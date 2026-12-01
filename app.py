import streamlit as st
from langgraph.graph import StateGraph, START, END
from typing import Dict, Any, Optional, TypedDict
from langchain_openai import ChatOpenAI
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from supabase import create_client, Client
import os
import re
import traceback
from dotenv import load_dotenv
load_dotenv()

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
DEFAULT_LLM_MODEL = "baidu/ernie-5.5-flash-preview:free"
MAX_SQL_ATTEMPTS = 3
SQL_FAILURE_MESSAGE = (
    "Sorry, I couldn't build a working database query for that question after "
    f"{MAX_SQL_ATTEMPTS} attempts. Please try rephrasing it, for example by naming "
    "the state, district, crop or year explicitly."
)


def get_secret(name):
    """Read a setting from Streamlit secrets, falling back to environment variables / .env."""
    try:
        value = st.secrets.get(name)
    except Exception:  # st.secrets raises when no secrets.toml exists
        value = None
    return value or os.getenv(name)


def describe_api_error(exc: Exception, _depth: int = 0) -> str | None:
    """Plain-language message for common OpenRouter/API failures, or None if it's something else.

    Also checks the wrapped cause (__cause__ / __context__), since LangGraph or the agent may
    re-raise the original API error inside another exception.
    """
    status = getattr(exc, "status_code", None) or getattr(getattr(exc, "response", None), "status_code", None)
    name = " ".join(cls.__name__ for cls in type(exc).__mro__)  # class name plus base classes
    if status == 429 or "RateLimit" in name:
        return ("The AI service is busy right now: the shared free quota has been used up. "
                "Please try again in a few minutes, or paste your own OpenRouter API key in the sidebar.")
    if status in (401, 403) or "Authentication" in name or "PermissionDenied" in name:
        return "The OpenRouter API key was rejected. Check the key in the sidebar or the app's secrets."
    if status == 402 or "InsufficientCredits" in name:
        return "The OpenRouter account is out of credits for this model. Try again later or use your own key."
    if status in (502, 503) or "APIConnection" in name or "APITimeout" in name or "InternalServer" in name:
        return "The AI service didn't respond. Please try again in a moment."
    inner = exc.__cause__ or exc.__context__
    if _depth < 2 and inner is not None and inner is not exc:
        return describe_api_error(inner, _depth + 1)
    return None


def show_api_error(exc: Exception) -> None:
    """Show a failed AI request in the page instead of Streamlit's uncaught-exception box."""
    message = describe_api_error(exc)
    if message:
        print(f"AI request failed: {exc!r}")
        st.warning(message)
    else:
        traceback.print_exception(exc)
        st.error("Sorry, something went wrong while answering. Please try again.")
        with st.expander("Technical details"):
            st.code("".join(traceback.format_exception(exc)), language=None)


LLM_MODEL = get_secret("OPENROUTER_MODEL") or DEFAULT_LLM_MODEL
OPENROUTER_API_KEY = get_secret("OPENROUTER_API_KEY")  # may be replaced by the sidebar input below


def get_llm():
    return ChatOpenAI(model=LLM_MODEL, api_key=OPENROUTER_API_KEY, base_url=OPENROUTER_BASE_URL, temperature=0.2)


def get_supabase() -> Client:
    return create_client(get_secret("SUPABASE_PROJECT_URL"), get_secret("SUPABASE_API_KEY"))


def strip_think(text: str) -> str:
    """Remove <think>...</think> reasoning a reasoning model may put in its reply."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE)
    return text.split("</think>")[-1].strip()


def extract_sql(text: str) -> str:
    """Pull the SQL statement out of an LLM reply (drops think text, ``` fences and leading prose)."""
    text = strip_think(text)
    fenced = re.findall(r"```(?:sql|postgresql|postgres)?\s*(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if fenced:
        text = fenced[-1]
    start = re.search(r"^\s*(with|select)\b", text, flags=re.IGNORECASE | re.MULTILINE)
    if start:
        text = text[start.start():]
    return text.strip().rstrip(";").strip()


FORBIDDEN_SQL = re.compile(
    r"\b(insert|update|delete|merge|drop|alter|create|truncate|grant|revoke|copy|call|do|execute|"
    r"prepare|into|vacuum|lock|set|reset|refresh|comment|listen|notify)\b",
    re.IGNORECASE,
)


def validate_sql(sql: str) -> Optional[str]:
    """Return an error message unless `sql` is a single read-only SELECT/WITH statement."""
    body = re.sub(r"'(?:[^']|'')*'", "''", sql)       # ignore string literal contents
    body = re.sub(r'"(?:[^"]|"")*"', '""', body)       # ignore quoted identifiers
    body = re.sub(r"--[^\n]*|/\*.*?\*/", " ", body, flags=re.DOTALL)  # ignore comments
    body = body.strip().rstrip(";").strip()
    if not re.match(r"(select|with)\b", body, flags=re.IGNORECASE):
        return "Only a single SELECT (or WITH ... SELECT) statement is allowed."
    if ";" in body:
        return "Only a single SQL statement is allowed (found ';')."
    forbidden = FORBIDDEN_SQL.search(body)
    if forbidden:
        return f"Only read-only queries are allowed (found '{forbidden.group(1).upper()}')."
    return None


def sql_ilike_contains(value: str) -> str:
    """Quote `value` as a SQL string literal '%value%' for ILIKE, escaping quotes and LIKE wildcards."""
    escaped = value.replace("\x00", "").replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
    return "'%" + escaped.replace("'", "''") + "%'"


# --- Backend Logic ---

class SamarthGraphState(TypedDict):
    user_query: str
    sql_query: str
    db_result: Any
    summary: str
    error: str
    verification: str
    retries: int

def process_user_query(state: SamarthGraphState) -> Dict[str, Any]:
    """
    Analyzes the user query, fetches exact values from the DB,
    and generates an aggregated SQL query using the OpenRouter LLM.
    """
    print(f"Node 1 : PRE-PROCESSING AND GENERATING SQL (using {LLM_MODEL})")

    current_retries = state.get("retries", 0)
    user_query = state['user_query']
    potential_entities = re.findall(r"'([^']*)'|\"([^\"]*)\"|(\b[A-Z][a-zA-Z\s]+\b)", user_query)
    value_hints = []
    entities_to_check = [item for sublist in potential_entities for item in sublist if item]
    
    if entities_to_check:
        print(f"--- Found potential entities to check: {entities_to_check} ---")
        try:
            supabase: Client = get_supabase()
            for entity in entities_to_check:
                # The entity comes from user text: pass it only as an escaped string literal.
                pattern = sql_ilike_contains(entity)
                query = (
                    "SELECT DISTINCT state, district, crop, season FROM master_data_view WHERE "
                    + " OR ".join(f"{column} ILIKE {pattern}" for column in ("state", "district", "crop", "season"))
                    + " LIMIT 3"
                )
                response = supabase.rpc('execute_sql', {'query': query}).execute()
                if response.data:
                    value_hints.append(f"Hint: For the term '{entity}', the database contains these related values: {response.data}")
        except Exception as e:
            print(f"--- Value lookup failed: {e} ---")

    llm = get_llm()
    
    prompt_string = """You are a world-class SQL generation expert. Your task is to convert the user's query into a precise and correct SQL query for a PostgreSQL database.

    ## Database Schema
    Table Name: master_data_view
Column Name,Data Type,Description
country,TEXT,"The country where the data was recorded (e.g., 'India')."
state,TEXT,The state or region within the country.
district,TEXT,The district within the state. Can be NULL if not available.
crop,TEXT,"The name of the crop, fruit, or vegetable."
year,TEXT,"The production year, often a range (e.g., '2019-20')."
season,TEXT,"The crop season (e.g., 'Kharif', 'Rabi'). Can be NULL."
area,NUMERIC,"The area of land used for cultivation, in hectares."
production,NUMERIC,"The volume of production, usually in tonnes."
temperature_c,NUMERIC,"The average temperature in Celsius."
humidity_percent,NUMERIC,"The average relative humidity in percent."
ph,NUMERIC,"The pH level of the soil."
rainfall_mm,NUMERIC,"The total rainfall in millimeters."
wind_speed_m_s,NUMERIC,"The average wind speed in meters per second."
solar_radiation_mj_m2_day,NUMERIC,"The solar radiation in MJ/m^2/day."
n_req_kg_per_ha,NUMERIC,"The recommended Nitrogen fertilizer amount in kg per hectare."
p_req_kg_per_ha,NUMERIC,"The recommended Phosphorus fertilizer amount in kg per hectare."
k_req_kg_per_ha,NUMERIC,"The recommended Potassium fertilizer amount in kg per hectare."
source_table,TEXT,"The original table name the data was imported from."

    ## CRITICAL AGGREGATION RULE
    If a user asks for a metric (like production, humidity, wind speed) for a broad area like a state or country, you MUST use an aggregate function (`AVG`, `SUM`) to provide a single summary value.
    - For production, use `SUM(production)`.
    - For climate data (humidity, wind speed, temperature, rainfall), use `AVG()`.
    - **Example:** If the query is "humidity in West Bengal", the correct SQL is `SELECT AVG(humidity_percent) FROM master_data_view WHERE state ILIKE 'West Bengal'`.
    - **Do NOT return multiple rows** for different districts unless the user explicitly asks for a "district-wise list" or "for a district" like that or similar.
    - Whenever you use an aggregate function like AVG(), SUM(), MAX(), etc., you MUST give the resulting column a clear name using the AS keyword. For example: SELECT AVG(production) AS average_production FROM ...
    ## Important Rules
    1.  **Use the provided hints to ensure correct spelling and capitalization.** The hints show you the real data from the database.
    2.  Always use the `ILIKE` operator for case-insensitive text comparisons.
    3.  Generate only the SQL query and nothing else. Do not wrap it in markdown.
    4.  Example - User can write query like - 'List the humidity and wind speed for Rice cultivation in West Bengal in 2012' so you have to identify either to use 'SUM' or 'SELECT' or 'AVG' based on the user query, because only state is mentioned not district in this example query.
    5. For 'text','varchar' data type columns,always use techniques like LIKE or = for filtering. Example - WHERE state LIKE '%Karnataka%', Not WHERE state = 'Karnataka'
    ## User Query
    {user_query}

    ## Data Hints (Use these for correct spelling)
    {value_hints}
    
    ## Self-Correction Info (If this is a retry)
    Previous Error: {error}
    Previous Failed Query: {sql_query}
    ## Final SQL Query:
    """
    
    prompt = PromptTemplate(
        input_variables=["user_query", "value_hints", "error", "sql_query"],
        template=prompt_string
    )
    
    chain = prompt | llm | StrOutputParser()
    
    response = chain.invoke({
        "user_query": user_query,
        "value_hints": '\n'.join(value_hints) if value_hints else "No specific value hints found.",
        "error": state.get('error', 'N/A'),
        "sql_query": state.get('sql_query', 'N/A')
    })
    
    sql_query = extract_sql(response)

    return {"sql_query": sql_query, "retries": current_retries + 1}

def execute_sql_via_api(state: SamarthGraphState) -> dict:
    print("Node 2 : EXECUTING SQL QUERY VIA API")

    sql_query = state.get("sql_query")
    if not sql_query:
        return {"error": "No SQL query found in state."}

    rejection = validate_sql(sql_query)
    if rejection:
        print(f"---REJECTED SQL: {rejection}---")
        return {"db_result": None, "error": f"Rejected generated SQL: {rejection}"}

    try:
        supabase: Client = get_supabase()

        response = supabase.rpc('execute_sql', {'query': sql_query}).execute()
        data = response.data

        print(f"---SUCCESS: Query executed. Found {len(data) if data else 0} records.---")
        return {"db_result": data, "error": ""}

    except Exception as e:
        error_message = f"API Execution Error: {e}"
        print(f"---ERROR: {error_message}---")
        return {"db_result": None, "error": error_message}

# def verify_db_result(state: SamarthGraphState) -> Dict[str, str]:
#     llm = get_llm()
#     print("Node 3: VERIFYING DATABASE RESULT")
#     prompt_string = """You are an expert data analyst and SQL query expert, your task is to verify if the database result is relevant to the user query.
#     Databse Result: {db_result}
#     User Query: {user_query}
#     Important points to note:
#     1. If the database result is relevant to the user query, respond with "YES" only.
#     2. If the database result is not relevant to the user query, respond with "NO" and Reason for non relevance only.
#     3. If the database result is empty or null, respond with "NULL" only.
#     4. Do not provide any explanations or additional text.
#     """

#     prompt = PromptTemplate(
#         input_variables=["db_result", "user_query"],
#         template=prompt_string
#     )

#     chain = prompt | llm
    
#     response = chain.invoke({"db_result": state['db_result'], "user_query": state['user_query']})
#     verification = response.content.strip()
#     return {"verification": verification}

def generate_summary(state: SamarthGraphState) -> Dict[str, str]:
    llm = get_llm()
    print("Node 4 : GENERATING NATURAL LANGUAGE SUMMARY")
    prompt_string = """You are an expert data analyst and SQL query expert, your task is to generate a natural language summary from the database result.
    Databse Result: {db_result}
    User Query: {user_query}
    Important points to note:
    1. Generate a concise and informative summary based on the database result.
    2. Do not make any assumptions about the data beyond what is provided.
    3. Provide the summary in 3-10 lines.
    """

    prompt = PromptTemplate(
        input_variables=["db_result", "user_query"],
        template=prompt_string
    )

    chain = prompt | llm | StrOutputParser()
    
    response = chain.invoke({"db_result": state['db_result'], "user_query": state['user_query']})
    summary = strip_think(response)
    return {"summary": summary}


def report_sql_failure(state: SamarthGraphState) -> Dict[str, str]:
    print(f"---GIVING UP after {state.get('retries', 0)} failed SQL attempts: {state.get('error')}---")
    return {"summary": SQL_FAILURE_MESSAGE}

def decide_after_sql_execution(state: SamarthGraphState) -> str:
    if state.get("error"):
        if state.get("retries", 0) >= MAX_SQL_ATTEMPTS:
            print("---DECISION: SQL Error detected and retry limit reached. Giving up.---")
            return "give_up"
        print("---DECISION: SQL Error detected. Revisiting query generation.---")
        return "revisit"
    else:
        print("---DECISION: SQL execution successful. Proceeding to verification.---")
        return "proceed"

def decide_after_verification(state: SamarthGraphState) -> str:
    if state.get("verification") == "YES":
        print("---DECISION: Verification successful. Proceeding to summary generation.---")
        return "proceed"
    else:
        print("---DECISION: Verification failed. Revisiting query generation.---")
        return "revisit"

workflow = StateGraph(SamarthGraphState)
workflow.add_node("process_user_query", process_user_query)
workflow.add_node("execute_sql_via_api", execute_sql_via_api)
workflow.add_node("generate_summary", generate_summary)
workflow.add_node("report_sql_failure", report_sql_failure)

workflow.add_edge(START, "process_user_query")
workflow.add_edge("process_user_query", "execute_sql_via_api")

workflow.add_conditional_edges(
    "execute_sql_via_api",
    decide_after_sql_execution, 
    {
        "revisit": "process_user_query",
        "proceed": "generate_summary",
        "give_up": "report_sql_failure",
    }
)
workflow.add_edge("generate_summary", END)
workflow.add_edge("report_sql_failure", END)

app = workflow.compile()

# --- Streamlit UI Logic ---

st.title("Samarth Q&A on Agriculture using Intelligent AI System" )

# The app's own key (secrets / env) is the default; a key typed in the sidebar overrides it.
default_api_key = OPENROUTER_API_KEY
user_api_key = st.sidebar.text_input(
    "OpenRouter API Key (optional)" if default_api_key else "OpenRouter API Key",
    type="password",
    help="Optional: use your own key. Leave empty to use the app's built-in key." if default_api_key else None,
).strip()
OPENROUTER_API_KEY = user_api_key or default_api_key
if user_api_key:
    st.sidebar.caption("Using your OpenRouter API key.")
elif default_api_key:
    st.sidebar.caption("Using the app's built-in OpenRouter key.")

missing_secrets = [name for name in ("SUPABASE_PROJECT_URL", "SUPABASE_API_KEY") if not get_secret(name)]
if missing_secrets:
    st.error(f"Missing secrets: {', '.join(missing_secrets)}. Add them to .streamlit/secrets.toml (or the app's Secrets settings).")
    st.stop()
if not OPENROUTER_API_KEY:
    st.info("Please enter your OpenRouter API Key in the sidebar to begin.")
    st.stop()

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

if prompt := st.chat_input("Ask a question about India's agricultural data..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        # LLM errors are not caught inside the graph, so a rate limit stops it at once
        # instead of going through the SQL self-correction retries.
        try:
            with st.spinner("Thinking..."):
                initial_state = {
                    "user_query": prompt,
                    "sql_query": "",
                    "db_result": None,
                    "summary": "",
                    "error": "",
                    "verification": "",
                    "retries": 0,
                }
                final_state = app.invoke(initial_state)
        except Exception as e:
            # Rate limit, bad key, outage...: show a message, keep the chat usable, save nothing to history
            st.session_state.messages.pop()
            show_api_error(e)
        else:
            response = final_state.get("summary", "Sorry, I encountered an error and could not find an answer.")
            st.markdown(response)
            st.session_state.messages.append({"role": "assistant", "content": response})
