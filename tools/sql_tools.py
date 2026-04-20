from langchain_community.agent_toolkits import SQLDatabaseToolkit
from langchain_community.utilities import SQLDatabase
from langchain_groq import ChatGroq

from config.settings import settings

# Schema is pre-injected in the system prompt, so only query execution tools are needed.
_QUERY_TOOLS = {"sql_db_query", "sql_db_query_checker"}


def get_sql_llm() -> ChatGroq:
    return ChatGroq(
        model=settings.GROQ_MODEL,
        temperature=0,
        api_key=settings.GROQ_API_KEY,
    )


def get_sql_tools(db: SQLDatabase, llm: ChatGroq) -> list:
    all_tools = SQLDatabaseToolkit(db=db, llm=llm).get_tools()
    return [t for t in all_tools if t.name in _QUERY_TOOLS]
