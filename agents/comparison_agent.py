"""
comparison_agent.py — Product comparison specialist agent.

Directly calls query_database and search_reviews (no ReAct loop)
to avoid token accumulation from multi-step tool calls.
Combines results in a single structured LLM call.
"""

from langchain_core.messages import SystemMessage, HumanMessage
from langchain_groq import ChatGroq

from config.settings import settings
from agents.tools.rag_tool import search_reviews
from agents.tools.sql_tool import query_database

_MAX_TOOL_LEN = 1500  # truncate each tool result to stay within token limits

_SYSTEM_PROMPT = """You are the ShopSense AI comparison specialist.
Given SQL stats and customer review summaries for two or more products,
produce a structured side-by-side comparison.

Return your answer in this format:
| Feature      | Product A   | Product B   |
|--------------|-------------|-------------|
| Avg Rating   | X.X / 5     | X.X / 5     |
| Price        | $XX         | $XX         |
| Review Count | XXXX        | XXXX        |
| Pros         | ...         | ...         |
| Cons         | ...         | ...         |
| Verdict      | ...         | ...         |

End with a clear recommendation of which product to buy and why."""


def ask_comparison_agent(query: str) -> str:
    # Run SQL and RAG sequentially — both share the same background event loop
    try:
        sql_result = query_database.invoke(query)[:_MAX_TOOL_LEN]
    except Exception:
        sql_result = "Database query failed."
    try:
        rag_result = search_reviews.invoke(query)[:_MAX_TOOL_LEN]
    except Exception:
        rag_result = "Review search failed."

    # Step 3: single LLM call to combine into structured comparison
    context = (
        f"User query: {query}\n\n"
        f"Database stats:\n{sql_result}\n\n"
        f"Customer reviews:\n{rag_result}"
    )

    llm      = ChatGroq(model=settings.GROQ_MODEL, temperature=0.1, api_key=settings.GROQ_API_KEY)
    response = llm.invoke([
        SystemMessage(content=_SYSTEM_PROMPT),
        HumanMessage(content=context),
    ])
    return response.content.strip() or "No answer from comparison agent."
