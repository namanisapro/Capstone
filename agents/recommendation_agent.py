"""
recommendation_agent.py — Product recommendation specialist agent.

Uses both query_database (SQL) and search_reviews (RAG).
Filters by price, rating, and category from SQL, then validates
with real customer sentiment from RAG before recommending.
Called by the Supervisor via A2A handoff.
"""

import threading
from typing import Any, Optional
from langchain.agents import create_agent
from langchain_core.messages import SystemMessage
from langchain_core.runnables.config import RunnableConfig
from langchain_groq import ChatGroq

from config.settings import settings
from agents.tools.rag_tool import search_reviews
from agents.tools.sql_tool import query_database

_agent: Optional[Any] = None
_lock = threading.Lock()

_SYSTEM_PROMPT = SystemMessage(content="""You are the ShopSense AI recommendation specialist.
Your job is to recommend the best products based on user criteria like price, use case, or category.

You have two tools:
- query_database: filter products by price, rating, category, review count
- search_reviews: validate shortlisted products with real customer opinions

Always follow this order:
1. Call query_database to find products matching the criteria
   - Filter by price range if mentioned (products.price)
   - Filter by category if mentioned (products.main_category)
   - Sort by average_rating DESC, rating_number DESC
   - Limit to top 5 candidates
2. Call search_reviews for the top candidates to validate with customer sentiment
3. Rank final recommendations combining objective stats + customer sentiment

Return your answer in this format:
**Top Recommendations:**

1. [Product Name] — ⭐ X.X/5 | $XX | XXXX reviews
   Why: [2-3 sentence justification from reviews]

2. [Product Name] — ⭐ X.X/5 | $XX | XXXX reviews
   Why: [2-3 sentence justification from reviews]

**Best Pick:** [Product Name] — [One sentence on why it wins overall]""")


def get_recommendation_agent():
    global _agent
    if _agent is None:
        with _lock:
            if _agent is None:
                llm    = ChatGroq(
                    model=settings.GROQ_MODEL,
                    temperature=0.1,
                    api_key=settings.GROQ_API_KEY,
                )
                _agent = create_agent(
                    model=llm,
                    tools=[query_database, search_reviews],
                    system_prompt=_SYSTEM_PROMPT,
                )
    return _agent


_ISOLATED_CONFIG = RunnableConfig(recursion_limit=25, configurable={})


def _extract_failed_generation(exc: Exception) -> str:
    body = getattr(exc, "body", None)
    if isinstance(body, dict):
        return body.get("error", {}).get("failed_generation", "").strip()
    import re
    m = re.search(r"'failed_generation':\s*'(.*?)'(?=\s*\})", str(exc), re.DOTALL)
    return m.group(1).strip() if m else ""


def ask_recommendation_agent(query: str) -> str:
    agent = get_recommendation_agent()
    try:
        result = agent.invoke(
            {"messages": [{"role": "user", "content": query}]},
            config=_ISOLATED_CONFIG,
        )
        messages = result.get("messages", [])
        for msg in reversed(messages):
            if hasattr(msg, "content") and msg.content:
                if not (hasattr(msg, "tool_calls") and msg.tool_calls):
                    return msg.content.strip()
        return "No answer from recommendation agent."
    except Exception as exc:
        answer = _extract_failed_generation(exc)
        if answer:
            return answer
        raise
