"""
rag_tool.py — RAG pipeline exposed as a LangChain tool.
Routes through MCP server (port 8002) via persistent connection.
"""

from langchain_core.tools import tool
from agents.mcp.client import call_mcp_tool


@tool
def search_reviews(query: str) -> str:
    """
    Search Amazon customer reviews to answer opinion-based questions.
    Use this tool when the user asks about:
    - What customers think or say about a product/category
    - Pros and cons of products
    - Whether a product is worth buying
    - Common complaints or praise
    - Sentiment or experience with products

    Args:
        query: Natural language question about product opinions or reviews.

    Returns:
        Structured answer with Pros, Cons, and Verdict based on real reviews.
    """
    return call_mcp_tool("search_reviews", query)
