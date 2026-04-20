"""
sql_tool.py — SQL tool exposed as a LangChain tool.
Routes through MCP server (port 8002) via persistent connection.
"""

from langchain_core.tools import tool
from agents.mcp.client import call_mcp_tool


@tool
def query_database(query: str) -> str:
    """
    Query the Amazon product database to answer data-driven questions.
    Use this tool when the user asks about:
    - Counts, averages, rankings, or statistics
    - How many reviews a product/category has
    - Average ratings of products or categories
    - Most reviewed or highest rated products
    - Price ranges or product listings
    - Verified vs unverified review counts
    - Year-wise or time-based trends

    Args:
        query: Natural language question about product data or statistics.

    Returns:
        Factual data retrieved directly from the database.
    """
    return call_mcp_tool("query_database", query)
