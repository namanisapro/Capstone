import sys
import os
import sqlite3
import threading
import argparse

# Parse args early to configure FastMCP properly
parser = argparse.ArgumentParser()
parser.add_argument("--transport", choices=["stdio", "sse", "streamable-http"], default="stdio")
parser.add_argument("--port", type=int, default=8002)
parser.add_argument("--host", type=str, default="127.0.0.1")
_args, _ = parser.parse_known_args()

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from mcp.server.fastmcp import FastMCP
from config.settings import settings

# Configure FastMCP with host/port for SSE transport
mcp = FastMCP(
    "reviewiq-tools",
    host=_args.host,
    port=_args.port,
)

# Separate locks: SQL and RAG can now run concurrently with each other
_sql_lock = threading.Lock()
_rag_lock = threading.Lock()

# Pre-warm models synchronously before accepting connections
# (model download can take several minutes on cold start — must complete before healthcheck passes)
def _prewarm():
    try:
        print("Pre-warming SQL agent...")
        from agents.sql_agent import get_sql_agent
        get_sql_agent()
        print("SQL agent ready.")
    except Exception as e:
        print(f"SQL pre-warm failed: {e}")
    try:
        print("Pre-warming RAG embedder (~1.3GB download on first run)...")
        from rag.embeddings.embedder import get_embedder
        get_embedder()
        print("RAG embedder ready.")
    except Exception as e:
        print(f"RAG pre-warm failed: {e}")

_prewarm()


@mcp.tool()
def query_database(query: str) -> str:
    """
    Query the Amazon product database to answer data-driven questions.
    Use for: counts, averages, rankings, statistics, prices, review volumes.

    Args:
        query: Natural language question about product data or statistics.

    Returns:
        Factual data retrieved directly from the database.
    """
    try:
        from agents.sql_agent import ask_sql_agent
        with _sql_lock:
            result = ask_sql_agent(query)
        return result
    except Exception as e:
        return f"Database query failed: {str(e)}"


@mcp.tool()
def search_reviews(query: str) -> str:
    """
    Search Amazon customer reviews to answer opinion-based questions.
    Use for: sentiment, pros/cons, customer opinions, product verdicts.

    Args:
        query: Natural language question about product opinions or reviews.

    Returns:
        Structured answer with Pros, Cons, and Verdict based on real reviews.
    """
    try:
        # Call RAG pipeline DIRECTLY — do NOT call agents.rag_agent here.
        # agents.rag_agent uses this MCP tool itself, so calling it would
        # create an infinite loop: MCP → ask_rag_agent → MCP → deadlock.
        from rag.retrieval.retriever import ChromaRetriever, extract_filters
        from rag.retrieval.re_ranker import rerank
        from rag.prompts.rag_prompt import build_rag_prompt
        from langchain_groq import ChatGroq
        with _rag_lock:
            retriever = ChromaRetriever(k=20)
            filters   = extract_filters(query)
            documents = retriever.retrieve(query, filters)
            documents = rerank(query, documents, top_n=5)
            if not documents:
                return "No relevant reviews found for that query."
            prompt = build_rag_prompt(query, documents)
            llm    = ChatGroq(
                model=settings.GROQ_MODEL,
                temperature=0.1,
                api_key=settings.GROQ_API_KEY,
            )
            return llm.invoke(prompt).content
    except Exception as e:
        return f"RAG search failed: {str(e)}"


if __name__ == "__main__":
    if _args.transport in ("sse", "streamable-http"):
        print(f"Starting MCP server on http://{_args.host}:{_args.port}")
        print(f"MCP endpoint: http://{_args.host}:{_args.port}/mcp")
        mcp.run(transport="streamable-http")
    else:
        # stdio transport (may timeout on long operations)
        import io
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, line_buffering=True)
        sys.stderr = io.TextIOWrapper(sys.stderr.buffer, line_buffering=True)
        mcp.run(transport="stdio")
