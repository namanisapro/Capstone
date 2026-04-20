import asyncio
import os
import threading
import traceback
from pathlib import Path
from dotenv import load_dotenv
from langchain_mcp_adapters.client import MultiServerMCPClient
from langsmith import traceable

load_dotenv(Path(__file__).resolve().parent.parent.parent / ".env")

_MCP_URL = os.getenv("MCP_SSE_URL", "http://127.0.0.1:8002/mcp")

_loop = asyncio.new_event_loop()
threading.Thread(target=_loop.run_forever, daemon=True).start()


@traceable(name="mcp_tool_call")
def call_mcp_tool(tool_name: str, query: str, timeout: int = 120) -> str:

    async def _invoke():
        config = {"reviewiq": {"url": _MCP_URL, "transport": "streamable_http"}}
        client = MultiServerMCPClient(config)
        raw_tools = await client.get_tools()
        tools = {t.name: t for t in raw_tools}
        print(f"[MCP client] Connected. Tools: {list(tools.keys())}")
        tool = tools.get(tool_name)
        if tool is None:
            return f"[MCP error: tool '{tool_name}' not found. Available: {list(tools.keys())}]"
        result = await tool.ainvoke({"query": query})
        if isinstance(result, list):
            return result[0].get("text", str(result)) if result else ""
        return str(result)

    try:
        future = asyncio.run_coroutine_threadsafe(
            asyncio.wait_for(_invoke(), timeout=timeout), _loop
        )
        return future.result(timeout=timeout + 5)
    except asyncio.TimeoutError:
        return f"[MCP error: tool '{tool_name}' timed out after {timeout}s]"
    except Exception as exc:
        traceback.print_exc()
        return f"[MCP error: {exc}]"
