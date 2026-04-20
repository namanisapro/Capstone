"""
graph.py — ShopSense AI main orchestrator.

Defines ALL node functions and builds the LangGraph StateGraph.
Each agent file contains only its own create_agent logic.
This file owns the graph topology.

Architecture:
  StateGraph(ShopSenseAIState)

  Nodes:
    guardrail            ← topic relevance check (rejects off-topic queries)
    supervisor           ← routing LLM node (no hardcoded logic)
    rag_agent            ← RAG specialist node
    sql_agent            ← SQL specialist node
    comparison_agent     ← comparison specialist node
    trend_agent          ← trend specialist node
    recommendation_agent ← recommendation specialist node

  Edges:
    START → guardrail → supervisor (if relevant) | END (if rejected)
    supervisor →(conditional on state["next"])→ specialist | END
    every specialist → supervisor   (always returns to supervisor)

A2A flow:
  guardrail passes → supervisor decides → specialist runs + writes to state
  → back to supervisor → decides again → ... → END + final_answer
"""

import time
from langgraph.graph import StateGraph, START, END

from agents.state import ShopSenseAIState
from agents.guardrails import check_topic_relevance, check_ethical, ensure_answer
from agents.supervisor import run_supervisor
from agents.rag_agent import ask_rag_agent
from agents.sql_agent import ask_sql_agent
from agents.comparison_agent import ask_comparison_agent
from agents.trend_agent import ask_trend_agent
from agents.recommendation_agent import ask_recommendation_agent


# ── Node functions ────────────────────────────────────────────────────────────

def guardrail_node(state: ShopSenseAIState) -> dict:
    """Runs topic relevance + ethical checks before any agent is invoked."""
    query = state["query"]

    # Ethical checks first (injection, fake reviews, prompt extraction)
    is_safe, rejection = check_ethical(query)
    if not is_safe:
        return {"guardrail_passed": False, "final_answer": rejection}

    # Topic relevance
    is_relevant, rejection = check_topic_relevance(query)
    if not is_relevant:
        return {"guardrail_passed": False, "final_answer": rejection}

    return {"guardrail_passed": True}


def _route_guardrail(state: ShopSenseAIState) -> str:
    return "supervisor" if state.get("guardrail_passed", True) else END


def supervisor_node(state: ShopSenseAIState) -> dict:
    """Calls supervisor LLM to decide next agent or END."""
    decision = run_supervisor(state)
    update: dict = {"next": decision.next_agent}
    if decision.next_agent == "END":
        if decision.final_answer:
            update["final_answer"] = decision.final_answer
        else:
            # LLM left ANSWER blank — use the best available agent result
            answer = (
                state.get("comparison_result")
                or state.get("trend_result")
                or state.get("recommendation_result")
                or state.get("rag_result")
                or state.get("sql_result")
                or ""
            )
            update["final_answer"] = answer
    return update


def rag_agent_node(state: ShopSenseAIState) -> dict:
    """Runs RAG specialist, writes result to state."""
    result        = ask_rag_agent(state["query"])
    agents_called = list(state.get("agents_called") or []) + ["rag_agent"]
    return {"rag_result": result, "agents_called": agents_called}


def sql_agent_node(state: ShopSenseAIState) -> dict:
    """Runs SQL specialist, writes result to state."""
    result        = ask_sql_agent(state["query"])
    agents_called = list(state.get("agents_called") or []) + ["sql_agent"]
    return {"sql_result": result, "agents_called": agents_called}


def comparison_agent_node(state: ShopSenseAIState) -> dict:
    """Runs comparison specialist, writes result to state."""
    result        = ask_comparison_agent(state["query"])
    agents_called = list(state.get("agents_called") or []) + ["comparison_agent"]
    return {"comparison_result": result, "agents_called": agents_called}


def trend_agent_node(state: ShopSenseAIState) -> dict:
    """Runs trend specialist, writes result to state."""
    result        = ask_trend_agent(state["query"])
    agents_called = list(state.get("agents_called") or []) + ["trend_agent"]
    return {"trend_result": result, "agents_called": agents_called}


def recommendation_agent_node(state: ShopSenseAIState) -> dict:
    """Runs recommendation specialist, writes result to state."""
    result        = ask_recommendation_agent(state["query"])
    agents_called = list(state.get("agents_called") or []) + ["recommendation_agent"]
    return {"recommendation_result": result, "agents_called": agents_called}


# ── Routing function (reads LLM decision from state) ─────────────────────────

def _route(state: ShopSenseAIState) -> str:
    return state.get("next", "END")


# ── Build and compile the StateGraph ─────────────────────────────────────────

def _build_graph():
    builder = StateGraph(ShopSenseAIState)

    # Register all nodes
    builder.add_node("guardrail",             guardrail_node)
    builder.add_node("supervisor",            supervisor_node)
    builder.add_node("rag_agent",             rag_agent_node)
    builder.add_node("sql_agent",             sql_agent_node)
    builder.add_node("comparison_agent",      comparison_agent_node)
    builder.add_node("trend_agent",           trend_agent_node)
    builder.add_node("recommendation_agent",  recommendation_agent_node)

    # Entry — guardrail first, then supervisor if query is relevant
    builder.add_edge(START, "guardrail")
    builder.add_conditional_edges("guardrail", _route_guardrail, {"supervisor": "supervisor", END: END})

    # Supervisor routes to specialist or END based on LLM decision
    builder.add_conditional_edges(
        "supervisor",
        _route,
        {
            "rag_agent":             "rag_agent",
            "sql_agent":             "sql_agent",
            "comparison_agent":      "comparison_agent",
            "trend_agent":           "trend_agent",
            "recommendation_agent":  "recommendation_agent",
            "END":                   END,
        },
    )

    # Every specialist always returns to supervisor after completing
    builder.add_edge("rag_agent",             "supervisor")
    builder.add_edge("sql_agent",             "supervisor")
    builder.add_edge("comparison_agent",      "supervisor")
    builder.add_edge("trend_agent",           "supervisor")
    builder.add_edge("recommendation_agent",  "supervisor")

    return builder.compile()


_graph = _build_graph()


# ── Public entry point ────────────────────────────────────────────────────────

def ask(question: str) -> dict:
    """
    Main entry point. Runs the full multi-agent graph for a user question.

    Returns:
        answer:        final synthesized response
        agents_called: A2A chain (which specialists were invoked)
        time_taken:    wall-clock seconds
    """
    start = time.time()

    initial_state: dict = {
        "query":                  question,
        "messages":               [],
        "agents_called":          [],
        "next":                   "",
        "rag_result":             "",
        "sql_result":             "",
        "comparison_result":      "",
        "trend_result":           "",
        "recommendation_result":  "",
        "final_answer":           "",
        "time_taken":             0.0,
        "guardrail_passed":       True,
    }

    result = _graph.invoke(initial_state)

    return {
        "answer":           ensure_answer(result.get("final_answer", "")),
        "agents_called":    result.get("agents_called", []),
        "guardrail_passed": result.get("guardrail_passed", True),
        "time_taken":       round(time.time() - start, 2),
    }
