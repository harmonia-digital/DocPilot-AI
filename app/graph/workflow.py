"""
DocPilot AI – LangGraph workflow definition.

Real graph with:
  - Typed state (DocPilotState)
  - START → ingest → supervisor → conditional fan-out → merge → risk → email → report → END
  - Conditional edges that branch based on Supervisor decision
  - Parallel agent execution via Send() API
"""

from __future__ import annotations

import time
from typing import Any, Literal

from langchain_community.callbacks import get_openai_callback

from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from app.graph.nodes import (
    node_email,
    node_executive_report,
    node_finance,
    node_ingest,
    node_legal,
    node_risk_score,
    node_sales,
    node_supervisor,
    node_task,
)
from app.logger import get_logger
from app.models.schemas import DocPilotState

logger = get_logger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
#  Routing function (conditional edge)
# ─────────────────────────────────────────────────────────────────────────────

def route_agents(state: dict[str, Any]) -> list[str]:
    """
    Conditional router: inspects the Supervisor decision and returns
    the list of agent node names to activate.

    This is used with ``add_conditional_edges`` in LangGraph to create
    a real branching graph — NOT a sequential pipeline.
    """
    s = DocPilotState(**state)

    if not s.supervisor_decision:
        logger.warning("route_agents.no_decision", fallback="task only")
        return ["task"]

    agents_map = {
        "legal": "legal",
        "finance": "finance",
        "sales": "sales",
        "task": "task",
    }

    selected = [
        agents_map[a]
        for a in s.supervisor_decision.agents_to_run
        if a in agents_map
    ]

    # Ensure task always runs
    if "task" not in selected:
        selected.append("task")

    logger.info("route_agents.selected", agents=selected)
    return selected


def _should_run_legal(state: dict[str, Any]) -> Literal["legal", "skip_legal"]:
    s = DocPilotState(**state)
    if s.supervisor_decision and "legal" in s.supervisor_decision.agents_to_run:
        return "legal"
    return "skip_legal"


def _should_run_finance(state: dict[str, Any]) -> Literal["finance", "skip_finance"]:
    s = DocPilotState(**state)
    if s.supervisor_decision and "finance" in s.supervisor_decision.agents_to_run:
        return "finance"
    return "skip_finance"


def _should_run_sales(state: dict[str, Any]) -> Literal["sales", "skip_sales"]:
    s = DocPilotState(**state)
    if s.supervisor_decision and "sales" in s.supervisor_decision.agents_to_run:
        return "sales"
    return "skip_sales"


# ─────────────────────────────────────────────────────────────────────────────
#  Graph builder
# ─────────────────────────────────────────────────────────────────────────────

def build_graph() -> CompiledStateGraph:
    """
    Construct and compile the DocPilot LangGraph.

    Graph topology (sequential conditional chain — avoids parallel writes):
        START → ingest → supervisor
                              ↓ (legal? or skip)
                           [legal / skip_legal]
                              ↓
                           (finance? or skip)
                           [finance / skip_finance]
                              ↓
                           (sales? or skip)
                           [sales / skip_sales]
                              ↓
                           task → risk_score → email → executive_report → END

    Each conditional branch is chained sequentially so that only one node
    writes to the shared state dict at a time, preventing
    InvalidUpdateError from concurrent writes to __root__.
    """
    graph = StateGraph(dict)

    # ── Add nodes ──────────────────────────────────────────────────────────
    graph.add_node("ingest", node_ingest)
    graph.add_node("supervisor", node_supervisor)
    graph.add_node("legal", node_legal)
    graph.add_node("finance", node_finance)
    graph.add_node("sales", node_sales)
    graph.add_node("task", node_task)
    graph.add_node("risk_score", node_risk_score)
    graph.add_node("email", node_email)
    graph.add_node("executive_report", node_executive_report)

    # Pass-through nodes for skipped optional agents
    graph.add_node("skip_legal", lambda s: s)
    graph.add_node("skip_finance", lambda s: s)
    graph.add_node("skip_sales", lambda s: s)

    # ── Linear spine: START → ingest → supervisor ──────────────────────────
    graph.add_edge(START, "ingest")
    graph.add_edge("ingest", "supervisor")

    # ── Sequential conditional chain ───────────────────────────────────────
    # 1. supervisor → legal or skip_legal
    graph.add_conditional_edges(
        "supervisor",
        _should_run_legal,
        {"legal": "legal", "skip_legal": "skip_legal"},
    )

    # 2. legal/skip_legal → finance or skip_finance
    graph.add_conditional_edges(
        "legal",
        _should_run_finance,
        {"finance": "finance", "skip_finance": "skip_finance"},
    )
    graph.add_conditional_edges(
        "skip_legal",
        _should_run_finance,
        {"finance": "finance", "skip_finance": "skip_finance"},
    )

    # 3. finance/skip_finance → sales or skip_sales
    graph.add_conditional_edges(
        "finance",
        _should_run_sales,
        {"sales": "sales", "skip_sales": "skip_sales"},
    )
    graph.add_conditional_edges(
        "skip_finance",
        _should_run_sales,
        {"sales": "sales", "skip_sales": "skip_sales"},
    )

    # 4. sales/skip_sales → task (always runs)
    graph.add_edge("sales", "task")
    graph.add_edge("skip_sales", "task")

    # ── Post-agent linear spine ────────────────────────────────────────────
    graph.add_edge("task", "risk_score")
    graph.add_edge("risk_score", "email")
    graph.add_edge("email", "executive_report")
    graph.add_edge("executive_report", END)

    return graph.compile()


# ─────────────────────────────────────────────────────────────────────────────
#  Public runner
# ─────────────────────────────────────────────────────────────────────────────

# Compiled graph singleton
_graph: CompiledStateGraph | None = None


def get_graph(force_rebuild: bool = False) -> CompiledStateGraph:
    """Return (or build and cache) the compiled LangGraph."""
    global _graph
    if _graph is None or force_rebuild:
        _graph = build_graph()
        logger.info("graph.compiled")
    return _graph


def run_pipeline(
    document_text: str,
    document_name: str = "document.pdf",
    query: str = "",
) -> DocPilotState:
    """
    Execute the full DocPilot pipeline for a given document.

    Args:
        document_text: Extracted plain text from the PDF.
        document_name: Original filename (used in report).
        query: Optional user query to guide retrieval focus.

    Returns:
        Final DocPilotState with all analyses and the executive report.
    """
    start_time = time.perf_counter()
    graph = get_graph()

    initial_state = DocPilotState(
        document_name=document_name,
        document_text=document_text,
        query=query,
    ).model_dump()

    logger.info("pipeline.start", document=document_name)
    with get_openai_callback() as cb:
        final_state_dict = graph.invoke(initial_state)
        final_state = DocPilotState(**final_state_dict)

    elapsed = time.perf_counter() - start_time

    if final_state.executive_report:
        final_state.executive_report.processing_time_seconds = round(elapsed, 2)
        final_state.executive_report.token_usage = {
            "prompt_tokens": cb.prompt_tokens,
            "completion_tokens": cb.completion_tokens,
            "total_tokens": cb.total_tokens,
        }
        final_state.executive_report.cost_usd = round(cb.total_cost, 5)

    logger.info(
        "pipeline.complete",
        document=document_name,
        elapsed_s=round(elapsed, 2),
        tokens=cb.total_tokens,
        cost_usd=round(cb.total_cost, 4),
        errors=len(final_state.errors),
    )
    return final_state
