"""
RetainIQ — LangGraph Workflow Graph
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Constructs and compiles the agentic pipeline as a StateGraph.

Pipeline topology (linear, left to right):
    analyzer → rag_retriever → reasoner → planner → report_generator → END

The graph is compiled once per call to build_retention_graph().
run_retention_pipeline() is the public entry point used by the app.
"""

# ══════════════════════════════════════════════════════════════
# IMPORTS
# ══════════════════════════════════════════════════════════════
from langgraph.graph import StateGraph, END

from src.agent.state import AgentState
from src.agent.nodes import (
    analyzer_node,
    rag_retriever_node,
    reasoner_node,
    planner_node,
    report_generator_node,
)


# ══════════════════════════════════════════════════════════════
# GRAPH BUILDER
# Registers all 5 nodes and wires linear edges between them.
# ══════════════════════════════════════════════════════════════
def build_retention_graph() -> StateGraph:
    """
    Construct and compile the RetainIQ LangGraph pipeline.

    Returns:
        A compiled StateGraph ready for invocation.
    """
    graph = StateGraph(AgentState)

    # ── Register Nodes ──────────────────────────────────────────
    graph.add_node("analyzer",        analyzer_node)
    graph.add_node("rag_retriever",   rag_retriever_node)
    graph.add_node("reasoner",        reasoner_node)
    graph.add_node("planner",         planner_node)
    graph.add_node("report_generator", report_generator_node)

    # ── Define Linear Execution Flow ────────────────────────────
    graph.set_entry_point("analyzer")
    graph.add_edge("analyzer",        "rag_retriever")
    graph.add_edge("rag_retriever",   "reasoner")
    graph.add_edge("reasoner",        "planner")
    graph.add_edge("planner",         "report_generator")
    graph.add_edge("report_generator", END)

    return graph.compile()


# ══════════════════════════════════════════════════════════════
# PUBLIC ENTRY POINT
# Called by app.py to run the full pipeline for one customer.
# ══════════════════════════════════════════════════════════════
def run_retention_pipeline(
    customer_profile: dict,
    selected_model: str = "Logistic Regression"
) -> AgentState:
    """
    Execute the full 5-node retention pipeline for a given customer.

    Args:
        customer_profile: Dictionary of 21 customer feature values.
        selected_model:   Name of the ML model to use for prediction.

    Returns:
        Final AgentState populated with all node outputs.
    """
    graph = build_retention_graph()

    # Initialise the shared state with sensible defaults
    initial_state: AgentState = {
        # ── Inputs ──────────────────────────────────────────────
        "customer_profile": customer_profile,
        "selected_model":   selected_model,

        # ── ML Prediction (filled by analyzer_node) ─────────────
        "churn_probability": 0.0,
        "churn_risk_level":  "unknown",
        "top_risk_factors":  [],

        # ── RAG Outputs (filled by rag_retriever_node) ───────────
        "retrieved_strategies": [],
        "retrieval_query":      "",

        # ── Reasoning Trace (filled by reasoner_node) ───────────
        "reasoning_steps":  [],
        "customer_segment": "Standard Customer",

        # ── Plan Outputs (filled by planner_node) ───────────────
        "primary_strategy":       {},
        "secondary_strategies":   [],
        "action_timeline":        [],
        "estimated_retention_lift": "N/A",

        # ── Report (filled by report_generator_node) ────────────
        "final_report":    "",
        "report_metadata": {},

        # ── Pipeline Control ─────────────────────────────────────
        "current_node":    "start",
        "completed_nodes": [],
        "error":           None,
    }

    return graph.invoke(initial_state)
