"""
RetainIQ — LangGraph Workflow Graph
Defines the agentic pipeline as a StateGraph with conditional routing.
"""
from langgraph.graph import StateGraph, END

from src.agent.state import AgentState
from src.agent.nodes import (
    analyzer_node,
    rag_retriever_node,
    reasoner_node,
    planner_node,
    report_generator_node,
)


def build_retention_graph() -> StateGraph:
    """
    Constructs the RetainIQ LangGraph agentic pipeline.
    
    Pipeline:
        analyzer → rag_retriever → reasoner → planner → report_generator → END
    
    Returns:
        A compiled LangGraph StateGraph
    """
    graph = StateGraph(AgentState)

    # Register all nodes
    graph.add_node("analyzer", analyzer_node)
    graph.add_node("rag_retriever", rag_retriever_node)
    graph.add_node("reasoner", reasoner_node)
    graph.add_node("planner", planner_node)
    graph.add_node("report_generator", report_generator_node)

    # Linear pipeline edges
    graph.set_entry_point("analyzer")
    graph.add_edge("analyzer", "rag_retriever")
    graph.add_edge("rag_retriever", "reasoner")
    graph.add_edge("reasoner", "planner")
    graph.add_edge("planner", "report_generator")
    graph.add_edge("report_generator", END)

    return graph.compile()


def run_retention_pipeline(customer_profile: dict, selected_model: str = "Random Forest") -> AgentState:
    """
    Runs the full LangGraph retention pipeline for a given customer.
    
    Args:
        customer_profile: Dictionary of customer features
        selected_model: ML model name to use for prediction
        
    Returns:
        Final AgentState with all outputs filled
    """
    graph = build_retention_graph()
    
    initial_state: AgentState = {
        "customer_profile": customer_profile,
        "selected_model": selected_model,
        "churn_probability": 0.0,
        "churn_risk_level": "unknown",
        "top_risk_factors": [],
        "retrieved_strategies": [],
        "retrieval_query": "",
        "reasoning_steps": [],
        "customer_segment": "Standard Customer",
        "primary_strategy": {},
        "secondary_strategies": [],
        "action_timeline": [],
        "estimated_retention_lift": "N/A",
        "final_report": "",
        "report_metadata": {},
        "current_node": "start",
        "completed_nodes": [],
        "error": None,
    }
    
    result = graph.invoke(initial_state)
    return result
