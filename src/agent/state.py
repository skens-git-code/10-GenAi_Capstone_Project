"""
RetainIQ — Agent State Definition
Defines the shared state flowing through the LangGraph pipeline
"""
from typing import TypedDict, List, Dict, Any, Optional


class AgentState(TypedDict):
    """Shared state object passed between all LangGraph nodes."""
    
    # Input
    customer_profile: Dict[str, Any]
    selected_model: str
    
    # ML Prediction outputs
    churn_probability: float
    churn_risk_level: str  # "critical", "high", "medium", "low"
    top_risk_factors: List[Dict[str, Any]]
    
    # RAG outputs
    retrieved_strategies: List[Dict[str, Any]]
    retrieval_query: str
    
    # Reasoning trace
    reasoning_steps: List[str]
    customer_segment: str
    
    # Planner outputs
    primary_strategy: Dict[str, Any]
    secondary_strategies: List[Dict[str, Any]]
    action_timeline: List[Dict[str, str]]
    estimated_retention_lift: str
    
    # Report
    final_report: str
    report_metadata: Dict[str, Any]
    
    # Pipeline control
    current_node: str
    completed_nodes: List[str]
    error: Optional[str]
