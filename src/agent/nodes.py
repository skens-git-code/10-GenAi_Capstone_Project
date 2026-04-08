"""
RetainIQ — LangGraph Agent Nodes
Five specialized nodes that form the agentic retention pipeline.
"""
import numpy as np
from typing import Dict, Any, List
from datetime import datetime
import joblib
import pandas as pd
import os

from src.agent.state import AgentState
from src.rag.retriever import get_retriever


# ─────────────────────────────────────────────
# Helpers — Model Loading
# ─────────────────────────────────────────────

MODELS_DIR = os.path.join(os.path.dirname(__file__), '..', '..', 'models')

def _load_model(name: str):
    return joblib.load(os.path.join(MODELS_DIR, name))

def _get_model(model_name: str):
    model_map = {
        'Logistic Regression': 'ecommerce_logistic_regression.pkl',
        'Random Forest': 'ecommerce_random_forest.pkl',
        'Decision Tree': 'ecommerce_decision_tree.pkl',
        'Gradient Boosting': 'ecommerce_gradient_boosting.pkl',
    }
    return _load_model(model_map[model_name])

def _get_scaler():
    return _load_model('ecommerce_scaler.pkl')

def _get_columns():
    return _load_model('ecommerce_model_columns.pkl')

def _get_encoders():
    return _load_model('ecommerce_encoders.pkl')


# ─────────────────────────────────────────────
# NODE 1 — Analyzer Node
# ─────────────────────────────────────────────

def analyzer_node(state: AgentState) -> AgentState:
    """
    Analyzes the customer profile using the selected ML model.
    Computes churn probability, risk level, and top risk factors.
    """
    state['current_node'] = 'analyzer'
    state['reasoning_steps'] = state.get('reasoning_steps', [])
    state['reasoning_steps'].append(
        "🔍 **Analyzer**: Loading customer profile and running ML churn prediction model..."
    )
    
    profile = state['customer_profile']
    model_name = state['selected_model']
    
    try:
        model = _get_model(model_name)
        scaler = _get_scaler()
        columns = _get_columns()
        encoders = _get_encoders()
        
        # Build feature vector
        cat_cols = ['gender', 'country', 'membership_tier', 'preferred_category']
        encoded_profile = dict(profile)
        for col in cat_cols:
            if col in encoded_profile and col in encoders:
                try:
                    encoded_profile[col] = int(encoders[col].transform([encoded_profile[col]])[0])
                except Exception:
                    encoded_profile[col] = 0
        
        row = {col: encoded_profile.get(col, 0) for col in columns}
        X = pd.DataFrame([row])[columns]
        
        # Scale for models that need it
        if model_name == 'Logistic Regression':
            X_input = scaler.transform(X)
        else:
            X_input = X.values
        
        prob = model.predict_proba(X_input)[0]
        churn_prob = float(prob[1])
        
        # Determine risk level
        if churn_prob >= 0.75:
            risk_level = "critical"
        elif churn_prob >= 0.55:
            risk_level = "high"
        elif churn_prob >= 0.35:
            risk_level = "medium"
        else:
            risk_level = "low"
        
        # Feature importances
        if hasattr(model, 'feature_importances_'):
            importances = model.feature_importances_
        elif hasattr(model, 'coef_'):
            importances = np.abs(model.coef_[0])
        else:
            importances = np.ones(len(columns))
        
        feature_importance_pairs = sorted(
            zip(columns, importances), key=lambda x: x[1], reverse=True
        )[:6]
        
        top_risk_factors = [
            {
                "feature": f.replace('_', ' ').title(),
                "importance": round(float(imp), 4),
                "value": profile.get(f, 'N/A'),
                "raw_key": f
            }
            for f, imp in feature_importance_pairs
        ]
        
        state['churn_probability'] = churn_prob
        state['churn_risk_level'] = risk_level
        state['top_risk_factors'] = top_risk_factors
        
        state['reasoning_steps'].append(
            f"✅ **Analyzer Complete**: Churn probability = **{churn_prob:.1%}** | "
            f"Risk level = **{risk_level.upper()}** | "
            f"Top driver = **{top_risk_factors[0]['feature']}** (importance: {top_risk_factors[0]['importance']:.3f})"
        )
        
    except Exception as e:
        state['churn_probability'] = 0.5
        state['churn_risk_level'] = 'medium'
        state['top_risk_factors'] = []
        state['reasoning_steps'].append(f"⚠️ **Analyzer Warning**: {str(e)}")
    
    state['completed_nodes'] = state.get('completed_nodes', []) + ['analyzer']
    return state


# ─────────────────────────────────────────────
# NODE 2 — RAG Retriever Node
# ─────────────────────────────────────────────

def rag_retriever_node(state: AgentState) -> AgentState:
    """
    Retrieves relevant retention strategies from the knowledge base
    using semantic search based on the customer's risk profile.
    """
    state['current_node'] = 'rag_retriever'
    state['reasoning_steps'].append(
        "📚 **RAG Retriever**: Querying retention strategy knowledge base for relevant interventions..."
    )
    
    profile = state['customer_profile']
    risk_level = state['churn_risk_level']
    churn_prob = state['churn_probability']
    top_factors = state['top_risk_factors']
    
    # Build a semantic query from the customer's risk profile
    factor_names = [f['raw_key'] for f in top_factors[:3]]
    
    query_parts = [
        f"{risk_level} churn risk customer",
        f"membership tier {profile.get('membership_tier', 'Bronze')}",
    ]
    if 'days_since_last_purchase' in factor_names:
        query_parts.append("win-back re-engagement campaign lapsed customer")
    if 'cart_abandonment_rate' in factor_names:
        query_parts.append("cart abandonment recovery email push notification")
    if 'support_tickets' in factor_names:
        query_parts.append("customer service complaints proactive support")
    if 'email_open_rate' in factor_names:
        query_parts.append("email personalization low engagement")
    if 'app_sessions_per_month' in factor_names:
        query_parts.append("app engagement gamification push notification")
    if 'payment_failures' in factor_names:
        query_parts.append("payment failure frictionless recovery billing")
    if 'return_rate' in factor_names:
        query_parts.append("high returns product quality improvement")
    if 'discount_usage_rate' in factor_names:
        query_parts.append("discount loyalty points reward program")
    if 'subscription_months' in factor_names:
        query_parts.append("new customer onboarding loyalty early stage retention")
    
    if churn_prob >= 0.75:
        query_parts.append("VIP critical high value customer white glove retention")
    
    query = ' '.join(query_parts)
    state['retrieval_query'] = query
    
    retriever = get_retriever()
    strategies = retriever.retrieve(query, top_k=4)
    state['retrieved_strategies'] = strategies
    
    strategy_names = [s['title'] for s in strategies]
    state['reasoning_steps'].append(
        f"✅ **RAG Complete**: Retrieved **{len(strategies)} strategies** — "
        f"{', '.join(strategy_names[:2])} and {len(strategies)-2} more"
    )
    
    state['completed_nodes'] = state.get('completed_nodes', []) + ['rag_retriever']
    return state


# ─────────────────────────────────────────────
# NODE 3 — Reasoner Node (Chain-of-Thought)
# ─────────────────────────────────────────────

def reasoner_node(state: AgentState) -> AgentState:
    """
    Multi-step chain-of-thought reasoning about the customer's churn risk.
    Synthesizes ML predictions + RAG context → structured insights.
    """
    state['current_node'] = 'reasoner'
    state['reasoning_steps'].append(
        "🧠 **Reasoner**: Performing chain-of-thought analysis of risk factors and strategy alignment..."
    )
    
    profile = state['customer_profile']
    churn_prob = state['churn_probability']
    risk_level = state['churn_risk_level']
    top_factors = state['top_risk_factors']
    strategies = state['retrieved_strategies']
    
    # Step 1: Determine customer segment
    tier = profile.get('membership_tier', 'Bronze')
    total_spend = profile.get('total_spend', 0)
    sub_months = profile.get('subscription_months', 1)
    
    if tier in ['Gold', 'Platinum'] or total_spend > 5000:
        segment = 'High-Value Customer'
    elif sub_months < 6:
        segment = 'New Customer (< 6 months)'
    elif profile.get('discount_usage_rate', 0) > 0.6:
        segment = 'Price-Sensitive Customer'
    elif profile.get('app_sessions_per_month', 0) < 3:
        segment = 'Disengaged Customer'
    elif profile.get('support_tickets', 0) > 5:
        segment = 'Service-Distressed Customer'
    else:
        segment = 'Standard Customer'
    
    state['customer_segment'] = segment
    
    # Step 2: Chain-of-thought reasoning trace (deterministic, structured)
    cot_steps = []
    
    cot_steps.append(
        f"**Step 1 — Risk Quantification**: Model predicts {churn_prob:.1%} churn probability. "
        f"Threshold analysis: {'ABOVE' if churn_prob > 0.5 else 'BELOW'} 50% churn threshold. "
        f"Risk classification: {risk_level.upper()}."
    )
    
    driver = top_factors[0] if top_factors else {}
    cot_steps.append(
        f"**Step 2 — Primary Driver Analysis**: The strongest churn signal is "
        f"'{driver.get('feature', 'N/A')}' with importance score {driver.get('importance', 0):.4f}. "
        f"Current value: {driver.get('value', 'N/A')}. This suggests the customer is "
        f"{'disengaged behaviorally' if 'session' in str(driver.get('raw_key','')) or 'email' in str(driver.get('raw_key','')) else 'experiencing service or value friction'}."
    )
    
    cot_steps.append(
        f"**Step 3 — Customer Segmentation**: Based on spending pattern (total spend: "
        f"${profile.get('total_spend', 0):,.0f}), membership ({tier}), and tenure "
        f"({sub_months} months), this customer is classified as: **{segment}**."
    )
    
    cot_steps.append(
        f"**Step 4 — Strategy Alignment**: Retrieved {len(strategies)} retention strategies from "
        f"knowledge base. Top match: '{strategies[0]['title'] if strategies else 'N/A'}' "
        f"(relevance: {strategies[0].get('relevance_score', 0):.3f}). "
        f"Strategy priorities: {', '.join(set(s['priority'] for s in strategies))}."
    )
    
    cot_steps.append(
        f"**Step 5 — Intervention Feasibility**: Given {risk_level} risk level, recommend "
        f"{'immediate escalation with high-impact interventions' if risk_level in ['critical', 'high'] else 'proactive engagement with medium-priority interventions'}. "
        f"Expected ROI: Retaining this {'high-value' if total_spend > 2000 else 'standard'} customer "
        f"is estimated to preserve ${total_spend * 0.3:,.0f} in future lifetime value."
    )
    
    state['reasoning_steps'].extend([f"  → {step}" for step in cot_steps])
    state['reasoning_steps'].append(
        f"✅ **Reasoner Complete**: Customer identified as **{segment}** with {risk_level.upper()} risk. "
        f"Chain-of-thought analysis complete across 5 reasoning steps."
    )
    
    state['completed_nodes'] = state.get('completed_nodes', []) + ['reasoner']
    return state


# ─────────────────────────────────────────────
# NODE 4 — Planner Node
# ─────────────────────────────────────────────

def planner_node(state: AgentState) -> AgentState:
    """
    Generates a prioritized retention intervention plan based on
    the reasoner's analysis and retrieved strategies.
    """
    state['current_node'] = 'planner'
    state['reasoning_steps'].append(
        "📋 **Planner**: Building prioritized retention intervention plan with action timeline..."
    )
    
    strategies = state['retrieved_strategies']
    risk_level = state['churn_risk_level']
    segment = state['customer_segment']
    churn_prob = state['churn_probability']
    profile = state['customer_profile']
    
    # Primary strategy (highest priority from retrieved)
    priority_order = {'critical': 0, 'high': 1, 'medium': 2, 'low': 3}
    sorted_strategies = sorted(strategies, key=lambda s: priority_order.get(s.get('priority', 'low'), 4))
    
    primary = sorted_strategies[0] if sorted_strategies else {}
    secondary = sorted_strategies[1:] if len(sorted_strategies) > 1 else []
    
    state['primary_strategy'] = primary
    state['secondary_strategies'] = secondary
    
    # Build action timeline
    timeline = []
    if risk_level in ['critical', 'high']:
        timeline.append({"timeframe": "Within 2 Hours", "action": f"Deploy primary strategy: {primary.get('title', 'N/A')}", "owner": "Customer Success Team"})
        timeline.append({"timeframe": "Day 1", "action": f"Execute: {primary.get('action_items', [''])[0]}", "owner": "Automated System"})
        if secondary:
            timeline.append({"timeframe": "Day 3", "action": f"Begin secondary: {secondary[0].get('title', '')}", "owner": "Marketing Team"})
        timeline.append({"timeframe": "Day 7", "action": "Follow-up satisfaction survey (NPS)", "owner": "Customer Success Team"})
        timeline.append({"timeframe": "Day 30", "action": "Evaluate retention outcome & adjust plan if needed", "owner": "Analytics Team"})
    else:
        timeline.append({"timeframe": "Day 1-3", "action": f"Launch campaign: {primary.get('title', 'N/A')}", "owner": "Marketing Team"})
        if secondary:
            timeline.append({"timeframe": "Day 7", "action": f"Activate: {secondary[0].get('title', '')}", "owner": "Automated System"})
        timeline.append({"timeframe": "Day 14", "action": "Mid-point check-in & engagement assessment", "owner": "Customer Success Team"})
        timeline.append({"timeframe": "Day 30", "action": "Evaluate campaign effectiveness & churn re-score", "owner": "Analytics Team"})
    
    state['action_timeline'] = timeline
    
    # Estimate retention lift
    impact_map = {
        'critical': '70-85%',
        'high': '50-70%',
        'medium': '30-50%',
        'low': '15-30%'
    }
    state['estimated_retention_lift'] = impact_map.get(risk_level, '30-50%')
    
    state['reasoning_steps'].append(
        f"✅ **Planner Complete**: Primary strategy = **{primary.get('title', 'N/A')}** | "
        f"{len(timeline)} action items across timeline | "
        f"Estimated retention lift = **{state['estimated_retention_lift']}**"
    )
    
    state['completed_nodes'] = state.get('completed_nodes', []) + ['planner']
    return state


# ─────────────────────────────────────────────
# NODE 5 — Report Generator Node
# ─────────────────────────────────────────────

def report_generator_node(state: AgentState) -> AgentState:
    """
    Generates a structured markdown retention report synthesizing
    all agent outputs into an executive-ready document.
    """
    state['current_node'] = 'report_generator'
    state['reasoning_steps'].append(
        "📄 **Report Generator**: Compiling structured retention intelligence report..."
    )
    
    profile = state['customer_profile']
    churn_prob = state['churn_probability']
    risk_level = state['churn_risk_level']
    segment = state['customer_segment']
    top_factors = state['top_risk_factors']
    primary = state['primary_strategy']
    secondary_list = state['secondary_strategies']
    timeline = state['action_timeline']
    retention_lift = state['estimated_retention_lift']
    model_name = state['selected_model']
    
    risk_emoji = {'critical': '🔴', 'high': '🟠', 'medium': '🟡', 'low': '🟢'}
    now = datetime.now().strftime("%B %d, %Y at %H:%M")
    
    report = f"""# 🛒 RetainIQ — Customer Retention Intelligence Report
*Generated by RetainIQ Agentic AI System | {now}*

---

## 📊 Executive Summary

| Metric | Value |
|--------|-------|
| **Customer ID** | {profile.get('customer_id', 'N/A')} |
| **Churn Probability** | {churn_prob:.1%} |
| **Risk Level** | {risk_emoji.get(risk_level, '⚪')} {risk_level.upper()} |
| **Customer Segment** | {segment} |
| **Membership Tier** | {profile.get('membership_tier', 'N/A')} |
| **ML Model Used** | {model_name} |
| **Estimated Retention Lift** | {retention_lift} with recommended interventions |

---

## 👤 Customer Profile

| Feature | Value |
|---------|-------|
| Age | {profile.get('age', 'N/A')} |
| Membership Tier | {profile.get('membership_tier', 'N/A')} |
| Subscription Months | {profile.get('subscription_months', 'N/A')} |
| Days Since Last Purchase | {profile.get('days_since_last_purchase', 'N/A')} days |
| Total Orders | {profile.get('total_orders', 'N/A')} |
| Average Order Value | ${profile.get('average_order_value', 0):,.2f} |
| Total Spend | ${profile.get('total_spend', 0):,.2f} |
| App Sessions/Month | {profile.get('app_sessions_per_month', 'N/A')} |
| Cart Abandonment Rate | {float(profile.get('cart_abandonment_rate', 0)):.0%} |
| Email Open Rate | {float(profile.get('email_open_rate', 0)):.0%} |
| Support Tickets | {profile.get('support_tickets', 'N/A')} |
| Preferred Category | {profile.get('preferred_category', 'N/A')} |

---

## 🔍 Top Churn Risk Drivers

| Rank | Feature | Importance Score |
|------|---------|-----------------|
"""
    
    for i, factor in enumerate(top_factors[:5], 1):
        bar = "█" * int(factor['importance'] * 50)
        report += f"| {i} | {factor['feature']} | {factor['importance']:.4f} `{bar}` |\n"
    
    report += f"""
---

## 🎯 Primary Retention Strategy

### {primary.get('title', 'N/A')}
**Category:** {primary.get('category', 'N/A')}  
**Priority:** {primary.get('priority', 'N/A').upper()}  
**Expected Impact:** {primary.get('expected_impact', 'N/A')}

**Strategy:**  
{primary.get('strategy', 'N/A')}

**Action Items:**
"""
    
    for item in primary.get('action_items', []):
        report += f"- ✅ {item}\n"
    
    if secondary_list:
        report += "\n---\n\n## 📌 Supporting Strategies\n\n"
        for i, strat in enumerate(secondary_list[:3], 1):
            report += f"### {i}. {strat.get('title', 'N/A')}\n"
            report += f"**Category:** {strat.get('category', 'N/A')} | **Priority:** {strat.get('priority', 'N/A').upper()}\n\n"
            report += f"{strat.get('strategy', 'N/A')[:200]}...\n\n"
    
    report += "\n---\n\n## 📅 Retention Action Plan Timeline\n\n"
    report += "| Timeframe | Action | Owner |\n|-----------|--------|-------|\n"
    for item in timeline:
        report += f"| {item['timeframe']} | {item['action']} | {item['owner']} |\n"
    
    report += f"""
---

## 📈 Business Impact Analysis

- **Retention Intervention Success Probability:** {retention_lift}
- **Current Lifetime Value at Risk:** ${float(profile.get('total_spend', 0)) * 2.5:,.0f} (estimated 2.5× current spend)
- **Average Telco Retention Cost:** $25–$150 per retained customer
- **ROI on Retention:** {'High — VIP customer, every dollar spent on retention yields significant LTV' if float(profile.get('total_spend', 0)) > 3000 else 'Moderate — standard intervention cost justified'}

---

## 🤖 Agent Pipeline Summary

| Node | Status | Output |
|------|--------|--------|
| 🔍 Analyzer | ✅ Complete | Churn probability: {churn_prob:.1%} |
| 📚 RAG Retriever | ✅ Complete | {len(state.get('retrieved_strategies', []))} strategies retrieved |
| 🧠 Reasoner | ✅ Complete | Segment: {segment} |
| 📋 Planner | ✅ Complete | {len(timeline)} action items |
| 📄 Report Generator | ✅ Complete | Full report generated |

---
*RetainIQ Agentic AI System — LangGraph Pipeline v2.0 | E-Commerce Retention Intelligence*
"""
    
    state['final_report'] = report
    state['report_metadata'] = {
        'generated_at': now,
        'risk_level': risk_level,
        'churn_probability': churn_prob,
        'model_used': model_name,
        'segment': segment,
        'strategies_count': len(state.get('retrieved_strategies', []))
    }
    
    state['reasoning_steps'].append(
        "✅ **Report Generator Complete**: Structured retention intelligence report generated. "
        f"Report contains executive summary, customer profile, risk drivers, primary strategy, "
        f"supporting strategies, action timeline, and business impact analysis."
    )
    
    state['completed_nodes'] = state.get('completed_nodes', []) + ['report_generator']
    state['current_node'] = 'complete'
    return state
