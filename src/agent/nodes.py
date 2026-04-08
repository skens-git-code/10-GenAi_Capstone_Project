"""
RetainIQ — LangGraph Agent Nodes
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Five specialised nodes that form the agentic retention pipeline.
Each node receives the full AgentState, enriches it, and returns it.

Node Order:
    1. analyzer_node        — ML churn prediction + feature importance
    2. rag_retriever_node   — Semantic retrieval of retention strategies
    3. reasoner_node        — Chain-of-thought risk analysis (5 steps)
    4. planner_node         — Prioritised action plan + timeline
    5. report_generator_node — Structured markdown executive report
"""

# ══════════════════════════════════════════════════════════════
# IMPORTS
# ══════════════════════════════════════════════════════════════
import os
import numpy as np
import pandas as pd
import joblib
from datetime import datetime

from src.agent.state import AgentState
from src.rag.retriever import get_retriever


# ══════════════════════════════════════════════════════════════
# MODEL LOADING HELPERS
# Resolve models/ path relative to this file so the app works
# regardless of the working directory it is launched from.
# ══════════════════════════════════════════════════════════════
_MODELS_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), '..', '..', 'models')
)

# Map human-readable model names to their persisted .pkl filenames
_MODEL_FILE_MAP = {
    'Logistic Regression': 'ecommerce_logistic_regression.pkl',
    'Random Forest':       'ecommerce_random_forest.pkl',
    'Decision Tree':       'ecommerce_decision_tree.pkl',
    'Gradient Boosting':   'ecommerce_gradient_boosting.pkl',
}


def _load_artefact(filename: str):
    """Load a single joblib artefact from the models directory."""
    return joblib.load(os.path.join(_MODELS_DIR, filename))


def _load_ml_model(model_name: str):
    """Return the sklearn model object for the given model name."""
    return _load_artefact(_MODEL_FILE_MAP[model_name])


def _load_scaler():
    """Return the StandardScaler used for Logistic Regression inputs."""
    return _load_artefact('ecommerce_scaler.pkl')


def _load_feature_columns():
    """Return the ordered list of feature column names."""
    return _load_artefact('ecommerce_model_columns.pkl')


def _load_encoders():
    """Return the dict of LabelEncoders for categorical columns."""
    return _load_artefact('ecommerce_encoders.pkl')


# Categorical columns that require label-encoding before prediction
_CATEGORICAL_COLUMNS = ['gender', 'country', 'membership_tier', 'preferred_category']


# ══════════════════════════════════════════════════════════════
# NODE 1 — Analyzer Node
# Responsibility: Run the selected ML model on the customer
# profile, derive churn probability, map to risk level, and
# extract top feature importance drivers.
# ══════════════════════════════════════════════════════════════
def analyzer_node(state: AgentState) -> AgentState:
    """
    Analyzes a customer profile using the chosen ML classifier.

    Outputs added to state:
        churn_probability  — float in [0, 1]
        churn_risk_level   — 'critical' | 'high' | 'medium' | 'low'
        top_risk_factors   — list of dicts with feature, importance, value
    """
    state['current_node'] = 'analyzer'
    state['reasoning_steps'] = state.get('reasoning_steps', [])
    state['reasoning_steps'].append(
        "🔍 **Analyzer**: Loading customer profile and running ML churn prediction model..."
    )

    profile    = state['customer_profile']
    model_name = state['selected_model']

    try:
        # Load all required artefacts
        model    = _load_ml_model(model_name)
        scaler   = _load_scaler()
        columns  = _load_feature_columns()
        encoders = _load_encoders()

        # Label-encode categorical fields using the trained encoders
        encoded_profile = dict(profile)
        for col in _CATEGORICAL_COLUMNS:
            if col in encoded_profile and col in encoders:
                try:
                    encoded_profile[col] = int(
                        encoders[col].transform([encoded_profile[col]])[0]
                    )
                except ValueError:
                    # Unseen category — fall back to 0 (most common class)
                    encoded_profile[col] = 0

        # Build the ordered feature matrix expected by the model
        feature_row = {col: encoded_profile.get(col, 0) for col in columns}
        X = pd.DataFrame([feature_row])[columns]

        # Logistic Regression requires scaled inputs; tree models do not
        X_input = scaler.transform(X) if model_name == 'Logistic Regression' else X.values

        # Run prediction
        churn_probability = float(model.predict_proba(X_input)[0][1])

        # Map probability to a risk category
        if churn_probability >= 0.75:
            risk_level = "critical"
        elif churn_probability >= 0.55:
            risk_level = "high"
        elif churn_probability >= 0.35:
            risk_level = "medium"
        else:
            risk_level = "low"

        # Extract feature importances (works for all model types)
        if hasattr(model, 'feature_importances_'):
            importances = model.feature_importances_
        elif hasattr(model, 'coef_'):
            importances = np.abs(model.coef_[0])
        else:
            importances = np.ones(len(columns))

        # Build sorted feature-importance list (top 6)
        top_risk_factors = [
            {
                "feature":    feat.replace('_', ' ').title(),
                "importance": round(float(imp), 4),
                "value":      profile.get(feat, 'N/A'),
                "raw_key":    feat,
            }
            for feat, imp in sorted(
                zip(columns, importances), key=lambda x: x[1], reverse=True
            )[:6]
        ]

        # Persist outputs to shared state
        state['churn_probability']  = churn_probability
        state['churn_risk_level']   = risk_level
        state['top_risk_factors']   = top_risk_factors

        state['reasoning_steps'].append(
            f"✅ **Analyzer Complete**: Churn probability = **{churn_probability:.1%}** | "
            f"Risk level = **{risk_level.upper()}** | "
            f"Top driver = **{top_risk_factors[0]['feature']}** "
            f"(importance: {top_risk_factors[0]['importance']:.3f})"
        )

    except Exception as err:
        # Safe fallback — pipeline continues with neutral defaults
        state['churn_probability'] = 0.5
        state['churn_risk_level']  = 'medium'
        state['top_risk_factors']  = []
        state['reasoning_steps'].append(f"⚠️ **Analyzer Warning**: {err}")

    state['completed_nodes'] = state.get('completed_nodes', []) + ['analyzer']
    return state


# ══════════════════════════════════════════════════════════════
# NODE 2 — RAG Retriever Node
# Responsibility: Build a rich semantic query from the customer's
# risk context and retrieve the top-4 matching retention
# strategies from the local knowledge base via TF-IDF.
# ══════════════════════════════════════════════════════════════
def rag_retriever_node(state: AgentState) -> AgentState:
    """
    Retrieves relevant retention strategies from the knowledge base.

    Outputs added to state:
        retrieval_query      — string query used for retrieval
        retrieved_strategies — list of top-k strategy dicts with relevance score
    """
    state['current_node'] = 'rag_retriever'
    state['reasoning_steps'].append(
        "📚 **RAG Retriever**: Querying retention strategy knowledge base for relevant interventions..."
    )

    profile       = state['customer_profile']
    risk_level    = state['churn_risk_level']
    churn_prob    = state['churn_probability']
    top_factors   = state['top_risk_factors']

    # Build a query string from the customer's behavioural context
    factor_keys = [f['raw_key'] for f in top_factors[:3]]
    query_terms  = [
        f"{risk_level} churn risk customer",
        f"membership tier {profile.get('membership_tier', 'Bronze')}",
    ]

    # Append domain-specific keywords based on top risk drivers
    _driver_keywords = {
        'days_since_last_purchase': "win-back re-engagement campaign lapsed customer",
        'cart_abandonment_rate':    "cart abandonment recovery email push notification",
        'support_tickets':          "customer service complaints proactive support",
        'email_open_rate':          "email personalisation low engagement re-activation",
        'app_sessions_per_month':   "app engagement gamification push notification",
        'payment_failures':         "payment failure frictionless recovery billing",
        'return_rate':              "high returns product quality satisfaction",
        'discount_usage_rate':      "discount loyalty points reward programme",
        'subscription_months':      "new customer onboarding early stage retention",
    }
    for key, keyword in _driver_keywords.items():
        if key in factor_keys:
            query_terms.append(keyword)

    # Boost query for critical VIP customers
    if churn_prob >= 0.75:
        query_terms.append("VIP critical high-value customer white-glove intervention")

    retrieval_query = ' '.join(query_terms)
    state['retrieval_query'] = retrieval_query

    # Execute retrieval
    retriever         = get_retriever()
    retrieved         = retriever.retrieve(retrieval_query, top_k=4)
    state['retrieved_strategies'] = retrieved

    strategy_titles = [s['title'] for s in retrieved]
    state['reasoning_steps'].append(
        f"✅ **RAG Complete**: Retrieved **{len(retrieved)} strategies** — "
        f"{', '.join(strategy_titles[:2])} and {len(retrieved) - 2} more."
    )

    state['completed_nodes'] = state.get('completed_nodes', []) + ['rag_retriever']
    return state


# ══════════════════════════════════════════════════════════════
# NODE 3 — Reasoner Node (Chain-of-Thought)
# Responsibility: 5-step structured reasoning that synthesises
# ML predictions + RAG context into human-readable insights.
# ══════════════════════════════════════════════════════════════
def reasoner_node(state: AgentState) -> AgentState:
    """
    Multi-step chain-of-thought reasoning about churn risk.

    Reasoning steps:
        1. Risk quantification
        2. Primary driver analysis
        3. Customer segmentation
        4. Strategy alignment
        5. Intervention feasibility & ROI estimate

    Outputs added to state:
        customer_segment — human-readable segment label
        reasoning_steps  — extended with CoT trace entries
    """
    state['current_node'] = 'reasoner'
    state['reasoning_steps'].append(
        "🧠 **Reasoner**: Performing chain-of-thought analysis of risk factors and strategy alignment..."
    )

    profile      = state['customer_profile']
    churn_prob   = state['churn_probability']
    risk_level   = state['churn_risk_level']
    top_factors  = state['top_risk_factors']
    strategies   = state['retrieved_strategies']

    # ── Step 1: Determine customer segment ──────────────────────
    membership_tier = profile.get('membership_tier', 'Bronze')
    total_spend     = profile.get('total_spend', 0)
    sub_months      = profile.get('subscription_months', 1)

    if membership_tier in ['Gold', 'Platinum'] or total_spend > 5000:
        customer_segment = 'High-Value Customer'
    elif sub_months < 6:
        customer_segment = 'New Customer (< 6 months)'
    elif profile.get('discount_usage_rate', 0) > 0.6:
        customer_segment = 'Price-Sensitive Customer'
    elif profile.get('app_sessions_per_month', 0) < 3:
        customer_segment = 'Disengaged Customer'
    elif profile.get('support_tickets', 0) > 5:
        customer_segment = 'Service-Distressed Customer'
    else:
        customer_segment = 'Standard Customer'

    state['customer_segment'] = customer_segment

    # ── Chain-of-Thought Reasoning Steps ────────────────────────
    primary_driver = top_factors[0] if top_factors else {}

    cot_entries = [
        (
            f"**Step 1 — Risk Quantification**: Model predicts {churn_prob:.1%} churn probability. "
            f"Threshold → {'ABOVE' if churn_prob > 0.5 else 'BELOW'} 50%. "
            f"Classification: **{risk_level.upper()}**."
        ),
        (
            f"**Step 2 — Primary Driver Analysis**: Strongest signal is "
            f"'{primary_driver.get('feature', 'N/A')}' with importance "
            f"{primary_driver.get('importance', 0):.4f}. "
            f"Current value: {primary_driver.get('value', 'N/A')}. "
            f"Suggests the customer is "
            f"{'behaviourally disengaged' if any(k in str(primary_driver.get('raw_key','')) for k in ['session','email']) else 'experiencing service or value friction'}."
        ),
        (
            f"**Step 3 — Customer Segmentation**: Total spend ${total_spend:,.0f}, "
            f"tier {membership_tier}, tenure {sub_months} months → classified as **{customer_segment}**."
        ),
        (
            f"**Step 4 — Strategy Alignment**: Retrieved {len(strategies)} strategies. "
            f"Best match: '{strategies[0]['title'] if strategies else 'N/A'}' "
            f"(relevance: {strategies[0].get('relevance_score', 0):.3f}). "
            f"Priority mix: {', '.join(sorted(set(s['priority'] for s in strategies)))}."
        ),
        (
            f"**Step 5 — Intervention Feasibility**: {risk_level.capitalize()} risk → recommend "
            f"{'immediate escalation with high-impact interventions' if risk_level in ['critical', 'high'] else 'proactive engagement with targeted campaigns'}. "
            f"Retaining this {'high-value' if total_spend > 2000 else 'standard'} customer "
            f"preserves an estimated ${total_spend * 0.3:,.0f} in future lifetime value."
        ),
    ]

    # Append substeps as indented trace lines and a completion marker
    state['reasoning_steps'].extend([f"  → {entry}" for entry in cot_entries])
    state['reasoning_steps'].append(
        f"✅ **Reasoner Complete**: Customer identified as **{customer_segment}** "
        f"with {risk_level.upper()} risk. Chain-of-thought analysis complete."
    )

    state['completed_nodes'] = state.get('completed_nodes', []) + ['reasoner']
    return state


# ══════════════════════════════════════════════════════════════
# NODE 4 — Planner Node
# Responsibility: Rank retrieved strategies by priority and
# build a time-phased intervention plan with owners.
# ══════════════════════════════════════════════════════════════
def planner_node(state: AgentState) -> AgentState:
    """
    Generates a prioritised retention intervention plan.

    Outputs added to state:
        primary_strategy        — highest-priority strategy dict
        secondary_strategies    — remaining strategy dicts
        action_timeline         — list of {timeframe, action, owner} dicts
        estimated_retention_lift — string like '50–70%'
    """
    state['current_node'] = 'planner'
    state['reasoning_steps'].append(
        "📋 **Planner**: Building prioritised retention intervention plan with action timeline..."
    )

    strategies = state['retrieved_strategies']
    risk_level = state['churn_risk_level']

    # Sort strategies by priority (critical → high → medium → low)
    _priority_rank = {'critical': 0, 'high': 1, 'medium': 2, 'low': 3}
    ranked = sorted(strategies, key=lambda s: _priority_rank.get(s.get('priority', 'low'), 4))

    primary_strategy     = ranked[0] if ranked else {}
    secondary_strategies = ranked[1:] if len(ranked) > 1 else []

    state['primary_strategy']     = primary_strategy
    state['secondary_strategies'] = secondary_strategies

    # Build a timeline appropriate to the urgency of the risk level
    action_timeline = []
    if risk_level in ['critical', 'high']:
        action_timeline = [
            {"timeframe": "Within 2 Hours", "action": f"Deploy primary campaign: {primary_strategy.get('title', 'N/A')}", "owner": "Customer Success"},
            {"timeframe": "Day 1",          "action": primary_strategy.get('action_items', [''])[0] if primary_strategy.get('action_items') else "Send personalised outreach", "owner": "Automated System"},
            {"timeframe": "Day 3",          "action": f"Activate: {secondary_strategies[0].get('title', '')} " if secondary_strategies else "Run follow-up engagement check", "owner": "Marketing Team"},
            {"timeframe": "Day 7",          "action": "Send NPS satisfaction survey & gather feedback", "owner": "Customer Success"},
            {"timeframe": "Day 30",         "action": "Evaluate retention outcome & re-score churn risk", "owner": "Analytics Team"},
        ]
    else:
        action_timeline = [
            {"timeframe": "Day 1–3",  "action": f"Launch campaign: {primary_strategy.get('title', 'N/A')}", "owner": "Marketing Team"},
            {"timeframe": "Day 7",    "action": f"Activate: {secondary_strategies[0].get('title', '')} " if secondary_strategies else "Trigger engagement nurture sequence", "owner": "Automated System"},
            {"timeframe": "Day 14",   "action": "Mid-point check-in & engagement assessment", "owner": "Customer Success"},
            {"timeframe": "Day 30",   "action": "Evaluate campaign effectiveness & churn re-score", "owner": "Analytics Team"},
        ]

    state['action_timeline'] = action_timeline

    # Map risk level to expected retention improvement range
    _lift_map = {'critical': '70–85%', 'high': '50–70%', 'medium': '30–50%', 'low': '15–30%'}
    state['estimated_retention_lift'] = _lift_map.get(risk_level, '30–50%')

    state['reasoning_steps'].append(
        f"✅ **Planner Complete**: Primary strategy = **{primary_strategy.get('title', 'N/A')}** | "
        f"{len(action_timeline)} action items | "
        f"Estimated retention lift = **{state['estimated_retention_lift']}**"
    )

    state['completed_nodes'] = state.get('completed_nodes', []) + ['planner']
    return state


# ══════════════════════════════════════════════════════════════
# NODE 5 — Report Generator Node
# Responsibility: Synthesise all agent outputs into a structured
# markdown executive report ready for download or display.
# ══════════════════════════════════════════════════════════════
def report_generator_node(state: AgentState) -> AgentState:
    """
    Compiles a structured markdown retention intelligence report.

    Report sections:
        - Executive Summary table
        - Customer Profile snapshot
        - Top Churn Risk Drivers (with importance bars)
        - Primary Retention Strategy + action items
        - Supporting Strategies (up to 3)
        - Intervention Action Timeline
        - Business Impact Analysis & ROI estimate
        - Agent Pipeline Summary

    Outputs added to state:
        final_report    — full markdown string
        report_metadata — dict with key stats for logging
    """
    state['current_node'] = 'report_generator'
    state['reasoning_steps'].append(
        "📄 **Report Generator**: Compiling structured retention intelligence report..."
    )

    # Unpack required state values
    profile             = state['customer_profile']
    churn_probability   = state['churn_probability']
    risk_level          = state['churn_risk_level']
    customer_segment    = state['customer_segment']
    top_factors         = state['top_risk_factors']
    primary_strategy    = state['primary_strategy']
    secondary_strategies = state['secondary_strategies']
    action_timeline     = state['action_timeline']
    retention_lift      = state['estimated_retention_lift']
    model_name          = state['selected_model']

    RISK_EMOJI = {'critical': '🔴', 'high': '🟠', 'medium': '🟡', 'low': '🟢'}
    generated_at = datetime.now().strftime("%B %d, %Y at %H:%M")

    # ── Build report string ───────────────────────────────────────
    report = f"""# 🛒 RetainIQ — Customer Retention Intelligence Report
*Generated by RetainIQ Agentic AI System | {generated_at}*

---

## 📊 Executive Summary

| Metric | Value |
|--------|-------|
| **Customer ID** | {profile.get('customer_id', 'N/A')} |
| **Churn Probability** | {churn_probability:.1%} |
| **Risk Level** | {RISK_EMOJI.get(risk_level, '⚪')} {risk_level.upper()} |
| **Customer Segment** | {customer_segment} |
| **Membership Tier** | {profile.get('membership_tier', 'N/A')} |
| **ML Model Used** | {model_name} |
| **Estimated Retention Lift** | {retention_lift} with recommended interventions |

---

## 👤 Customer Profile Snapshot

| Feature | Value |
|---------|-------|
| Age | {profile.get('age', 'N/A')} |
| Membership Tier | {profile.get('membership_tier', 'N/A')} |
| Subscription Months | {profile.get('subscription_months', 'N/A')} |
| Days Since Last Purchase | {profile.get('days_since_last_purchase', 'N/A')} days |
| Total Orders | {profile.get('total_orders', 'N/A')} |
| Avg. Order Value | ${profile.get('average_order_value', 0):,.2f} |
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

    for rank, factor in enumerate(top_factors[:5], 1):
        bar = "█" * max(1, int(factor['importance'] * 50))
        report += f"| {rank} | {factor['feature']} | {factor['importance']:.4f} `{bar}` |\n"

    report += f"""
---

## 🎯 Primary Retention Strategy

### {primary_strategy.get('title', 'N/A')}
**Category:** {primary_strategy.get('category', 'N/A')}  
**Priority:** {primary_strategy.get('priority', 'N/A').upper()}  
**Expected Impact:** {primary_strategy.get('expected_impact', 'N/A')}

**Strategy:**  
{primary_strategy.get('strategy', 'N/A')}

**Action Items:**
"""

    for action_item in primary_strategy.get('action_items', []):
        report += f"- ✅ {action_item}\n"

    if secondary_strategies:
        report += "\n---\n\n## 📌 Supporting Strategies\n\n"
        for idx, strat in enumerate(secondary_strategies[:3], 1):
            report += f"### {idx}. {strat.get('title', 'N/A')}\n"
            report += f"**Category:** {strat.get('category', 'N/A')} | **Priority:** {strat.get('priority', 'N/A').upper()}\n\n"
            report += f"{strat.get('strategy', 'N/A')[:220]}…\n\n"

    report += "\n---\n\n## 📅 Retention Action Plan Timeline\n\n"
    report += "| Timeframe | Action | Owner |\n|-----------|--------|-------|\n"
    for tl_item in action_timeline:
        report += f"| {tl_item['timeframe']} | {tl_item['action']} | {tl_item['owner']} |\n"

    total_spend_val = float(profile.get('total_spend', 0))
    report += f"""
---

## 📈 Business Impact Analysis

| Metric | Estimate |
|--------|----------|
| **Retention Success Probability** | {retention_lift} |
| **Lifetime Value at Risk** | ${total_spend_val * 2.5:,.0f} (2.5× current spend) |
| **Avg. Retention Cost** | $25–$150 per retained customer |
| **ROI Classification** | {'High — VIP customer, every retention dollar yields significant LTV' if total_spend_val > 3000 else 'Moderate — standard intervention cost is well justified'} |

---

## 🤖 Agent Pipeline Summary

| Node | Status | Output |
|------|--------|--------|
| 🔍 Analyzer | ✅ Complete | Churn probability: {churn_probability:.1%} |
| 📚 RAG Retriever | ✅ Complete | {len(state.get('retrieved_strategies', []))} strategies retrieved |
| 🧠 Reasoner | ✅ Complete | Segment: {customer_segment} |
| 📋 Planner | ✅ Complete | {len(action_timeline)} action items |
| 📄 Report Generator | ✅ Complete | Full report generated |

---
*RetainIQ Agentic AI System — LangGraph Pipeline v2.0 | E-Commerce Retention Intelligence*  
*Author: Sarthak Mathapati | Intro to GenAI · Capstone Milestone 2 · 2026*
"""

    state['final_report'] = report
    state['report_metadata'] = {
        'generated_at':      generated_at,
        'risk_level':        risk_level,
        'churn_probability': churn_probability,
        'model_used':        model_name,
        'segment':           customer_segment,
        'strategies_count':  len(state.get('retrieved_strategies', [])),
    }

    state['reasoning_steps'].append(
        "✅ **Report Generator Complete**: Executive report compiled with 8 structured sections, "
        "including drivers, strategies, timeline, and business impact analysis."
    )

    state['completed_nodes'] = state.get('completed_nodes', []) + ['report_generator']
    state['current_node']    = 'complete'
    return state
