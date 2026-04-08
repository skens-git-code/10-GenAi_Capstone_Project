"""
RetainIQ — E-Commerce Customer Retention Intelligence Platform
A LangGraph-powered agentic AI system for predicting churn and generating
structured retention strategies using RAG + Chain-of-Thought Reasoning.

Team: Shreyash Golhani | Gokul VKS | Vaageesh Kumar Singh | Mohammad Affan Anas
"""
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
import time
import joblib
import os

# ──────────────────────────────────────────────
# Page Config
# ──────────────────────────────────────────────
st.set_page_config(
    page_title="RetainIQ — E-Commerce Retention Intelligence",
    page_icon="🛒",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# ──────────────────────────────────────────────
# Global CSS — Dark Mode Command Center Theme
# ──────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800;900&family=JetBrains+Mono:wght@400;500&display=swap');

:root {
    --bg-primary: #080d1a;
    --bg-secondary: #0d1526;
    --bg-card: rgba(255,255,255,0.04);
    --bg-card-hover: rgba(255,255,255,0.07);
    --cyan: #00e5ff;
    --cyan-dim: #00b4cc;
    --violet: #7c3aed;
    --violet-light: #a855f7;
    --emerald: #10b981;
    --amber: #f59e0b;
    --red: #ef4444;
    --text-primary: #f0f6ff;
    --text-secondary: #8b9abf;
    --border: rgba(0, 229, 255, 0.15);
    --border-strong: rgba(0, 229, 255, 0.35);
    --glass: rgba(13, 21, 38, 0.85);
}

* { font-family: 'Inter', sans-serif !important; }

.stApp {
    background: var(--bg-primary);
    background-image:
        radial-gradient(ellipse at 20% 20%, rgba(124, 58, 237, 0.12) 0%, transparent 60%),
        radial-gradient(ellipse at 80% 80%, rgba(0, 229, 255, 0.08) 0%, transparent 60%);
    color: var(--text-primary);
}

[data-testid="stSidebar"] { display: none; }
header[data-testid="stHeader"] { display: none; }
.block-container { padding: 0 !important; max-width: 100% !important; }

/* ─── TOP NAV BAR ─── */
.nav-bar {
    background: rgba(8, 13, 26, 0.95);
    border-bottom: 1px solid var(--border);
    padding: 16px 40px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    position: sticky;
    top: 0;
    z-index: 100;
    backdrop-filter: blur(20px);
}
.nav-logo {
    font-size: 1.6em;
    font-weight: 900;
    background: linear-gradient(135deg, var(--cyan) 0%, var(--violet-light) 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    letter-spacing: -0.5px;
}
.nav-badge {
    background: rgba(0,229,255,0.1);
    border: 1px solid var(--border-strong);
    color: var(--cyan);
    padding: 4px 14px;
    border-radius: 20px;
    font-size: 0.75em;
    font-weight: 600;
    letter-spacing: 1px;
    text-transform: uppercase;
}

/* ─── HERO SECTION ─── */
.hero-section {
    padding: 80px 60px 60px;
    text-align: center;
}
.hero-title {
    font-size: 3.8em;
    font-weight: 900;
    line-height: 1.1;
    letter-spacing: -2px;
    margin-bottom: 20px;
    background: linear-gradient(135deg, #ffffff 0%, var(--cyan) 50%, var(--violet-light) 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}
.hero-sub {
    font-size: 1.2em;
    color: var(--text-secondary);
    max-width: 680px;
    margin: 0 auto 40px;
    line-height: 1.7;
}
.hero-stats {
    display: flex;
    justify-content: center;
    gap: 40px;
    margin-top: 40px;
    flex-wrap: wrap;
}
.hero-stat {
    text-align: center;
}
.hero-stat-value {
    font-size: 2.2em;
    font-weight: 800;
    color: var(--cyan);
    display: block;
}
.hero-stat-label {
    font-size: 0.85em;
    color: var(--text-secondary);
    text-transform: uppercase;
    letter-spacing: 1px;
}

/* ─── FEATURE CARDS ─── */
.feature-grid {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 20px;
    padding: 20px 0;
}
.feature-card {
    background: var(--bg-card);
    border: 1px solid var(--border);
    border-radius: 16px;
    padding: 28px 24px;
    transition: all 0.3s ease;
    text-align: center;
}
.feature-card:hover {
    background: var(--bg-card-hover);
    border-color: var(--border-strong);
    transform: translateY(-4px);
    box-shadow: 0 12px 40px rgba(0, 229, 255, 0.1);
}
.feature-icon { font-size: 2.4em; margin-bottom: 16px; }
.feature-title {
    font-size: 1em;
    font-weight: 700;
    color: var(--text-primary);
    margin-bottom: 8px;
}
.feature-desc { font-size: 0.85em; color: var(--text-secondary); line-height: 1.6; }

/* ─── SECTION HEADERS ─── */
.section-wrap { padding: 40px 60px; }
.section-title {
    font-size: 1.8em;
    font-weight: 800;
    color: var(--text-primary);
    margin-bottom: 8px;
    letter-spacing: -0.5px;
}
.section-sub {
    font-size: 0.95em;
    color: var(--text-secondary);
    margin-bottom: 32px;
}
.section-divider {
    border: none;
    border-top: 1px solid var(--border);
    margin: 0 60px 40px;
}

/* ─── INPUT FORM CARDS ─── */
.form-section-title {
    font-size: 0.85em;
    font-weight: 700;
    color: var(--cyan);
    text-transform: uppercase;
    letter-spacing: 1.5px;
    margin: 24px 0 12px;
    padding-bottom: 8px;
    border-bottom: 1px solid var(--border);
}

/* ─── MODEL SELECT CARDS ─── */
.model-card {
    background: var(--bg-card);
    border: 2px solid var(--border);
    border-radius: 18px;
    padding: 30px 24px;
    text-align: center;
    cursor: pointer;
    transition: all 0.3s ease;
    height: 100%;
}
.model-card:hover, .model-card.selected {
    border-color: var(--cyan);
    background: rgba(0, 229, 255, 0.06);
    box-shadow: 0 0 30px rgba(0, 229, 255, 0.15), inset 0 0 30px rgba(0, 229, 255, 0.03);
}
.model-icon { font-size: 3em; margin-bottom: 16px; }
.model-name {
    font-size: 1.1em;
    font-weight: 700;
    color: var(--text-primary);
    margin-bottom: 8px;
}
.model-acc {
    font-size: 1.8em;
    font-weight: 900;
    color: var(--cyan);
    margin-bottom: 4px;
}
.model-auc {
    font-size: 0.8em;
    color: var(--text-secondary);
    margin-bottom: 14px;
}
.model-desc { font-size: 0.85em; color: var(--text-secondary); line-height: 1.6; }

/* ─── AGENT PIPELINE ─── */
.pipeline-node {
    background: var(--bg-card);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 20px;
    margin-bottom: 12px;
    display: flex;
    align-items: center;
    gap: 16px;
    transition: all 0.4s ease;
}
.pipeline-node.active {
    border-color: var(--cyan);
    background: rgba(0, 229, 255, 0.06);
    box-shadow: 0 0 20px rgba(0, 229, 255, 0.1);
}
.pipeline-node.done {
    border-color: var(--emerald);
    background: rgba(16, 185, 129, 0.05);
}
.node-indicator {
    width: 12px; height: 12px;
    border-radius: 50%;
    flex-shrink: 0;
}
.node-indicator.pending { background: var(--text-secondary); }
.node-indicator.active { background: var(--cyan); box-shadow: 0 0 10px var(--cyan); animation: pulse 1.5s infinite; }
.node-indicator.done { background: var(--emerald); }

@keyframes pulse {
    0%, 100% { opacity: 1; transform: scale(1); }
    50% { opacity: 0.6; transform: scale(1.3); }
}

/* ─── RISK BADGE ─── */
.risk-badge {
    display: inline-block;
    padding: 8px 24px;
    border-radius: 50px;
    font-weight: 800;
    font-size: 1em;
    text-transform: uppercase;
    letter-spacing: 2px;
}
.risk-critical { background: rgba(239,68,68,0.15); color: #ef4444; border: 2px solid #ef4444; }
.risk-high { background: rgba(245,158,11,0.15); color: #f59e0b; border: 2px solid #f59e0b; }
.risk-medium { background: rgba(251,191,36,0.15); color: #fbbf24; border: 2px solid #fbbf24; }
.risk-low { background: rgba(16,185,129,0.15); color: #10b981; border: 2px solid #10b981; }

/* ─── METRIC CARDS ─── */
.metric-card {
    background: var(--bg-card);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 24px;
    text-align: center;
    transition: all 0.3s ease;
}
.metric-card:hover {
    border-color: var(--border-strong);
    background: var(--bg-card-hover);
}
.metric-value {
    font-size: 2.4em;
    font-weight: 900;
    margin-bottom: 4px;
}
.metric-label {
    font-size: 0.8em;
    color: var(--text-secondary);
    text-transform: uppercase;
    letter-spacing: 1px;
}

/* ─── REASONING TRACE ─── */
.reasoning-container {
    background: rgba(0,0,0,0.3);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 24px;
    font-family: 'JetBrains Mono', monospace !important;
    max-height: 400px;
    overflow-y: auto;
}
.reasoning-line {
    font-size: 0.82em;
    color: var(--text-secondary);
    line-height: 1.8;
    padding: 4px 0;
    border-bottom: 1px solid rgba(255,255,255,0.03);
}
.reasoning-line:last-child { border-bottom: none; }
.reasoning-header {
    font-size: 0.82em;
    font-weight: 700;
    color: var(--cyan);
}
.reasoning-step {
    font-size: 0.78em;
    color: #64748b;
    padding-left: 16px;
}

/* ─── STRATEGY CARD ─── */
.strategy-card {
    background: linear-gradient(135deg, rgba(124,58,237,0.1) 0%, rgba(0, 229, 255, 0.05) 100%);
    border: 1px solid rgba(124,58,237,0.3);
    border-radius: 16px;
    padding: 28px;
    margin-bottom: 16px;
}
.strategy-title {
    font-size: 1.1em;
    font-weight: 700;
    color: var(--text-primary);
    margin-bottom: 8px;
}
.strategy-tag {
    display: inline-block;
    padding: 3px 12px;
    border-radius: 20px;
    font-size: 0.72em;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 1px;
    margin-right: 6px;
}
.tag-critical { background: rgba(239,68,68,0.15); color: #ef4444; }
.tag-high { background: rgba(245,158,11,0.15); color: #f59e0b; }
.tag-medium { background: rgba(16,185,129,0.15); color: #10b981; }
.tag-low { background: rgba(139,154,191,0.15); color: #8b9abf; }

/* ─── CTA BUTTON OVERRIDES ─── */
.stButton > button {
    background: linear-gradient(135deg, var(--violet) 0%, var(--cyan-dim) 100%) !important;
    color: white !important;
    border: none !important;
    border-radius: 12px !important;
    font-weight: 700 !important;
    font-size: 0.95em !important;
    padding: 14px 28px !important;
    transition: all 0.3s ease !important;
    letter-spacing: 0.3px !important;
}
.stButton > button:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 8px 25px rgba(124, 58, 237, 0.4) !important;
}
.stButton > button[kind="secondary"] {
    background: var(--bg-card) !important;
    border: 1px solid var(--border) !important;
    color: var(--text-secondary) !important;
}

/* ─── FORM INPUTS ─── */
.stSelectbox > div > div, .stNumberInput > div > div > input, .stSlider {
    background: rgba(255,255,255,0.05) !important;
    border: 1px solid var(--border) !important;
    color: var(--text-primary) !important;
    border-radius: 10px !important;
}
.stSelectbox label, .stNumberInput label, .stSlider label {
    color: var(--text-secondary) !important;
    font-size: 0.85em !important;
    font-weight: 500 !important;
}

/* ─── REPORT ─── */
.report-container {
    background: var(--bg-secondary);
    border: 1px solid var(--border);
    border-radius: 16px;
    padding: 32px;
    font-size: 0.9em;
    line-height: 1.8;
}

/* ─── FOOTER ─── */
.footer {
    text-align: center;
    padding: 40px 60px 60px;
    color: var(--text-secondary);
    font-size: 0.8em;
    border-top: 1px solid var(--border);
    margin-top: 60px;
}
.footer-logo {
    font-size: 1.3em;
    font-weight: 900;
    background: linear-gradient(135deg, var(--cyan) 0%, var(--violet-light) 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin-bottom: 8px;
}
</style>
""", unsafe_allow_html=True)


# ──────────────────────────────────────────────
# Session State Init
# ──────────────────────────────────────────────
for key, default in {
    'page': 'home',
    'customer_profile': None,
    'selected_model': None,
    'agent_result': None,
    'animation_done': False
}.items():
    if key not in st.session_state:
        st.session_state[key] = default


# ──────────────────────────────────────────────
# Load ML Models (cached)
# ──────────────────────────────────────────────
@st.cache_resource
def load_all_resources():
    models_dir = 'models'
    models = {
        'Logistic Regression': joblib.load(f'{models_dir}/ecommerce_logistic_regression.pkl'),
        'Random Forest': joblib.load(f'{models_dir}/ecommerce_random_forest.pkl'),
        'Decision Tree': joblib.load(f'{models_dir}/ecommerce_decision_tree.pkl'),
        'Gradient Boosting': joblib.load(f'{models_dir}/ecommerce_gradient_boosting.pkl'),
    }
    scaler = joblib.load(f'{models_dir}/ecommerce_scaler.pkl')
    columns = joblib.load(f'{models_dir}/ecommerce_model_columns.pkl')
    encoders = joblib.load(f'{models_dir}/ecommerce_encoders.pkl')
    return models, scaler, columns, encoders

models, scaler, columns, encoders = load_all_resources()


# ──────────────────────────────────────────────
# Navigation Bar
# ──────────────────────────────────────────────
def render_navbar():
    st.markdown("""
    <div class="nav-bar">
        <div class="nav-logo">🛒 RetainIQ</div>
        <div class="nav-badge">⚡ LangGraph Powered</div>
    </div>
    """, unsafe_allow_html=True)


# ──────────────────────────────────────────────
# PAGE 1 — HOME
# ──────────────────────────────────────────────
if st.session_state.page == 'home':
    render_navbar()
    
    st.markdown("""
    <div class="hero-section">
        <div style="display:inline-block; background:rgba(0,229,255,0.08); border:1px solid rgba(0,229,255,0.2); 
             color:#00e5ff; padding:6px 20px; border-radius:20px; font-size:0.8em; font-weight:600; 
             letter-spacing:1.5px; text-transform:uppercase; margin-bottom:28px;">
            🤖 Milestone 2 — Agentic AI System
        </div>
        <h1 class="hero-title">E-Commerce Retention<br>Intelligence Platform</h1>
        <p class="hero-sub">
            RetainIQ predicts customer churn using ML models, then deploys a 
            <strong style="color:#00e5ff">LangGraph agentic pipeline</strong> to retrieve best-practice 
            retention strategies via <strong style="color:#a855f7">RAG</strong>, reason through risk factors, 
            and generate structured intervention reports.
        </p>
        <div class="hero-stats">
            <div class="hero-stat">
                <span class="hero-stat-value">8,000</span>
                <span class="hero-stat-label">E-Commerce Customers</span>
            </div>
            <div class="hero-stat">
                <span class="hero-stat-value">4</span>
                <span class="hero-stat-label">ML Models</span>
            </div>
            <div class="hero-stat">
                <span class="hero-stat-value">5</span>
                <span class="hero-stat-label">Agent Nodes</span>
            </div>
            <div class="hero-stat">
                <span class="hero-stat-value">15+</span>
                <span class="hero-stat-label">RAG Strategies</span>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)
    
    hr_col = st.columns([1])[0]
    st.markdown('<hr class="section-divider">', unsafe_allow_html=True)
    
    st.markdown('<div class="section-wrap">', unsafe_allow_html=True)
    st.markdown("""
    <p class="section-title">🧠 Agentic AI Pipeline</p>
    <p class="section-sub">Five specialized LangGraph nodes work in sequence to analyze, retrieve, reason, plan, and report.</p>
    <div class="feature-grid">
        <div class="feature-card">
            <div class="feature-icon">🔍</div>
            <div class="feature-title">Analyzer Node</div>
            <div class="feature-desc">Processes customer profile with selected ML model to compute churn probability and top risk drivers.</div>
        </div>
        <div class="feature-card">
            <div class="feature-icon">📚</div>
            <div class="feature-title">RAG Retriever Node</div>
            <div class="feature-desc">Semantic search over 15 curated e-commerce retention strategies using TF-IDF similarity matching.</div>
        </div>
        <div class="feature-card">
            <div class="feature-icon">🧠</div>
            <div class="feature-title">Reasoner Node</div>
            <div class="feature-desc">Multi-step chain-of-thought reasoning: quantifies risk, identifies drivers, segments customer, aligns strategies.</div>
        </div>
        <div class="feature-card">
            <div class="feature-icon">📋</div>
            <div class="feature-title">Planner Node</div>
            <div class="feature-desc">Builds a prioritized retention intervention plan with action timeline and estimated retention lift.</div>
        </div>
    </div>
    """, unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)
    
    st.markdown('<hr class="section-divider">', unsafe_allow_html=True)
    
    col1, col2, col3 = st.columns([1.5, 1, 1.5])
    with col2:
        st.markdown("<br>", unsafe_allow_html=True)
        if st.button("🚀 Start Customer Analysis", use_container_width=True, key="home_cta"):
            st.session_state.page = 'input'
            st.rerun()
        st.markdown("<br>", unsafe_allow_html=True)
    
    st.markdown("""
    <div class="footer">
        <div class="footer-logo">RetainIQ</div>
        <div>E-Commerce Customer Retention Intelligence Platform</div>
        <div style="margin-top:8px">Team: Shreyash Golhani · Gokul VKS · Vaageesh Kumar Singh · Mohammad Affan Anas</div>
        <div style="margin-top:6px; color:#4a5568">Intro to GenAI · Capstone Project Milestone 2 · 2026</div>
    </div>
    """, unsafe_allow_html=True)


# ──────────────────────────────────────────────
# PAGE 2 — CUSTOMER INPUT
# ──────────────────────────────────────────────
elif st.session_state.page == 'input':
    render_navbar()
    
    st.markdown("""
    <div class="section-wrap">
        <p class="section-title">👤 Customer Profile Input</p>
        <p class="section-sub">Enter the e-commerce customer's details to run the retention intelligence pipeline.</p>
    </div>
    """, unsafe_allow_html=True)
    
    col_back, _ = st.columns([1, 8])
    with col_back:
        if st.button("← Home", key="back_home"):
            st.session_state.page = 'home'
            st.rerun()
    
    with st.form("customer_form"):
        c1, c2, c3 = st.columns(3)
        
        with c1:
            st.markdown('<div class="form-section-title">👤 Demographics</div>', unsafe_allow_html=True)
            age = st.slider("Age", 18, 70, 32)
            gender = st.selectbox("Gender", ["Male", "Female", "Other"])
            country = st.selectbox("Country", ["India", "USA", "UK", "Germany", "Australia"])
            membership_tier = st.selectbox("Membership Tier", ["Bronze", "Silver", "Gold", "Platinum"])
            subscription_months = st.slider("Subscription Months", 1, 60, 12)
            preferred_category = st.selectbox("Preferred Category",
                ["Electronics", "Fashion", "Home & Kitchen", "Books", "Sports", "Beauty", "Groceries"])
        
        with c2:
            st.markdown('<div class="form-section-title">🛍️ Purchase Behavior</div>', unsafe_allow_html=True)
            days_since_last_purchase = st.slider("Days Since Last Purchase", 1, 365, 30)
            total_orders = st.number_input("Total Orders", 1, 150, 15)
            average_order_value = st.number_input("Avg. Order Value ($)", 10.0, 2000.0, 85.0, step=5.0)
            total_spend = st.number_input("Total Spend ($)", 10.0, 50000.0, 1200.0, step=50.0)
            return_rate = st.slider("Return Rate", 0.0, 1.0, 0.12, step=0.01, format="%.2f")
            discount_usage_rate = st.slider("Discount Usage Rate", 0.0, 1.0, 0.30, step=0.01, format="%.2f")
        
        with c3:
            st.markdown('<div class="form-section-title">📱 Engagement & Account</div>', unsafe_allow_html=True)
            wishlist_items = st.number_input("Wishlist Items", 0, 50, 5)
            cart_abandonment_rate = st.slider("Cart Abandonment Rate", 0.0, 1.0, 0.35, step=0.01, format="%.2f")
            email_open_rate = st.slider("Email Open Rate", 0.0, 1.0, 0.22, step=0.01, format="%.2f")
            app_sessions_per_month = st.number_input("App Sessions / Month", 0, 60, 8)
            support_tickets = st.number_input("Support Tickets Raised", 0, 20, 1)
            reviews_written = st.number_input("Reviews Written", 0, 30, 2)
            referrals_made = st.number_input("Referrals Made", 0, 10, 0)
            payment_failures = st.number_input("Payment Failures", 0, 10, 0)
        
        st.markdown("<br>", unsafe_allow_html=True)
        cola, colb, colc = st.columns([1, 1, 1])
        with colb:
            submitted = st.form_submit_button("⚡ Continue to Model Selection →", use_container_width=True)
        
        if submitted:
            st.session_state.customer_profile = {
                'customer_id': f'EC{np.random.randint(10000, 99999)}',
                'age': int(age),
                'gender': gender,
                'country': country,
                'membership_tier': membership_tier,
                'subscription_months': int(subscription_months),
                'preferred_category': preferred_category,
                'days_since_last_purchase': int(days_since_last_purchase),
                'total_orders': int(total_orders),
                'average_order_value': float(average_order_value),
                'total_spend': float(total_spend),
                'return_rate': float(return_rate),
                'discount_usage_rate': float(discount_usage_rate),
                'wishlist_items': int(wishlist_items),
                'cart_abandonment_rate': float(cart_abandonment_rate),
                'email_open_rate': float(email_open_rate),
                'app_sessions_per_month': int(app_sessions_per_month),
                'support_tickets': int(support_tickets),
                'reviews_written': int(reviews_written),
                'referrals_made': int(referrals_made),
                'payment_failures': int(payment_failures),
            }
            st.session_state.page = 'model_select'
            st.rerun()


# ──────────────────────────────────────────────
# PAGE 3 — MODEL SELECTION
# ──────────────────────────────────────────────
elif st.session_state.page == 'model_select':
    render_navbar()
    
    st.markdown("""
    <div class="section-wrap">
        <p class="section-title">🤖 Select Prediction Model</p>
        <p class="section-sub">Choose the ML model to power the churn prediction. The selected model feeds into the LangGraph agent pipeline.</p>
    </div>
    """, unsafe_allow_html=True)
    
    col_back, _ = st.columns([1, 8])
    with col_back:
        if st.button("← Back", key="back_input"):
            st.session_state.page = 'input'
            st.rerun()
    
    MODEL_INFO = {
        'Logistic Regression': {
            'icon': '📊', 'acc': '78.5%', 'auc': 'AUC 0.864',
            'desc': 'Fast & interpretable linear model. Best for understanding feature contributions clearly.',
            'badge': 'Most Interpretable'
        },
        'Random Forest': {
            'icon': '🌲', 'acc': '76.2%', 'auc': 'AUC 0.843',
            'desc': 'Ensemble of decision trees. Robust to noise and provides reliable feature importances.',
            'badge': 'Most Robust'
        },
        'Decision Tree': {
            'icon': '🌳', 'acc': '69.6%', 'auc': 'AUC 0.760',
            'desc': 'Explainable decision rules. Best for understanding the exact decision path per customer.',
            'badge': 'Most Explainable'
        },
        'Gradient Boosting': {
            'icon': '⚡', 'acc': '75.8%', 'auc': 'AUC 0.851',
            'desc': 'Sequential boosting ensemble. Strong generalization with minimal overfitting.',
            'badge': 'Best AUC Score'
        },
    }
    
    st.markdown("<br>", unsafe_allow_html=True)
    cols = st.columns(4)
    for i, (model_name, info) in enumerate(MODEL_INFO.items()):
        with cols[i]:
            st.markdown(f"""
            <div class="model-card">
                <div style="font-size:0.7em;font-weight:700;color:#a855f7;letter-spacing:1.5px;
                     text-transform:uppercase;margin-bottom:12px;">✦ {info['badge']}</div>
                <div class="model-icon">{info['icon']}</div>
                <div class="model-name">{model_name}</div>
                <div class="model-acc">{info['acc']}</div>
                <div class="model-auc">{info['auc']}</div>
                <div class="model-desc">{info['desc']}</div>
            </div>
            """, unsafe_allow_html=True)
            st.markdown("<br>", unsafe_allow_html=True)
            if st.button(f"Select {info['icon']}", use_container_width=True, key=f"model_{i}"):
                st.session_state.selected_model = model_name
                st.session_state.agent_result = None
                st.session_state.animation_done = False
                st.session_state.page = 'agent'
                st.rerun()


# ──────────────────────────────────────────────
# PAGE 4 — AGENT PIPELINE + RESULTS
# ──────────────────────────────────────────────
elif st.session_state.page == 'agent':
    render_navbar()
    
    profile = st.session_state.customer_profile
    model_name = st.session_state.selected_model
    
    # ─── Run pipeline if not done ───
    if st.session_state.agent_result is None:
        st.markdown("""
        <div class="section-wrap">
            <p class="section-title">🤖 Running Agentic Pipeline</p>
            <p class="section-sub">LangGraph is orchestrating 5 AI nodes to analyze, retrieve, reason, plan, and report.</p>
        </div>
        """, unsafe_allow_html=True)
        
        NODES = [
            ("🔍 Analyzer Node", "Processing customer profile & running ML model..."),
            ("📚 RAG Retriever Node", "Semantic search over retention knowledge base..."),
            ("🧠 Reasoner Node", "Chain-of-thought risk analysis across 5 reasoning steps..."),
            ("📋 Planner Node", "Building prioritized intervention action plan..."),
            ("📄 Report Generator Node", "Compiling structured retention intelligence report..."),
        ]
        
        status_placeholder = st.empty()
        
        with st.spinner(""):
            # Show live animation
            for i, (node_name, node_desc) in enumerate(NODES):
                html_nodes = ""
                for j, (n, d) in enumerate(NODES):
                    if j < i:
                        cls, ind_cls, status_txt = "done", "done", "✓ Complete"
                    elif j == i:
                        cls, ind_cls, status_txt = "active", "active", "⟳ Running..."
                    else:
                        cls, ind_cls, status_txt = "", "pending", "Queued"
                    
                    html_nodes += f"""
                    <div class="pipeline-node {cls}">
                        <div class="node-indicator {ind_cls}"></div>
                        <div style="flex:1">
                            <div style="font-weight:700;color:{'#00e5ff' if j==i else '#10b981' if j<i else '#8b9abf'};font-size:0.9em">{n}</div>
                            <div style="font-size:0.8em;color:#64748b;margin-top:2px">{'→ ' + d if j==i else status_txt}</div>
                        </div>
                    </div>
                    """
                
                status_placeholder.markdown(f"""
                <div class="section-wrap">
                    <div style="background:var(--bg-card);border:1px solid var(--border);border-radius:16px;padding:28px;">
                        {html_nodes}
                    </div>
                </div>
                """, unsafe_allow_html=True)
                time.sleep(0.6)
            
            # Actually run the pipeline
            try:
                from src.agent.graph import run_retention_pipeline
                result = run_retention_pipeline(profile, model_name)
                st.session_state.agent_result = result
            except Exception as e:
                st.error(f"Pipeline error: {str(e)}")
                st.stop()
        
        st.session_state.animation_done = True
        st.rerun()
    
    # ─── Show Results ───
    result = st.session_state.agent_result
    churn_prob = result['churn_probability']
    risk_level = result['churn_risk_level']
    segment = result['customer_segment']
    top_factors = result['top_risk_factors']
    reasoning_steps = result['reasoning_steps']
    primary = result['primary_strategy']
    secondary_list = result['secondary_strategies']
    timeline = result['action_timeline']
    retention_lift = result['estimated_retention_lift']
    final_report = result['final_report']
    
    risk_color = {'critical': '#ef4444', 'high': '#f59e0b', 'medium': '#fbbf24', 'low': '#10b981'}
    color = risk_color.get(risk_level, '#8b9abf')
    
    # Navigation
    col_back, col_title, col_actions = st.columns([1, 4, 2])
    with col_back:
        st.markdown("<br>", unsafe_allow_html=True)
        if st.button("← New Analysis", key="back_model"):
            st.session_state.page = 'model_select'
            st.session_state.agent_result = None
            st.rerun()
    
    # ── Section 1: Summary Metrics ──
    st.markdown("""
    <div class="section-wrap">
        <p class="section-title">📊 Retention Intelligence Dashboard</p>
        <p class="section-sub">LangGraph pipeline complete — all 5 nodes executed successfully.</p>
    </div>
    """, unsafe_allow_html=True)
    
    with st.container():
        m1, m2, m3, m4, m5 = st.columns(5)
        metric_data = [
            (m1, f"{churn_prob:.1%}", "Churn Probability", color),
            (m2, risk_level.upper(), "Risk Level", color),
            (m3, segment.split()[0], "Segment", "#a855f7"),
            (m4, retention_lift, "Est. Retention Lift", "#10b981"),
            (m5, model_name.split()[0], "Model Used", "#00e5ff"),
        ]
        for col, val, label, col_hex in metric_data:
            with col:
                st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-value" style="color:{col_hex}">{val}</div>
                    <div class="metric-label">{label}</div>
                </div>
                """, unsafe_allow_html=True)
    
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown('<hr class="section-divider">', unsafe_allow_html=True)
    
    # ── Section 2: Churn Gauge + Feature Importance ──
    st.markdown('<div class="section-wrap">', unsafe_allow_html=True)
    viz_col1, viz_col2 = st.columns([1, 1])
    
    with viz_col1:
        st.markdown(f'<p style="font-weight:700;color:#8b9abf;font-size:0.85em;text-transform:uppercase;letter-spacing:1px;">Churn Risk Gauge</p>', unsafe_allow_html=True)
        fig_gauge = go.Figure(go.Indicator(
            mode="gauge+number",
            value=churn_prob * 100,
            number={'suffix': '%', 'font': {'size': 36, 'color': color, 'family': 'Inter'}},
            gauge={
                'axis': {'range': [0, 100], 'tickcolor': '#2d3748', 'tickwidth': 1},
                'bar': {'color': color, 'thickness': 0.25},
                'bgcolor': 'rgba(255,255,255,0.03)',
                'borderwidth': 0,
                'steps': [
                    {'range': [0, 35], 'color': 'rgba(16,185,129,0.15)'},
                    {'range': [35, 55], 'color': 'rgba(251,191,36,0.15)'},
                    {'range': [55, 75], 'color': 'rgba(245,158,11,0.15)'},
                    {'range': [75, 100], 'color': 'rgba(239,68,68,0.15)'},
                ],
                'threshold': {'line': {'color': color, 'width': 3}, 'thickness': 0.75, 'value': churn_prob * 100}
            }
        ))
        fig_gauge.update_layout(
            paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
            font={'color': '#f0f6ff', 'family': 'Inter'}, height=280,
            margin=dict(l=20, r=20, t=30, b=20)
        )
        st.plotly_chart(fig_gauge, use_container_width=True)
    
    with viz_col2:
        st.markdown('<p style="font-weight:700;color:#8b9abf;font-size:0.85em;text-transform:uppercase;letter-spacing:1px;">Top Churn Drivers</p>', unsafe_allow_html=True)
        if top_factors:
            feat_df = pd.DataFrame(top_factors[:6])
            fig_bar = px.bar(
                feat_df, y='feature', x='importance', orientation='h',
                color='importance',
                color_continuous_scale=[[0, '#7c3aed'], [0.5, '#00b4cc'], [1, '#00e5ff']],
            )
            fig_bar.update_layout(
                paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
                font={'color': '#f0f6ff', 'family': 'Inter', 'size': 11},
                height=280, showlegend=False, coloraxis_showscale=False,
                margin=dict(l=10, r=10, t=10, b=10),
                xaxis=dict(gridcolor='rgba(255,255,255,0.05)', title=''),
                yaxis=dict(gridcolor='rgba(255,255,255,0.0)', title='')
            )
            st.plotly_chart(fig_bar, use_container_width=True)
    
    st.markdown('</div>', unsafe_allow_html=True)
    st.markdown('<hr class="section-divider">', unsafe_allow_html=True)
    
    # ── Section 3: Reasoning Trace ──
    st.markdown('<div class="section-wrap">', unsafe_allow_html=True)
    st.markdown('<p class="section-title">🧠 Agent Reasoning Trace</p>', unsafe_allow_html=True)
    st.markdown('<p class="section-sub">Live chain-of-thought reasoning from all 5 LangGraph nodes.</p>', unsafe_allow_html=True)
    
    reasoning_html = ""
    for step in reasoning_steps:
        if step.startswith("  →"):
            reasoning_html += f'<div class="reasoning-line reasoning-step">　{step[3:]}</div>'
        else:
            reasoning_html += f'<div class="reasoning-line reasoning-header">{step}</div>'
    
    st.markdown(f'<div class="reasoning-container">{reasoning_html}</div>', unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)
    
    st.markdown('<hr class="section-divider">', unsafe_allow_html=True)
    
    # ── Section 4: Retention Strategies ──
    st.markdown('<div class="section-wrap">', unsafe_allow_html=True)
    st.markdown('<p class="section-title">🎯 Retention Strategy Recommendations</p>', unsafe_allow_html=True)
    st.markdown('<p class="section-sub">Retrieved via RAG from the e-commerce retention knowledge base, ranked by relevance and priority.</p>', unsafe_allow_html=True)
    
    strat_col1, strat_col2 = st.columns([1, 1])
    
    with strat_col1:
        st.markdown('**Primary Recommendation**', unsafe_allow_html=False)
        if primary:
            priority_tag = primary.get('priority', 'medium')
            st.markdown(f"""
            <div class="strategy-card" style="border-color:rgba(0,229,255,0.4);background:linear-gradient(135deg,rgba(0,229,255,0.08) 0%,rgba(124,58,237,0.05) 100%)">
                <div style="margin-bottom:12px">
                    <span class="strategy-tag tag-{priority_tag}">{priority_tag}</span>
                    <span class="strategy-tag" style="background:rgba(0,229,255,0.1);color:#00e5ff">{primary.get('category','')}</span>
                </div>
                <div class="strategy-title" style="font-size:1.2em">⭐ {primary.get('title','')}</div>
                <div style="font-size:0.85em;color:#8b9abf;line-height:1.7;margin:12px 0">{primary.get('strategy','')}</div>
                <div style="font-size:0.82em;color:#10b981;font-weight:600">📈 {primary.get('expected_impact','')}</div>
                <div style="margin-top:16px">
                    {''.join([f'<div style="font-size:0.82em;color:#8b9abf;padding:4px 0;border-bottom:1px solid rgba(255,255,255,0.04)">✓ {item}</div>' for item in primary.get('action_items',[])])}
                </div>
            </div>
            """, unsafe_allow_html=True)
    
    with strat_col2:
        st.markdown('**Supporting Strategies**', unsafe_allow_html=False)
        for strat in secondary_list[:3]:
            priority_tag = strat.get('priority', 'medium')
            st.markdown(f"""
            <div class="strategy-card" style="padding:20px">
                <div style="margin-bottom:8px">
                    <span class="strategy-tag tag-{priority_tag}">{priority_tag}</span>
                    <span class="strategy-tag" style="background:rgba(168,85,247,0.1);color:#a855f7">{strat.get('category','')}</span>
                </div>
                <div class="strategy-title">{strat.get('title','')}</div>
                <div style="font-size:0.82em;color:#8b9abf;line-height:1.6;margin-top:8px">{strat.get('strategy','')[:180]}...</div>
                <div style="font-size:0.8em;color:#10b981;font-weight:600;margin-top:10px">📈 {strat.get('expected_impact','')}</div>
            </div>
            """, unsafe_allow_html=True)
    
    st.markdown('</div>', unsafe_allow_html=True)
    st.markdown('<hr class="section-divider">', unsafe_allow_html=True)
    
    # ── Section 5: Action Timeline ──
    st.markdown('<div class="section-wrap">', unsafe_allow_html=True)
    st.markdown('<p class="section-title">📅 Intervention Action Timeline</p>', unsafe_allow_html=True)
    
    timeline_html = ""
    colors_tl = ['#00e5ff', '#a855f7', '#10b981', '#f59e0b', '#ef4444']
    for i, item in enumerate(timeline):
        c = colors_tl[i % len(colors_tl)]
        timeline_html += f"""
        <div style="display:flex;align-items:flex-start;gap:20px;margin-bottom:16px;padding:16px;
             background:rgba(255,255,255,0.03);border:1px solid rgba(255,255,255,0.06);border-radius:12px;">
            <div style="min-width:130px;font-size:0.8em;font-weight:700;color:{c};padding-top:2px">{item['timeframe']}</div>
            <div style="flex:1;font-size:0.88em;color:#f0f6ff">{item['action']}</div>
            <div style="font-size:0.75em;color:#8b9abf;white-space:nowrap;padding-top:2px">{item['owner']}</div>
        </div>
        """
    st.markdown(timeline_html, unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)
    
    st.markdown('<hr class="section-divider">', unsafe_allow_html=True)
    
    # ── Section 6: Full Report Download ──
    st.markdown('<div class="section-wrap">', unsafe_allow_html=True)
    st.markdown('<p class="section-title">📄 Structured Retention Report</p>', unsafe_allow_html=True)
    st.markdown('<p class="section-sub">Auto-generated by the Report Generator node. Download as markdown or view inline.</p>', unsafe_allow_html=True)
    
    with st.expander("👁️ View Full Report", expanded=False):
        st.markdown(final_report)
    
    col_dl1, col_dl2, col_dl3 = st.columns([1, 1, 1])
    with col_dl1:
        st.download_button(
            "⬇️ Download Report (.md)",
            data=final_report,
            file_name=f"RetainIQ_Report_{profile.get('customer_id','customer')}.md",
            mime="text/markdown",
            use_container_width=True
        )
    with col_dl2:
        if st.button("🔄 Try Different Model", use_container_width=True):
            st.session_state.agent_result = None
            st.session_state.page = 'model_select'
            st.rerun()
    with col_dl3:
        if st.button("🛒 New Customer Analysis", use_container_width=True):
            st.session_state.customer_profile = None
            st.session_state.agent_result = None
            st.session_state.page = 'input'
            st.rerun()
    
    st.markdown('</div>', unsafe_allow_html=True)
    
    st.markdown("""
    <div class="footer">
        <div class="footer-logo">RetainIQ</div>
        <div>E-Commerce Customer Retention Intelligence Platform — LangGraph Agentic AI</div>
        <div style="margin-top:8px">Team: Shreyash Golhani · Gokul VKS · Vaageesh Kumar Singh · Mohammad Affan Anas</div>
        <div style="margin-top:6px; color:#4a5568">Intro to GenAI · Capstone Project Milestone 2 · 2026</div>
    </div>
    """, unsafe_allow_html=True)
