"""
RetainIQ — E-Commerce Customer Retention Intelligence Platform
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
A LangGraph-powered agentic AI system that predicts customer churn
and generates structured, data-driven retention strategies using
RAG retrieval + Chain-of-Thought reasoning.

Pages:
    home          → Landing page with hero section & pipeline overview
    input         → Customer profile form (21 features, 3 categories)
    model_select  → ML model comparison & selection
    agent         → Live pipeline execution + full results dashboard

Author  : Sarthak Mathapati
Project : Intro to GenAI — Capstone Milestone 2 — 2026
"""

# ══════════════════════════════════════════════════════════════
# IMPORTS
# ══════════════════════════════════════════════════════════════
import os
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
import time
import joblib


# ══════════════════════════════════════════════════════════════
# PAGE CONFIGURATION
# ══════════════════════════════════════════════════════════════
st.set_page_config(
    page_title="RetainIQ — E-Commerce Retention Intelligence",
    page_icon="🛒",
    layout="wide",
    initial_sidebar_state="collapsed",
    menu_items={"Get Help": None, "Report a bug": None, "About": None}
)


# ══════════════════════════════════════════════════════════════
# GLOBAL CSS — Premium Dark Glassmorphic Theme
# Font: Inter (body) + JetBrains Mono (code/trace)
# color palette: Deep Navy | Cyan | Violet | Emerald | Amber
# ══════════════════════════════════════════════════════════════
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800;900&family=JetBrains+Mono:wght@400;500&display=swap');

/* ── Design Tokens ─────────────────────────────────────── */
:root {
    --bg-primary:      #060b18;
    --bg-secondary:    #0a1020;
    --bg-card:         rgba(255,255,255,0.042);
    --bg-card-hover:   rgba(255,255,255,0.075);
    --cyan:            #00e5ff;
    --cyan-dim:        #00b4cc;
    --violet:          #7c3aed;
    --violet-light:    #a855f7;
    --emerald:         #10b981;
    --amber:           #f59e0b;
    --red:             #ef4444;
    --text-primary:    #eef4ff;
    --text-secondary:  #8896b8;
    --text-muted:      #445060;
    --border:          rgba(0,229,255,0.13);
    --border-strong:   rgba(0,229,255,0.38);
    --glass:           rgba(10,16,32,0.82);
    --radius-sm:       12px;
    --radius-md:       18px;
    --radius-lg:       24px;
    --radius-xl:       32px;
}

/* ── Global Reset ────────────────────────────────────────── */
* { font-family: 'Inter', sans-serif !important; box-sizing: border-box; }

/* ── App Background ─────────────────────────────────────── */
.stApp {
    background: var(--bg-primary);
    background-image:
        radial-gradient(ellipse 80% 60% at 15% 10%,  rgba(124,58,237,0.18) 0%, transparent 55%),
        radial-gradient(ellipse 60% 60% at 85% 85%,  rgba(0,229,255,0.11)  0%, transparent 55%),
        radial-gradient(ellipse 50% 50% at 50% 50%,  rgba(16,185,129,0.04) 0%, transparent 60%);
    color: var(--text-primary);
    overflow-x: hidden;
}

/* ── Hide Streamlit Clutter ─────────────────────────────── */
[data-testid="stSidebar"]          { display: none !important; }
header[data-testid="stHeader"]     { display: none !important; }
.block-container                   { padding: 0 !important; max-width: 100% !important; }
footer                             { display: none !important; }
[data-testid="stToolbar"]          { display: none !important; }
.stDeployButton                    { display: none !important; }

/* ── Ambient Floating Orbs ───────────────────────────────── */
.stApp::before {
    content: '';
    position: fixed;
    top: -25%; left: -15%;
    width: 700px; height: 700px;
    background: radial-gradient(circle, rgba(124,58,237,0.16) 0%, transparent 65%);
    border-radius: 50%;
    animation: orbFloat1 20s ease-in-out infinite;
    pointer-events: none;
    z-index: 0;
}
.stApp::after {
    content: '';
    position: fixed;
    bottom: -20%; right: -15%;
    width: 600px; height: 600px;
    background: radial-gradient(circle, rgba(0,229,255,0.11) 0%, transparent 65%);
    border-radius: 50%;
    animation: orbFloat2 25s ease-in-out infinite;
    pointer-events: none;
    z-index: 0;
}
@keyframes orbFloat1 {
    0%,100% { transform: translate(0,0)    scale(1);    }
    33%     { transform: translate(70px,-50px)  scale(1.12); }
    66%     { transform: translate(-30px,55px) scale(0.93); }
}
@keyframes orbFloat2 {
    0%,100% { transform: translate(0,0)    scale(1);    }
    33%     { transform: translate(-60px,35px) scale(1.09); }
    66%     { transform: translate(45px,-65px) scale(0.9);  }
}

/* ══════════════════════════════════════════════════════════
   NAVIGATION BAR
   ══════════════════════════════════════════════════════════ */
.nav-bar {
    background: rgba(6,11,24,0.80);
    border-bottom: 1px solid rgba(0,229,255,0.16);
    padding: 16px 52px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    position: sticky;
    top: 0; z-index: 300;
    backdrop-filter: blur(32px) saturate(180%);
    -webkit-backdrop-filter: blur(32px) saturate(180%);
    box-shadow: 0 1px 0 rgba(0,229,255,0.07), 0 4px 40px rgba(0,0,0,0.5);
}
.nav-logo {
    font-size: 1.55em;
    font-weight: 900;
    background: linear-gradient(135deg, #ffffff 0%, var(--cyan) 45%, var(--violet-light) 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    letter-spacing: -0.8px;
    filter: drop-shadow(0 0 20px rgba(0,229,255,0.42));
}
.nav-badge {
    background: linear-gradient(135deg, rgba(0,229,255,0.1), rgba(124,58,237,0.1));
    border: 1px solid rgba(0,229,255,0.28);
    color: var(--cyan);
    padding: 6px 18px;
    border-radius: 30px;
    font-size: 0.69em;
    font-weight: 700;
    letter-spacing: 1.8px;
    text-transform: uppercase;
    animation: badgePulse 3.5s ease-in-out infinite;
}
@keyframes badgePulse {
    0%,100% { box-shadow: 0 0 18px rgba(0,229,255,0.12); }
    50%     { box-shadow: 0 0 32px rgba(0,229,255,0.28); }
}

/* ══════════════════════════════════════════════════════════
   HERO SECTION (Home Page)
   ══════════════════════════════════════════════════════════ */
.hero-section {
    padding: 90px 60px 70px;
    text-align: center;
    position: relative;
    z-index: 1;
}
.hero-eyebrow {
    display: inline-block;
    background: linear-gradient(135deg, rgba(0,229,255,0.1), rgba(124,58,237,0.1));
    border: 1px solid rgba(0,229,255,0.3);
    color: var(--cyan);
    padding: 6px 20px;
    border-radius: 30px;
    font-size: 0.7em;
    font-weight: 700;
    letter-spacing: 2px;
    text-transform: uppercase;
    margin-bottom: 28px;
}
.hero-title {
    font-size: 4.0em;
    font-weight: 900;
    line-height: 1.06;
    letter-spacing: -3px;
    margin-bottom: 24px;
    background: linear-gradient(135deg, #ffffff 0%, #b8d4ff 20%, var(--cyan) 50%, var(--violet-light) 80%, #ffffff 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    background-size: 300% auto;
    animation: heroShimmer 5s linear infinite;
}
@keyframes heroShimmer {
    0%   { background-position: 0% center;   }
    100% { background-position: 300% center; }
}
.hero-subtitle {
    font-size: 1.1em;
    color: var(--text-secondary);
    max-width: 680px;
    margin: 0 auto 48px;
    line-height: 1.8;
    font-weight: 400;
}
.hero-stats-row {
    display: flex;
    justify-content: center;
    gap: 20px;
    margin-top: 52px;
    flex-wrap: wrap;
}
.hero-stat-pill {
    display: flex;
    align-items: center;
    gap: 14px;
    padding: 20px 32px;
    background: rgba(255,255,255,0.038);
    border: 1px solid rgba(0,229,255,0.13);
    border-radius: var(--radius-lg);
    backdrop-filter: blur(14px);
    transition: all 0.4s cubic-bezier(0.175,0.885,0.32,1.275);
    cursor: default;
    min-width: 160px;
}
.hero-stat-pill:hover {
    border-color: rgba(0,229,255,0.38);
    background: rgba(0,229,255,0.065);
    transform: translateY(-6px);
    box-shadow: 0 20px 50px rgba(0,229,255,0.14);
}
.hero-stat-value {
    font-size: 2.2em;
    font-weight: 900;
    background: linear-gradient(135deg, var(--cyan), var(--violet-light));
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    line-height: 1;
}
.hero-stat-label {
    font-size: 0.72em;
    color: var(--text-secondary);
    text-transform: uppercase;
    letter-spacing: 1.5px;
    font-weight: 600;
    text-align: left;
    line-height: 1.4;
}

/* ══════════════════════════════════════════════════════════
   FEATURE CARDS (Pipeline Steps)
   ══════════════════════════════════════════════════════════ */
.feature-grid {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 18px;
    padding: 12px 0;
}
.feature-card {
    background: rgba(255,255,255,0.035);
    border: 1px solid var(--border);
    border-radius: var(--radius-lg);
    padding: 32px 22px;
    transition: all 0.45s cubic-bezier(0.175,0.885,0.32,1.275);
    text-align: center;
    position: relative;
    overflow: hidden;
    backdrop-filter: blur(12px);
}
.feature-card::before {
    content: '';
    position: absolute;
    top: 0; left: -100%;
    width: 100%; height: 2px;
    background: linear-gradient(90deg, transparent, var(--cyan), var(--violet-light), transparent);
    transition: left 0.55s ease;
}
.feature-card::after {
    content: '';
    position: absolute;
    inset: 0;
    background: radial-gradient(circle at 50% 0%, rgba(0,229,255,0.09), transparent 70%);
    opacity: 0;
    transition: opacity 0.4s;
    border-radius: var(--radius-lg);
}
.feature-card:hover::before { left: 100%; }
.feature-card:hover::after  { opacity: 1; }
.feature-card:hover {
    border-color: rgba(0,229,255,0.38);
    transform: translateY(-10px);
    box-shadow: 0 24px 60px rgba(0,229,255,0.13);
}
.feature-node-num {
    display: inline-block;
    width: 32px; height: 32px;
    border-radius: 50%;
    background: linear-gradient(135deg, rgba(0,229,255,0.15), rgba(124,58,237,0.15));
    border: 1px solid rgba(0,229,255,0.3);
    color: var(--cyan);
    font-size: 0.78em;
    font-weight: 800;
    line-height: 30px;
    margin-bottom: 18px;
}
.feature-icon {
    font-size: 2.6em;
    margin-bottom: 16px;
    display: block;
    filter: drop-shadow(0 0 12px rgba(0,229,255,0.42));
    transition: filter 0.4s, transform 0.4s;
}
.feature-card:hover .feature-icon {
    filter: drop-shadow(0 0 22px rgba(0,229,255,0.7));
    transform: scale(1.1);
}
.feature-title {
    font-size: 0.95em;
    font-weight: 700;
    color: var(--text-primary);
    margin-bottom: 10px;
}
.feature-desc {
    font-size: 0.81em;
    color: var(--text-secondary);
    line-height: 1.68;
}

/* ══════════════════════════════════════════════════════════
   SECTION WRAPPER & DIVIDERS
   ══════════════════════════════════════════════════════════ */
.section-wrap {
    padding: 40px 64px;
    position: relative;
    z-index: 1;
}
.section-title {
    font-size: 1.75em;
    font-weight: 800;
    color: var(--text-primary);
    margin-bottom: 6px;
    letter-spacing: -0.8px;
}
.section-sub {
    font-size: 0.92em;
    color: var(--text-secondary);
    margin-bottom: 30px;
    line-height: 1.65;
}
.section-divider {
    border: none;
    height: 1px;
    background: linear-gradient(90deg,
        transparent 0%,
        rgba(0,229,255,0.22) 25%,
        rgba(124,58,237,0.22) 75%,
        transparent 100%);
    margin: 0 64px 32px;
}

/* ══════════════════════════════════════════════════════════
   STEP PROGRESS INDICATOR (Breadcrumbs)
   ══════════════════════════════════════════════════════════ */
.step-bar {
    display: flex;
    align-items: center;
    padding: 28px 64px 0;
    gap: 0;
    margin-bottom: 28px;
}
.step-item {
    display: flex;
    align-items: center;
    gap: 10px;
}
.step-circle {
    width: 34px; height: 34px;
    border-radius: 50%;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 0.82em;
    font-weight: 800;
    flex-shrink: 0;
    transition: all 0.35s;
}
.step-circle.active  { background: linear-gradient(135deg, #7c3aed, #00b4cc); color: white; }
.step-circle.done    { background: rgba(16,185,129,0.2); border: 2px solid #10b981; color: #10b981; }
.step-circle.pending { background: rgba(255,255,255,0.06); border: 2px solid rgba(0,229,255,0.18); color: var(--text-muted); }
.step-label { font-size: 0.83em; font-weight: 600; white-space: nowrap; }
.step-line {
    flex: 1;
    height: 2px;
    margin: 0 14px;
    border-radius: 2px;
}
.step-line.done    { background: linear-gradient(90deg, rgba(16,185,129,0.6), rgba(0,229,255,0.4)); }
.step-line.pending { background: rgba(255,255,255,0.06); }

/* ══════════════════════════════════════════════════════════
   CUSTOMER FORM — Section Headers & Inputs
   ══════════════════════════════════════════════════════════ */
.form-section-badge {
    font-size: 0.72em;
    font-weight: 800;
    color: var(--cyan);
    text-transform: uppercase;
    letter-spacing: 2.2px;
    margin: 24px 0 12px;
    padding-bottom: 8px;
    border-bottom: 1px solid rgba(0,229,255,0.16);
}
.stSlider label, .stNumberInput label, .stSelectbox label {
    color: var(--text-secondary) !important;
    font-size: 0.8em !important;
    font-weight: 600 !important;
    letter-spacing: 0.3px !important;
}
.stSelectbox > div > div {
    background: rgba(255,255,255,0.045) !important;
    border: 1px solid rgba(0,229,255,0.18) !important;
    border-radius: var(--radius-sm) !important;
    color: var(--text-primary) !important;
}
.stNumberInput > div > div > input {
    background: rgba(255,255,255,0.045) !important;
    border: 1px solid rgba(0,229,255,0.18) !important;
    border-radius: var(--radius-sm) !important;
    color: var(--text-primary) !important;
}

/* ══════════════════════════════════════════════════════════
   MODEL SELECTION CARDS
   ══════════════════════════════════════════════════════════ */
.model-card {
    background: rgba(255,255,255,0.034);
    border: 1px solid var(--border);
    border-radius: var(--radius-lg);
    padding: 32px 22px;
    text-align: center;
    cursor: pointer;
    transition: all 0.45s cubic-bezier(0.175,0.885,0.32,1.275);
    height: 100%;
    position: relative;
    overflow: hidden;
    backdrop-filter: blur(14px);
}
.model-card::after {
    content: '';
    position: absolute;
    inset: 0;
    background: radial-gradient(circle at 50% -10%, rgba(0,229,255,0.12), transparent 65%);
    opacity: 0;
    transition: opacity 0.45s;
    border-radius: var(--radius-lg);
    pointer-events: none;
}
.model-card:hover::after  { opacity: 1; }
.model-card:hover {
    border-color: rgba(0,229,255,0.52);
    background: rgba(0,229,255,0.06);
    box-shadow: 0 0 0 1px rgba(0,229,255,0.15), 0 24px 60px rgba(0,229,255,0.18);
    transform: translateY(-10px);
}
.model-badge {
    font-size: 0.65em;
    font-weight: 700;
    color: var(--violet-light);
    letter-spacing: 1.4px;
    text-transform: uppercase;
    margin-bottom: 14px;
}
.model-icon {
    font-size: 3.2em;
    margin-bottom: 18px;
    display: block;
    filter: drop-shadow(0 0 16px rgba(0,229,255,0.45));
    transition: filter 0.4s, transform 0.4s;
}
.model-card:hover .model-icon {
    filter: drop-shadow(0 0 26px rgba(0,229,255,0.75));
    transform: scale(1.08);
}
.model-name {
    font-size: 1.05em;
    font-weight: 700;
    color: var(--text-primary);
    margin-bottom: 10px;
}
.model-accuracy {
    font-size: 2.0em;
    font-weight: 900;
    background: linear-gradient(135deg, var(--cyan), var(--violet-light));
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    margin-bottom: 4px;
    display: block;
    line-height: 1.1;
}
.model-auc   { font-size: 0.77em; color: var(--text-secondary); margin-bottom: 14px; }
.model-desc  { font-size: 0.81em; color: var(--text-secondary); line-height: 1.65; }

/* ══════════════════════════════════════════════════════════
   PIPELINE ANIMATION NODES (Agent Page)
   ══════════════════════════════════════════════════════════ */
.pipeline-node {
    background: rgba(255,255,255,0.034);
    border: 1px solid rgba(0,229,255,0.1);
    border-radius: var(--radius-md);
    padding: 20px 26px;
    margin-bottom: 12px;
    display: flex;
    align-items: center;
    gap: 18px;
    transition: all 0.5s ease;
    position: relative;
    overflow: hidden;
    backdrop-filter: blur(12px);
}
.pipeline-node.active {
    border-color: rgba(0,229,255,0.5);
    background: rgba(0,229,255,0.065);
    box-shadow: 0 0 36px rgba(0,229,255,0.12), inset 0 0 24px rgba(0,229,255,0.03);
}
.pipeline-node.active::before {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 2px;
    background: linear-gradient(90deg, transparent, var(--cyan), var(--violet-light), transparent);
    animation: scanLine 1.8s linear infinite;
}
@keyframes scanLine {
    0%   { transform: translateX(-100%); }
    100% { transform: translateX(100%); }
}
.pipeline-node.done {
    border-color: rgba(16,185,129,0.35);
    background: rgba(16,185,129,0.055);
    box-shadow: 0 0 20px rgba(16,185,129,0.09);
}
.node-dot {
    width: 13px; height: 13px;
    border-radius: 50%;
    flex-shrink: 0;
    transition: all 0.4s ease;
}
.node-dot.pending { background: rgba(139,154,191,0.3); border: 2px solid rgba(139,154,191,0.22); }
.node-dot.active  {
    background: var(--cyan);
    box-shadow: 0 0 0 5px rgba(0,229,255,0.16), 0 0 20px var(--cyan);
    animation: dotPulse 1.4s ease-in-out infinite;
}
.node-dot.done    { background: var(--emerald); box-shadow: 0 0 16px rgba(16,185,129,0.6); }
@keyframes dotPulse {
    0%,100% { transform: scale(1);   box-shadow: 0 0 0 5px rgba(0,229,255,0.16), 0 0 20px var(--cyan); }
    50%     { transform: scale(1.3); box-shadow: 0 0 0 9px rgba(0,229,255,0.07), 0 0 32px var(--cyan); }
}

/* ══════════════════════════════════════════════════════════
   RESULTS — METRIC CARDS (KPI Row)
   ══════════════════════════════════════════════════════════ */
.metric-card {
    background: rgba(255,255,255,0.04);
    border: 1px solid var(--border);
    border-radius: var(--radius-md);
    padding: 26px 18px;
    text-align: center;
    transition: all 0.4s cubic-bezier(0.175,0.885,0.32,1.275);
    position: relative;
    overflow: hidden;
    backdrop-filter: blur(12px);
}
.metric-card::after {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 1px;
    background: linear-gradient(90deg, transparent, rgba(0,229,255,0.45), transparent);
    opacity: 0;
    transition: opacity 0.35s;
}
.metric-card:hover::after { opacity: 1; }
.metric-card:hover {
    border-color: rgba(0,229,255,0.35);
    background: rgba(0,229,255,0.065);
    transform: translateY(-5px);
    box-shadow: 0 16px 50px rgba(0,229,255,0.12);
}
.metric-value {
    font-size: 2.0em;
    font-weight: 900;
    margin-bottom: 6px;
    line-height: 1;
    letter-spacing: -1px;
}
.metric-label {
    font-size: 0.68em;
    color: var(--text-secondary);
    text-transform: uppercase;
    letter-spacing: 1.5px;
    font-weight: 600;
}

/* ══════════════════════════════════════════════════════════
   RESULTS — RISK BADGES
   ══════════════════════════════════════════════════════════ */
.risk-badge {
    display: inline-block;
    padding: 7px 26px;
    border-radius: 50px;
    font-weight: 800;
    font-size: 0.88em;
    text-transform: uppercase;
    letter-spacing: 2.2px;
}
.risk-critical { background: rgba(239,68,68,0.12);  color: #ef4444; border: 2px solid rgba(239,68,68,0.42);  box-shadow: 0 0 20px rgba(239,68,68,0.16); }
.risk-high     { background: rgba(245,158,11,0.12); color: #f59e0b; border: 2px solid rgba(245,158,11,0.42); box-shadow: 0 0 20px rgba(245,158,11,0.16); }
.risk-medium   { background: rgba(251,191,36,0.12); color: #fbbf24; border: 2px solid rgba(251,191,36,0.42); box-shadow: 0 0 20px rgba(251,191,36,0.16); }
.risk-low      { background: rgba(16,185,129,0.12); color: #10b981; border: 2px solid rgba(16,185,129,0.42); box-shadow: 0 0 20px rgba(16,185,129,0.16); }

/* ══════════════════════════════════════════════════════════
   REASONING TRACE — Terminal-style Log
   ══════════════════════════════════════════════════════════ */
.trace-container {
    background: linear-gradient(135deg, rgba(0,0,0,0.5), rgba(6,11,24,0.7));
    border: 1px solid rgba(0,229,255,0.13);
    border-radius: var(--radius-md);
    padding: 28px 32px;
    font-family: 'JetBrains Mono', monospace !important;
    max-height: 420px;
    overflow-y: auto;
    box-shadow: inset 0 0 50px rgba(0,0,0,0.3);
    scrollbar-width: thin;
    scrollbar-color: rgba(0,229,255,0.25) transparent;
}
.trace-container::-webkit-scrollbar       { width: 3px; }
.trace-container::-webkit-scrollbar-thumb { background: linear-gradient(180deg, var(--cyan), var(--violet-light)); border-radius: 4px; }
.trace-line {
    font-size: 0.81em;
    color: var(--text-secondary);
    line-height: 1.9;
    padding: 4px 0;
    border-bottom: 1px solid rgba(255,255,255,0.024);
    transition: color 0.25s;
}
.trace-line:hover      { color: var(--text-primary); }
.trace-line:last-child { border-bottom: none; }
.trace-header  { font-size: 0.81em; font-weight: 700; color: var(--cyan); text-shadow: 0 0 10px rgba(0,229,255,0.4); }
.trace-substep { font-size: 0.76em; color: var(--text-muted); padding-left: 20px; }

/* ══════════════════════════════════════════════════════════
   STRATEGY CARDS (Retention Recommendations)
   ══════════════════════════════════════════════════════════ */
.strategy-card {
    background: linear-gradient(135deg, rgba(124,58,237,0.07) 0%, rgba(0,229,255,0.04) 100%);
    border: 1px solid rgba(124,58,237,0.2);
    border-radius: var(--radius-lg);
    padding: 26px;
    margin-bottom: 16px;
    transition: all 0.38s ease;
    position: relative;
    overflow: hidden;
}
.strategy-card::before {
    content: '';
    position: absolute;
    top: 0; left: 0;
    width: 3px; height: 100%;
    background: linear-gradient(180deg, var(--violet-light), var(--cyan));
    border-radius: 3px 0 0 3px;
    opacity: 0.6;
}
.strategy-card:hover {
    border-color: rgba(124,58,237,0.45);
    transform: translateX(6px);
    box-shadow: 0 14px 48px rgba(124,58,237,0.14);
}
.strategy-title { font-size: 1.02em; font-weight: 700; color: var(--text-primary); margin-bottom: 8px; }
.strategy-tag {
    display: inline-block;
    padding: 3px 11px;
    border-radius: 20px;
    font-size: 0.67em;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 1.2px;
    margin-right: 6px;
    margin-bottom: 4px;
}
.tag-critical { background: rgba(239,68,68,0.13);  color: #ef4444; border: 1px solid rgba(239,68,68,0.26);  }
.tag-high     { background: rgba(245,158,11,0.13); color: #f59e0b; border: 1px solid rgba(245,158,11,0.26); }
.tag-medium   { background: rgba(16,185,129,0.13); color: #10b981; border: 1px solid rgba(16,185,129,0.26); }
.tag-low      { background: rgba(139,154,191,0.1); color: #8896b8; border: 1px solid rgba(139,154,191,0.2); }

/* ══════════════════════════════════════════════════════════
   BUTTONS
   ══════════════════════════════════════════════════════════ */
.stButton > button {
    background: linear-gradient(135deg, var(--violet) 0%, var(--cyan-dim) 100%) !important;
    color: white !important;
    border: none !important;
    border-radius: var(--radius-sm) !important;
    font-weight: 700 !important;
    font-size: 0.92em !important;
    padding: 14px 28px !important;
    transition: all 0.35s cubic-bezier(0.175,0.885,0.32,1.275) !important;
    letter-spacing: 0.3px !important;
    box-shadow: 0 5px 20px rgba(124,58,237,0.3) !important;
}
.stButton > button:hover {
    transform: translateY(-3px) !important;
    box-shadow: 0 14px 38px rgba(124,58,237,0.5) !important;
    filter: brightness(1.1) !important;
}
.stButton > button:active { transform: translateY(-1px) !important; }
/* Back / secondary buttons */
.stButton > button[kind="secondary"] {
    background: rgba(255,255,255,0.055) !important;
    border: 1px solid rgba(0,229,255,0.2) !important;
    color: var(--text-secondary) !important;
    box-shadow: none !important;
}

/* ══════════════════════════════════════════════════════════
   INFO PANEL / LEADERBOARD (Model Page)
   ══════════════════════════════════════════════════════════ */
.info-panel {
    background: rgba(0,229,255,0.045);
    border: 1px solid rgba(0,229,255,0.15);
    border-radius: var(--radius-md);
    padding: 18px 24px;
    margin-bottom: 24px;
}
.info-stat-item { display: inline-block; margin-right: 36px; }
.info-stat-label { font-size: 0.68em; color: var(--text-secondary); text-transform: uppercase; letter-spacing: 1.2px; }
.info-stat-val   { font-size: 0.95em; font-weight: 700; color: var(--cyan); }

/* ══════════════════════════════════════════════════════════
   REPORT VIEWER
   ══════════════════════════════════════════════════════════ */
.report-container {
    background: linear-gradient(135deg, rgba(10,16,32,0.88), rgba(6,11,24,0.92));
    border: 1px solid rgba(0,229,255,0.13);
    border-radius: var(--radius-md);
    padding: 36px;
    font-size: 0.88em;
    line-height: 1.88;
    backdrop-filter: blur(12px);
}

/* ══════════════════════════════════════════════════════════
   DOWNLOAD BUTTON
   ══════════════════════════════════════════════════════════ */
.stDownloadButton > button {
    background: linear-gradient(135deg, rgba(16,185,129,0.16), rgba(0,229,255,0.12)) !important;
    border: 1px solid rgba(16,185,129,0.36) !important;
    color: #10b981 !important;
    border-radius: var(--radius-sm) !important;
    font-weight: 700 !important;
    transition: all 0.32s ease !important;
}
.stDownloadButton > button:hover {
    background: linear-gradient(135deg, rgba(16,185,129,0.3), rgba(0,229,255,0.22)) !important;
    box-shadow: 0 10px 32px rgba(16,185,129,0.25) !important;
    transform: translateY(-3px) !important;
}

/* ══════════════════════════════════════════════════════════
   FOOTER
   ══════════════════════════════════════════════════════════ */
.site-footer {
    text-align: center;
    padding: 48px 60px 68px;
    color: var(--text-secondary);
    font-size: 0.82em;
    position: relative;
    margin-top: 40px;
}
.site-footer::before {
    content: '';
    position: absolute;
    top: 0; left: 8%; right: 8%;
    height: 1px;
    background: linear-gradient(90deg, transparent, rgba(0,229,255,0.28), rgba(124,58,237,0.28), transparent);
}
.footer-brand {
    font-size: 1.45em;
    font-weight: 900;
    background: linear-gradient(135deg, var(--cyan), var(--violet-light));
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    margin-bottom: 10px;
    filter: drop-shadow(0 0 12px rgba(0,229,255,0.28));
    display: inline-block;
}

/* ══════════════════════════════════════════════════════════
   EXPANDER OVERRIDE
   ══════════════════════════════════════════════════════════ */
.streamlit-expanderHeader {
    background: rgba(255,255,255,0.04) !important;
    border-radius: var(--radius-sm) !important;
    font-weight: 600 !important;
    color: var(--text-secondary) !important;
}

/* ══════════════════════════════════════════════════════════
   RESPONSIVE BREAKPOINTS
   Breakpoints:
     ≤ 1200px — laptop / small desktop
     ≤ 1024px — tablet landscape
     ≤  768px — tablet portrait
     ≤  600px — large mobile
     ≤  480px — mobile portrait
   ══════════════════════════════════════════════════════════ */

/* ── ≤ 1200px: Laptop / small desktop ────────────────────── */
@media (max-width: 1200px) {
    .section-wrap           { padding: 32px 40px; }
    .section-divider        { margin: 0 40px 28px; }
    .step-bar               { padding: 22px 40px 0; }
    .hero-title             { font-size: 3.2em; }
}

/* ── ≤ 1024px: Tablet landscape ──────────────────────────── */
@media (max-width: 1024px) {
    /* Nav */
    .nav-bar                { padding: 14px 28px; }
    .nav-logo               { font-size: 1.3em; }
    .nav-badge              { font-size: 0.62em; padding: 5px 14px; }

    /* Hero layout: stack hero columns vertically */
    .hero-title             { font-size: 2.8em; letter-spacing: -2px; }
    .hero-subtitle          { font-size: 1em; }

    /* Feature grid: 2 columns */
    .feature-grid           { grid-template-columns: repeat(2, 1fr); gap: 14px; }

    /* Section padding */
    .section-wrap           { padding: 28px 32px; }
    .section-divider        { margin: 0 32px 24px; }
    .section-title          { font-size: 1.5em; }

    /* Step bar: hide labels on small screens*/
    .step-label             { display: none; }
    .step-bar               { padding: 18px 32px 0; }

    /* Model cards: show 2×2 grid via Streamlit's st.columns override */
    .model-card             { padding: 24px 16px; }
    .model-accuracy         { font-size: 1.7em; }
    .model-icon             { font-size: 2.6em; }

    /* Metric cards smaller text */
    .metric-value           { font-size: 1.65em; }
    .metric-card            { padding: 20px 12px; }

    /* Strategy cards: single column handled by Streamlit columns */
    .strategy-card          { padding: 20px; }

    /* Trace */
    .trace-container        { max-height: 320px; padding: 20px 24px; }
    .trace-line             { font-size: 0.76em; }

    /* Footer */
    .site-footer            { padding: 36px 32px 52px; }
}

/* ── ≤ 768px: Tablet portrait ────────────────────────────── */
@media (max-width: 768px) {
    /* Nav: tighten */
    .nav-bar                { padding: 12px 20px; }
    .nav-logo               { font-size: 1.2em; }
    .nav-badge              { display: none; }          /* Hide badge on small nav */

    /* Hero */
    .hero-title             { font-size: 2.2em; letter-spacing: -1.5px; margin-bottom: 16px; }
    .hero-subtitle          { font-size: 0.92em; margin-bottom: 28px; }
    .hero-eyebrow           { font-size: 0.62em; }
    .hero-stat-pill         { min-width: 120px; padding: 14px 20px; gap: 10px; }
    .hero-stat-value        { font-size: 1.8em; }
    .hero-stat-label        { font-size: 0.64em; }
    .hero-stats-row         { gap: 12px; }

    /* Feature grid: 1 column on small tablet */
    .feature-grid           { grid-template-columns: 1fr 1fr; gap: 12px; }
    .feature-card           { padding: 22px 16px; }
    .feature-icon           { font-size: 2em; margin-bottom: 12px; }
    .feature-title          { font-size: 0.9em; }
    .feature-desc           { font-size: 0.77em; }

    /* Section */
    .section-wrap           { padding: 22px 20px; }
    .section-divider        { margin: 0 20px 20px; }
    .section-title          { font-size: 1.3em; }
    .section-sub            { font-size: 0.85em; margin-bottom: 20px; }

    /* Step bar */
    .step-bar               { padding: 14px 20px 0; gap: 0; }
    .step-label             { display: none; }
    .step-circle            { width: 28px; height: 28px; font-size: 0.75em; }
    .step-line              { margin: 0 6px; }

    /* Model cards */
    .model-card             { padding: 20px 12px; border-radius: 18px; }
    .model-accuracy         { font-size: 1.55em; }
    .model-icon             { font-size: 2.2em; margin-bottom: 12px; }
    .model-name             { font-size: 0.92em; }
    .model-desc             { font-size: 0.76em; }
    .model-auc              { font-size: 0.72em; }

    /* Pipeline nodes */
    .pipeline-node          { padding: 14px 16px; gap: 12px; }

    /* KPI metric cards */
    .metric-card            { padding: 16px 10px; border-radius: 14px; }
    .metric-value           { font-size: 1.4em; letter-spacing: -0.5px; }
    .metric-label           { font-size: 0.62em; letter-spacing: 1px; }

    /* Strategy cards */
    .strategy-card          { padding: 16px; }
    .strategy-title         { font-size: 0.95em; }

    /* Reasoning trace */
    .trace-container        { max-height: 260px; padding: 16px 18px; }
    .trace-line             { font-size: 0.72em; line-height: 1.7; }

    /* Info panel */
    .info-panel             { padding: 14px 16px; }
    .info-stat-item         { display: block; margin-right: 0; margin-bottom: 10px; }

    /* Footer */
    .site-footer            { padding: 28px 20px 44px; font-size: 0.78em; }
    .footer-brand           { font-size: 1.25em; }

    /* Buttons */
    .stButton > button      { padding: 12px 20px !important; font-size: 0.85em !important; }
}

/* ── ≤ 600px: Large mobile ───────────────────────────────── */
@media (max-width: 600px) {
    /* Hero */
    .hero-title             { font-size: 1.85em; letter-spacing: -1px; }
    .hero-stats-row         { flex-direction: column; align-items: center; }
    .hero-stat-pill         { width: 100%; max-width: 280px; }

    /* Feature grid: single column */
    .feature-grid           { grid-template-columns: 1fr; }

    /* Section */
    .section-wrap           { padding: 18px 16px; }
    .section-divider        { margin: 0 16px 16px; }
    .section-title          { font-size: 1.2em; }

    /* Nav */
    .nav-bar                { padding: 10px 16px; }
    .nav-logo               { font-size: 1.1em; }

    /* Model card: tighten */
    .model-badge            { font-size: 0.58em; }

    /* Metric cards: 8px padding */
    .metric-card            { padding: 12px 8px; }
    .metric-value           { font-size: 1.25em; }

    /* Pipeline nodes */
    .pipeline-node          { padding: 12px 14px; gap: 10px; }

    /* Form badges */
    .form-section-badge     { font-size: 0.66em; letter-spacing: 1.8px; }
}

/* ── ≤ 480px: Mobile portrait ────────────────────────────── */
@media (max-width: 480px) {
    .hero-title             { font-size: 1.6em; letter-spacing: -0.8px; }
    .hero-subtitle          { font-size: 0.85em; }
    .hero-eyebrow           { font-size: 0.58em; padding: 5px 14px; }

    .section-title          { font-size: 1.1em; }
    .section-sub            { font-size: 0.8em; }

    .nav-logo               { font-size: 1.0em; }

    .model-accuracy         { font-size: 1.35em; }
    .metric-value           { font-size: 1.15em; }
    .metric-label           { font-size: 0.58em; letter-spacing: 0.8px; }

    .trace-container        { max-height: 220px; padding: 12px 14px; }
    .trace-line             { font-size: 0.68em; }

    .strategy-card          { padding: 14px; }
    .strategy-title         { font-size: 0.88em; }

    .stButton > button      { padding: 10px 16px !important; font-size: 0.8em !important; border-radius: 10px !important; }
    .step-line              { margin: 0 4px; }
    .step-circle            { width: 24px; height: 24px; font-size: 0.68em; }

    .site-footer            { padding: 22px 16px 36px; }
    .footer-brand           { font-size: 1.1em; }
}
</style>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════
# SESSION STATE INITIALISATION
# Keys: page, customer_profile, selected_model, agent_result
# ══════════════════════════════════════════════════════════════
for _key, _default in {
    'page':             'home',
    'customer_profile': None,
    'selected_model':   None,
    'agent_result':     None,
}.items():
    if _key not in st.session_state:
        st.session_state[_key] = _default


# ══════════════════════════════════════════════════════════════
# CACHED RESOURCE LOADER — ML Models, Scaler, Columns, Encoders
# Uses @st.cache_resource so models are loaded once per session
# ══════════════════════════════════════════════════════════════
@st.cache_resource(show_spinner=False)
def load_all_resources():
    """
    Load all persisted ML artefacts from the models/ directory.
    Uses __file__-relative path so the app works correctly whether
    launched from the repo root, a subdirectory, or Streamlit Cloud.
    """
    models_dir = os.path.abspath(
        os.path.join(os.path.dirname(__file__), 'models')
    )
    models = {
        'Logistic Regression': joblib.load(os.path.join(models_dir, 'ecommerce_logistic_regression.pkl')),
        'Random Forest':       joblib.load(os.path.join(models_dir, 'ecommerce_random_forest.pkl')),
        'Decision Tree':       joblib.load(os.path.join(models_dir, 'ecommerce_decision_tree.pkl')),
        'Gradient Boosting':   joblib.load(os.path.join(models_dir, 'ecommerce_gradient_boosting.pkl')),
    }
    scaler   = joblib.load(os.path.join(models_dir, 'ecommerce_scaler.pkl'))
    columns  = joblib.load(os.path.join(models_dir, 'ecommerce_model_columns.pkl'))
    encoders = joblib.load(os.path.join(models_dir, 'ecommerce_encoders.pkl'))
    return models, scaler, columns, encoders


# Load resources at startup (cached)
_models, _scaler, _columns, _encoders = load_all_resources()


# ══════════════════════════════════════════════════════════════
# SHARED HELPER — Navigation Bar
# Rendered at the top of every page
# ══════════════════════════════════════════════════════════════
def render_navbar():
    """Render the sticky top navigation bar."""
    st.markdown("""
    <div class="nav-bar">
        <div class="nav-logo">🛒 RetainIQ</div>
        <div class="nav-badge">⚡ LangGraph Powered</div>
    </div>
    """, unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════
# SHARED HELPER — Step Progress Bar
# Highlights which pages are done / active / upcoming
# ══════════════════════════════════════════════════════════════
def render_step_bar(active_step: int):
    """
    Render the 3-step breadcrumb progress indicator.
    active_step: 1 = Customer Profile, 2 = Model Selection, 3 = AI Dashboard
    """
    steps = ["Customer Profile", "Model Selection", "AI Dashboard"]
    circles, lines = [], []

    for i, label in enumerate(steps, 1):
        if i < active_step:
            circle_cls = "done"
            label_color = "#10b981"
            text = "✓"
        elif i == active_step:
            circle_cls = "active"
            label_color = "#eef4ff"
            text = str(i)
        else:
            circle_cls = "pending"
            label_color = "#445060"
            text = str(i)

        circles.append(f"""
            <div class="step-item">
                <div class="step-circle {circle_cls}">{text}</div>
                <span class="step-label" style="color:{label_color}">{label}</span>
            </div>
        """)

        if i < len(steps):
            line_cls = "done" if i < active_step else "pending"
            lines.append(f'<div class="step-line {line_cls}"></div>')

    # Interleave circles and connector lines
    combined = ""
    for j, c in enumerate(circles):
        combined += c
        if j < len(lines):
            combined += lines[j]

    st.markdown(f'<div class="step-bar">{combined}</div>', unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════
# SHARED HELPER — Footer
# ══════════════════════════════════════════════════════════════
def render_footer():
    """Render the branded page footer."""
    st.markdown("""
    <div class="site-footer">
        <div class="footer-brand">RetainIQ</div>
        <div>E-Commerce Customer Retention Intelligence Platform — LangGraph Agentic AI</div>
        <div style="margin-top:8px">Created by Sarthak Mathapati</div>
        <div style="margin-top:6px;color:#445060">Intro to GenAI · Capstone Project Milestone 2 · 2026</div>
    </div>
    """, unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════
# MODEL METADATA — Performance stats & descriptions
# Source: training run on 8 000-customer e-commerce dataset
# ══════════════════════════════════════════════════════════════
MODEL_CATALOGUE = {
    'Logistic Regression': {
        'icon':    '📊',
        'accuracy': '78.5%',
        'auc':      'AUC 0.864',
        'badge':    '⭐ Best Overall',
        'desc':     'Fast, interpretable linear model. Best for understanding which features drive churn probability most directly.',
    },
    'Gradient Boosting': {
        'icon':    '⚡',
        'accuracy': '75.8%',
        'auc':      'AUC 0.851',
        'badge':    '🚀 Best AUC',
        'desc':     'Sequential boosting ensemble with strong generalisation, minimal overfitting, and excellent calibration.',
    },
    'Random Forest': {
        'icon':    '🌲',
        'accuracy': '76.2%',
        'auc':      'AUC 0.843',
        'badge':    '🛡️ Most Robust',
        'desc':     'Ensemble of decision trees — resistant to noise, produces reliable feature importance rankings.',
    },
    'Decision Tree': {
        'icon':    '🌳',
        'accuracy': '69.6%',
        'auc':      'AUC 0.760',
        'badge':    '🔍 Most Explainable',
        'desc':     'Clear decision rules you can follow step-by-step. Best for full transparency on each prediction.',
    },
}

# Risk-level display helpers
RISK_COLOUR = {
    'critical': '#ef4444',
    'high':     '#f59e0b',
    'medium':   '#fbbf24',
    'low':      '#10b981',
}

RISK_LIFT_MAP = {
    'critical': '70–85%',
    'high':     '50–70%',
    'medium':   '30–50%',
    'low':      '15–30%',
}

PIPELINE_STAGES = [
    ("🔍 Analyzer Node",        "Running ML model on customer profile..."),
    ("📚 RAG Retriever Node",   "Semantic search over retention knowledge base..."),
    ("🧠 Reasoner Node",        "Chain-of-thought across 5 reasoning steps..."),
    ("📋 Planner Node",         "Building prioritised intervention action plan..."),
    ("📄 Report Generator Node","Compiling final retention intelligence report..."),
]

TIMELINE_COLOURS = ['#00e5ff', '#a855f7', '#10b981', '#f59e0b', '#ef4444']


# ══════════════════════════════════════════════════════════════
# PAGE 1 — HOME
# Landing page: hero, pipeline explainer, CTA button
# ══════════════════════════════════════════════════════════════
if st.session_state.page == 'home':
    render_navbar()

    # ── Hero Section (split layout: text left, stats card right) ──
    hero_left, hero_right = st.columns([1.1, 0.9], gap="large")

    with hero_left:
        st.markdown("""
        <div style="padding:80px 20px 60px 64px;">
            <div class="hero-eyebrow">🤖 Milestone 2 — Agentic AI System</div>
            <h1 class="hero-title" style="text-align:left;margin-top:0;">
                E-Commerce<br>Retention<br>Intelligence
            </h1>
            <p class="hero-subtitle" style="margin:0 0 36px;text-align:left;">
                RetainIQ uses a <strong style="color:#00e5ff">LangGraph agentic pipeline</strong> with
                <strong style="color:#a855f7">RAG retrieval</strong> and chain-of-thought reasoning
                to predict churn and generate structured, actionable retention strategies.
            </p>
            <div style="display:flex;gap:10px;flex-wrap:wrap;">
                <div style="background:linear-gradient(135deg,rgba(16,185,129,0.14),rgba(0,229,255,0.09));
                     border:1px solid rgba(16,185,129,0.28);border-radius:12px;padding:11px 18px;">
                    <div style="font-size:0.66em;color:#8896b8;text-transform:uppercase;letter-spacing:1.4px;">Technology</div>
                    <div style="font-size:0.86em;color:#10b981;font-weight:700;margin-top:3px;">LangGraph + RAG</div>
                </div>
                <div style="background:linear-gradient(135deg,rgba(124,58,237,0.14),rgba(168,85,247,0.09));
                     border:1px solid rgba(124,58,237,0.28);border-radius:12px;padding:11px 18px;">
                    <div style="font-size:0.66em;color:#8896b8;text-transform:uppercase;letter-spacing:1.4px;">Domain</div>
                    <div style="font-size:0.86em;color:#a855f7;font-weight:700;margin-top:3px;">E-Commerce</div>
                </div>
                <div style="background:linear-gradient(135deg,rgba(0,229,255,0.11),rgba(0,180,204,0.07));
                     border:1px solid rgba(0,229,255,0.22);border-radius:12px;padding:11px 18px;">
                    <div style="font-size:0.66em;color:#8896b8;text-transform:uppercase;letter-spacing:1.4px;">ML Models</div>
                    <div style="font-size:0.86em;color:#00e5ff;font-weight:700;margin-top:3px;">4 Classifiers</div>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)

    with hero_right:
        # Platform overview stats card
        st.markdown("""
        <div style="padding:60px 64px 40px 20px;">
          <div style="background:rgba(255,255,255,0.038);border:1px solid rgba(0,229,255,0.14);
               border-radius:28px;padding:36px;backdrop-filter:blur(16px);position:relative;overflow:hidden;">
            <div style="position:absolute;top:-60px;right:-60px;width:180px;height:180px;
                 background:radial-gradient(circle,rgba(0,229,255,0.11),transparent 70%);border-radius:50%;"></div>
            <div style="position:absolute;bottom:-40px;left:-40px;width:130px;height:130px;
                 background:radial-gradient(circle,rgba(124,58,237,0.11),transparent 70%);border-radius:50%;"></div>
            <div style="font-size:0.68em;font-weight:800;color:#8896b8;text-transform:uppercase;letter-spacing:2px;margin-bottom:22px;">
              Platform Overview
            </div>
            <div style="display:grid;grid-template-columns:1fr 1fr;gap:14px;margin-bottom:26px;">
              <div style="background:rgba(0,229,255,0.055);border:1px solid rgba(0,229,255,0.18);border-radius:16px;padding:22px;text-align:center;">
                <div style="font-size:2.6em;font-weight:900;background:linear-gradient(135deg,#00e5ff,#a855f7);
                     -webkit-background-clip:text;-webkit-text-fill-color:transparent;line-height:1;">8K</div>
                <div style="font-size:0.68em;color:#8896b8;text-transform:uppercase;letter-spacing:1.4px;margin-top:5px;">Customers</div>
              </div>
              <div style="background:rgba(124,58,237,0.065);border:1px solid rgba(124,58,237,0.22);border-radius:16px;padding:22px;text-align:center;">
                <div style="font-size:2.6em;font-weight:900;background:linear-gradient(135deg,#a855f7,#00e5ff);
                     -webkit-background-clip:text;-webkit-text-fill-color:transparent;line-height:1;">5</div>
                <div style="font-size:0.68em;color:#8896b8;text-transform:uppercase;letter-spacing:1.4px;margin-top:5px;">Agent Nodes</div>
              </div>
              <div style="background:rgba(16,185,129,0.055);border:1px solid rgba(16,185,129,0.2);border-radius:16px;padding:22px;text-align:center;">
                <div style="font-size:2.6em;font-weight:900;color:#10b981;line-height:1;">4</div>
                <div style="font-size:0.68em;color:#8896b8;text-transform:uppercase;letter-spacing:1.4px;margin-top:5px;">ML Models</div>
              </div>
              <div style="background:rgba(245,158,11,0.055);border:1px solid rgba(245,158,11,0.18);border-radius:16px;padding:22px;text-align:center;">
                <div style="font-size:2.6em;font-weight:900;color:#f59e0b;line-height:1;">15+</div>
                <div style="font-size:0.68em;color:#8896b8;text-transform:uppercase;letter-spacing:1.4px;margin-top:5px;">RAG Strategies</div>
              </div>
            </div>
            <div style="border-top:1px solid rgba(0,229,255,0.1);padding-top:18px;">
              <div style="font-size:0.68em;color:#8896b8;margin-bottom:12px;text-transform:uppercase;letter-spacing:1.4px;">Pipeline Flow</div>
              <div style="display:flex;align-items:center;gap:5px;flex-wrap:wrap;">
                <span style="background:rgba(0,229,255,0.1);color:#00e5ff;padding:4px 12px;border-radius:8px;font-size:0.7em;font-weight:700;">🔍 Analyzer</span>
                <span style="color:#445060;font-size:0.8em;">→</span>
                <span style="background:rgba(124,58,237,0.1);color:#a855f7;padding:4px 12px;border-radius:8px;font-size:0.7em;font-weight:700;">📚 RAG</span>
                <span style="color:#445060;font-size:0.8em;">→</span>
                <span style="background:rgba(0,229,255,0.07);color:#00e5ff;padding:4px 12px;border-radius:8px;font-size:0.7em;font-weight:700;">🧠 Reasoner</span>
                <span style="color:#445060;font-size:0.8em;">→</span>
                <span style="background:rgba(124,58,237,0.07);color:#a855f7;padding:4px 12px;border-radius:8px;font-size:0.7em;font-weight:700;">📋 Planner</span>
                <span style="color:#445060;font-size:0.8em;">→</span>
                <span style="background:rgba(16,185,129,0.1);color:#10b981;padding:4px 12px;border-radius:8px;font-size:0.7em;font-weight:700;">📄 Report</span>
              </div>
            </div>
          </div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown('<hr class="section-divider">', unsafe_allow_html=True)

    # ── Pipeline Explainer — 4 Feature Cards ──
    st.markdown('<div class="section-wrap">', unsafe_allow_html=True)
    st.markdown("""
    <p class="section-title">🧠 How the Pipeline Works</p>
    <p class="section-sub">Five LangGraph nodes execute sequentially — each passing enriched state to the next.</p>
    <div class="feature-grid">
        <div class="feature-card">
            <div class="feature-node-num">1</div>
            <span class="feature-icon">🔍</span>
            <div class="feature-title">Analyzer Node</div>
            <div class="feature-desc">Runs the selected ML model to compute churn probability and extract the top behavioural risk drivers.</div>
        </div>
        <div class="feature-card">
            <div class="feature-node-num">2</div>
            <span class="feature-icon">📚</span>
            <div class="feature-title">RAG Retriever</div>
            <div class="feature-desc">Semantically queries 15 curated retention strategies via TF-IDF cosine similarity over a local knowledge base.</div>
        </div>
        <div class="feature-card">
            <div class="feature-node-num">3</div>
            <span class="feature-icon">🧠</span>
            <div class="feature-title">Reasoner Node</div>
            <div class="feature-desc">5-step chain-of-thought: quantifies risk, identifies root drivers, segments the customer, aligns strategies.</div>
        </div>
        <div class="feature-card">
            <div class="feature-node-num">4–5</div>
            <span class="feature-icon">📄</span>
            <div class="feature-title">Planner & Report</div>
            <div class="feature-desc">Produces a prioritised action timeline and a full markdown executive report with business impact analysis.</div>
        </div>
    </div>
    """, unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('<hr class="section-divider">', unsafe_allow_html=True)

    # ── CTA Button ──
    _c1, _c2, _c3 = st.columns([2, 1, 2])
    with _c2:
        st.markdown("<br>", unsafe_allow_html=True)
        if st.button("🚀 Start Customer Analysis", use_container_width=True, key="home_cta"):
            st.session_state.page = 'input'
            st.rerun()
        st.markdown("<br>", unsafe_allow_html=True)

    render_footer()


# ══════════════════════════════════════════════════════════════
# PAGE 2 — CUSTOMER PROFILE FORM
# 21 features across 3 categories:
#   Demographics | Purchase Behaviour | Engagement & Account
# ══════════════════════════════════════════════════════════════
elif st.session_state.page == 'input':
    render_navbar()
    render_step_bar(active_step=1)

    # ── Page Header ──
    st.markdown("""
    <div style="padding:0 64px 24px;">
        <div style="background:rgba(255,255,255,0.038);border:1px solid rgba(0,229,255,0.13);
             border-radius:20px;padding:28px 36px;backdrop-filter:blur(14px);">
            <div style="font-size:1.45em;font-weight:800;color:#eef4ff;letter-spacing:-0.5px;">
                👤 Customer Profile
            </div>
            <div style="font-size:0.87em;color:#8896b8;margin-top:4px;">
                Fill in all 21 e-commerce customer features across 3 categories to begin analysis.
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # ── Back Navigation ──
    _bk, _ = st.columns([1, 10])
    with _bk:
        if st.button("← Home", key="btn_back_home"):
            st.session_state.page = 'home'
            st.rerun()

    # ── Customer Data Form ──
    with st.form("customer_profile_form"):
        col_demo, col_purchase, col_engage = st.columns(3)

        # Section 1 — Demographics
        with col_demo:
            st.markdown('<div class="form-section-badge">👤 Demographics</div>', unsafe_allow_html=True)
            age                = st.slider("Age", 18, 70, 32)
            gender             = st.selectbox("Gender", ["Male", "Female", "Other"])
            country            = st.selectbox("Country", ["India", "USA", "UK", "Germany", "Australia"])
            membership_tier    = st.selectbox("Membership Tier", ["Bronze", "Silver", "Gold", "Platinum"])
            subscription_months = st.slider("Subscription Months", 1, 60, 12)
            preferred_category = st.selectbox("Preferred Category",
                ["Electronics", "Fashion", "Home & Kitchen", "Books", "Sports", "Beauty", "Groceries"])

        # Section 2 — Purchase Behaviour
        with col_purchase:
            st.markdown('<div class="form-section-badge">🛍️ Purchase Behaviour</div>', unsafe_allow_html=True)
            days_since_last_purchase = st.slider("Days Since Last Purchase", 1, 365, 30)
            total_orders             = st.number_input("Total Orders", 1, 150, 15)
            average_order_value      = st.number_input("Avg. Order Value ($)", 10.0, 2000.0, 85.0, step=5.0)
            total_spend              = st.number_input("Total Spend ($)", 10.0, 50000.0, 1200.0, step=50.0)
            return_rate              = st.slider("Return Rate", 0.0, 1.0, 0.12, step=0.01, format="%.2f")
            discount_usage_rate      = st.slider("Discount Usage Rate", 0.0, 1.0, 0.30, step=0.01, format="%.2f")

        # Section 3 — Engagement & Account
        with col_engage:
            st.markdown('<div class="form-section-badge">📱 Engagement & Account</div>', unsafe_allow_html=True)
            wishlist_items          = st.number_input("Wishlist Items", 0, 50, 5)
            cart_abandonment_rate   = st.slider("Cart Abandonment Rate", 0.0, 1.0, 0.35, step=0.01, format="%.2f")
            email_open_rate         = st.slider("Email Open Rate", 0.0, 1.0, 0.22, step=0.01, format="%.2f")
            app_sessions_per_month  = st.number_input("App Sessions / Month", 0, 60, 8)
            support_tickets         = st.number_input("Support Tickets Raised", 0, 20, 1)
            reviews_written         = st.number_input("Reviews Written", 0, 30, 2)
            referrals_made          = st.number_input("Referrals Made", 0, 10, 0)
            payment_failures        = st.number_input("Payment Failures", 0, 10, 0)

        st.markdown("<br>", unsafe_allow_html=True)
        _fa, _fb, _fc = st.columns([1, 1.4, 1])
        with _fb:
            submitted = st.form_submit_button(
                "⚡ Continue to Model Selection →",
                use_container_width=True
            )

        if submitted:
            # Build the customer profile dictionary
            st.session_state.customer_profile = {
                'customer_id':             f'EC{np.random.randint(10000, 99999)}',
                'age':                     int(age),
                'gender':                  gender,
                'country':                 country,
                'membership_tier':         membership_tier,
                'subscription_months':     int(subscription_months),
                'preferred_category':      preferred_category,
                'days_since_last_purchase': int(days_since_last_purchase),
                'total_orders':            int(total_orders),
                'average_order_value':     float(average_order_value),
                'total_spend':             float(total_spend),
                'return_rate':             float(return_rate),
                'discount_usage_rate':     float(discount_usage_rate),
                'wishlist_items':          int(wishlist_items),
                'cart_abandonment_rate':   float(cart_abandonment_rate),
                'email_open_rate':         float(email_open_rate),
                'app_sessions_per_month':  int(app_sessions_per_month),
                'support_tickets':         int(support_tickets),
                'reviews_written':         int(reviews_written),
                'referrals_made':          int(referrals_made),
                'payment_failures':        int(payment_failures),
            }
            st.session_state.page = 'model_select'
            st.rerun()


# ══════════════════════════════════════════════════════════════
# PAGE 3 — MODEL SELECTION
# Displays 4 ML model cards with accuracy, AUC, descriptions.
# User clicks to select and trigger the agent pipeline.
# ══════════════════════════════════════════════════════════════
elif st.session_state.page == 'model_select':
    render_navbar()
    render_step_bar(active_step=2)

    # ── Page Header ──
    st.markdown("""
    <div style="padding:0 64px 24px;">
        <div style="font-size:1.45em;font-weight:800;color:#eef4ff;letter-spacing:-0.4px;margin-bottom:5px;">
            🤖 Select Prediction Model
        </div>
        <div style="font-size:0.88em;color:#8896b8;">
            Choose the ML model to power churn prediction. Each model offers different accuracy/explainability trade-offs.
        </div>
    </div>
    """, unsafe_allow_html=True)

    # ── Model Performance Leaderboard Info Panel ──
    st.markdown("""
    <div style="padding:0 64px 20px;">
        <div class="info-panel" style="display:flex;gap:36px;flex-wrap:wrap;align-items:center;">
            <div class="info-stat-item">
                <div class="info-stat-label">Best Accuracy</div>
                <div class="info-stat-val">Logistic Regression — 78.5%</div>
            </div>
            <div class="info-stat-item">
                <div class="info-stat-label">Best AUC-ROC</div>
                <div class="info-stat-val">Logistic Regression — 0.864</div>
            </div>
            <div class="info-stat-item">
                <div class="info-stat-label">Most Explainable</div>
                <div class="info-stat-val" style="color:#a855f7;">Decision Tree</div>
            </div>
            <div class="info-stat-item">
                <div class="info-stat-label">Most Robust</div>
                <div class="info-stat-val" style="color:#a855f7;">Random Forest</div>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # ── Back Navigation ──
    _bk2, _ = st.columns([1, 10])
    with _bk2:
        if st.button("← Back", key="btn_back_input"):
            st.session_state.page = 'input'
            st.rerun()

    st.markdown("<br>", unsafe_allow_html=True)

    # ── 4 Model Cards ──
    model_cols = st.columns(4)
    for col_idx, (model_name, info) in enumerate(MODEL_CATALOGUE.items()):
        with model_cols[col_idx]:
            st.markdown(f"""
            <div class="model-card">
                <div class="model-badge">{info['badge']}</div>
                <div class="model-icon">{info['icon']}</div>
                <div class="model-name">{model_name}</div>
                <div class="model-accuracy">{info['accuracy']}</div>
                <div class="model-auc">{info['auc']}</div>
                <div class="model-desc">{info['desc']}</div>
            </div>
            """, unsafe_allow_html=True)
            st.markdown("<br>", unsafe_allow_html=True)

            # Each button triggers model selection + agent page
            if st.button(
                f"Select {info['icon']} {model_name}",
                use_container_width=True,
                key=f"btn_model_{col_idx}"
            ):
                st.session_state.selected_model  = model_name
                st.session_state.agent_result    = None
                st.session_state.page            = 'agent'
                st.rerun()


# ══════════════════════════════════════════════════════════════
# PAGE 4 — AGENT PIPELINE + RESULTS DASHBOARD
# Runs 5-node LangGraph pipeline with animated progress display.
# Then renders: KPI metrics, gauge chart, feature importance bar,
# reasoning trace, strategy cards, action timeline, report.
# ══════════════════════════════════════════════════════════════
elif st.session_state.page == 'agent':
    render_navbar()

    profile    = st.session_state.customer_profile
    model_name = st.session_state.selected_model

    # ── Guard: redirect if state is missing ──
    if not profile or not model_name:
        st.warning("Session expired. Please restart the analysis.")
        if st.button("← Return to Home"):
            st.session_state.page = 'home'
            st.rerun()
        st.stop()

    # ──────────────────────────────────────────────────────────
    # PIPELINE EXECUTION PHASE
    # Shows animated nodes while the LangGraph pipeline runs
    # ──────────────────────────────────────────────────────────
    if st.session_state.agent_result is None:

        st.markdown("""
        <div class="section-wrap">
            <p class="section-title">🤖 Running Agentic Pipeline</p>
            <p class="section-sub">LangGraph is orchestrating 5 AI nodes — Analyze → Retrieve → Reason → Plan → Report.</p>
        </div>
        """, unsafe_allow_html=True)

        pipeline_placeholder = st.empty()

        with st.spinner(""):
            # Animate each node sequentially
            for stage_idx, (stage_name, stage_desc) in enumerate(PIPELINE_STAGES):
                nodes_html = ""
                for j, (n, d) in enumerate(PIPELINE_STAGES):
                    if j < stage_idx:
                        cls, dot_cls, status = "done", "done", "✓ Complete"
                    elif j == stage_idx:
                        cls, dot_cls, status = "active", "active", "⟳ Running..."
                    else:
                        cls, dot_cls, status = "", "pending", "Queued"

                    name_color = '#00e5ff' if j == stage_idx else '#10b981' if j < stage_idx else '#445060'
                    desc_text  = f"→ {d}" if j == stage_idx else status

                    nodes_html += f"""
                    <div class="pipeline-node {cls}">
                        <div class="node-dot {dot_cls}"></div>
                        <div style="flex:1">
                            <div style="font-weight:700;color:{name_color};font-size:0.88em">{n}</div>
                            <div style="font-size:0.79em;color:#445060;margin-top:2px">{desc_text}</div>
                        </div>
                    </div>
                    """

                pipeline_placeholder.markdown(f"""
                <div class="section-wrap" style="padding-top:0">
                    <div style="background:rgba(255,255,255,0.026);border:1px solid rgba(0,229,255,0.1);
                         border-radius:20px;padding:28px 32px;max-width:700px;margin:0 auto;">
                        {nodes_html}
                    </div>
                </div>
                """, unsafe_allow_html=True)
                time.sleep(0.55)

            # Execute the real LangGraph pipeline
            try:
                from src.agent.graph import run_retention_pipeline
                result = run_retention_pipeline(profile, model_name)
                st.session_state.agent_result = result
            except Exception as pipeline_error:
                st.error(f"Pipeline error: {pipeline_error}")
                st.stop()

        st.rerun()

    # ──────────────────────────────────────────────────────────
    # RESULTS DISPLAY PHASE
    # All agent outputs are read from session state
    # ──────────────────────────────────────────────────────────
    result          = st.session_state.agent_result
    churn_prob      = result['churn_probability']
    risk_level      = result['churn_risk_level']
    customer_segment = result['customer_segment']
    top_factors     = result['top_risk_factors']
    reasoning_steps = result['reasoning_steps']
    primary_strategy    = result['primary_strategy']
    secondary_strategies = result['secondary_strategies']
    action_timeline = result['action_timeline']
    retention_lift  = result['estimated_retention_lift']
    final_report    = result['final_report']
    risk_color      = RISK_COLOUR.get(risk_level, '#8b9abf')

    render_step_bar(active_step=3)

    # ── Results Page Header + Back Navigation ──
    _nav_back, _nav_title = st.columns([1, 6])
    with _nav_back:
        st.markdown("<br>", unsafe_allow_html=True)
        if st.button("← New Analysis", key="btn_new_analysis"):
            st.session_state.page       = 'model_select'
            st.session_state.agent_result = None
            st.rerun()

    st.markdown("""
    <div class="section-wrap" style="padding-bottom:0">
        <p class="section-title">📊 Retention Intelligence Dashboard</p>
        <p class="section-sub">LangGraph pipeline complete — all 5 nodes executed successfully.</p>
    </div>
    """, unsafe_allow_html=True)

    # ── Section A: KPI Metric Cards ──
    kpi_cols = st.columns(5)
    kpi_data = [
        (f"{churn_prob:.1%}",       "Churn Probability", risk_color),
        (risk_level.upper(),        "Risk Level",        risk_color),
        (customer_segment.split()[0], "Segment",         "#a855f7"),
        (retention_lift,            "Retention Lift",    "#10b981"),
        (model_name.split()[0],     "Model Used",        "#00e5ff"),
    ]
    for kpi_col, (kpi_val, kpi_label, kpi_color) in zip(kpi_cols, kpi_data):
        with kpi_col:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-value" style="color:{kpi_color}">{kpi_val}</div>
                <div class="metric-label">{kpi_label}</div>
            </div>
            """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown('<hr class="section-divider">', unsafe_allow_html=True)

    # ── Section B: Gauge Chart + Feature Importance Bar ──
    st.markdown('<div class="section-wrap">', unsafe_allow_html=True)
    viz_col_gauge, viz_col_bar = st.columns(2)

    with viz_col_gauge:
        # Churn probability gauge
        st.markdown('<p style="font-weight:700;color:#8b9abf;font-size:0.83em;text-transform:uppercase;letter-spacing:1px;">Churn Risk Gauge</p>', unsafe_allow_html=True)
        gauge_fig = go.Figure(go.Indicator(
            mode="gauge+number",
            value=churn_prob * 100,
            number={'suffix': '%', 'font': {'size': 34, 'color': risk_color, 'family': 'Inter'}},
            gauge={
                'axis': {'range': [0, 100], 'tickcolor': '#2d3748', 'tickwidth': 1},
                'bar': {'color': risk_color, 'thickness': 0.25},
                'bgcolor': 'rgba(255,255,255,0.02)',
                'borderwidth': 0,
                'steps': [
                    {'range': [0, 35],   'color': 'rgba(16,185,129,0.14)'},
                    {'range': [35, 55],  'color': 'rgba(251,191,36,0.14)'},
                    {'range': [55, 75],  'color': 'rgba(245,158,11,0.14)'},
                    {'range': [75, 100], 'color': 'rgba(239,68,68,0.14)'},
                ],
                'threshold': {'line': {'color': risk_color, 'width': 3}, 'thickness': 0.75, 'value': churn_prob * 100}
            }
        ))
        gauge_fig.update_layout(
            paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
            font={'color': '#f0f6ff', 'family': 'Inter'}, height=270,
            margin=dict(l=20, r=20, t=30, b=10)
        )
        st.plotly_chart(gauge_fig, use_container_width=True)

    with viz_col_bar:
        # Top churn driver importance bar chart
        st.markdown('<p style="font-weight:700;color:#8b9abf;font-size:0.83em;text-transform:uppercase;letter-spacing:1px;">Top Churn Drivers</p>', unsafe_allow_html=True)
        if top_factors:
            bar_df = pd.DataFrame(top_factors[:6])
            bar_fig = px.bar(
                bar_df, y='feature', x='importance', orientation='h',
                color='importance',
                color_continuous_scale=[[0, '#7c3aed'], [0.5, '#00b4cc'], [1, '#00e5ff']],
            )
            bar_fig.update_layout(
                paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
                font={'color': '#f0f6ff', 'family': 'Inter', 'size': 11},
                height=270, showlegend=False, coloraxis_showscale=False,
                margin=dict(l=10, r=10, t=10, b=10),
                xaxis=dict(gridcolor='rgba(255,255,255,0.05)', title=''),
                yaxis=dict(gridcolor='rgba(0,0,0,0)', title='')
            )
            st.plotly_chart(bar_fig, use_container_width=True)

    st.markdown('</div>', unsafe_allow_html=True)
    st.markdown('<hr class="section-divider">', unsafe_allow_html=True)

    # ── Section C: Agent Reasoning Trace (scrollable terminal) ──
    st.markdown('<div class="section-wrap">', unsafe_allow_html=True)
    st.markdown('<p class="section-title">🧠 Agent Reasoning Trace</p>', unsafe_allow_html=True)
    st.markdown('<p class="section-sub">Live chain-of-thought log from all 5 LangGraph nodes.</p>', unsafe_allow_html=True)

    trace_html = ""
    for step in reasoning_steps:
        if step.startswith("  →"):
            trace_html += f'<div class="trace-line trace-substep">　{step[3:]}</div>'
        else:
            trace_html += f'<div class="trace-line trace-header">{step}</div>'

    st.markdown(f'<div class="trace-container">{trace_html}</div>', unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)
    st.markdown('<hr class="section-divider">', unsafe_allow_html=True)

    # ── Section D: Retention Strategy Recommendations ──
    st.markdown('<div class="section-wrap">', unsafe_allow_html=True)
    st.markdown('<p class="section-title">🎯 Retention Strategy Recommendations</p>', unsafe_allow_html=True)
    st.markdown('<p class="section-sub">Retrieved via RAG from the e-commerce retention knowledge base, ranked by semantic relevance and priority.</p>', unsafe_allow_html=True)

    strat_col_primary, strat_col_secondary = st.columns([1, 1])

    with strat_col_primary:
        st.markdown("**Primary Recommendation**")
        if primary_strategy:
            p_priority = primary_strategy.get('priority', 'medium')
            st.markdown(f"""
            <div class="strategy-card" style="border-color:rgba(0,229,255,0.35);
                 background:linear-gradient(135deg,rgba(0,229,255,0.07),rgba(124,58,237,0.04))">
                <div style="margin-bottom:10px">
                    <span class="strategy-tag tag-{p_priority}">{p_priority}</span>
                    <span class="strategy-tag" style="background:rgba(0,229,255,0.09);color:#00e5ff;border:1px solid rgba(0,229,255,0.2)">
                        {primary_strategy.get('category','')}
                    </span>
                </div>
                <div class="strategy-title" style="font-size:1.1em">⭐ {primary_strategy.get('title','')}</div>
                <div style="font-size:0.84em;color:#8b9abf;line-height:1.72;margin:10px 0">
                    {primary_strategy.get('strategy','')}
                </div>
                <div style="font-size:0.81em;color:#10b981;font-weight:600">
                    📈 {primary_strategy.get('expected_impact','')}
                </div>
                <div style="margin-top:14px">
                    {''.join([
                        f'<div style="font-size:0.81em;color:#8b9abf;padding:4px 0;border-bottom:1px solid rgba(255,255,255,0.036)">✓ {item}</div>'
                        for item in primary_strategy.get('action_items', [])
                    ])}
                </div>
            </div>
            """, unsafe_allow_html=True)

    with strat_col_secondary:
        st.markdown("**Supporting Strategies**")
        for strat in secondary_strategies[:3]:
            s_priority = strat.get('priority', 'medium')
            strategy_text = strat.get('strategy', '')
            # Safely truncate strategy text for display
            display_text = strategy_text[:180] + "…" if len(strategy_text) > 180 else strategy_text
            st.markdown(f"""
            <div class="strategy-card" style="padding:20px">
                <div style="margin-bottom:7px">
                    <span class="strategy-tag tag-{s_priority}">{s_priority}</span>
                    <span class="strategy-tag" style="background:rgba(168,85,247,0.09);color:#a855f7;border:1px solid rgba(168,85,247,0.2)">
                        {strat.get('category','')}
                    </span>
                </div>
                <div class="strategy-title">{strat.get('title','')}</div>
                <div style="font-size:0.81em;color:#8b9abf;line-height:1.62;margin-top:7px">{display_text}</div>
                <div style="font-size:0.79em;color:#10b981;font-weight:600;margin-top:8px">
                    📈 {strat.get('expected_impact','')}
                </div>
            </div>
            """, unsafe_allow_html=True)

    st.markdown('</div>', unsafe_allow_html=True)
    st.markdown('<hr class="section-divider">', unsafe_allow_html=True)

    # ── Section E: Action Timeline ──
    st.markdown('<div class="section-wrap">', unsafe_allow_html=True)
    st.markdown('<p class="section-title">📅 Intervention Action Timeline</p>', unsafe_allow_html=True)

    timeline_html = ""
    for tl_idx, tl_item in enumerate(action_timeline):
        tl_color = TIMELINE_COLOURS[tl_idx % len(TIMELINE_COLOURS)]
        timeline_html += f"""
        <div style="display:flex;align-items:flex-start;gap:18px;margin-bottom:12px;padding:14px 20px;
             background:rgba(255,255,255,0.026);border:1px solid rgba(255,255,255,0.055);border-radius:12px;">
            <div style="min-width:130px;font-size:0.78em;font-weight:700;color:{tl_color};padding-top:2px">
                {tl_item['timeframe']}
            </div>
            <div style="flex:1;font-size:0.87em;color:#eef4ff">{tl_item['action']}</div>
            <div style="font-size:0.74em;color:#8896b8;white-space:nowrap;padding-top:2px">
                {tl_item['owner']}
            </div>
        </div>
        """
    st.markdown(timeline_html, unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)
    st.markdown('<hr class="section-divider">', unsafe_allow_html=True)

    # ── Section F: Full Markdown Report + Download ──
    st.markdown('<div class="section-wrap">', unsafe_allow_html=True)
    st.markdown('<p class="section-title">📄 Structured Retention Report</p>', unsafe_allow_html=True)
    st.markdown('<p class="section-sub">Auto-generated by the Report Generator node. Download as markdown or view inline.</p>', unsafe_allow_html=True)

    with st.expander("👁️ View Full Retention Report", expanded=False):
        st.markdown(final_report)

    # Download + Further Action Buttons
    dl_col, retry_col, new_col = st.columns(3)

    with dl_col:
        st.download_button(
            label="⬇️ Download Report (.md)",
            data=final_report,
            file_name=f"RetainIQ_Report_{profile.get('customer_id', 'customer')}.md",
            mime="text/markdown",
            use_container_width=True
        )
    with retry_col:
        if st.button("🔄 Try a Different Model", use_container_width=True, key="btn_retry_model"):
            st.session_state.agent_result = None
            st.session_state.page         = 'model_select'
            st.rerun()
    with new_col:
        if st.button("🛒 Analyse New Customer", use_container_width=True, key="btn_new_customer"):
            st.session_state.customer_profile = None
            st.session_state.agent_result     = None
            st.session_state.page             = 'input'
            st.rerun()

    st.markdown('</div>', unsafe_allow_html=True)

    render_footer()