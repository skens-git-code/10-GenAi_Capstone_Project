# 🛒 RetainIQ — E-Commerce Customer Retention Intelligence Platform

> **LangGraph-powered agentic AI** that predicts customer churn and generates structured, data-driven retention strategies using RAG retrieval + Chain-of-Thought reasoning.

[![Streamlit](https://img.shields.io/badge/Built%20with-Streamlit-ff4b4b?logo=streamlit)](https://streamlit.io)
[![LangGraph](https://img.shields.io/badge/Agent-LangGraph-6366f1)](https://langchain-ai.github.io/langgraph/)
[![Python](https://img.shields.io/badge/Python-3.11+-3776ab?logo=python)](https://python.org)

---

## 📋 Project Overview

**RetainIQ** is a two-milestone AI capstone project:

- **Milestone 1** — Classical ML models trained on 8,000 synthetic e-commerce customers (21 behavioural features)
- **Milestone 2** — A full **LangGraph agentic pipeline** that reasons about churn risk, retrieves retention strategies via **RAG**, builds intervention plans, and generates downloadable executive reports

---

## 🧠 LangGraph Pipeline Architecture

```
Customer Profile Input
        │
        ▼
┌──────────────────────────────────────────────────────────┐
│                  RetainIQ — LangGraph Graph               │
│                                                           │
│  ┌─────────────┐    ┌─────────────────────────────────┐  │
│  │ 🔍 Analyzer  │──▶│ 📚 RAG Retriever                 │  │
│  │  Node        │   │  (TF-IDF + Knowledge Base)       │  │
│  └─────────────┘   └─────────────────────────────────┘  │
│         │                          │                      │
│         ▼                          ▼                      │
│  ┌─────────────┐    ┌─────────────────────────────────┐  │
│  │ 🧠 Reasoner  │──▶│ 📋 Planner Node                  │  │
│  │  Node        │   │  (Action Timeline)               │  │
│  └─────────────┘   └─────────────────────────────────┘  │
│                                    │                      │
│                                    ▼                      │
│                    ┌─────────────────────────────────┐   │
│                    │ 📄 Report Generator Node         │   │
│                    └─────────────────────────────────┘   │
└──────────────────────────────────────────────────────────┘
        │
        ▼
Structured Retention Report + Live Reasoning Trace
```

### Agent Node Reference

| Node | Responsibility |
|------|---------------|
| 🔍 **Analyzer** | Runs selected ML model, computes churn probability, extracts top feature importances |
| 📚 **RAG Retriever** | Semantic TF-IDF search over 15 curated e-commerce retention strategies |
| 🧠 **Reasoner** | 5-step Chain-of-Thought: quantify risk → identify drivers → segment customer → align strategies → estimate ROI |
| 📋 **Planner** | Builds prioritised intervention plan with urgency-aware action timeline |
| 📄 **Report Generator** | Compiles full markdown executive report with strategy, timeline, and business impact |

---

## 🤖 ML Model Performance

Trained on 8,000 synthetic e-commerce customers:

| Model | Accuracy | AUC-ROC | Best For |
|-------|----------|---------|----------|
| Logistic Regression | **78.5%** | **0.864** | Interpretable predictions |
| Random Forest | 76.2% | 0.843 | Robust feature importances |
| Gradient Boosting | 75.8% | 0.851 | Best generalisation |
| Decision Tree | 69.6% | 0.760 | Full explainability |

---

## 📁 Project Structure

```
retainiq/
├── app.py                          # Main Streamlit application (4 pages)
├── requirements.txt                # Python dependencies
├── README.md                       # This file
├── Makefile                        # Dev commands
├── .streamlit/
│   └── config.toml                 # Theme + server configuration
├── data/
│   ├── generate_ecommerce_data.py  # Synthetic dataset generator
│   ├── ecommerce_churn.csv         # 8,000-customer training dataset
│   └── ecommerce_retention_kb.json # RAG knowledge base (15 strategies)
├── models/
│   ├── ecommerce_logistic_regression.pkl
│   ├── ecommerce_random_forest.pkl
│   ├── ecommerce_gradient_boosting.pkl
│   ├── ecommerce_decision_tree.pkl
│   ├── ecommerce_scaler.pkl
│   ├── ecommerce_encoders.pkl
│   └── ecommerce_model_columns.pkl
└── src/
    ├── train_ecommerce_models.py   # Model training script (run once)
    ├── agent/
    │   ├── state.py                # AgentState TypedDict definition
    │   ├── nodes.py                # 5 LangGraph agent node functions
    │   └── graph.py                # StateGraph wiring + run_retention_pipeline()
    └── rag/
        └── retriever.py            # TF-IDF semantic retriever (no API needed)
```

---

## 🚀 Getting Started

### 1. Clone the repository

```bash
git clone <repository-url>
cd retainiq
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. (Optional) Re-generate dataset & retrain models

> The trained models are already committed. Only run this if you want to regenerate:

```bash
python data/generate_ecommerce_data.py
python src/train_ecommerce_models.py
```

### 4. Run the app

```bash
streamlit run app.py
```

Navigate to **http://localhost:8501** in your browser.

---

## ☁️ Deployment (Streamlit Community Cloud)

1. Push this repo to GitHub (ensure `models/*.pkl` files are committed)
2. Go to [share.streamlit.io](https://share.streamlit.io) → **New app**
3. Select your repo, set **Main file** = `app.py`
4. Click **Deploy** — no environment variables needed

> ℹ️ The `models/` directory must be committed to the repo since Streamlit Cloud has no training step. If models are too large for GitHub, use [Git LFS](https://git-lfs.github.com/).

---

## 📊 Application Flow

| Page | Description |
|------|-------------|
| **🏠 Home** | Platform overview, pipeline architecture, stats |
| **👤 Customer Profile** | 21-feature form across 3 categories (Demographics, Purchase, Engagement) |
| **🤖 Model Selection** | Compare and choose from 4 ML classifiers |
| **📊 AI Dashboard** | Live animated pipeline + full results (gauge, charts, strategies, report) |

---

## 🛠️ Technology Stack

| Component | Technology |
|-----------|-----------|
| UI Framework | Streamlit + Custom CSS (Dark Glassmorphic) |
| Agent Framework | **LangGraph** (StateGraph, 5 nodes) |
| RAG System | Custom TF-IDF retriever (no external API) |
| ML Models | Scikit-learn (LR, RF, DT, GB) |
| Data Processing | Pandas, NumPy |
| Visualisation | Plotly |
| Fonts | Inter + JetBrains Mono (Google Fonts) |

---

## 👤 Author

**Sarthak Mathapati**  
Intro to GenAI · Capstone Project Milestone 2 · 2026

---

## 📄 License

Developed for educational purposes. All rights reserved.
