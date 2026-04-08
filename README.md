# RetainIQ — E-Commerce Customer Retention Intelligence Platform

## Transforming Churn Prediction into Intelligent Intervention

### Project Overview

**RetainIQ** is an AI-powered **E-Commerce Customer Retention Intelligence Platform** that predicts customer churn using classical ML and evolves into an autonomous agentic strategist.

- **Milestone 1:** Classical machine learning models trained on 8,000 synthetic e-commerce customers with 21 behavioural features.
- **Milestone 2:** A full **LangGraph agentic pipeline** that autonomously reasons about churn risk, retrieves retention best practices via **RAG**, plans interventions, and generates structured reports.

---

### Technology Stack

| Component | Technology |
| :--- | :--- |
| **ML Models** | Logistic Regression, Decision Tree, Random Forest, Gradient Boosting |
| **Agent Framework** | **LangGraph** (StateGraph with 5 nodes) |
| **RAG System** | TF-IDF Semantic Retriever over curated retention knowledge base |
| **UI Framework** | Streamlit (Dark-mode Command Center UI) |
| **Data Processing** | Pandas, NumPy, Scikit-learn |
| **Visualization** | Plotly |

---

### Domain: E-Commerce (Not Telco)

Unlike common churn prediction projects, RetainIQ focuses on **e-commerce customers** with features specifically designed for online retail:

| Feature Category | Features |
|---|---|
| Demographics | Age, Gender, Country, Membership Tier |
| Purchase Behaviour | Days Since Last Purchase, Total Orders, Avg. Order Value, Total Spend |
| Engagement | Email Open Rate, App Sessions/Month, Cart Abandonment Rate |
| Loyalty | Return Rate, Discount Usage Rate, Wishlist Items, Reviews, Referrals |
| Account Health | Support Tickets, Payment Failures, Subscription Months |

---

### LangGraph Agent Architecture

```
Customer Profile
       │
       ▼
┌──────────────────────────────────────────────────┐
│              RetainIQ LangGraph Graph             │
│                                                   │
│  ┌─────────────┐    ┌──────────────────────────┐ │
│  │  🔍 Analyzer │──▶│  📚 RAG Retriever         │ │
│  │    Node      │   │  (TF-IDF + Knowledge Base)│ │
│  └─────────────┘    └──────────────────────────┘ │
│         │                        │                │
│         ▼                        ▼                │
│  ┌─────────────┐    ┌──────────────────────────┐ │
│  │  🧠 Reasoner │──▶│  📋 Planner Node          │ │
│  │    Node      │   │  (Action Timeline)        │ │
│  └─────────────┘    └──────────────────────────┘ │
│                                  │                │
│                                  ▼                │
│                    ┌──────────────────────────┐   │
│                    │  📄 Report Generator Node │   │
│                    └──────────────────────────┘   │
└──────────────────────────────────────────────────┘
       │
       ▼
Structured Retention Report + Live Reasoning Trace
```

#### Agent Nodes

| Node | Function |
|---|---|
| **🔍 Analyzer** | Runs ML model prediction, extracts churn probability and top risk features |
| **📚 RAG Retriever** | Semantically queries 15 e-commerce retention strategies from knowledge base |
| **🧠 Reasoner** | 5-step chain-of-thought reasoning: quantify risk → identify drivers → segment → align strategies → assess ROI |
| **📋 Planner** | Builds prioritized intervention plan with action timeline |
| **📄 Report Generator** | Generates structured markdown report with executive summary, strategy, timeline, and business impact |

---

### ML Model Performance

| Model | Accuracy | AUC-ROC |
|---|---|---|
| Logistic Regression | 78.5% | 0.864 |
| Gradient Boosting | 75.8% | 0.851 |
| Random Forest | 76.2% | 0.843 |
| Decision Tree | 69.6% | 0.760 |

---

### Project Structure

```
genAI_capstone_project/
├── app.py                              # RetainIQ Streamlit Application
├── requirements.txt                    # Python dependencies
├── README.md                           # Project documentation
├── data/
│   ├── ecommerce_churn.csv             # Synthetic e-commerce dataset (8,000 customers)
│   ├── ecommerce_retention_kb.json     # RAG Knowledge Base (15 strategies)
│   └── generate_ecommerce_data.py      # Dataset generation script
├── models/
│   ├── ecommerce_logistic_regression.pkl
│   ├── ecommerce_random_forest.pkl
│   ├── ecommerce_decision_tree.pkl
│   ├── ecommerce_gradient_boosting.pkl
│   ├── ecommerce_scaler.pkl
│   ├── ecommerce_encoders.pkl
│   └── ecommerce_model_columns.pkl
└── src/
    ├── train_ecommerce_models.py       # Model training script
    ├── agent/
    │   ├── state.py                    # AgentState TypedDict
    │   ├── nodes.py                    # 5 LangGraph agent nodes
    │   └── graph.py                    # StateGraph definition + run_retention_pipeline()
    └── rag/
        └── retriever.py                # TF-IDF RAG retriever
```

---

### Getting Started

#### Installation

```bash
git clone <repository-url>
cd genAI_capstone_project
pip install -r requirements.txt
```

#### Generate Dataset & Train Models (one-time)

```bash
python data/generate_ecommerce_data.py
python src/train_ecommerce_models.py
```

#### Run RetainIQ

```bash
streamlit run app.py
```

---

### Application Flow

1. **Home** — Overview of the RetainIQ platform, team info, agent architecture
2. **Customer Input** — 21 e-commerce customer features across 3 categories
3. **Model Selection** — Choose from 4 ML models (with accuracy/AUC displayed)
4. **Agent Dashboard** — Live LangGraph pipeline execution with:
   - Animated 5-node progress visualization
   - Churn risk gauge + feature importance chart
   - Live reasoning trace (chain-of-thought from all 5 nodes)
   - RAG-retrieved retention strategy cards
   - Intervention action timeline
   - Downloadable structured retention report

---

### Team

- Shreyash Golhani
- Gokul VKS
- Vaageesh Kumar Singh
- Mohammad Affan Anas

---

### License

Developed for educational purposes — Intro to GenAI Capstone Project, 2026.
