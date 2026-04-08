"""
RetainIQ — E-Commerce Churn Model Training Script
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Trains four ML classifiers on the synthetic e-commerce churn dataset
and persists all artefacts (models, scaler, encoders, column list)
to the models/ directory for use by the LangGraph pipeline.

Models trained:
    1. Logistic Regression  — Best accuracy & AUC; most interpretable linear model
    2. Decision Tree        — Fully explainable decision rules
    3. Random Forest        — Robust ensemble; reliable feature importances
    4. Gradient Boosting    — Sequential boosting; strong AUC performance

Run:
    python src/train_ecommerce_models.py
"""

# ══════════════════════════════════════════════════════════════
# IMPORTS
# ══════════════════════════════════════════════════════════════
import os

import joblib
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier


# ══════════════════════════════════════════════════════════════
# CONFIGURATION
# ══════════════════════════════════════════════════════════════
DATA_PATH  = 'data/ecommerce_churn.csv'
MODELS_DIR = 'models'

# Categorical columns that require label encoding
CATEGORICAL_COLUMNS = ['gender', 'country', 'membership_tier', 'preferred_category']

# Train/test split ratio and reproducibility seed
TEST_SIZE    = 0.20
RANDOM_STATE = 42


# ══════════════════════════════════════════════════════════════
# STEP 1 — Setup Output Directory
# ══════════════════════════════════════════════════════════════
os.makedirs(MODELS_DIR, exist_ok=True)


# ══════════════════════════════════════════════════════════════
# STEP 2 — Load & Inspect Dataset
# ══════════════════════════════════════════════════════════════
print("Loading e-commerce churn dataset...")
df = pd.read_csv(DATA_PATH)
print(f"  Dataset shape: {df.shape}")
print(f"  Churn rate   : {df['churn'].mean():.1%}\n")

# Drop non-feature identifier column
df = df.drop(columns=['customer_id'])


# ══════════════════════════════════════════════════════════════
# STEP 3 — Encode Categorical Features
# Each LabelEncoder is persisted so the app can transform
# unseen customer inputs identically at inference time.
# ══════════════════════════════════════════════════════════════
label_encoders: dict = {}

for col in CATEGORICAL_COLUMNS:
    encoder = LabelEncoder()
    df[col] = encoder.fit_transform(df[col])
    label_encoders[col] = encoder

joblib.dump(label_encoders, f'{MODELS_DIR}/ecommerce_encoders.pkl')
print(f"Encoders saved for: {CATEGORICAL_COLUMNS}")


# ══════════════════════════════════════════════════════════════
# STEP 4 — Feature/Target Split & Column Persistence
# Column order is saved so inference code can build feature
# vectors in the exact same order as during training.
# ══════════════════════════════════════════════════════════════
X = df.drop(columns=['churn'])
y = df['churn']

feature_columns = list(X.columns)
joblib.dump(feature_columns, f'{MODELS_DIR}/ecommerce_model_columns.pkl')
print(f"Feature columns saved: {len(feature_columns)} features")


# ══════════════════════════════════════════════════════════════
# STEP 5 — Train / Test Split (stratified to preserve churn ratio)
# ══════════════════════════════════════════════════════════════
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE,
    stratify=y
)
print(f"\nTrain size: {len(X_train)} | Test size: {len(X_test)}\n")


# ══════════════════════════════════════════════════════════════
# STEP 6 — Feature Scaling (for Logistic Regression)
# Tree-based models receive raw unscaled data.
# The scaler is persisted for use at inference time.
# ══════════════════════════════════════════════════════════════
scaler       = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled  = scaler.transform(X_test)
joblib.dump(scaler, f'{MODELS_DIR}/ecommerce_scaler.pkl')
print("StandardScaler saved.\n")


# ══════════════════════════════════════════════════════════════
# STEP 7 — Model Training & Evaluation
# Each model is trained, evaluated, and saved individually.
# ══════════════════════════════════════════════════════════════

# Helper: train, evaluate, and persist a model
def _train_and_save(
    model_name: str,
    model,
    X_tr,
    X_te,
    y_tr,
    y_te,
    filename: str
) -> tuple:
    """Train a model, print metrics, save to disk, and return (accuracy, auc)."""
    print(f"Training {model_name}...")
    model.fit(X_tr, y_tr)
    predictions = model.predict(X_te)
    accuracy    = accuracy_score(y_te, predictions)
    auc         = roc_auc_score(y_te, model.predict_proba(X_te)[:, 1])
    print(f"  Accuracy: {accuracy:.4f} | AUC-ROC: {auc:.4f}")
    joblib.dump(model, f'{MODELS_DIR}/{filename}')
    return accuracy, auc


# ── Model 1: Logistic Regression (uses scaled inputs) ──────────
lr_model = LogisticRegression(max_iter=1000, random_state=RANDOM_STATE, C=1.0)
lr_acc, lr_auc = _train_and_save(
    "Logistic Regression", lr_model,
    X_train_scaled, X_test_scaled, y_train, y_test,
    'ecommerce_logistic_regression.pkl'
)

# ── Model 2: Decision Tree (raw inputs) ─────────────────────────
dt_model = DecisionTreeClassifier(max_depth=8, random_state=RANDOM_STATE, min_samples_split=20)
dt_acc, dt_auc = _train_and_save(
    "Decision Tree", dt_model,
    X_train, X_test, y_train, y_test,
    'ecommerce_decision_tree.pkl'
)

# ── Model 3: Random Forest (raw inputs) ─────────────────────────
rf_model = RandomForestClassifier(n_estimators=150, max_depth=12, random_state=RANDOM_STATE, n_jobs=-1)
rf_acc, rf_auc = _train_and_save(
    "Random Forest", rf_model,
    X_train, X_test, y_train, y_test,
    'ecommerce_random_forest.pkl'
)

# ── Model 4: Gradient Boosting (raw inputs) ─────────────────────
gb_model = GradientBoostingClassifier(
    n_estimators=200, learning_rate=0.05, max_depth=5, random_state=RANDOM_STATE
)
gb_acc, gb_auc = _train_and_save(
    "Gradient Boosting", gb_model,
    X_train, X_test, y_train, y_test,
    'ecommerce_gradient_boosting.pkl'
)


# ══════════════════════════════════════════════════════════════
# STEP 8 — Summary Report
# ══════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("  MODEL TRAINING COMPLETE")
print("=" * 60)
print(f"{'Model':<25} {'Accuracy':>10} {'AUC-ROC':>10}")
print("-" * 50)
print(f"{'Logistic Regression':<25} {lr_acc:>10.4f} {lr_auc:>10.4f}")
print(f"{'Decision Tree':<25} {dt_acc:>10.4f} {dt_auc:>10.4f}")
print(f"{'Random Forest':<25} {rf_acc:>10.4f} {rf_auc:>10.4f}")
print(f"{'Gradient Boosting':<25} {gb_acc:>10.4f} {gb_auc:>10.4f}")
print(f"\nAll artefacts saved to → {MODELS_DIR}/")
