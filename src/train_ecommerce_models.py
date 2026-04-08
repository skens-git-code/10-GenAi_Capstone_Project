"""
RetainIQ — E-Commerce Churn Model Training Script
Trains ML models on the new e-commerce dataset
"""
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import accuracy_score, classification_report, roc_auc_score
import joblib
import os

os.makedirs('models', exist_ok=True)

print("Loading e-commerce dataset...")
df = pd.read_csv('data/ecommerce_churn.csv')
print(f"Dataset shape: {df.shape}")

df = df.drop('customer_id', axis=1)

cat_cols = ['gender', 'country', 'membership_tier', 'preferred_category']
encoders = {}
for col in cat_cols:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    encoders[col] = le

X = df.drop('churn', axis=1)
y = df['churn']

columns = list(X.columns)
joblib.dump(columns, 'models/ecommerce_model_columns.pkl')
print(f"Feature columns saved: {len(columns)} features")

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
joblib.dump(scaler, 'models/ecommerce_scaler.pkl')
joblib.dump(encoders, 'models/ecommerce_encoders.pkl')

# Model 1: Logistic Regression
print("\nTraining Logistic Regression...")
lr = LogisticRegression(max_iter=1000, random_state=42, C=1.0)
lr.fit(X_train_scaled, y_train)
lr_pred = lr.predict(X_test_scaled)
lr_auc = roc_auc_score(y_test, lr.predict_proba(X_test_scaled)[:, 1])
print(f"  Accuracy: {accuracy_score(y_test, lr_pred):.4f} | AUC: {lr_auc:.4f}")
joblib.dump(lr, 'models/ecommerce_logistic_regression.pkl')

# Model 2: Decision Tree
print("\nTraining Decision Tree...")
dt = DecisionTreeClassifier(max_depth=8, random_state=42, min_samples_split=20)
dt.fit(X_train, y_train)
dt_pred = dt.predict(X_test)
dt_auc = roc_auc_score(y_test, dt.predict_proba(X_test)[:, 1])
print(f"  Accuracy: {accuracy_score(y_test, dt_pred):.4f} | AUC: {dt_auc:.4f}")
joblib.dump(dt, 'models/ecommerce_decision_tree.pkl')

# Model 3: Random Forest
print("\nTraining Random Forest...")
rf = RandomForestClassifier(n_estimators=150, max_depth=12, random_state=42, n_jobs=-1)
rf.fit(X_train, y_train)
rf_pred = rf.predict(X_test)
rf_auc = roc_auc_score(y_test, rf.predict_proba(X_test)[:, 1])
print(f"  Accuracy: {accuracy_score(y_test, rf_pred):.4f} | AUC: {rf_auc:.4f}")
joblib.dump(rf, 'models/ecommerce_random_forest.pkl')

# Model 4: Gradient Boosting (XGBoost-style)
print("\nTraining Gradient Boosting...")
gb = GradientBoostingClassifier(n_estimators=200, learning_rate=0.05, max_depth=5, random_state=42)
gb.fit(X_train, y_train)
gb_pred = gb.predict(X_test)
gb_auc = roc_auc_score(y_test, gb.predict_proba(X_test)[:, 1])
print(f"  Accuracy: {accuracy_score(y_test, gb_pred):.4f} | AUC: {gb_auc:.4f}")
joblib.dump(gb, 'models/ecommerce_gradient_boosting.pkl')

print("\n" + "="*60)
print("MODEL TRAINING COMPLETE")
print("="*60)
print(f"{'Model':<25} {'Accuracy':>10} {'AUC-ROC':>10}")
print("-"*50)
print(f"{'Logistic Regression':<25} {accuracy_score(y_test, lr_pred):>10.4f} {lr_auc:>10.4f}")
print(f"{'Decision Tree':<25} {accuracy_score(y_test, dt_pred):>10.4f} {dt_auc:>10.4f}")
print(f"{'Random Forest':<25} {accuracy_score(y_test, rf_pred):>10.4f} {rf_auc:>10.4f}")
print(f"{'Gradient Boosting':<25} {accuracy_score(y_test, gb_pred):>10.4f} {gb_auc:>10.4f}")
print("\nAll models saved to models/ directory")
