# =====================================================
# Customer Support Ticket Escalation Predictor
# =====================================================

import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, roc_auc_score

# -----------------------------------------------------
# 1. SYNTHETIC DATA CREATION
# -----------------------------------------------------
def create_dataset(n=1200):
    np.random.seed(42)
    
    data = pd.DataFrame({
        "ticket_category": np.random.choice(
            ["Login", "Payment", "Bug", "Feature"], n
        ),
        "time_to_first_response": np.random.randint(2, 120, n),
        "customer_tier": np.random.choice(
            ["Basic", "Premium", "Enterprise"], n
        ),
        "interactions": np.random.randint(1, 15, n),
        "past_escalations": np.random.randint(0, 6, n)
    })
    
    # Target logic (business-inspired)
    data["escalated"] = (
        (data["time_to_first_response"] > 45).astype(int) |
        (data["interactions"] > 6).astype(int) |
        (data["past_escalations"] > 2).astype(int)
    )
    
    return data

df = create_dataset()

# -----------------------------------------------------
# 2. DATA PREPROCESSING
# -----------------------------------------------------
def preprocess_data(df):
    df = df.copy()
    
    encoder = LabelEncoder()
    for col in ["ticket_category", "customer_tier"]:
        df[col] = encoder.fit_transform(df[col])
    
    X = df.drop("escalated", axis=1)
    y = df["escalated"]
    
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    return X_scaled, y

X, y = preprocess_data(df)

# -----------------------------------------------------
# 3. TRAIN-TEST SPLIT
# -----------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# -----------------------------------------------------
# 4. MODEL TRAINING
# -----------------------------------------------------
def train_models(X_train, y_train):
    models = {
        "Logistic Regression": LogisticRegression(),
        "Random Forest": RandomForestClassifier(
            n_estimators=150, random_state=42
        )
    }
    
    for model in models.values():
        model.fit(X_train, y_train)
    
    return models

models = train_models(X_train, y_train)

# -----------------------------------------------------
# 5. MODEL EVALUATION
# -----------------------------------------------------
def evaluate_models(models, X_test, y_test):
    for name, model in models.items():
        preds = model.predict(X_test)
        probas = model.predict_proba(X_test)[:, 1]
        
        print("\n==============================")
        print(f"Model: {name}")
        print("==============================")
        print("Accuracy:", round(accuracy_score(y_test, preds), 3))
        print("ROC-AUC:", round(roc_auc_score(y_test, probas), 3))
        print("\nClassification Report:")
        print(classification_report(y_test, preds))

evaluate_models(models, X_test, y_test)
