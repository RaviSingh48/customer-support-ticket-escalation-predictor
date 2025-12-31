# Customer Support Ticket Escalation Predictor

## 📌 Problem Statement
In SaaS and IT companies, customer support tickets initially handled by L1 agents may escalate to L2/L3, increasing resolution time and operational cost.  
This project predicts whether a support ticket will escalate based on operational features.

## 🎯 Objective
Build a machine learning model to classify support tickets as:
- Resolved at L1
- Escalated to L2/L3

## 🛠 Tech Stack
- Python
- NumPy
- Pandas
- Scikit-learn

## 📊 Dataset
Synthetic dataset generated using business logic inspired by real SaaS support workflows.  
Real support data is confidential, so synthetic data ensures realism while maintaining privacy.

## 🔄 Workflow
1. Data generation
2. Data preprocessing & encoding
3. Feature scaling
4. Model training
5. Model evaluation & comparison

## 🤖 Models Used
- Logistic Regression
- Random Forest Classifier

## 📈 Evaluation Metrics
- Accuracy
- ROC-AUC Score
- Precision, Recall, F1-score

## ▶️ How to Run
```bash
python -m venv venv
venv\Scripts\activate   # Windows
pip install numpy pandas scikit-learn
python support_ticket_escalation_predictor.py
