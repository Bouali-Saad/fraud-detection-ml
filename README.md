# Fraud Detection – Machine Learning Project

## 🎯 Objective
Build an end-to-end machine learning system to detect fraudulent credit card transactions,
with a strong focus on:
- class imbalance
- business-oriented decision thresholds
- explainability
- production readiness

## 📊 Dataset
Credit Card Fraud Dataset (Kaggle)
- 284,807 transactions
- Highly imbalanced (≈ 0.17% fraud)
- PCA-transformed features (V1–V28)

## 🧠 Modeling Approach
1. Exploratory Data Analysis (EDA)
2. Feature engineering (amount, log-amount, temporal features)
3. Temporal train/validation/test split
4. Baseline model (Logistic Regression)
5. Advanced model (XGBoost)
6. Handling class imbalance (`scale_pos_weight`)
7. Threshold selection based on business constraints
8. Model explainability with SHAP

## 🏆 Final Model
- XGBoost (gradient boosting)
- Optimized for recall under precision constraints
- Decision threshold selected on validation set

## 📈 Results (Test Set)
- Fraud recall ≈ 0.73
- Fraud precision ≈ 0.83
- Strong trade-off between fraud capture and false positives

## 🔍 Explainability
SHAP was used to:
- understand global feature importance
- explain individual fraud predictions
- validate model behavior before deployment

## 🚀 Deployment
The trained model is exposed via a FastAPI service:
- Input: JSON transaction
- Output: fraud score + decision

## 🛠️ How to Run

### Install dependencies
```bash
pip install -r requirements.txt