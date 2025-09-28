
# Customer Churn Prediction & Sales Dashboard

This project contains:
- synthetic data: `customers.csv`, `transactions.csv`, `products.csv`
- `train_model.py` - trains RandomForest and Logistic Regression models and saves artifacts
- `app.py` - Streamlit dashboard to explore data, segments, sales trend and run churn predictions
- `requirements.txt` - Python dependencies

## Quick start

1. Create a virtual environment and install dependencies:
   ```
   python -m venv venv
   source venv/bin/activate   # or `venv\Scripts\activate` on Windows
   pip install -r requirements.txt
   ```

2. Train models:
   ```
   python train_model.py
   ```
   This will produce: `scaler.joblib`, `rf_model.joblib`, `lr_model.joblib`, `model_report.json`, and `model_features.joblib`

3. Run dashboard:
   ```
   streamlit run app.py
   ```

Replace the CSVs with your real `customers.csv`, `transactions.csv`, and `products.csv` (same column names) if available.

## Data schema (expected)

customers.csv:
- customer_id, gender, age, tenure_months, monthly_spend, num_logins_30d, last_purchase_date, signup_date, churn

transactions.csv:
- transaction_id, customer_id, product_id, date (YYYY-MM-DD), amount

products.csv:
- product_id, category, price

