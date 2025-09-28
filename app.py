
"""
Streamlit dashboard: app.py
Features:
- Load provided synthetic CSVs or user-uploaded CSVs
- Show KPIs: total customers, churn rate, monthly sales
- Monthly sales trend plot
- Top products table
- KMeans segmentation visualization
- Predict churn for a single customer via form (uses saved RF model & scaler)
Run: streamlit run app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import joblib
from datetime import datetime
from sklearn.cluster import KMeans

st.set_page_config(layout="wide", page_title="Customer Churn & Sales Dashboard")

st.title("Customer Churn Prediction & Sales Dashboard")

data_dir = "."

@st.cache_data
def load_data():
    customers = pd.read_csv(f"{data_dir}/customers.csv", parse_dates=["last_purchase_date","signup_date"])
    transactions = pd.read_csv(f"{data_dir}/transactions.csv", parse_dates=["date"])
    products = pd.read_csv(f"{data_dir}/products.csv")
    return customers, transactions, products

customers, transactions, products = load_data()

# Sidebar: allow upload
st.sidebar.header("Data (optional)")
cust_up = st.sidebar.file_uploader("Upload customers.csv", type=["csv"])
trans_up = st.sidebar.file_uploader("Upload transactions.csv", type=["csv"])
prod_up = st.sidebar.file_uploader("Upload products.csv", type=["csv"])

if cust_up is not None:
    customers = pd.read_csv(cust_up, parse_dates=["last_purchase_date","signup_date"])
if trans_up is not None:
    transactions = pd.read_csv(trans_up, parse_dates=["date"])
if prod_up is not None:
    products = pd.read_csv(prod_up)

# Basic KPIs
st.markdown("## Key Metrics")
col1, col2, col3, col4 = st.columns(4)
total_customers = customers.shape[0]
churn_rate = customers["churn"].mean() if "churn" in customers.columns else np.nan
total_revenue = transactions["amount"].sum()

col1.metric("Total Customers", f"{total_customers}")
col2.metric("Churn Rate", f"{churn_rate:.2%}" if not np.isnan(churn_rate) else "N/A")
col3.metric("Total Revenue", f"₹{total_revenue:,.2f}")
col4.metric("Avg Monthly Spend", f"₹{customers['monthly_spend'].mean():.2f}")

# Sales trend
st.markdown("### Monthly Sales Trend")
transactions["month"] = transactions["date"].dt.to_period("M")
monthly_sales = transactions.groupby("month")["amount"].sum().reset_index()
monthly_sales["month_str"] = monthly_sales["month"].astype(str)
st.line_chart(data=monthly_sales.set_index("month_str")["amount"])

# Top products
st.markdown("### Top Products by Revenue")
top_products = transactions.merge(products, on="product_id", how="left")
top_prod = top_products.groupby(["product_id","category"])["amount"].sum().reset_index().sort_values("amount", ascending=False).head(10)
st.dataframe(top_prod)

# Customer segmentation
st.markdown("### Customer Segmentation (K-Means)")
seg_features = ["tenure_months","monthly_spend","num_logins_30d"]
seg_df = customers[seg_features].fillna(0)
if seg_df.shape[0] >= 3:
    k = st.slider("Number of segments (k)", 2, 8, 3)
    km = KMeans(n_clusters=k, random_state=42)
    customers["segment"] = km.fit_predict(seg_df)
    seg_counts = customers.groupby("segment").size().reset_index(name="count")
    st.bar_chart(seg_counts.set_index("segment")["count"])
    st.markdown("Segment sample (first 50 rows)")
    st.dataframe(customers.head(50))
else:
    st.write("Not enough data for segmentation.")

# Model-based churn prediction
st.markdown("### Churn Prediction (use the trained RandomForest model)")
try:
    scaler = joblib.load(f"{data_dir}/scaler.joblib")
    rf = joblib.load(f"{data_dir}/rf_model.joblib")
    model_features = joblib.load(f"{data_dir}/model_features.joblib")
except Exception as e:
    st.warning("Model artifacts not found. Please run train_model.py first. Error: " + str(e))
    scaler = None
    rf = None
    model_features = None

st.markdown("#### Predict churn for a single customer")
with st.form("predict_form"):
    age = st.number_input("Age", min_value=10, max_value=100, value=30)
    tenure = st.number_input("Tenure (months)", min_value=0, max_value=240, value=6)
    monthly = st.number_input("Monthly spend (₹)", min_value=0.0, max_value=100000.0, value=50.0)
    logins = st.number_input("Logins (30d)", min_value=0, max_value=1000, value=5)
    days_since = st.number_input("Days since last purchase", min_value=0, max_value=5000, value=30)
    signup_days = st.number_input("Signup days ago", min_value=0, max_value=5000, value=400)
    gender = st.selectbox("Gender", ["Male","Female","Other"])
    submitted = st.form_submit_button("Predict")
    if submitted:
        if rf is None or scaler is None or model_features is None:
            st.error("Model not available. Run training script first.")
        else:
            import numpy as np
            from sklearn.preprocessing import LabelEncoder
            # prepare features in same order as training
            ge = {"Male":0,"Female":1,"Other":2}
            feat = np.array([[age, tenure, monthly, logins, days_since, signup_days, ge.get(gender,2)]])
            feat_s = scaler.transform(feat)
            prob = rf.predict_proba(feat_s)[0,1]
            pred = rf.predict(feat_s)[0]
            st.write(f"Churn probability: **{prob:.2%}**")
            st.write("Predicted churn:", "**Yes**" if pred==1 else "**No**")

st.markdown("---")
st.markdown("Project files are included in the repository. You can replace the CSVs with real data of the same schema.")

