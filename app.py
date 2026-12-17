import streamlit as st
import pandas as pd
import numpy as np
import joblib
import re

st.set_page_config(page_title="Loan Repayment Predictor", layout="wide")

# 1. Load Model Bundle & Customer Lookup Data
@st.cache_resource
def load_assets():
    bundle = joblib.load("loan_repayment_prediction_model.pkl")
    df = pd.read_csv("customer_data.csv")
    df["Customer"] = df["Customer"].astype(str).str.strip()
    return bundle, df

bundle, customer_df = load_assets()
model = bundle["model"]
encoder = bundle["encoder"]
cat_columns = bundle["cat_columns"]
feature_columns = bundle["feature_columns"]
threshold_pct = bundle.get("threshold_pct", 50.0)

# Exact preprocessing matching your Jupyter notebook
def preprocess_row(raw_row_df):
    df_proc = raw_row_df.copy()
    for col in cat_columns:
        if col in df_proc.columns:
            df_proc[col] = df_proc[col].fillna("missing").astype(str)
    X_ohe = encoder.transform(df_proc)
    X_ohe.columns = X_ohe.columns.str.replace(r"^(encoding_|remainder_)+", "", regex=True)
    X_ohe.columns = [re.sub(r"[^A-Za-z0-9_]+", "_", str(col)) for col in X_ohe.columns]
    # Align exact columns expected by HistGradientBoosting
    X_ohe = X_ohe.reindex(columns=feature_columns, fill_value=0)
    return X_ohe

def predict_customer(raw_row_df):
    X_ready = preprocess_row(raw_row_df)
    probs = model.predict_proba(X_ready)[0]
    neg_pct = round(probs[0] * 100, 2)
    pos_pct = round(probs[1] * 100, 2)
    return pos_pct, neg_pct

# --- UI LAYOUT ---
st.title("🏦 Customer Loan Repayment Prediction Dashboard")
st.markdown("Enter or paste a *Customer ID* below to check repayment probability, key risk drivers, and feature suggestions.")

# Input Box (with a sample ID placeholder from your dataset)
sample_id = customer_df["Customer"].iloc[0]
customer_id = st.text_input("Paste Customer ID:", value=sample_id).strip()

if customer_id:
    match = customer_df[customer_df["Customer"] == customer_id]

    if match.empty:
        st.error(f"Customer ID {customer_id} not found in customer_data.csv.")
    else:
        raw_features = match.drop(columns=["Customer"])
        pos_pct, neg_pct = predict_customer(raw_features)
        is_positive = pos_pct >= threshold_pct

        # 1. Main Prediction Banner (Positive vs Negative)
        st.divider()
        if is_positive:
            st.success(f"### Prediction: *POSITIVE (Likely to Repay / Good)* — {pos_pct}% Positive vs {neg_pct}% Negative")
        else:
            st.error(f"### Prediction: *NEGATIVE (High Default Risk / Bad)* — {neg_pct}% Negative vs {pos_pct}% Positive")

        # 2. Probability Metrics
        col1, col2, col3 = st.columns(3)
        col1.metric("Positive (Repay) %", f"{pos_pct}%")
        col2.metric("Negative (Default) %", f"{neg_pct}%")
        risk_val = match["RISK_SCORE"].values[0] if "RISK_SCORE" in match.columns else "N/A"
        col3.metric("Customer RISK_SCORE", f"{risk_val}")

        # 3. Key Customer Features
        st.subheader("📌 Main Customer Features")
        key_cols = [
            "RISK_SCORE", "BUREAU_DEFAULT", "BUREAU_ENQUIRIES_12_MONTHS",
            "RESIDENTIAL", "LICENCE_AVAILABLE", "CD_OCCUPATION", "CD_STS_RESIDE"
        ]
        available_keys = [c for c in key_cols if c in match.columns]
        st.dataframe(match[available_keys], use_container_width=True, hide_index=True)

        # 4. Dynamic Feature Importance / What-If Suggestions for this Customer
        st.subheader("💡 Feature Impact & Suggestions for This Customer")
        suggestions = []

        if "RISK_SCORE" in raw_features.columns and pd.notna(raw_features["RISK_SCORE"].values[0]):
            curr_score = float(raw_features["RISK_SCORE"].values[0])
            test_high = raw_features.copy()
            test_high["RISK_SCORE"] = curr_score + 150
            new_pos, _ = predict_customer(test_high)
            diff = round(new_pos - pos_pct, 2)
            if diff > 0:
                suggestions.append(f"*RISK_SCORE ({curr_score:.0f}): Increasing Risk Score by +150 points raises Positive probability from *{pos_pct}%* to *{new_pos}%** (+{diff}%).")

        if "BUREAU_DEFAULT" in raw_features.columns:
            curr_def = str(raw_features["BUREAU_DEFAULT"].values[0])
            if "Default" in curr_def and "Missing" not in curr_def:
                suggestions.append(f"*BUREAU_DEFAULT ({curr_def})*: Active or recent bureau default strongly increases Negative probability.")

        if "BUREAU_ENQUIRIES_12_MONTHS" in raw_features.columns:
            curr_enq = str(raw_features["BUREAU_ENQUIRIES_12_MONTHS"].values[0])
            suggestions.append(f"*BUREAU_ENQUIRIES_12_MONTHS ({curr_enq})*: Recent credit enquiries are a major driver in your HistGradientBoosting model.")

        if suggestions:
            for s in suggestions:
                st.info(s)
        else:
            st.write("Customer profile is stable across major bureau and risk score indicators.")

        with st.expander("View All 91 Raw Features for this Customer"):
            st.dataframe(raw_features, use_container_width=True, hide_index=True)