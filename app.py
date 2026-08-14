"""
Customer Churn Predictor — Streamlit Web App
------------------------------------------------
A dashboard UI for the Logistic Regression customer churn model.

BEFORE YOU RUN THIS:
  1. Install dependencies:
       pip install streamlit pandas scikit-learn
  2. Make sure "customer_churn.csv" is in this same folder.
  3. Run with:
       streamlit run app.py
"""

import pandas as pd
import streamlit as st
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# ---------------------------------------------------------------------------
# Page config + styling — Navy & Cyan theme
# ---------------------------------------------------------------------------

st.set_page_config(page_title="Customer Churn Predictor", page_icon="📡", layout="wide")

st.markdown("""
<style>
    .stApp { background-color: #0B1526; }
    section[data-testid="stSidebar"] { background-color: #131F36; }
    div[data-testid="stMetric"] {
        background-color: #131F36;
        border: 1px solid #223250;
        border-radius: 10px;
        padding: 16px;
    }
    div.stButton > button {
        background-color: #00C2D1;
        color: #0B1526;
        font-weight: 600;
        border: none;
    }
    div.stButton > button:hover {
        background-color: #4FD9E3;
        color: #0B1526;
    }
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Train the model (cached so it only trains once per session)
# ---------------------------------------------------------------------------

@st.cache_resource
def load_model():
    df = pd.read_csv("customer_churn.csv")
    df = df.drop("customerID", axis=1)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df = df.dropna()
    df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0})

    df_encoded = pd.get_dummies(df, drop_first=True)

    X = df_encoded.drop("Churn", axis=1)
    y = df_encoded["Churn"]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    model = LogisticRegression(max_iter=3000)
    model.fit(X_train, y_train)

    acc = accuracy_score(y_test, model.predict(X_test))
    return model, acc, len(df), X.columns


model, acc, n_rows, feature_columns = load_model()


def build_input_row(raw_input: dict):
    """Turn raw form inputs into the same one-hot encoded shape the model was trained on."""
    raw_df = pd.DataFrame([raw_input])
    encoded = pd.get_dummies(raw_df, drop_first=True)
    encoded = encoded.reindex(columns=feature_columns, fill_value=0)
    return encoded


# ---------------------------------------------------------------------------
# Sidebar — Model Control
# ---------------------------------------------------------------------------

with st.sidebar:
    st.markdown("## 📡 Model Control")
    st.markdown("### Model Info")
    st.markdown("🔹 **Algorithm:** Logistic Regression")
    st.markdown(f"🔹 **Dataset:** Telecom Customers ({n_rows} rows)")
    st.markdown(f"🔹 **Test Accuracy:** {acc*100:.1f}%")

    st.markdown("---")
    st.markdown("### Settings")
    show_probability = st.checkbox("Show churn probability", value=True)


# ---------------------------------------------------------------------------
# Main panel
# ---------------------------------------------------------------------------

st.title("Customer Churn Predictor")
st.caption("Enter a customer's profile below to estimate their likelihood of churning.")

st.markdown("---")

col1, col2 = st.columns(2)

with col1:
    st.markdown("### Customer & Account")
    gender = st.radio("Gender", ["Male", "Female"], horizontal=True)
    senior = st.radio("Senior Citizen?", ["No", "Yes"], horizontal=True)
    partner = st.radio("Has Partner?", ["No", "Yes"], horizontal=True)
    dependents = st.radio("Has Dependents?", ["No", "Yes"], horizontal=True)
    tenure = st.slider("Tenure (months)", 0, 72, 12)
    contract = st.selectbox("Contract Type", ["Month-to-month", "One year", "Two year"])
    paperless = st.radio("Paperless Billing?", ["No", "Yes"], horizontal=True)
    payment_method = st.selectbox("Payment Method", [
        "Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"
    ])
    monthly_charges = st.number_input("Monthly Charges ($)", min_value=0.0, max_value=200.0, value=70.0, step=1.0)
    total_charges = st.number_input("Total Charges ($)", min_value=0.0, max_value=10000.0, value=840.0, step=10.0)

with col2:
    st.markdown("### Services")
    phone_service = st.radio("Phone Service?", ["No", "Yes"], horizontal=True, index=1)
    multiple_lines = st.selectbox("Multiple Lines", ["No", "Yes", "No phone service"])
    internet_service = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
    online_security = st.selectbox("Online Security", ["No", "Yes", "No internet service"])
    online_backup = st.selectbox("Online Backup", ["No", "Yes", "No internet service"])
    device_protection = st.selectbox("Device Protection", ["No", "Yes", "No internet service"])
    tech_support = st.selectbox("Tech Support", ["No", "Yes", "No internet service"])
    streaming_tv = st.selectbox("Streaming TV", ["No", "Yes", "No internet service"])
    streaming_movies = st.selectbox("Streaming Movies", ["No", "Yes", "No internet service"])

st.markdown("---")

if st.button("📡 Predict Churn", type="primary"):
    raw_input = {
        "gender": gender,
        "SeniorCitizen": 1 if senior == "Yes" else 0,
        "Partner": partner,
        "Dependents": dependents,
        "tenure": tenure,
        "PhoneService": phone_service,
        "MultipleLines": multiple_lines,
        "InternetService": internet_service,
        "OnlineSecurity": online_security,
        "OnlineBackup": online_backup,
        "DeviceProtection": device_protection,
        "TechSupport": tech_support,
        "StreamingTV": streaming_tv,
        "StreamingMovies": streaming_movies,
        "Contract": contract,
        "PaperlessBilling": paperless,
        "PaymentMethod": payment_method,
        "MonthlyCharges": monthly_charges,
        "TotalCharges": total_charges,
    }

    input_row = build_input_row(raw_input)
    prediction = model.predict(input_row)[0]

    if prediction == 1:
        st.error("⚠️ Customer Likely to CHURN")
    else:
        st.success("✅ Customer Likely to STAY")

    if show_probability:
        proba = model.predict_proba(input_row)[0]
        churn_pct = proba[1] * 100
        st.metric("Churn Probability", f"{churn_pct:.1f}%")
        st.caption(f"Model test accuracy on unseen data: {acc*100:.1f}%")
