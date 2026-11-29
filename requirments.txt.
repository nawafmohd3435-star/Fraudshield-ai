
import streamlit as st
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score,
    recall_score, f1_score, confusion_matrix
)

st.set_page_config(
    page_title="FraudShield AI Bahrain",
    page_icon="🛡️",
    layout="wide"
)

# ==========================================
# DASHBOARD DESIGN
# ==========================================

st.markdown("""
<style>
.stApp {
    background-color: #07182F;
    color: #FFFFFF;
}
[data-testid="stSidebar"] {
    background-color: #102740;
}
h1, h2, h3 {
    color: #39DED1 !important;
}
[data-testid="stMetric"] {
    background-color: #122D48;
    padding: 18px;
    border-radius: 12px;
    border: 1px solid #24536A;
}
.stButton > button {
    background-color: #19B9AD;
    color: #07182F;
    font-weight: bold;
    border-radius: 8px;
    width: 100%;
}
</style>
""", unsafe_allow_html=True)

# ==========================================
# SYNTHETIC BAHRAIN TRANSACTION DATA
# ==========================================

FEATURES = [
    "amount", "hour", "new_device",
    "international", "failed_logins",
    "frequency", "spending_ratio"
]

@st.cache_resource
def train_model():

    rng = np.random.default_rng(42)
    n = 12000

    data = pd.DataFrame({
        "amount": np.clip(
            rng.lognormal(3.4, 1.4, n), 0.1, 5000
        ),
        "hour": rng.integers(0, 24, n),
        "new_device": rng.binomial(1, 0.12, n),
        "international": rng.binomial(1, 0.10, n),
        "failed_logins": rng.poisson(0.35, n),
        "frequency": rng.poisson(1.8, n) + 1,
        "spending_ratio": np.clip(
            rng.lognormal(0, 0.7, n), 0.1, 15
        )
    })

    # Assumed fraud-risk relationships for simulation.
    # These are not estimated from actual Bahrain bank data.

    latent_risk = (
        -5.2
        + 0.001 * data["amount"]
        + 1.3 * (data["hour"] < 5)
        + 2.0 * data["new_device"]
        + 0.9 * data["international"]
        + 0.8 * data["failed_logins"]
        + 0.35 * data["frequency"]
        + 0.65 * data["spending_ratio"]
    )

    probability = 1 / (1 + np.exp(-latent_risk))

    data["fraud"] = rng.binomial(1, probability)

    X = data[FEATURES]
    y = data["fraud"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.25,
        random_state=42,
        stratify=y
    )

    model = RandomForestClassifier(
        n_estimators=150,
        max_depth=10,
        min_samples_leaf=10,
        random_state=42,
        n_jobs=-1
    )

    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    metrics = {
        "Accuracy": accuracy_score(y_test, predictions),
        "Precision": precision_score(
            y_test, predictions, zero_division=0
        ),
        "Recall": recall_score(
            y_test, predictions, zero_division=0
        ),
        "F1 Score": f1_score(
            y_test, predictions, zero_division=0
        )
    }

    matrix = confusion_matrix(
        y_test, predictions, labels=[0, 1]
    )

    return model, data, metrics, matrix

model, dataset, metrics, matrix = train_model()

# ==========================================
# REALISTIC ILLUSTRATIVE BANKING SCENARIOS
# ==========================================

scenarios = {
    "Weekly supermarket shopping": {
        "amount": 24.750,
        "location": "Manama",
        "payment": "Debit Card",
        "hour": 17,
        "device": "Recognised",
        "destination": "Domestic",
        "failed": 0,
        "frequency": 1,
        "usual": 30.0
    },
    "Monthly apartment rent": {
        "amount": 350.000,
        "location": "Muharraq",
        "payment": "Fawri+",
        "hour": 10,
        "device": "Recognised",
        "destination": "Domestic",
        "failed": 0,
        "frequency": 1,
        "usual": 350.0
    },
    "Restaurant payment": {
        "amount": 12.500,
        "location": "Adliya",
        "payment": "BenefitPay",
        "hour": 20,
        "device": "Recognised",
        "destination": "Domestic",
        "failed": 0,
        "frequency": 2,
        "usual": 15.0
    },
    "Unusual electronics purchase": {
        "amount": 549.900,
        "location": "Seef",
        "payment": "Credit Card",
        "hour": 18,
        "device": "Unrecognised",
        "destination": "Domestic",
        "failed": 1,
        "frequency": 3,
        "usual": 100.0
    },
    "Suspected account takeover": {
        "amount": 950.000,
        "location": "Riffa",
        "payment": "Fawri+",
        "hour": 2,
        "device": "Unrecognised",
        "destination": "Domestic",
        "failed": 4,
        "frequency": 7,
        "usual": 80.0
    },
    "Suspicious international transfer": {
        "amount": 1850.000,
        "location": "Manama",
        "payment": "Bank Transfer",
        "hour": 3,
        "device": "Unrecognised",
        "destination": "International",
        "failed": 3,
        "frequency": 6,
        "usual": 150.0
    }
}

if "history" not in st.session_state:
    st.session_state.history = []

# ==========================================
# SIDEBAR
# ==========================================

st.sidebar.title("🛡️ FraudShield AI")
st.sidebar.caption("Bahrain Banking Security")

page = st.sidebar.radio(
    "Navigation",
    [
        "Transaction Analysis",
        "Transaction History",
        "Model Performance",
        "About the System"
    ]
)

st.sidebar.divider()
st.sidebar.info(
    "Educational prototype using synthetic data. "
    "No connection to real bank accounts."
)

# ==========================================
# TRANSACTION ANALYSIS
# ==========================================

if page == "Transaction Analysis":

    st.title("🛡️ FraudShield AI")
    st.subheader("Intelligent Fraud Detection | Bahrain 🇧🇭")

    st.write(
        "Machine-learning transaction monitoring "
        "with explainable risk assessment."
    )

    selected = st.selectbox(
        "Select a realistic banking scenario",
        list(scenarios.keys())
    )

    s = scenarios[selected]

    locations = [
        "Manama", "Muharraq", "Riffa",
        "Seef", "Adliya", "Isa Town",
        "Hamad Town", "Saar", "Sitra", "Budaiya"
    ]

    payments = [
        "BenefitPay", "Fawri+", "Debit Card",
        "Credit Card", "Bank Transfer", "ATM Withdrawal"
    ]

    st.divider()

    with st.form("transaction_" + selected):

        left, right = st.columns(2)

        with left:

            st.subheader("Transaction Details")

            amount = st.number_input(
                "Transaction amount (BHD)",
                min_value=0.001,
                max_value=100000.0,
                value=float(s["amount"]),
                format="%.3f"
            )

            location = st.selectbox(
                "Customer location",
                locations,
                index=locations.index(s["location"])
            )

            payment = st.selectbox(
                "Payment method",
                payments,
                index=payments.index(s["payment"])
            )

            hour = st.slider(
                "Transaction hour (24-hour clock)",
                0, 23, s["hour"]
            )

            destination = st.selectbox(
                "Transaction destination",
                ["Domestic", "International"],
                index=int(
                    s["destination"] == "International"
                )
            )

        with right:

            st.subheader("Customer Behaviour")

            device = st.selectbox(
                "Device recognition",
                ["Recognised", "Unrecognised"],
                index=int(s["device"] == "Unrecognised")
            )

            failed = st.number_input(
                "Recent failed login attempts",
                min_value=0,
                max_value=20,
                value=s["failed"]
            )

            frequency = st.number_input(
                "Transactions in the last hour",
                min_value=1,
                max_value=50,
                value=s["frequency"]
            )

            usual = st.number_input(
                "Typical transaction amount (BHD)",
                min_value=0.001,
                max_value=100000.0,
                value=float(s["usual"]),
                format="%.3f"
            )

        analyse = st.form_submit_button(
            "Analyse Transaction"
        )

    if analyse:

        ratio = amount / usual

        transaction = pd.DataFrame([{
            "amount": amount,
            "hour": hour,
            "new_device": int(device == "Unrecognised"),
            "international": int(
                destination == "International"
            ),
            "failed_logins": failed,
            "frequency": frequency,
            "spending_ratio": ratio
        }], columns=FEATURES)

        probability = model.predict_proba(
            transaction
        )[0][1]

        score = round(probability * 100, 1)

        if score >= 70:
            risk = "HIGH"
            action = "Refer for fraud analyst investigation"
            colour = "#FF5555"
        elif score >= 40:
            risk = "MEDIUM"
            action = "Request additional customer verification"
            colour = "#FFC107"
        else:
            risk = "LOW"
            action = "Approve under normal banking controls"
            colour = "#35D07F"

        st.divider()
        st.header("Fraud Assessment Results")

        a, b, c = st.columns(3)

        a.metric("Transaction Amount", f"BHD {amount:,.3f}")
        b.metric("Model Risk Score", f"{score:.1f}/100")
        c.metric("Risk Classification", risk)

        st.progress(int(score))

        st.markdown(
            f"<h2 style='color:{colour} !important;'>"
            f"{risk} RISK</h2>",
            unsafe_allow_html=True
        )

        st.subheader("Recommended Banking Action")

        if risk == "HIGH":
            st.error(action)
        elif risk == "MEDIUM":
            st.warning(action)
        else:
            st.success(action)

        # Model-based local sensitivity explanations.
        # Compare the prediction against safer reference
        # values, changing one feature at a time.

        references = {
            "amount": (
                min(amount, usual),
                "Transaction amount above typical spending"
            ),
            "hour": (
                12 if hour < 5 else hour,
                "Unusual transaction time"
            ),
            "new_device": (
                0, "Unrecognised device"
            ),
            "international": (
                0, "International transaction"
            ),
            "failed_logins": (
                0, "Failed login attempts"
            ),
            "frequency": (
                min(frequency, 1),
                "High transaction frequency"
            ),
            "spending_ratio": (
                min(ratio, 1.0),
                "Spending above normal behaviour"
            )
        }

        explanations = []

        for feature, (reference, label) in references.items():

            alternative = transaction.copy()
            alternative.loc[0, feature] = reference

            alternative_score = (
                model.predict_proba(alternative)[0][1]
                * 100
            )

            impact = score - alternative_score

            if impact > 0.5:
                explanations.append({
                    "Risk indicator": label,
                    "Score reduction (points)": round(
                        impact, 1
                    )
                })

        st.subheader("Explainable Risk Assessment")

        if explanations:

            explanation_df = pd.DataFrame(
                explanations
            ).sort_values(
                "Score reduction (points)",
                ascending=False
            )

            st.dataframe(
                explanation_df,
                use_container_width=True,
                hide_index=True
            )

            st.bar_chart(
                explanation_df.set_index("Risk indicator")
            )

        else:
            st.info(
                "No strong positive risk indicators were "
                "identified by the reference-value analysis."
            )

        st.caption(
            "Explanations show changes in model score when "
            "individual inputs are replaced by reference "
            "values. They are not causal explanations and "
            "should not be added together."
        )

        st.session_state.history.append({
            "Scenario": selected,
            "Amount (BHD)": round(amount, 3),
            "Location": location,
            "Payment Method": payment,
            "Risk Score": score,
            "Risk Level": risk,
            "Recommended Action": action
        })

        st.caption(
            "Location and payment method provide context "
            "but are not model predictors. The score is "
            "not a validated real-world fraud probability."
        )

# ==========================================
# TRANSACTION HISTORY
# ==========================================

elif page == "Transaction History":

    st.title("Transaction Monitoring History")

    if st.session_state.history:

        history = pd.DataFrame(st.session_state.history)

        a, b, c = st.columns(3)

        a.metric("Transactions Analysed", len(history))

        b.metric(
            "High-Risk Transactions",
            int((history["Risk Level"] == "HIGH").sum())
        )

        c.metric(
            "Total Transaction Value",
            f"BHD {history['Amount (BHD)'].sum():,.3f}"
        )

        st.dataframe(
            history,
            use_container_width=True,
            hide_index=True
        )

        st.subheader("Risk Distribution")
        st.bar_chart(history["Risk Level"].value_counts())

        st.download_button(
            "Download Transaction Report",
            history.to_csv(index=False),
            file_name="FraudShield_Transaction_Report.csv",
            mime="text/csv"
        )

        if st.button("Clear Transaction History"):
            st.session_state.history = []
            st.rerun()

    else:
        st.info("Analyse a transaction to generate history.")

# ==========================================
# MODEL TESTING AND PERFORMANCE
# ==========================================

elif page == "Model Performance":

    st.title("Machine Learning Testing and Evaluation")

    st.subheader("Random Forest Classification Model")

    a, b, c = st.columns(3)

    a.metric("Synthetic Records", f"{len(dataset):,}")
    b.metric("Training Records", "9,000")
    c.metric("Testing Records", "3,000")

    st.subheader("Held-Out Synthetic Test Results")

    cols = st.columns(4)

    for col, (name, value) in zip(cols, metrics.items()):
        col.metric(name, f"{value * 100:.2f}%")

    st.subheader("Confusion Matrix")

    matrix_df = pd.DataFrame(
        matrix,
        index=["Actual Legitimate", "Actual Fraud"],
        columns=[
            "Predicted Legitimate", "Predicted Fraud"
        ]
    )

    st.dataframe(matrix_df, use_container_width=True)

    st.subheader("Model Feature Importance")

    importance = pd.DataFrame({
        "Feature": FEATURES,
        "Importance": model.feature_importances_
    }).sort_values("Importance", ascending=False)

    st.bar_chart(importance.set_index("Feature"))

    st.subheader("Scenario-Based Testing")

    expected = {
        "Weekly supermarket shopping": "LOW",
        "Monthly apartment rent": "LOW",
        "Restaurant payment": "LOW",
        "Unusual electronics purchase": "MEDIUM",
        "Suspected account takeover": "HIGH",
        "Suspicious international transfer": "HIGH"
    }

    results = []

    for name, s in scenarios.items():

        sample = pd.DataFrame([{
            "amount": s["amount"],
            "hour": s["hour"],
            "new_device": int(
                s["device"] == "Unrecognised"
            ),
            "international": int(
                s["destination"] == "International"
            ),
            "failed_logins": s["failed"],
            "frequency": s["frequency"],
            "spending_ratio": s["amount"] / s["usual"]
        }], columns=FEATURES)

        score = model.predict_proba(sample)[0][1] * 100

        actual = (
            "HIGH" if score >= 70
            else "MEDIUM" if score >= 40
            else "LOW"
        )

        results.append({
            "Scenario": name,
            "Expected Risk": expected[name],
            "Actual Risk": actual,
            "Score": round(score, 1),
            "Result": (
                "PASS" if actual == expected[name]
                else "REVIEW"
            )
        })

    test_results = pd.DataFrame(results)

    st.dataframe(
        test_results,
        use_container_width=True,
        hide_index=True
    )

    agreement = (
        test_results["Result"] == "PASS"
    ).mean()

    st.metric(
        "Scenario Agreement",
        f"{agreement * 100:.1f}%"
    )

    st.download_button(
        "Download Testing Evidence",
        test_results.to_csv(index=False),
        file_name="FraudShield_Testing_Results.csv",
        mime="text/csv"
    )

    st.warning(
        "All performance results are based on synthetic "
        "data generated using assumed risk relationships. "
        "They do not establish real-world fraud detection "
        "accuracy. Scenario expectations are illustrative "
        "and require independent validation."
    )

# ==========================================
# ABOUT THE SYSTEM
# ==========================================

elif page == "About the System":

    st.title("About FraudShield AI")

    st.markdown("""
    ### Project Overview

    FraudShield AI is an educational financial technology
    prototype designed around the Bahrain banking environment.

    ### Main Objectives

    - Identify potentially suspicious financial transactions.
    - Support fraud analysts with explainable risk assessments.
    - Reduce unnecessary disruption to legitimate customers.
    - Demonstrate responsible machine-learning applications.

    ### Technology

    - Python
    - Streamlit
    - Random Forest machine learning
    - Scikit-learn
    - Pandas and NumPy

    ### Risk Classification

    - **Low:** Below 40
    - **Medium:** 40 to below 70
    - **High:** 70 and above

    These thresholds are illustrative and have not been
    validated by a financial institution.

    ### Responsible AI and Privacy

    The system uses synthetic data and does not request
    personal customer information, card numbers or passwords.

    Fraud alerts are recommendations rather than final
    decisions. Human oversight remains necessary.

    Production deployment would require assessment against
    applicable Central Bank of Bahrain requirements and
    Bahrain's Personal Data Protection Law No. 30 of 2018.

    ### Limitations

    This prototype is not connected to real banking systems.
    Its performance has not been validated using actual
    Bahraini financial transactions.

    ### Academic Project

    BU7306 Financial Technology

    Bahrain Polytechnic
    """)

st.divider()
st.caption(
    "FraudShield AI | Bahrain Polytechnic | "
    "BU7306 Financial Technology | Educational Prototype"
)
