
import os
import streamlit as st
import pandas as pd
import numpy as np
import joblib

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix
)

# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="FraudGuard AI | Transaction Intelligence",
    page_icon="💳",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==========================================
# VERIFIED MODEL COMPARISON RESULTS
# ==========================================

comparison_data = {
    "Model": [
        "Logistic Regression",
        "Decision Tree",
        "Random Forest",
        "XGBoost"
    ],
    "Accuracy": [
        0.9741055440469084,
        0.9864997717776763,
        0.9985253326779256,
        0.9970682209192093
    ],
    "Precision": [
        0.057803468208092484,
        0.09723889555822329,
        0.5454545454545454,
        0.35564853556485354
    ],
    "Recall": [
        0.9183673469387755,
        0.826530612244898,
        0.8571428571428571,
        0.8673469387755102
    ],
    "F1 Score": [
        0.10876132930513595,
        0.17400644468313642,
        0.6666666666666666,
        0.5044510385756676
    ],
    "ROC-AUC": [
        0.9708434302252134,
        0.868879058376305,
        0.9810900408278111,
        0.9737645603401743
    ]
}

comparison_df = pd.DataFrame(comparison_data)

# ==========================================
# PROFESSIONAL UI DESIGN
# ==========================================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background-color: #F4F7FB;
}

[data-testid="stSidebar"] {
    background-color: #101D35;
}

[data-testid="stSidebar"] * {
    color: #FFFFFF !important;
}

[data-testid="stSidebar"] [data-testid="stRadio"] label {
    background: #192B49;
    padding: 12px;
    border-radius: 8px;
    margin-bottom: 6px;
}

.main-title {
    font-size: 32px;
    font-weight: 800;
    color: #142541;
    margin-bottom: 4px;
}

.subtitle {
    color: #68778D;
    font-size: 14px;
    margin-bottom: 25px;
}

.hero {
    background: linear-gradient(120deg, #142541, #203F65);
    padding: 30px;
    border-radius: 16px;
    color: white;
    margin-bottom: 25px;
}

.hero h1 {
    color: white;
    font-size: 30px;
    font-weight: 800;
}

.hero p {
    color: #D6E5F5;
    font-size: 15px;
}

.section-title {
    color: #142541;
    font-size: 21px;
    font-weight: 700;
    margin-top: 15px;
    margin-bottom: 12px;
}

div[data-testid="stMetric"] {
    background: white;
    border: 1px solid #E4EAF2;
    padding: 18px;
    border-radius: 12px;
    box-shadow: 0 2px 8px rgba(20, 37, 65, 0.04);
}

div[data-testid="stMetricLabel"] {
    color: #68778D;
}

div[data-testid="stMetricValue"] {
    color: #142541;
    font-weight: 700;
}

.stButton > button {
    background: #087F8C;
    color: white;
    border: none;
    border-radius: 8px;
    padding: 10px 22px;
    font-weight: 600;
    min-height: 44px;
}

.stButton > button:hover {
    background: #066B76;
    color: white;
    border: none;
}

.stDownloadButton > button {
    background: #142541;
    color: white;
    border-radius: 8px;
    border: none;
}

div[data-testid="stForm"] {
    background: white;
    padding: 20px;
    border: 1px solid #E4EAF2;
    border-radius: 12px;
}

hr {
    border-color: #E4EAF2;
}

.stMarkdown h3 {
    color: #142541 !important;
}

.stMarkdown p {
    color: #52627A !important;
}

[data-testid="stMetricLabel"] p {
    color: #68778D !important;
    opacity: 1 !important;
}

.hero p {
    color: #D6E5F5 !important;
}

.metric-card {
    background-color: #FFFFFF;
    padding: 18px 22px;
    border-radius: 12px;
    border: 1px solid #DCE3ED;
    margin-bottom: 12px;
}

.metric-card h4 {
    color: #142541 !important;
    margin: 0 0 8px 0;
    font-size: 18px;
}

.metric-card p {
    color: #52627A !important;
    margin: 0;
    font-size: 14px;
    line-height: 1.6;
}
</style>
""", unsafe_allow_html=True)

# ==========================================
# LOAD MODEL
# ==========================================

MODEL_PATH = "models/fraud_model.pkl"
SCALER_PATH = "models/scaler.pkl"

try:
    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    model_loaded = True
except Exception as e:
    model_loaded = False
    model_error = str(e)

required_columns = (
    ["Time"] +
    [f"V{i}" for i in range(1, 29)] +
    ["Amount"]
)

# ==========================================
# SIDEBAR NAVIGATION
# ==========================================

with st.sidebar:
    st.markdown("# 💳 FraudGuard AI")
    st.caption("TRANSACTION INTELLIGENCE PLATFORM")
    st.divider()

    page = st.radio(
        "NAVIGATION",
        [
            "Overview",
            "Single Prediction",
            "Batch Analysis",
            "Model Evaluation"
        ],
        label_visibility="visible"
    )

    st.divider()

    st.markdown("### Model Information")
    st.markdown("**Algorithm:** Random Forest")
    st.markdown("**Input Features:** 30")
    st.markdown("**Prediction:** Binary Classification")

    st.divider()
    st.caption("FraudGuard AI | Machine Learning Project")

# ==========================================
# MODEL STATUS
# ==========================================

if not model_loaded:
    st.error(
        "Unable to load the trained model or scaler. "
        "Please check your models folder."
    )
    st.code(model_error)
    st.stop()

# ==========================================
# OVERVIEW PAGE
# ==========================================

if page == "Overview":

    st.markdown("""
    <div class="hero">
        <h1>Credit Risk & Fraud Intelligence</h1>
        <p>
        An intelligent machine learning application designed
        to identify potentially fraudulent credit card transactions.
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown(
        '<div class="main-title">Dashboard Overview</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">Monitor transactions and access fraud detection tools.</div>',
        unsafe_allow_html=True
    )

    c1, c2, c3 = st.columns(3)

    c1.metric("Machine Learning Model", "Random Forest")
    c2.metric("Input Features", "30")
    c3.metric("Detection Type", "Binary Classification")

    st.markdown(
        '<div class="section-title">Platform Capabilities</div>',
        unsafe_allow_html=True
    )

    a, b = st.columns(2)

    with a:
        st.markdown("### 🔍 Single Transaction Analysis")
        st.write(
            "Enter transaction details and receive a model prediction "
            "with an estimated fraud probability."
        )

        st.markdown("### 📊 Model Evaluation")
        st.write(
            "Compare four machine learning algorithms using "
            "classification performance metrics."
        )

    with b:
        st.markdown("### 📁 Batch Transaction Analysis")
        st.write(
            "Upload a CSV file to analyze multiple transactions "
            "and download the prediction results."
        )

        st.markdown("### 🛡️ Fraud Intelligence")
        st.write(
            "Use machine learning predictions to help identify "
            "transactions that may require further investigation."
        )

    st.info(
        "Important: Predictions are generated by a trained machine "
        "learning model. They are not a guarantee that a transaction "
        "is safe or fraudulent."
    )

# ==========================================
# SINGLE TRANSACTION PREDICTION
# ==========================================

elif page == "Single Prediction":

    st.markdown(
        '<div class="main-title">Single Transaction Analysis</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">Analyze one credit card transaction using the trained model.</div>',
        unsafe_allow_html=True
    )

    st.info(
        "The model requires all 30 input features. V1–V28 are "
        "anonymized PCA-transformed features from the original dataset. "
        "Use valid transformed transaction values for meaningful predictions."
    )

    with st.form("single_prediction_form"):

        st.markdown("### Transaction Information")

        col1, col2 = st.columns(2)

        with col1:
            amount = st.number_input(
                "Transaction Amount",
                min_value=0.0,
                value=100.0,
                step=1.0
            )

        with col2:
            time = st.number_input(
                "Transaction Time (seconds)",
                min_value=0.0,
                value=0.0,
                step=1.0
            )

        st.markdown("### Advanced Transaction Features")

        features = {}

        with st.expander("Enter PCA Features (V1–V28)", expanded=True):

            feature_cols = st.columns(4)

            for i in range(1, 29):
                with feature_cols[(i - 1) % 4]:
                    features[f"V{i}"] = st.number_input(
                        f"V{i}",
                        value=0.0,
                        format="%.6f",
                        key=f"single_v{i}"
                    )

        submitted = st.form_submit_button(
            "Analyze Transaction",
            use_container_width=True
        )

    if submitted:

        try:
            input_data = pd.DataFrame([{
                "Time": time,
                **features,
                "Amount": amount
            }])

            input_data = input_data[required_columns]

            if not np.isfinite(input_data.to_numpy()).all():
                st.error("Please enter valid finite numeric values.")
            else:
                input_scaled = scaler.transform(input_data)

                prediction = model.predict(input_scaled)[0]
                probability = model.predict_proba(input_scaled)[0][1]

                st.divider()
                st.markdown("### Analysis Result")

                c1, c2 = st.columns(2)

                c1.metric(
                    "Estimated Fraud Probability",
                    f"{probability * 100:.2f}%"
                )

                c2.metric(
                    "Transaction Amount",
                    f"{amount:,.2f}"
                )

                if prediction == 1:
                    st.error(
                        "⚠️ Potential Fraudulent Transaction Detected"
                    )
                else:
                    st.success(
                        "✅ Transaction Classified as Legitimate"
                    )

                st.progress(float(probability))

                st.caption(
                    "The probability is the model's estimated fraud "
                    "score, not a guarantee of transaction safety."
                )

        except Exception as e:
            st.error(f"Prediction failed: {e}")

# ==========================================
# BATCH ANALYSIS
# ==========================================

elif page == "Batch Analysis":

    st.markdown(
        '<div class="main-title">Batch Transaction Analysis</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">Analyze multiple transactions through a CSV upload.</div>',
        unsafe_allow_html=True
    )

    st.markdown("### Upload Transaction Dataset")

    uploaded_file = st.file_uploader(
        "Choose a CSV file",
        type=["csv"],
        help="CSV must contain Time, V1–V28 and Amount."
    )

    if uploaded_file is not None:

        try:
            batch_df = pd.read_csv(uploaded_file)

            st.markdown("### Dataset Preview")

            col1, col2 = st.columns(2)
            col1.metric("Total Uploaded Rows", len(batch_df))
            col2.metric("Total Columns", len(batch_df.columns))

            st.dataframe(
                batch_df.head(10),
                use_container_width=True
            )

            if "Class" in batch_df.columns:
                batch_df = batch_df.drop(columns=["Class"])

            missing_columns = [
                col for col in required_columns
                if col not in batch_df.columns
            ]

            if missing_columns:
                st.error(
                    "Missing required columns: "
                    + ", ".join(missing_columns)
                )

            elif len(batch_df) == 0:
                st.warning("The uploaded CSV contains no transactions.")

            else:

                if st.button(
                    "Run Batch Prediction",
                    use_container_width=True
                ):

                    input_df = batch_df[required_columns].copy()

                    input_df = input_df.apply(
                        pd.to_numeric,
                        errors="coerce"
                    )

                    if input_df.isnull().any().any():
                        st.error(
                            "The dataset contains missing or "
                            "non-numeric values."
                        )

                    elif not np.isfinite(input_df.to_numpy()).all():
                        st.error(
                            "The dataset contains infinite values."
                        )

                    else:

                        try:
                            scaled_data = scaler.transform(input_df)

                            probabilities = model.predict_proba(
                                scaled_data
                            )[:, 1]

                            predictions = (
                                probabilities >= 0.5
                            ).astype(int)

                            result_df = batch_df.copy()

                            result_df["Fraud_Probability"] = (
                                probabilities * 100
                            ).round(2)

                            result_df["Prediction"] = [
                                "Fraud" if p == 1 else "Legitimate"
                                for p in predictions
                            ]

                            fraud_count = int(
                                (predictions == 1).sum()
                            )

                            legitimate_count = (
                                len(predictions) - fraud_count
                            )

                            st.success("Batch analysis completed!")

                            st.markdown("### Transaction Summary")

                            c1, c2, c3 = st.columns(3)

                            c1.metric(
                                "Total Transactions",
                                len(predictions)
                            )

                            c2.metric(
                                "Potential Fraud",
                                fraud_count
                            )

                            c3.metric(
                                "Legitimate",
                                legitimate_count
                            )

                            st.markdown("### Prediction Results")

                            st.dataframe(
                                result_df,
                                use_container_width=True
                            )

                            csv_output = result_df.to_csv(
                                index=False
                            ).encode("utf-8")

                            st.download_button(
                                "⬇️ Download Prediction Report",
                                data=csv_output,
                                file_name="fraud_detection_results.csv",
                                mime="text/csv",
                                use_container_width=True
                            )

                        except Exception as e:
                            st.error(f"Batch prediction failed: {e}")

        except Exception as e:
            st.error(f"Unable to read the uploaded CSV: {e}")

# ==========================================
# MODEL EVALUATION
# ==========================================

elif page == "Model Evaluation":

    st.markdown(
        '<div class="main-title">Model Performance & Evaluation</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">Comparison of four machine learning models for credit card fraud detection.</div>',
        unsafe_allow_html=True
    )

    # BEST MODEL SUMMARY

    st.markdown("### Best Performing Model")

    c1, c2, c3 = st.columns(3)

    c1.metric("Selected Model", "Random Forest")
    c2.metric("Accuracy", "99.85%")
    c3.metric("F1 Score", "66.67%")

    st.success(
        "Random Forest achieved the highest accuracy, precision, "
        "F1-score and ROC-AUC among the four evaluated models. "
        "Logistic Regression achieved the highest recall."
    )

    # MODEL COMPARISON

    st.markdown("### Model Comparison")

    display_df = comparison_df.copy()

    metric_columns = [
        "Accuracy",
        "Precision",
        "Recall",
        "F1 Score",
        "ROC-AUC"
    ]

    for column in metric_columns:
        display_df[column] = (
            display_df[column] * 100
        ).map(lambda x: f"{x:.2f}%")

    st.dataframe(
        display_df,
        use_container_width=True,
        hide_index=True
    )

    st.caption(
        "All values are percentages. These are the recorded "
        "four-model comparison results supplied for this project."
    )

    # RANDOM FOREST METRICS

    st.markdown("### Random Forest Performance")

    rf = comparison_df[
        comparison_df["Model"] == "Random Forest"
    ].iloc[0]

    c1, c2, c3 = st.columns(3)

    c1.metric("Accuracy", f"{rf['Accuracy'] * 100:.2f}%")
    c2.metric("Precision", f"{rf['Precision'] * 100:.2f}%")
    c3.metric("Recall", f"{rf['Recall'] * 100:.2f}%")

    c4, c5 = st.columns(2)

    c4.metric("F1 Score", f"{rf['F1 Score'] * 100:.2f}%")
    c5.metric("ROC-AUC", f"{rf['ROC-AUC'] * 100:.2f}%")

    # METRIC EXPLANATIONS

    st.divider()
    st.markdown("### Understanding Evaluation Metrics")

    st.markdown("""
    <div class="metric-card">
        <h4>1. Accuracy</h4>
        <p>Percentage of all transactions that the model classified correctly.</p>
    </div>

    <div class="metric-card">
        <h4>2. Precision</h4>
        <p>Of all transactions predicted as fraud, how many were actually fraudulent.</p>
    </div>

    <div class="metric-card">
        <h4>3. Recall</h4>
        <p>Of all actual fraudulent transactions, how many the model successfully detected.</p>
    </div>

    <div class="metric-card">
        <h4>4. F1 Score</h4>
        <p>The harmonic mean of precision and recall. It balances both metrics.</p>
    </div>

    <div class="metric-card">
        <h4>5. ROC-AUC</h4>
        <p>Measures how well the model distinguishes fraudulent transactions from legitimate ones across different classification thresholds.</p>
    </div>
    """, unsafe_allow_html=True)

    st.warning(
        "Credit card fraud datasets are highly imbalanced. "
        "Accuracy alone is not sufficient to judge model performance. "
        "Precision, recall and F1-score are also important."
    )

    # LIVE TEST DATASET EVALUATION

    st.divider()

    st.markdown("### Live Evaluation on Test Dataset")

    st.caption(
        "This section evaluates the currently loaded Random Forest "
        "model using dataset/test_data.csv, if that file is available."
    )

    test_file = "dataset/test_data.csv"

    if not os.path.exists(test_file):

        st.info(
            "Test dataset not found. The recorded model comparison "
            "metrics above remain available. Single and batch "
            "predictions can still work."
        )

    else:

        if st.button(
            "Evaluate Loaded Random Forest Model",
            use_container_width=True
        ):

            try:
                test_df = pd.read_csv(test_file)

                if "Class" not in test_df.columns:
                    st.error(
                        "The test dataset must contain a Class column."
                    )

                else:

                    missing_columns = [
                        col for col in required_columns
                        if col not in test_df.columns
                    ]

                    if missing_columns:
                        st.error(
                            "Missing model features: "
                            + ", ".join(missing_columns)
                        )

                    else:

                        X_eval = test_df[required_columns].copy()

                        X_eval = X_eval.apply(
                            pd.to_numeric,
                            errors="raise"
                        )

                        y_actual = pd.to_numeric(
                            test_df["Class"],
                            errors="raise"
                        )

                        if not np.isfinite(X_eval.to_numpy()).all():
                            st.error(
                                "Test dataset contains missing or "
                                "infinite feature values."
                            )

                        elif y_actual.isnull().any() or not y_actual.isin([0, 1]).all():
                            st.error(
                                "Class must contain only valid 0 and 1 labels."
                            )

                        elif y_actual.nunique() < 2:
                            st.error(
                                "The test dataset must contain both "
                                "legitimate and fraudulent classes."
                            )

                        else:

                            X_eval_scaled = scaler.transform(X_eval)

                            y_pred = model.predict(X_eval_scaled)
                            y_prob = model.predict_proba(
                                X_eval_scaled
                            )[:, 1]

                            accuracy = accuracy_score(
                                y_actual, y_pred
                            )

                            precision = precision_score(
                                y_actual,
                                y_pred,
                                zero_division=0
                            )

                            recall = recall_score(
                                y_actual,
                                y_pred,
                                zero_division=0
                            )

                            f1 = f1_score(
                                y_actual,
                                y_pred,
                                zero_division=0
                            )

                            auc = roc_auc_score(
                                y_actual,
                                y_prob
                            )

                            st.success(
                                "Live model evaluation completed!"
                            )

                            st.markdown(
                                "### Current Random Forest Test Results"
                            )

                            c1, c2, c3 = st.columns(3)

                            c1.metric(
                                "Accuracy",
                                f"{accuracy * 100:.2f}%"
                            )

                            c2.metric(
                                "Precision",
                                f"{precision * 100:.2f}%"
                            )

                            c3.metric(
                                "Recall",
                                f"{recall * 100:.2f}%"
                            )

                            c4, c5 = st.columns(2)

                            c4.metric(
                                "F1 Score",
                                f"{f1 * 100:.2f}%"
                            )

                            c5.metric(
                                "ROC-AUC",
                                f"{auc * 100:.2f}%"
                            )

                            st.markdown("### Confusion Matrix")

                            cm = confusion_matrix(
                                y_actual,
                                y_pred,
                                labels=[0, 1]
                            )

                            cm_df = pd.DataFrame(
                                cm,
                                index=[
                                    "Actual Legitimate",
                                    "Actual Fraud"
                                ],
                                columns=[
                                    "Predicted Legitimate",
                                    "Predicted Fraud"
                                ]
                            )

                            st.dataframe(
                                cm_df,
                                use_container_width=True
                            )

                            st.caption(
                                "Confusion matrix values show the "
                                "number of transactions in each "
                                "actual and predicted class."
                            )

            except Exception as e:
                st.error(f"Evaluation failed: {e}")
