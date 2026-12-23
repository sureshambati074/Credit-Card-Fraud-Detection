
import streamlit as st
import pandas as pd
import numpy as np
import joblib

# Load trained model and scaler
model = joblib.load("models/fraud_model.pkl")
scaler = joblib.load("models/scaler.pkl")

st.set_page_config(
    page_title="Credit Card Fraud Detection",
    page_icon="💳",
    layout="wide"
)

st.title("💳 Credit Card Fraud Detection System")
st.write("Enter transaction details to predict whether a transaction is potentially fraudulent.")

st.info("This application uses a trained Random Forest model.")

# Transaction inputs
st.subheader("Transaction Details")

amount = st.number_input(
    "Transaction Amount",
    min_value=0.0,
    value=100.0
)

time = st.number_input(
    "Transaction Time (seconds)",
    min_value=0.0,
    value=0.0
)

st.subheader("Transaction Features")

features = {}

for i in range(1, 29):
    features[f"V{i}"] = st.number_input(
        f"V{i}",
        value=0.0,
        format="%.6f"
    )

if st.button("Check Transaction"):

    input_data = pd.DataFrame([{
        "Time": time,
        **features,
        "Amount": amount
    }])

    # Ensure original training feature order
    input_data = input_data[
        ["Time"] +
        [f"V{i}" for i in range(1, 29)] +
        ["Amount"]
    ]

    # Scale input
    input_scaled = scaler.transform(input_data)

    # Prediction
    prediction = model.predict(input_scaled)[0]
    probability = model.predict_proba(input_scaled)[0][1]

    st.subheader("Prediction Result")

    st.metric(
        "Fraud Probability",
        f"{probability * 100:.2f}%"
    )

    if prediction == 1:
        st.error("⚠️ Potential Fraudulent Transaction Detected")
    else:
        st.success("✅ Transaction Classified as Legitimate")

    st.caption(
        "This is a model prediction, not a guarantee that a transaction is safe."
    )

# ==========================================
# BATCH FRAUD DETECTION USING CSV
# ==========================================

st.divider()

st.header("📂 Batch Fraud Detection")
st.write("Upload a CSV file to predict multiple transactions.")

uploaded_file = st.file_uploader(
    "Upload transaction CSV",
    type=["csv"]
)

if uploaded_file is not None:

    batch_df = pd.read_csv(uploaded_file)

    st.subheader("Uploaded Dataset")
    st.write("Total transactions:", len(batch_df))
    st.dataframe(batch_df.head())

    # Expected model features
    required_columns = (
        ["Time"] +
        [f"V{i}" for i in range(1, 29)] +
        ["Amount"]
    )

    # Remove target column if present
    if "Class" in batch_df.columns:
        batch_df = batch_df.drop(columns=["Class"])

    # Validate required columns
    missing_columns = [
        col for col in required_columns
        if col not in batch_df.columns
    ]

    if missing_columns:

        st.error(
            "Missing columns: " + ", ".join(missing_columns)
        )

    else:

        if st.button("Predict All Transactions"):

            try:
                # Select features in correct order
                input_df = batch_df[required_columns].copy()

                # Convert features to numeric values
                input_df = input_df.apply(
                    pd.to_numeric,
                    errors="raise"
                )

                # Check missing values
                if not np.isfinite(input_df.to_numpy()).all():

                    st.error(
                        "Your CSV contains missing or infinite values. "
                        "Please clean the dataset first."
                    )

                else:

                    # Scale the input data
                    scaled_data = scaler.transform(input_df)

                    # Predict fraud probabilities
                    probabilities = model.predict_proba(
                        scaled_data
                    )[:, 1]

                    # Classify using threshold 0.5
                    predictions = (
                        probabilities >= 0.5
                    ).astype(int)

                    # Create result dataset
                    result_df = batch_df.copy()

                    result_df["Fraud_Probability"] = (
                        probabilities * 100
                    ).round(2)

                    result_df["Prediction"] = [
                        "Fraud" if p == 1 else "Legitimate"
                        for p in predictions
                    ]

                    st.success("Batch prediction completed!")

                    # Display summary
                    fraud_count = int(
                        (predictions == 1).sum()
                    )

                    legitimate_count = (
                        len(predictions) - fraud_count
                    )

                    col1, col2, col3 = st.columns(3)

                    col1.metric(
                        "Total Transactions",
                        len(predictions)
                    )

                    col2.metric(
                        "Potential Fraud",
                        fraud_count
                    )

                    col3.metric(
                        "Legitimate",
                        legitimate_count
                    )

                    # Display predictions
                    st.subheader("Prediction Results")
                    st.dataframe(result_df)

                    # Download results
                    csv_output = result_df.to_csv(
                        index=False
                    ).encode("utf-8")

                    st.download_button(
                        label="Download Prediction Results",
                        data=csv_output,
                        file_name="fraud_detection_results.csv",
                        mime="text/csv"
                    )

            except Exception as e:
                st.error(f"Prediction failed: {e}")

# ==========================================
# MODEL EVALUATION DASHBOARD
# ==========================================


# ==========================================
# MODEL EVALUATION DASHBOARD
# ==========================================

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix
)

st.divider()
st.header("📊 Model Evaluation Dashboard")

if st.button("Evaluate Model"):

    import os

    test_file = "dataset/test_data.csv"

    if not os.path.exists(test_file):
        st.warning(
            "Evaluation dataset is not available. "
            "The prediction application is working, but "
            "model evaluation requires a test dataset."
        )

    else:
        try:
            test_df = pd.read_csv(test_file)

            X_eval = test_df.drop("Class", axis=1)
            y_actual = test_df["Class"]

            X_eval_scaled = scaler.transform(X_eval)

            y_eval_pred = model.predict(X_eval_scaled)
            y_eval_prob = model.predict_proba(X_eval_scaled)[:, 1]

            accuracy = accuracy_score(y_actual, y_eval_pred)
            precision = precision_score(
                y_actual, y_eval_pred, zero_division=0
            )
            recall = recall_score(
                y_actual, y_eval_pred, zero_division=0
            )
            f1 = f1_score(
                y_actual, y_eval_pred, zero_division=0
            )
            auc = roc_auc_score(y_actual, y_eval_prob)

            c1, c2, c3 = st.columns(3)

            c1.metric("Accuracy", f"{accuracy:.4f}")
            c2.metric("Precision", f"{precision:.4f}")
            c3.metric("Recall", f"{recall:.4f}")

            c4, c5 = st.columns(2)

            c4.metric("F1 Score", f"{f1:.4f}")
            c5.metric("ROC-AUC", f"{auc:.4f}")

            st.subheader("Confusion Matrix")

            cm = confusion_matrix(y_actual, y_eval_pred)

            st.write(
                pd.DataFrame(
                    cm,
                    index=["Actual Legitimate", "Actual Fraud"],
                    columns=["Predicted Legitimate", "Predicted Fraud"]
                )
            )

            st.success("Model evaluation completed!")

        except Exception as e:
            st.error(f"Evaluation failed: {e}")
