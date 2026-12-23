# Credit Card Fraud Detection Using Machine Learning

## 🚀 Live Demo

Try the deployed application here:

[Credit Card Fraud Detection - Live App](https://sureshambati074-credit-card-fraud-detection-app-iqqoms.streamlit.app/)


## Project Overview

Developed a machine learning-based system to identify potentially fraudulent credit card transactions.

The system uses transaction data to classify transactions as legitimate or fraudulent and provides predictions through a Streamlit web application.

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- TensorFlow (not used in this project)
- Matplotlib
- Seaborn
- SMOTE
- Streamlit
- Joblib

## Machine Learning Algorithms

- Logistic Regression
- Decision Tree
- Random Forest
- XGBoost

## Key Features

- Data preprocessing
- Exploratory Data Analysis
- Handling class imbalance using SMOTE
- Machine learning model training
- Model evaluation
- Individual transaction prediction
- Batch CSV prediction
- Downloadable prediction results
- Streamlit deployment

## Dataset

Credit Card Fraud Detection dataset from Kaggle:

https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud

Download `creditcard.csv` and place it inside the `dataset` folder.

## Project Structure

Credit_Card_Fraud_Detection/

- dataset/
- notebooks/
- models/
- app.py
- requirements.txt
- README.md

## Installation

Install the required packages:

pip install -r requirements.txt

## Run Application

streamlit run app.py

## Evaluation Metrics

- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC
- Confusion Matrix

## Future Enhancements

- Real-time fraud detection
- Model explainability
- Advanced anomaly detection
