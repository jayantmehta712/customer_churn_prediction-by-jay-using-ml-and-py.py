# Customer Churn Prediction

A Python machine learning project that predicts whether a customer is likely to churn.

## Overview

Customer churn prediction helps businesses identify at-risk customers before they leave. This repository trains and compares Logistic Regression and Random Forest classifiers, reports evaluation metrics, and saves the best model.

The project is runnable immediately because it can generate demo customer data when no CSV is provided.

## Features

- Loads customer data from CSV or generated demo data.
- Handles numeric and categorical features with a scikit-learn preprocessing pipeline.
- Trains Logistic Regression and Random Forest models.
- Uses `class_weight="balanced"` to improve churn-class handling.
- Prints confusion matrix, classification report, and ROC-AUC score.
- Saves the trained Random Forest pipeline to `churn_model.pkl`.

## Repository Structure

```text
customer_churn_prediction-by-jay-using-ml-and-py.py/
  customer_churn_prediction.py
  requirements.txt
  README.md
```

## Requirements

```bash
pip install -r requirements.txt
```

## Run With Demo Data

```bash
python customer_churn_prediction.py
```

## Run With Your Own Dataset

```bash
python customer_churn_prediction.py --data customer_churn_data.csv
```

Your CSV must include a `Churn` target column. A value of `1` means the customer churned, and `0` means the customer stayed.

## Interview Talking Points

- Built a reusable ML pipeline for mixed numeric and categorical customer data.
- Compared baseline and ensemble classifiers.
- Evaluated with churn-relevant metrics including precision, recall, F1-score, confusion matrix, and ROC-AUC.
- Made the project easy to run without external datasets by adding demo-data generation.
