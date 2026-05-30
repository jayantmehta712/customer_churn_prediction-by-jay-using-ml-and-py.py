# Customer Churn Prediction

A machine learning project built in Python that predicts whether a customer is likely to churn. The pipeline covers data preprocessing, model training with multiple classifiers, evaluation, and inference on new customer records.

---

## Overview

Customer churn prediction helps businesses identify at-risk customers before they leave. This project trains and compares two classification models — Logistic Regression and Random Forest — on a labelled customer dataset, then saves the best model for future inference.

---

## Repository Structure

```
customer_churn_prediction-by-jay-using-ml-and-py.py/
└── customer_churn_prediction by jay using ml and py.py   # Main Python script
```

---

## Features

- **Data Loading** — Reads customer data from a CSV file
- **Preprocessing** — Label encodes categorical columns, scales features with StandardScaler, handles missing values
- **Model Training** — Trains Logistic Regression and Random Forest classifiers with an 80/20 train-test split
- **Evaluation** — Outputs confusion matrix, classification report, and ROC-AUC score for each model
- **Model Persistence** — Saves the trained model and scaler as `.pkl` files using `pickle`
- **Inference** — Predicts churn probability for a new customer given a feature dictionary

---

## Requirements

- Python 3.7+
- pandas
- numpy
- scikit-learn
- matplotlib
- seaborn

Install dependencies with:

```bash
pip install pandas numpy scikit-learn matplotlib seaborn
```

---

## Getting Started

### 1. Prepare your dataset

Place your CSV file in the project directory. The file should contain a `Churn` column as the target variable (or update `target_col` accordingly). A `customerID` column, if present, is automatically dropped.

### 2. Run the script

```bash
python "customer_churn_prediction by jay using ml and py.py"
```

Update the data file path in the `__main__` block:

```python
df = load_data('customer_churn_data.csv')  # replace with your actual file path
```

### 3. Output

The script prints evaluation metrics for both models and saves the Random Forest model and scaler:

```
churn_model.pkl
scaler.pkl
```

---

## Usage

### Training

```python
df = load_data('your_data.csv')
X, y, scaler, feature_list = preprocess_data(df, target_col='Churn')
models = train_models(X, y)
save_model(models['RandomForest'], scaler)
```

### Predicting a New Customer

```python
model, scaler = load_model_and_scaler()

new_customer = {
    'Gender': 1,       # encoded value
    'Age': 35,
    'Tenure': 5,
    'Balance': 50000,
    # ... add all required features
}

prediction, probability = predict_new(model, scaler, new_customer, feature_list)
print("Prediction (1 = churn, 0 = stay):", prediction)
print("Churn Probability:", probability)
```

---

## Models Used

| Model                | Notes                                          |
|----------------------|------------------------------------------------|
| Logistic Regression  | Baseline linear classifier, max_iter=1000      |
| Random Forest        | Ensemble classifier, 100 estimators            |

---

## Evaluation Metrics

Each model is assessed using:

- Confusion Matrix
- Classification Report (Precision, Recall, F1-Score)
- ROC-AUC Score

---

## Author

**Jayant Mehta**  
[![LinkedIn](https://img.shields.io/badge/LinkedIn-0077B5?style=for-the-badge&logo=linkedin&logoColor=white)](https://www.linkedin.com/in/jayant-mehta-b2752a302/)

---
