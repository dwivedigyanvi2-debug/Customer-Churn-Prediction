# Customer Churn Prediction

An end-to-end machine learning project that predicts whether a telecom customer is likely to churn (leave the service). I built it as my first full ML project, from raw data to a deployed web app.

**Live demo:** https://customer-churn-prediction-pnfv7zcax9kb7valpawcow.streamlit.app/

![App screenshot]
<img width="636" height="904" alt="image" src="https://github.com/user-attachments/assets/9319d6b6-c4e8-49b7-b987-7a6c9c228642" />


## Problem

Keeping an existing customer is usually cheaper than finding a new one. If a company can spot customers who are likely to leave, it can reach out before they go. This is a binary classification problem: Churn = Yes / No.

## Dataset

IBM Telco Customer Churn dataset from Kaggle:
https://www.kaggle.com/datasets/blastchar/telco-customer-churn

7,043 customers and 20 features after dropping the ID column. About 26.5% of customers churned, so the classes are imbalanced.

## What I did

1. **Cleaning:** `TotalCharges` was stored as text. Converting it exposed 11 blank values. All 11 customers had tenure 0 and had not churned (new customers with no bill yet), so I filled them with 0. I dropped `customerID` because it carries no pattern. I found 22 duplicate rows, but they looked like different customers with similar simple plans, so I kept them.
2. **EDA:** I explored churn against contract type, tenure, monthly charges and internet service, and checked correlations.
3. **Preprocessing:** One-hot encoding for categorical columns and standard scaling for numeric ones, combined in a scikit-learn `ColumnTransformer` and `Pipeline`. I split the data (80/20, stratified) before fitting the preprocessor, so no test-set information leaked into training.
4. **Modeling:** Logistic Regression, Decision Tree and Random Forest, all with `class_weight="balanced"`.
5. **Deployment:** Saved the best pipeline with joblib and built a Streamlit app.

## Key findings from EDA

- Month-to-month customers churned at 42.70%, one-year at 11.26% and two-year at 2.83%.
- Churn is highest in the first few months. Tenure has the strongest correlation with churn (-0.35) among numeric columns.
- Churned customers paid more per month (median 79.6 vs 64.4).
- Fiber optic customers churned at 41.8%, compared with 18.9% for DSL and 7.4% with no internet.
- These are associations, not proof of cause.

## Results

Test set: 1,409 customers.

| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| Logistic Regression | 0.738 | 0.504 | 0.783 | 0.614 |
| Decision Tree (max_depth=5) | 0.754 | 0.526 | 0.757 | 0.621 |
| Random Forest | 0.759 | 0.532 | 0.762 | 0.626 |

A model that always predicts "No churn" would score about 0.735 accuracy, so I focused on recall and F1 instead of accuracy. Without class weighting, my first Logistic Regression had 0.806 accuracy but caught only about 56% of churners. Weighting classes lowered accuracy and raised recall to about 78%.

I chose Random Forest because it had the highest F1, but the three models are very close, and I used a single train/test split without cross-validation, so the differences may not be meaningful.

## Limitations

- The dataset has no columns for network speed, discounts, complaints or competitor offers, so the model cannot capture those reasons for churn.
- Precision is about 0.53, so roughly half of the customers flagged as churners would not actually leave.
- Only one train/test split was used. No cross-validation or hyperparameter tuning was done.
- In the app, `TotalCharges` is estimated as tenure x monthly charges, since users would not know it.

## Project structure

```
Customer-Churn-Prediction/
├── data/            raw dataset
├── notebooks/       01_data_exploration.ipynb, 02_preprocessing_and_modeling.ipynb
├── models/          saved model (churn_model.joblib)
├── screenshots/     app screenshot
├── app.py           Streamlit app
└── requirements.txt
```

## Run locally

```
pip install -r requirements.txt
streamlit run app.py
```

## Tools

Python, Pandas, NumPy, Matplotlib, Seaborn, scikit-learn, Streamlit, joblib, Google Colab, Git/GitHub.

## Next steps

Cross-validation, hyperparameter tuning, adjusting the decision threshold, and trying gradient boosting.

## About me
Gyanvi, B.Tech CSE (AI & ML) student. GitHub: dwivedigyanvi2-debug

