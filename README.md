# Customer-Churn-Prediction

# Customer Churn Prediction

I'm a B.Tech CSE (AI & ML) student, and this is my first end-to-end machine learning project. I'm building it step by step while learning each part properly, instead of copying a tutorial.

## What problem am I solving?

Telecom companies lose customers all the time, and keeping an old customer is usually cheaper than finding a new one. If a company knew which customers were likely to leave, it could reach out to them before they go.

So the goal is simple: **given a customer's details, predict whether they will churn (leave) or not.**

This is a binary classification problem. The answer is either Yes or No.

## Dataset

I'm using the IBM Telco Customer Churn dataset from Kaggle:
https://www.kaggle.com/datasets/blastchar/telco-customer-churn

Each row is one customer. The columns include things like tenure, contract type, monthly charges and which services they use. The column I'm trying to predict is `Churn`.

The raw CSV is in the `data/` folder. I never edit it directly. All cleaning is done in code.

## What I plan to do

- [x] Set up the repo and add the dataset
- [ ] Load and understand the data
- [ ] Clean the data
- [ ] Exploratory data analysis (EDA) with charts
- [ ] Feature engineering and preprocessing
- [ ] Train three models: Logistic Regression, Decision Tree, Random Forest
- [ ] Compare them with proper metrics (not just accuracy)
- [ ] Save the best model
- [ ] Build a small Streamlit app
- [ ] Write up what I learned and what the model can't do

I'll tick these off as I finish them.

## Tools

Python, NumPy, Pandas, Matplotlib, Seaborn, scikit-learn, Streamlit, Google Colab and Git/GitHub.

## Folder structure

```
Customer-Churn-Prediction/
├── data/        raw dataset
├── notebooks/   Colab/Jupyter notebooks
├── notes/       my own revision notes
└── README.md
```

More folders (like `models/` and `app.py`) will be added when I get to those steps.

## What I'm learning along the way

I'm keeping notes as I go, starting with NumPy (see `notes/numpy_notes.md`). I'm writing them in my own words so I can actually explain things in an interview later.

## Results

Nothing yet, because I haven't trained any models. I'll add real numbers here once I have them, along with what worked, what didn't, and what the limitations are.

## About me

I'm Gyanvi Dwivedi, a B.Tech CSE (AI & ML) student.
