# Job Change Prediction Using Machine Learning

## Project Overview
This project uses machine learning to predict whether an individual is likely to look for a new job based on demographic, educational, experience, and company-related information.

## Objective
To build and evaluate machine learning models that can identify employees who may be looking for a job change.

## Dataset
The dataset contains employee-related information, including:
- City development index
- Education and experience
- Company size and type
- Relevant experience
- Training hours

## Data Preparation
- Handled missing values
- Encoded categorical variables
- Scaled numerical features
- Used a stratified 80:20 train-validation split

## Models Evaluated
- Logistic Regression
- Random Forest
- Tuned Random Forest
- XGBoost
- Soft Voting Classifier
- Stacking Classifier

## Final Model
The Soft Voting Classifier was selected based on its validation performance.

**Validation results:**
- Accuracy: 79.41%
- Precision: 56.30%
- Recall: 77.70%
- F1-score: 65.29%
- ROC-AUC: 82.01%

## Tools and Technologies
Python, Pandas, NumPy, Matplotlib, Seaborn, Scikit-learn, XGBoost, Jupyter Notebook

## Project Outcome
The final model was used to generate job-change predictions and associated probabilities for the test dataset.

## Disclaimer
This project is for educational and portfolio purposes. Predictions are statistical estimates and should not be used as the sole basis for employment decisions.
