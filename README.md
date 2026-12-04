# Employee Job Change Prediction Using Machine Learning

A machine learning project that predicts whether an individual is likely to seek a job change based on demographic, educational, professional experience, and company-related information.

The project includes exploratory data analysis, data preprocessing, model development, model comparison, experimentation, and an interactive Streamlit application for making predictions.

## Project Overview

Employee turnover can create significant costs for organizations. Identifying employees who may be considering a job change can help organizations better understand workforce trends and plan appropriate retention initiatives.

The objective of this project is to build a classification model that predicts an individual's likelihood of looking for a new job.

**Final model:** Soft Voting Classifier combining Random Forest and XGBoost.

## Dataset

The project uses the HR Analytics Job Change dataset.

- `aug_train.csv`: Training dataset containing 19,158 records.
- `aug_test.csv`: Test dataset containing 2,129 records without target labels.

The dataset includes features such as:

- City development index
- Gender
- Relevant experience
- Education level and major discipline
- Years of experience
- Company size and company type
- Previous job-change history
- Training hours

**Target variable:**
- `0` – Not looking for a job change
- `1` – Looking for a job change

## Project Workflow

1. Exploratory Data Analysis (EDA)
2. Missing-value analysis and treatment
3. Numerical feature scaling
4. Categorical feature encoding
5. Stratified train-validation split
6. Model training and evaluation
7. Hyperparameter tuning and experimentation
8. Final model selection
9. Prediction generation on the test dataset
10. Interactive deployment using Streamlit

## Data Preprocessing

The preprocessing pipeline includes:

- Median imputation for numerical features
- Standard scaling of numerical features
- Constant-value imputation for categorical features
- One-hot encoding of categorical variables
- Removal of the non-predictive enrollee ID column

A stratified 80:20 train-validation split was used to preserve the target-class distribution.

## Models Evaluated

The following classification models were developed and compared:

- Logistic Regression
- Random Forest
- Tuned Random Forest
- XGBoost
- Soft Voting Classifier
- Stacking Classifier

Additional experiments included:
- Feature engineering
- Class-weight adjustments
- SMOTENC oversampling
- Classification threshold analysis

The Soft Voting Classifier was selected based on its overall validation performance.

## Final Model Performance

The final model was evaluated on the held-out validation dataset.

| Metric | Score |
|---|---:|
| Accuracy | 79.41% |
| Precision | 56.30% |
| Recall | 77.70% |
| F1-score | 65.29% |
| ROC-AUC | 82.01% |
| PR-AUC | 55.70% |

### Model Interpretation

- **Recall of 77.70%:** The model identifies approximately 78% of individuals who are looking for a job change.
- **Precision of 56.30%:** Of the individuals predicted to be looking for a job change, approximately 56% belong to the positive class.
- **ROC-AUC of 82.01%:** The model demonstrates a good ability to distinguish between the two target classes.

The classification threshold of 0.50 was selected based on validation F1-score performance.

## Streamlit Application

🚀 **Try the live application:** [Talent Insight – Employee Job Change Predictor](https://job-change-prediction-ml-m5e6vzgkpetzxqzyok7and.streamlit.app/)


### Application Screenshots

**1. Employee Information Input Form**

![Employee Information Input Form](screenshots/app_interface.png)

**2. Job Change Prediction Results**

![Job Change Prediction Results](screenshots/prediction_result.png)


The project includes an interactive web application built with Streamlit.

The application allows users to enter employee-related information and receive:

- Predicted job-change status
- Estimated probability of job change
- Prediction results through an interactive interface

### Run the Application Locally

**1. Clone the repository**

```bash
git clone https://github.com/neelhire/job-change-prediction-ml.git
cd job-change-prediction-ml
```

**2. Create and activate a virtual environment**

```bash
python -m venv venv
```

Windows:

```bash
venv\Scripts\activate
```

**3. Install dependencies**

```bash
pip install -r requirements.txt
```

**4. Run the Streamlit application**

```bash
streamlit run app/app.py
```

The application will open in your browser, usually at:

`http://localhost:8501`

**Note:** The trained model is stored using Git LFS. Make sure Git LFS is installed and the model file has been downloaded when cloning the repository.

## Project Structure

```text
job-change-prediction-ml/
│
├── app/
│   └── app.py
│
├── aug_train.csv
├── aug_test.csv
├── job_change_prediction_model.pkl
├── job_change_predictions.csv
├── ml_job_change_prediction.ipynb
├── requirements.txt
├── .gitattributes
├── .gitignore
└── README.md
```

## Prediction Output

The trained pipeline was used to generate predictions for all 2,129 records in the test dataset.

The output file `job_change_predictions.csv` contains:

- `enrollee_id`
- `predicted_target`
- `probability_of_job_change`

The prediction probabilities represent the model's estimated likelihood of the positive class.

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- XGBoost
- Matplotlib
- Seaborn
- Jupyter Notebook
- Streamlit
- Git and Git LFS

## Key Learnings

- Exploratory data analysis and feature understanding
- Handling missing values and categorical variables
- Building end-to-end machine learning pipelines
- Training and comparing classification models
- Evaluating imbalanced classification problems
- Experimenting with class weights and oversampling
- Model selection using multiple evaluation metrics
- Saving and deploying a trained ML pipeline
- Building an interactive Streamlit application

## Disclaimer

This project is intended for educational and portfolio purposes only.

The model produces statistical predictions and should not be used as the sole basis for employment, hiring, promotion, or other workforce-related decisions. Predictions may contain errors and should be interpreted responsibly.

## Author

**Neel Hire**

GitHub: [@neelhire](https://github.com/neelhire)