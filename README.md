# Diabetes Prediction Using Machine Learning

## Project Overview
This project uses Machine Learning to predict the likelihood of diabetes based on medical measurements such as glucose level, blood pressure, BMI, insulin, age, and other health-related features.

The project uses Python and Scikit-learn to perform data preprocessing, train a Logistic Regression model, and evaluate its performance.

**Note:** This is an educational project and is not intended for medical diagnosis.

## Technologies Used
- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Streamlit (planned for the web interface)

## Project Structure

```text
Diabetes_prediction/
│
├── data/
│   ├── diabetes.csv
│   └── diabetes_cleaned.csv
│
├── explore_data.py
├── clean_data.py
├── train_model.py
├── app.py
├── requirements.txt
├── README.md
└── .gitignore
```

## Work Completed

### 1. Data Exploration
- Loaded and explored the dataset using Pandas.
- Examined dataset shape, columns, and statistical summaries.
- Checked missing values and invalid zero values.
- Examined outcome distribution.
- Identified and investigated duplicate records.

### 2. Data Cleaning
- Removed exact duplicate records.
- Replaced invalid zero measurements in selected medical features with NaN.
- Used median imputation to handle missing values.

### 3. Data Preprocessing
- Separated input features (X) and target variable (y).
- Split the dataset into training and testing sets.
- Used stratified splitting to preserve class proportions.
- Applied SimpleImputer with the median strategy.
- Applied StandardScaler for feature scaling.

### 4. Model Development
- Implemented Logistic Regression using Scikit-learn.
- Trained the model using training data.
- Generated predictions using `predict()`.
- Generated prediction probabilities using `predict_proba()`.

### 5. Model Evaluation
Evaluated the initial model using:
- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix

Also experimented with a classification threshold of 0.4 to understand the trade-off between precision and recall.

## Initial Model Results

**Logistic Regression — Default Threshold (0.5)**

| Metric | Class 1 (Diabetes) |
|---|---:|
| Precision | 0.72 |
| Recall | 0.51 |
| F1-score | 0.60 |

- Accuracy: 76.51%
- True Positives: 26
- True Negatives: 88
- False Positives: 10
- False Negatives: 25

These results are from the initial train-test split, before introducing a separate validation set.

## Current Progress

- [x] Dataset exploration
- [x] Duplicate removal
- [x] Missing-value handling
- [x] Train-test splitting
- [x] Feature scaling
- [x] Logistic Regression training
- [x] Initial model evaluation
- [x] Threshold experimentation
- [ ] Validation-based threshold tuning
- [ ] Final model evaluation
- [ ] Model serialization
- [ ] Streamlit web application
- [ ] Deployment

## Future Improvements
- Introduce a separate validation dataset.
- Experiment with different classification thresholds.
- Compare Logistic Regression with other classification algorithms.
- Improve model evaluation.
- Build an interactive Streamlit application.
- Deploy the application.

## Disclaimer
This project is developed for educational purposes only. Its predictions are not clinically validated and should not be used for medical diagnosis or treatment decisions.
