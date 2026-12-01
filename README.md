# Diabetes Prediction with Machine Learning

<a href="https://faizarashid-ai.github.io/Diabetes-Prediction-ML/"><img src="assets/page_preview.png" alt="Preview of the interactive project page. Click to open it." width="100%"></a>

**[Open the interactive project page](https://faizarashid-ai.github.io/Diabetes-Prediction-ML/)** with the 3D results chart and a step-by-step view of how it works.


Classical machine learning models for predicting diabetes on two datasets, plus a Streamlit risk predictor that explains each prediction with SHAP. Based on the comparison in [this paper](https://link.springer.com/article/10.1007/s44174-023-00104-w).

> This is a learning project, not a medical tool. Its predictions must not be used for diagnosis.

## Contents

| File | What it does |
|---|---|
| `diabetes_prediction.ipynb` | Data analysis, cleaning, and seven classifiers on PIMA and Diabetes 2019, with MLflow tracking |
| `app/diabetes_risk_app.py` | Streamlit app: upload a CSV, train an XGBoost model, see the ROC curve and SHAP feature importance, and predict risk with sliders |
| `app/run_app_colab.ipynb` | Runs the app on Google Colab with a public ngrok link |

## Datasets

- **PIMA Indians Diabetes:** 768 patients, 8 clinical measurements (glucose, BMI, insulin, age and others)
- **Diabetes 2019:** lifestyle and health survey answers (sleep, physical activity, family history, blood pressure and others), cleaned with median imputation and one-hot encoding

Put `pima.csv` and `diabetes2019.csv` in a `data/` folder before running the notebook.

## Results

![Results](assets/results.png)

**PIMA, 10-fold cross-validation:**

| Model | Accuracy |
|---|---|
| Logistic Regression | 77.1% |
| SVM (linear) | 76.4% |
| Random Forest | 76.3% |
| Naive Bayes | 75.1% |
| Decision Tree | 71.0% |
| KNN | 69.9% |

**Diabetes 2019, held-out test set (before class balancing):**

| Model | Accuracy |
|---|---|
| Decision Tree | 95.8% |
| Random Forest | 95.1% |
| KNN | 91.6% |
| Logistic Regression | 89.5% |
| Linear Regression (thresholded) | 88.8% |
| SVM (linear) | 87.8% |
| Naive Bayes | 85.3% |

**Findings:**
- On PIMA, simple linear models are as good as or better than tree ensembles, and cross-validation gives a more reliable picture than a single split
- On Diabetes 2019, tree-based models clearly win because the survey features interact non-linearly
- The notebook also balances the classes with SMOTE (Random Forest then reaches 98.3%), but SMOTE is applied before the train/test split, so synthetic test-like samples leak into training and that number is optimistic. Applying SMOTE only to the training split is the correct next step

## Run the App

```bash
pip install streamlit pandas numpy scikit-learn xgboost shap matplotlib imbalanced-learn
streamlit run app/diabetes_risk_app.py
```

Upload a CSV with the PIMA columns (`Glucose`, `BMI`, `DiabetesPedigreeFunction`, `Age`, `BloodPressure`, `Insulin`, `Outcome`).
