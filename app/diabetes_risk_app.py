import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, roc_auc_score, roc_curve
from imblearn.over_sampling import SMOTE
import xgboost as xgb
import shap
import matplotlib.pyplot as plt

st.title("Simple Diabetes Risk Predictor with SHAP Explanation")

uploaded_file = st.sidebar.file_uploader("Upload your CSV dataset", type=["csv"])

if uploaded_file:
    df = pd.read_csv(uploaded_file)

    features = ['Glucose','BMI','DiabetesPedigreeFunction','Age', 'BloodPressure', 'Insulin']
    target = 'Outcome'

    # Fill missing values
    #for col in features:
        #if df[col].dtype == 'object':
            #df[col].fillna(df[col].mode()[0], inplace=True)
        #else:
            #df[col].fillna(df[col].median(), inplace=True)

    # Ensure target is numeric 0/1
    df[target] = df[target].astype(int)

    X = df[features]
    y = df[target]

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)

    # Balance with SMOTE
    #smote = SMOTE(random_state=42)
    #X_train_bal, y_train_bal = smote.fit_resample(X_train, y_train)

    # Calculate ratio -ve to +ve samples in data
    neg, pos = np.bincount(y_train)
    scale = neg / pos

    model = xgb.XGBClassifier(
    use_label_encoder=False,
    eval_metric='logloss',
    scale_pos_weight=scale,  # only if not using SMOTE/adjust imbalanced data
    n_estimators=300, #Generalization
    max_depth=6, #Generalization
    learning_rate=0.05, #Generalization
    subsample=0.9,  #90%
    colsample_bytree=0.9,
    gamma=1,
    reg_lambda=2, #Reduce Overfitting
    reg_alpha=1,  #Reduce Overfitting
    random_state=42
    )

    #model = xgb.XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=42)
    model.fit(X_train, y_train)

    # Evaluate
    # Predict probabilities and apply threshold
    y_proba = model.predict_proba(X_test)[:, 1]
    threshold = 0.5  # You can turn this into a Streamlit slider
    y_pred = (y_proba >= threshold).astype(int)

    # Metrics
    acc = accuracy_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_proba)

    fpr, tpr, _ = roc_curve(y_test, y_proba)
    fig_roc, ax_roc = plt.subplots()
    ax_roc.plot(fpr, tpr, label=f'ROC curve (area = {auc:.2f})')
    ax_roc.plot([0, 1], [0, 1], 'k--')
    ax_roc.set_xlabel('False Positive Rate')
    ax_roc.set_ylabel('True Positive Rate')
    ax_roc.set_title('ROC Curve')
    ax_roc.legend(loc='lower right')
    st.pyplot(fig_roc)

    # Display metrics
    st.write(f"Accuracy: {acc:.2f}")
    st.write(f"ROC-AUC Score: {auc:.2f}")
    st.text(classification_report(y_test, y_pred))

    # SHAP explanation
    st.subheader("Model Explanation with SHAP")
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_test)

    fig, ax = plt.subplots(figsize=(10, 5))
    shap.summary_plot(shap_values, X_test, plot_type="bar", show=False)
    st.pyplot(fig)

    # Input sliders for prediction
    st.subheader("Predict Your Diabetes Risk")
    user_input = {}
    for col in features:
        min_val = int(X[col].min())
        max_val = int(X[col].max())
        median_val = int(X[col].median())
        user_input[col] = st.slider(col, min_val, max_val, median_val)

    input_df = pd.DataFrame([user_input])

    if st.button("Predict Risk"):
        prob = model.predict_proba(input_df)[0][1]
        st.write(f"Predicted Diabetes Risk Probability: {prob:.2f}")
        if prob > 0.5:
            st.success("High Risk: Diabetic")
        else:
            st.info("Low Risk: Not Diabetic")
else:
    st.info("Please upload a CSV file.")
