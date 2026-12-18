"""
Diabetes Risk Predictor — Streamlit Community Cloud Version
Self-contained: trains the model from CSV at first startup (cached).
Files required in GitHub repo: app.py, requirements.txt, diabetes_prediction_dataset.csv
"""
import streamlit as st
import numpy as np
import pandas as pd
import os
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, recall_score, f1_score
from sklearn.feature_selection import SelectKBest, f_classif
from imblearn.over_sampling import SMOTE

st.set_page_config(
    page_title='Diabetes Risk Predictor',
    page_icon='🩺',
    layout='centered')

# @st.cache_resource = run ONCE, cache result for all visitors
@st.cache_resource
def load_model():
    st.info('First launch: training model from CSV... (~30-60 sec). Please wait.')

    csv_path = 'diabetes_prediction_dataset.csv'
    if not os.path.exists(csv_path):
        st.error(f'Missing file: {csv_path} — upload it to your GitHub repo.')
        st.stop()

    df = pd.read_csv(csv_path)
    df.drop_duplicates(inplace=True)

    le_gender = LabelEncoder()
    le_smoke  = LabelEncoder()
    df['gender']          = le_gender.fit_transform(df['gender'])
    df['smoking_history'] = le_smoke.fit_transform(df['smoking_history'])

    X = df.drop(columns=['diabetes'])
    y = df['diabetes']
    feature_names = X.columns.tolist()

    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y)

    sm = SMOTE(random_state=42)
    X_tr_sm, y_tr_sm = sm.fit_resample(X_tr, y_tr)

    scaler = StandardScaler()
    X_tr_sc = scaler.fit_transform(X_tr_sm)
    X_te_sc = scaler.transform(X_te)

    k   = len(feature_names)
    sel = SelectKBest(f_classif, k=k).fit(X_tr_sc, y_tr_sm)
    sdf = pd.DataFrame({'Feature': feature_names, 'Score': sel.scores_})
    top = sdf.nlargest(k // 2 + 1, 'Score')['Feature'].tolist()
    idx = [feature_names.index(f) for f in top]

    model = RandomForestClassifier(
        n_estimators=200, class_weight='balanced',
        random_state=42, n_jobs=-1)
    model.fit(X_tr_sc[:, idx], y_tr_sm)

    y_p = model.predict_proba(X_te_sc[:, idx])[:, 1]
    y_c = model.predict(X_te_sc[:, idx])
    metrics = {
        'AUC_ROC': round(roc_auc_score(y_te, y_p), 4),
        'Recall':  round(recall_score(y_te, y_c), 4),
        'F1':      round(f1_score(y_te, y_c), 4),
    }
    return model, scaler, le_gender, le_smoke, feature_names, idx, top, metrics

model, scaler, le_gender, le_smoke, feature_names, feat_idx, top_features, metrics = load_model()

# Header
st.title('🩺 Diabetes Risk Predictor')
st.markdown(
    f"**Model:** `Random Forest` &nbsp;|&nbsp; "
    f"**AUC-ROC:** `{metrics['AUC_ROC']}` &nbsp;|&nbsp; "
    f"**Recall:** `{metrics['Recall']}`")
st.warning('⚠️ Educational purposes only — not a substitute for clinical diagnosis.')
st.divider()

# Sidebar inputs
st.sidebar.header('📋 Patient Information')
gender  = st.sidebar.selectbox('Gender', ['Female', 'Male', 'Other'])
age     = st.sidebar.slider('Age (years)', 0, 80, 45)
bmi     = st.sidebar.slider('BMI', 10.0, 60.0, 27.0, 0.1,
              help='Normal <25 | Overweight 25-29.9 | Obese >=30')
hba1c   = st.sidebar.slider('HbA1c Level (%)', 3.5, 9.0, 5.5, 0.1,
              help='Normal <5.7% | Pre-diabetes 5.7-6.4% | Diabetes >=6.5%')
glucose = st.sidebar.slider('Blood Glucose (mg/dL)', 80, 300, 130,
              help='Normal <100 | Pre-diabetes 100-125 | Diabetes >=126')
hypertension  = st.sidebar.checkbox('Has Hypertension')
heart_disease = st.sidebar.checkbox('Has Heart Disease')
smoke = st.sidebar.selectbox('Smoking History',
        ['No Info', 'never', 'former', 'current', 'not current', 'ever'])

# Build input row
g_enc = int(le_gender.transform([gender])[0]) if gender in le_gender.classes_ else 2
s_enc = int(le_smoke.transform([smoke])[0])   if smoke  in le_smoke.classes_  else 0
row   = pd.DataFrame(
    [[g_enc, float(age), int(hypertension), int(heart_disease),
      s_enc, float(bmi), float(hba1c), int(glucose)]],
    columns=feature_names)
row_sc = scaler.transform(row)[:, feat_idx]

# Predict
st.sidebar.divider()
if st.sidebar.button('🔍  Predict Diabetes Risk',
                     use_container_width=True, type='primary'):
    proba = model.predict_proba(row_sc)[0][1]
    c1, c2 = st.columns(2)
    with c1:
        if proba >= 0.5:
            st.error(f'### ⚠️ High Risk\n**Probability: {proba:.1%}**')
        else:
            st.success(f'### ✅ Low Risk\n**Probability: {proba:.1%}**')
    with c2:
        risk = '🔴 High' if proba > 0.7 else '🟡 Moderate' if proba > 0.4 else '🟢 Low'
        st.metric('Risk Level', risk)
        st.metric('Diabetes Probability',    f'{proba:.1%}')
        st.metric('No-Diabetes Probability', f'{1-proba:.1%}')

    st.divider()
    st.subheader('📌 Risk Factor Checklist')
    for factor, present in [
        ('HbA1c >= 6.5%  (Diabetic range)',       hba1c >= 6.5),
        ('HbA1c 5.7-6.4%  (Pre-diabetic range)',  5.7 <= hba1c < 6.5),
        ('Blood glucose >= 126 mg/dL',             glucose >= 126),
        ('Blood glucose 100-125 mg/dL',            100 <= glucose < 126),
        ('BMI >= 30  (Obese)',                     bmi >= 30),
        ('Age >= 45',                              age >= 45),
        ('Hypertension',                           hypertension),
        ('Heart Disease',                          heart_disease),
        ('Current Smoker',                         smoke == 'current'),
    ]:
        st.write(f"{'⚠️' if present else '✅'}  {factor}")

    with st.expander('📊 Model Details'):
        st.write(f'**Features used:** {", ".join(top_features)}')
        st.write(f'Test AUC-ROC={metrics["AUC_ROC"]} | Recall={metrics["Recall"]} | F1={metrics["F1"]}')

else:
    st.info('👈 Set patient values in the sidebar and click Predict Diabetes Risk.')
