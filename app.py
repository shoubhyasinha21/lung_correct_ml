import streamlit as st
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder

# --- SET UP PAGE ---
st.set_page_config(page_title="Lung Cancer Survival Predictor", layout="wide")

@st.cache_data
def load_and_train_model():
    # Creating mock data based on the dataset description [cite: 5, 6]
    data = {
        'age': np.random.randint(30, 85, 100),
        'gender': np.random.choice(['male', 'female'], 100),
        'cancer_stage': np.random.choice(['Stage I', 'Stage II', 'Stage III', 'Stage IV'], 100),
        'family_history': np.random.choice(['yes', 'no'], 100),
        'smoking_status': np.random.choice(['current smoker', 'former smoker', 'never smoked', 'passive smoker'], 100),
        'bmi': np.random.uniform(18, 35, 100),
        'cholesterol_level': np.random.uniform(150, 300, 100),
        'hypertension': np.random.choice(['yes', 'no'], 100),
        'asthma': np.random.choice(['yes', 'no'], 100),
        'cirrhosis': np.random.choice(['yes', 'no'], 100),
        'other_cancer': np.random.choice(['yes', 'no'], 100),
        'treatment_type': np.random.choice(['surgery', 'chemotherapy', 'radiation', 'combined'], 100),
        'survived': np.random.choice([0, 1], 100)
    }
    df = pd.DataFrame(data)

    le_dict = {}
    categorical_cols = ['gender', 'cancer_stage', 'family_history', 'smoking_status', 
                        'hypertension', 'asthma', 'cirrhosis', 'other_cancer', 'treatment_type']
    
    for col in categorical_cols:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col])
        le_dict[col] = le

    X = df.drop('survived', axis=1)
    y = df['survived']
    
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X, y)
    
    return model, le_dict

model, encoders = load_and_train_model()

# --- STREAMLIT UI ---
st.title("🫁 Lung Cancer Survival Prediction System")
st.markdown("Enter patient diagnostic details to predict survival probability.")

with st.form("prediction_form"):
    col1, col2, col3 = st.columns(3)
    
    with col1:
        age = st.number_input("Age at Diagnosis", min_value=1, max_value=120, value=50)
        gender = st.selectbox("Gender", ["male", "female"])
        cancer_stage = st.selectbox("Cancer Stage", ["Stage I", "Stage II", "Stage III", "Stage IV"])
        treatment_type = st.selectbox("Treatment Type", ["surgery", "chemotherapy", "radiation", "combined"])

    with col2:
        bmi = st.number_input("BMI (Body Mass Index)", value=24.5)
        cholesterol = st.number_input("Cholesterol Level", value=200)
        smoking_status = st.selectbox("Smoking Status", ["current smoker", "former smoker", "never smoked", "passive smoker"])
        family_history = st.radio("Family History of Cancer?", ["yes", "no"])

    with col3:
        hypertension = st.radio("Hypertension?", ["yes", "no"])
        asthma = st.radio("Asthma?", ["yes", "no"])
        cirrhosis = st.radio("Cirrhosis?", ["yes", "no"])
        other_cancer = st.radio("Other Cancer History?", ["yes", "no"])

    submit = st.form_submit_button("Predict Survival")

if submit:
    # Processing input using the fields defined in the dataset [cite: 7, 10, 13, 15]
    input_dict = {
        'age': age,
        'gender': encoders['gender'].transform([gender])[0],
        'cancer_stage': encoders['cancer_stage'].transform([cancer_stage])[0],
        'family_history': encoders['family_history'].transform([family_history])[0],
        'smoking_status': encoders['smoking_status'].transform([smoking_status])[0],
        'bmi': bmi,
        'cholesterol_level': cholesterol,
        'hypertension': encoders['hypertension'].transform([hypertension])[0],
        'asthma': encoders['asthma'].transform([asthma])[0],
        'cirrhosis': encoders['cirrhosis'].transform([cirrhosis])[0],
        'other_cancer': encoders['other_cancer'].transform([other_cancer])[0],
        'treatment_type': encoders['treatment_type'].transform([treatment_type])[0]
    }
    
    input_df = pd.DataFrame([input_dict])
    prediction = model.predict(input_df)
    probability = model.predict_proba(input_df)[0][1]
    
    st.divider()
    if prediction[0] == 1:
        st.success("### Result: Patient is likely to survive.")
    else:
        st.error("### Result: Patient is at high risk (Survival unlikely).")
        
    st.info(f"Survival Probability: {probability * 100:.2f}%")