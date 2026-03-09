# Lung Cancer Survival Prediction System 🫁

## Objective
[cite_start]The goal of this project is to build a system that can predict the survival of a patient given details of the patient[cite: 3]. [cite_start]This involves exploring patient diagnosis data to understand features and develop a predictive approach[cite: 2, 4].

## Dataset Description
[cite_start]This dataset contains comprehensive patient information focused on individuals diagnosed with lung cancer and tracks mortality[cite: 6].

### Key Features (Columns):
* [cite_start]**Demographics**: `age` (at time of diagnosis) and `gender`[cite: 10].
* [cite_start]**Clinical Info**: `diagnosis_date`, `cancer_stage` (I-IV), and `treatment_type` (surgery, chemotherapy, radiation, combined)[cite: 12, 13, 22].
* [cite_start]**Health Metrics**: `bmi`, `cholesterol_level`, and `smoking_status`[cite: 15, 16, 17].
* [cite_start]**Medical History**: Includes family history of cancer, hypertension, asthma, and cirrhosis[cite: 14, 18, 19, 20].
* [cite_start]**Target Variable**: `survived` (Indicates whether the patient survived)[cite: 24].

## How to Run
1. Install requirements: `pip install -r requirements.txt`
2. Run the Streamlit app: `streamlit run app.py`

## Project Structure
- `app.py`: Streamlit interface and machine learning logic.
- [cite_start]`dataset_med.csv`: The patient diagnosis dataset[cite: 6].
- `requirements.txt`: Python dependencies.
