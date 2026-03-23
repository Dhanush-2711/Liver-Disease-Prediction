import streamlit as st
import numpy as np
import pandas as pd
import joblib


# Page Config

st.set_page_config(
    page_title="Liver Disease Classification",
    layout="wide"
)


# Load Model Files

@st.cache_resource
def load_files():
    model = joblib.load("best_model.joblib")
    scaler = joblib.load("scaler.joblib")
    label_encoder = joblib.load("label_encoder.joblib")
    return model, scaler, label_encoder

model, scaler, label_encoder = load_files()

CLASS_LABELS = label_encoder.classes_


# Sidebar Inputs (with ranges)

st.sidebar.title("Input Parameters")

age = st.sidebar.slider("Age", 1, 100, 40)
sex = st.sidebar.selectbox("Sex", ["male", "female"])

albumin = st.sidebar.slider("Albumin", 10.0, 60.0, 40.0)
alkaline_phosphatase = st.sidebar.slider("Alkaline Phosphatase", 10.0, 400.0, 100.0)
alanine_aminotransferase = st.sidebar.slider("ALT", 0.0, 500.0, 30.0)
aspartate_aminotransferase = st.sidebar.slider("AST", 0.0, 500.0, 30.0)
bilirubin = st.sidebar.slider("Bilirubin", 0.0, 50.0, 10.0)
cholinesterase = st.sidebar.slider("Cholinesterase", 0.0, 30.0, 10.0)
cholesterol = st.sidebar.slider("Cholesterol", 2.0, 15.0, 5.0)
creatinina = st.sidebar.slider("Creatinina", 20.0, 200.0, 80.0)
gamma_glutamyl_transferase = st.sidebar.slider("GGT", 0.0, 300.0, 40.0)
protein = st.sidebar.slider("Protein", 0.0, 200.0, 30.0)

predict_btn = st.sidebar.button("🔍 Predict")


# Input DataFrame

sex_map = {"male": 1, "female": 0}

input_data = {
    "age": age,
    "sex": sex_map[sex],
    "albumin": albumin,
    "alkaline_phosphatase": alkaline_phosphatase,
    "alanine_aminotransferase": alanine_aminotransferase,
    "aspartate_aminotransferase": aspartate_aminotransferase,
    "bilirubin": bilirubin,
    "cholinesterase": cholinesterase,
    "cholesterol": cholesterol,
    "creatinina": creatinina,
    "gamma_glutamyl_transferase": gamma_glutamyl_transferase,
    "protein": protein
}

df = pd.DataFrame([input_data])


# Main UI

st.title("Liver Disease Prediction System")

tab1, tab2= st.tabs(["Info","Prediction"])

# -------- Info Section --------
with tab1:
    st.subheader("Project Information")

    st.markdown("""
    **Classes:**
    - No Disease  
    - Suspect Disease  
    - Hepatitis C  
    - Fibrosis  
    - Cirrhosis  

    **Age** 
    - Age of the patient in years.  

    **sex** 
    - Gender of the patient (female,male).  

    **Albumin** 
    - Amount of albumin protein in the blood, indicating liver and kidney health.  

    **Alkaline_phosphatase** 
    -Enzyme level that helps detect liver or bone disorders.  

    **Alanine_aminotransferase** 
    - Liver enzyme (ALT) that increases when liver cells are damaged.  

    **Aspartate_aminotransferase** 
    - Enzyme (AST) released when the liver or muscles are injured.  

    **Bilirubin** 
    - Yellow pigment in blood that increases when the liver cannot properly process waste.  

    **Cholinesterase** 
    - Enzyme produced by the liver that reflects liver’s metabolic capacity.  
                
    **Cholesterol** 
    - Total cholesterol level in the blood, linked to liver lipid metabolism.  

    **Creatinina** 
    - Waste product level in blood that indicates kidney and liver function.  

    **Gamma_Glutamyl_Transferase** 
    - GGT enzyme level used to detect bile duct and alcohol-related liver damage.  

    **Protein** 
    - Amount of protein in urine or blood, used to assess kidney and liver filtration health.  
    """)

# -------- Single Prediction --------
with tab2:
    st.subheader("Patient Diagnosis")

    st.dataframe(df.T, use_container_width=True)

    disease_info = {
    "no_disease": "The liver is functioning normally with no visible damage.",
    "suspect_disease": "Mild abnormalities detected. Further medical tests are recommended.",
    "hepatitis": "A viral infection causing inflammation and damage to the liver.",
    "fibrosis": "Early stage of liver scarring due to long-term damage.",
    "cirrhosis": "Severe liver scarring that permanently affects liver function."
   }

    if predict_btn:
        scaled_data = scaler.transform(df)
        prediction = model.predict(scaled_data)
        proba = model.predict_proba(scaled_data)

        predicted_label = label_encoder.inverse_transform(prediction)[0]

        st.success(f"✅ Predicted Disease: **{predicted_label}**")

        st.info(f"ℹ️ About this disease: {disease_info[predicted_label]}")

        # Probability Chart
        prob_df = pd.DataFrame({
            "Class": CLASS_LABELS,
            "Probability": proba[0]
        })
        st.subheader("Prediction Confidence")
        st.bar_chart(prob_df.set_index("Class"))