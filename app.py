import streamlit as st
import pandas as pd
import joblib

# Page Config
st.set_page_config(page_title="CVD Risk Assessment", layout="centered")

# --- 1. LOAD THE MODEL ---
# Make sure 'cvd_lite_model_v2.pkl' is in the SAME folder as this file
try:
    model = joblib.load('cvd_lite_model_v2.pkl')
except FileNotFoundError:
    st.error("Error: Model file 'cvd_lite_model_v2.pkl' not found.")
    st.info("Please move the downloaded .pkl file into the same folder as this script.")
    st.stop()

# --- 2. THE INTERFACE ---
st.title("Cardiovascular Disease Risk Assessment")
st.markdown("This tool uses the top 8 predictive factors identified in *Chen et al.*")
st.divider()

st.subheader("Patient Demographics")
age = st.number_input("Age (Years)", min_value=45, max_value=100, value=60)
srh_display = st.selectbox("Self-Rated Health", 
                           options=[1, 2, 3, 4, 5],
                           format_func=lambda x: {
                               1: "1 - Very Poor",
                               2: "2 - Poor", 
                               3: "3 - Fair",
                               4: "4 - Good",
                               5: "5 - Excellent"
                           }[x])

st.subheader("Medical History")
col1, col2 = st.columns(2)

with col1:
    hibpe = st.radio("Hypertension?", ["No", "Yes"], horizontal=True)
    dyslipe = st.radio("Dyslipidemia?", ["No", "Yes"], horizontal=True)
    digeste = st.radio("Digestive Disease?", ["No", "Yes"], horizontal=True)

with col2:
    lunge = st.radio("Lung Disease?", ["No", "Yes"], horizontal=True)
    retire = st.radio("Retired?", ["No", "Yes"], horizontal=True)
    da042s6 = st.radio("Chest Pain?", ["No", "Yes"], horizontal=True)

# --- 3. PREDICTION LOGIC ---
if st.button("Calculate Risk Score", type="primary"):
    
    # Map Inputs to DataFrame (Must match training columns exactly)
    input_data = pd.DataFrame({
        'hibpe':   [1 if hibpe == "Yes" else 0],
        'srh':     [srh_display],
        'dyslipe': [1 if dyslipe == "Yes" else 0],
        'age':     [age],
        'digeste': [1 if digeste == "Yes" else 0],
        'retire':  [1 if retire == "Yes" else 0],
        'da042s6': [1 if da042s6 == "Yes" else 0],
        'lunge':   [1 if lunge == "Yes" else 0]
    })
    
    # Ensure types match training (category)
    for col in input_data.columns:
        if col != 'age':
            input_data[col] = input_data[col].astype('category')

    # Predict
    probability = model.predict_proba(input_data)[0, 1]
    
    # Display Result
    st.markdown(f"### Estimated Risk: **{probability:.1%}**")
    
    st.progress(float(probability))
    
    if probability < 0.20:
        st.success("Risk Category: Low")
    elif probability < 0.50:
        st.warning("Risk Category: Moderate")
    else:
        st.error("Risk Category: High")
