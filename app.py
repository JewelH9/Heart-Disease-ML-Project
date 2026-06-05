import streamlit as st
import pandas as pd
import joblib

# Page Config
st.set_page_config(
    page_title="Heart Disease Predictor",
    page_icon="💖",
    layout="wide"
)

# Custom CSS
st.markdown("""
<style>

.main {
    background: linear-gradient(to right, #0f172a, #1e293b);
    color: white;
}

.stApp {
    background: linear-gradient(135deg, #0f172a, #1e293b);
}

h1, h2, h3, h4, h5, h6 {
    color: white !important;
}

label, .stMarkdown, .stText {
    color: white !important;
}

.card {
    background: rgba(255,255,255,0.08);
    padding: 25px;
    border-radius: 20px;
    backdrop-filter: blur(10px);
    box-shadow: 0 8px 32px rgba(0,0,0,0.3);
    margin-bottom: 20px;
}

.result-card {
    padding: 30px;
    border-radius: 20px;
    text-align: center;
    font-size: 24px;
    font-weight: bold;
    margin-top: 25px;
}

.high-risk {
    background: linear-gradient(135deg, #ff4b4b, #b91c1c);
    color: white;
}

.low-risk {
    background: linear-gradient(135deg, #22c55e, #15803d);
    color: white;
}

.stButton>button {
    width: 100%;
    background: linear-gradient(90deg, #ec4899, #8b5cf6);
    color: white;
    border: none;
    border-radius: 12px;
    height: 55px;
    font-size: 18px;
    font-weight: bold;
    transition: 0.3s;
}

.stButton>button:hover {
    transform: scale(1.03);
    background: linear-gradient(90deg, #db2777, #7c3aed);
}

div[data-baseweb="select"] {
    color: black;
}

input {
    color: white !important;
}

</style>
""", unsafe_allow_html=True)

# Load Model Files
model = joblib.load("KNN_heart.pkl")
scaler = joblib.load("scaler.pkl")
expected_columns = joblib.load("columns.pkl")

# Header
st.markdown("""
<div style='text-align:center; padding:20px;'>
    <h1 style='font-size:50px;'>💖 Heart Disease Prediction</h1>
    <p style='font-size:20px; color:#cbd5e1;'>
        AI-powered health risk prediction system by <b>Jewel Hossain</b>
    </p>
</div>
""", unsafe_allow_html=True)

# Layout
col1, col2 = st.columns([1, 1])

with col1:

    st.markdown("<div class='card'>", unsafe_allow_html=True)

    st.subheader("👤 Personal Information")

    age = st.slider("Age", 18, 100, 40)

    sex = st.selectbox(
        "Sex",
        ["M", "F"]
    )

    chest_pain = st.selectbox(
        "Chest Pain Type",
        ["ATA", "NAP", "TA", "ASY"]
    )

    resting_bp = st.number_input(
        "Resting Blood Pressure (mm Hg)",
        80,
        200,
        120
    )

    cholesterol = st.number_input(
        "Cholesterol (mg/dL)",
        100,
        600,
        200
    )

    fasting_bs = st.selectbox(
        "Fasting Blood Sugar > 120 mg/dL",
        [0, 1]
    )

    st.markdown("</div>", unsafe_allow_html=True)

with col2:

    st.markdown("<div class='card'>", unsafe_allow_html=True)

    st.subheader("❤️ Medical Information")

    resting_ecg = st.selectbox(
        "Resting ECG",
        ["Normal", "ST", "LVH"]
    )

    max_hr = st.slider(
        "Max Heart Rate",
        60,
        220,
        150
    )

    exercise_angina = st.selectbox(
        "Exercise-Induced Angina",
        ["Y", "N"]
    )

    oldpeak = st.slider(
        "Oldpeak (ST Depression)",
        0.0,
        6.0,
        1.0
    )

    st_slope = st.selectbox(
        "ST Slope",
        ["Up", "Flat", "Down"]
    )

    st.markdown("<br>", unsafe_allow_html=True)

    predict_btn = st.button("🔍 Predict Heart Risk")

    st.markdown("</div>", unsafe_allow_html=True)

# Prediction Logic
if predict_btn:

    raw_input = {
        'Age': age,
        'RestingBP': resting_bp,
        'Cholesterol': cholesterol,
        'FastingBS': fasting_bs,
        'MaxHR': max_hr,
        'Oldpeak': oldpeak,
        'Sex_' + sex: 1,
        'ChestPainType_' + chest_pain: 1,
        'RestingECG_' + resting_ecg: 1,
        'ExerciseAngina_' + exercise_angina: 1,
        'ST_Slope_' + st_slope: 1
    }

    input_df = pd.DataFrame([raw_input])

    # Add missing columns
    for col in expected_columns:
        if col not in input_df.columns:
            input_df[col] = 0

    # Reorder columns
    input_df = input_df[expected_columns]

    # Scale input
    scaled_input = scaler.transform(input_df)

    # Predict
    prediction = model.predict(scaled_input)[0]

    # Display Result
    st.markdown("<br>", unsafe_allow_html=True)

    if prediction == 1:

        st.markdown("""
        <div class='result-card high-risk'>
            ⚠️ High Risk of Heart Disease
            <br><br>
            Please consult a medical professional.
        </div>
        """, unsafe_allow_html=True)

    else:

        st.markdown("""
        <div class='result-card low-risk'>
            ✅ Low Risk of Heart Disease
            <br><br>
            Your heart health looks good.
        </div>
        """, unsafe_allow_html=True)

# Footer
st.markdown("""
<br><br>
<hr style='border:1px solid #334155;'>

<div style='text-align:center; color:#94a3b8;'>

Made with ❤️ using Streamlit & Machine Learning

</div>
""", unsafe_allow_html=True)