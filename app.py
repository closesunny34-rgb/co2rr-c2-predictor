import streamlit as st
import pandas as pd
import joblib

# 모델 로드
clf_model = joblib.load("classifier_model.pkl")
reg_model = joblib.load("regression_model.pkl")
model_columns = joblib.load("model_columns.pkl")

st.title("CO2RR Predictor")

# 입력값
voltage = st.number_input(
    "Voltage (V)",
    value=2.3
)

PVP = st.number_input(
    "PVP (mg)",
    value=500
)

citrate = st.number_input(
    "Citrate (mg)",
    value=150
)

ctab = st.number_input(
    "CTAB (mg)",
    value=0
)

facet = st.slider(
    "Facet (111) ratio",
    0.0,
    1.0,
    0.2
)

morphology = st.selectbox(
    "Morphology",
    [
        "cube",
        "octahedron",
        "mixed"
    ]
)

binder = st.selectbox(
    "Binder",
    [
        "PTFE",
        "Nafion"
    ]
)

st.write("ALL INPUTS OK")
if st.button("Predict"):

    new_data = pd.DataFrame({
        "voltage_V": [voltage],
        "PVP_mg": [PVP],
        "citrate_mg": [citrate],
        "ctab_mg": [ctab],
        "facet_111_ratio": [facet],
        "morphology": [morphology],
        "binder": [binder]
    })

    st.write("DATAFRAME CREATED")

    new_data = pd.get_dummies(new_data)

    st.write("DUMMIES OK")

    new_data = new_data.reindex(
        columns=model_columns,
        fill_value=0
    )

    st.write("REINDEX OK")

    pred_class = clf_model.predict(new_data)[0]

    st.write("CLASSIFICATION OK")

    pred_prob = clf_model.predict_proba(
        new_data
    )[0][1]

    st.write("PROBABILITY OK")

    pred_c2 = reg_model.predict(new_data)[0]

    st.write("REGRESSION OK")

    st.subheader("Prediction Result")

    st.write(
        f"C2-selective probability: {pred_prob*100:.1f}%"
    )

    st.write(
        f"Predicted C2_total: {pred_c2:.1f}%"
    )