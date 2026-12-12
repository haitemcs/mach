import os

import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")

st.set_page_config(page_title="ForgeGuard", page_icon="⚙️")
st.title("ForgeGuard")
st.caption("Industrial predictive-maintenance demo")

with st.form("reading"):
    machine_type = st.selectbox("Machine type", ["L", "M", "H"])
    left, right = st.columns(2)
    with left:
        air = st.number_input("Air temperature (K)", 250.0, 350.0, 300.0)
        speed = st.number_input("Rotational speed (rpm)", 0, 10000, 1500)
        wear = st.number_input("Tool wear (min)", 0, 500, 120)
    with right:
        process = st.number_input("Process temperature (K)", 250.0, 370.0, 310.0)
        torque = st.number_input("Torque (Nm)", 0.0, 200.0, 40.0)
    submitted = st.form_submit_button("Estimate failure risk")

if submitted:
    payload = {
        "machine_type": machine_type,
        "air_temperature_k": air,
        "process_temperature_k": process,
        "rotational_speed_rpm": speed,
        "torque_nm": torque,
        "tool_wear_min": wear,
    }
    try:
        response = requests.post(f"{API_URL}/predict", json=payload, timeout=15)
        response.raise_for_status()
        result = response.json()
        st.metric("Failure probability", f"{result['failure_probability']:.1%}")
        st.write(f"**Risk:** {result['risk_level'].upper()}")
        st.write(f"**Model decision:** {'Failure risk detected' if result['prediction'] else 'No failure predicted'}")
        st.caption(f"Threshold: {result['threshold']:.2f} · Model: {result['model_name']}")
        st.warning("Synthetic benchmark only. Do not use for real maintenance decisions.")
    except requests.RequestException as error:
        st.error(f"API request failed: {error}")
