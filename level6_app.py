"""
LEVEL 6 - Interactive Train Journey Time Predictor (Task 6.1)
Run with:  streamlit run level6_app.py
"""
import joblib
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from journey_helpers import FEATURE_CSV, OUT_DIR

st.set_page_config(page_title="Train Journey Time Predictor", page_icon="🚆", layout="wide")


@st.cache_resource
def get_model():
    return joblib.load(OUT_DIR / "best_model.joblib")


@st.cache_data
def get_data():
    return pd.read_csv(FEATURE_CSV)


def pretty(minutes):
    minutes = int(round(minutes))
    return f"{minutes // 60} h {minutes % 60} min"


if not (OUT_DIR / "best_model.joblib").exists() or not FEATURE_CSV.exists():
    st.error("Model files not found. Run level2 and level5 scripts first (see README).")
    st.stop()

bundle = get_model()
model, cols = bundle["model"], bundle["columns"]
data = get_data()
data["Predicted_Minutes"] = model.predict(data[cols])

st.title("🚆 Train Journey Time Predictor")
st.caption(f"Model in use: {bundle['name']}  •  typical error ≈ {bundle['mae']:.0f} minutes (MAE)")

tab_new, tab_existing = st.tabs(["Predict a new journey", "Check an existing train"])

# ------------------------------------------------------------ tab 1
with tab_new:
    left, right = st.columns([1, 1.4])
    with left:
        st.subheader("Enter journey details")
        km = st.number_input("Total distance (km)", min_value=1, max_value=5000, value=350, step=10)
        stops = st.number_input("Number of stops (including start and end)", min_value=2, max_value=150, value=12)
        hour = st.slider("Departure hour (0-23)", 0, 23, 9)
        go = st.button("Predict duration", type="primary")

    row = pd.DataFrame([{"Total_Distance_km": km, "Total_Stops": stops, "Departure_Hour": hour}])[cols]
    guess = float(model.predict(row)[0])

    with right:
        st.subheader("Result")
        if go:
            st.success(f"Estimated journey time: **{pretty(guess)}** ({guess:.0f} minutes)")
            st.write(f"Average speed implied: {km / (guess / 60):.1f} km/h")
        else:
            st.info("Fill in the details and press **Predict duration**.")

        fig, ax = plt.subplots(figsize=(6.5, 4.5))
        ax.scatter(data["Total_Distance_km"], data["Duration_Minutes"], s=6, alpha=0.25,
                   color="#457b9d", label="Real trains (actual)")
        ax.scatter([km], [guess], s=140, color="#e63946", marker="*", label="Your prediction", zorder=5)
        ax.set_xlabel("Distance (km)")
        ax.set_ylabel("Duration (min)")
        ax.set_title("Your journey compared with real trains")
        ax.legend()
        st.pyplot(fig)

# ------------------------------------------------------------ tab 2
with tab_existing:
    st.subheader("Predicted vs actual for a real train")
    train_no = st.selectbox("Choose train number", sorted(data["Train_No"].unique()))
    rec = data[data["Train_No"] == train_no].iloc[0]
    a, b, c = st.columns(3)
    a.metric("Route", f"{rec['Start_Station']} → {rec['End_Station']}")
    b.metric("Actual duration", pretty(rec["Duration_Minutes"]))
    c.metric("Predicted duration", pretty(rec["Predicted_Minutes"]),
             delta=f"{rec['Predicted_Minutes'] - rec['Duration_Minutes']:.0f} min vs actual")

    fig2, ax2 = plt.subplots(figsize=(5, 3.5))
    ax2.bar(["Actual", "Predicted"], [rec["Duration_Minutes"], rec["Predicted_Minutes"]],
            color=["#2a9d8f", "#e76f51"])
    ax2.set_ylabel("Minutes")
    st.pyplot(fig2)

    st.subheader("Overall: actual vs predicted (all trains)")
    fig3, ax3 = plt.subplots(figsize=(6, 5))
    ax3.scatter(data["Duration_Minutes"], data["Predicted_Minutes"], s=5, alpha=0.3, color="#264653")
    top = data["Duration_Minutes"].max()
    ax3.plot([0, top], [0, top], "r--")
    ax3.scatter([rec["Duration_Minutes"]], [rec["Predicted_Minutes"]], s=120, color="gold",
                edgecolor="black", zorder=5, label=f"Train {train_no}")
    ax3.set_xlabel("Actual (min)")
    ax3.set_ylabel("Predicted (min)")
    ax3.legend()
    st.pyplot(fig3)
