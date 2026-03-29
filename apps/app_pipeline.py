import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))
import pandas as pd
import streamlit as st

from config.config import ARTIFACT_PIPELINE
from src.utils.io import load_artifact


# =========================
# LOAD MODEL
# =========================
@st.cache_resource
def load_pipeline():
    try:
        model = load_artifact(ARTIFACT_PIPELINE)
        return model
    except Exception as e:
        st.error(f"Error loading model: {e}")
        st.stop()


# =========================
# MAIN APP
# =========================
def main():
    st.set_page_config(
        page_title="Spaceship Titanic Model Deployment🚀",
        page_icon="🚀",
        layout="centered"
    )

    st.title("ASG 04 MD - Naufal Akhira - Spaceship Titanic Model Deployment🚀")
    st.markdown("### Predict whether a passenger is transported")

    # load model
    model = load_pipeline()

    st.markdown("---")

    # =========================
    # INPUT SECTION
    # =========================
    st.subheader("🧾 Passenger Information")

    col1, col2 = st.columns(2)

    with col1:
        home_planet = st.selectbox("🌍 Home Planet", ["Earth", "Europa", "Mars"])
        cryo_sleep = st.selectbox("❄️ Cryo Sleep", [True, False])
        destination = st.selectbox("🪐 Destination", ["TRAPPIST-1e", "PSO J318.5-22", "55 Cancri e"])

    with col2:
        age = st.number_input("🎂 Age", 0, 100, 25)
        vip = st.selectbox("⭐ VIP", [True, False])
        cabin = st.text_input("🚪 Cabin", "F/0/S")

    st.markdown("---")

    # =========================
    # SPENDING SECTION
    # =========================
    st.subheader("💰 Spending")

    col3, col4 = st.columns(2)

    with col3:
        room = st.number_input("🛎️ Room Service", 0.0, 10000.0, 0.0)
        food = st.number_input("🍔 Food Court", 0.0, 10000.0, 0.0)

    with col4:
        shop = st.number_input("🛍️ Shopping Mall", 0.0, 10000.0, 0.0)
        spa = st.number_input("💆 Spa", 0.0, 10000.0, 0.0)
        vr = st.number_input("🎮 VR Deck", 0.0, 10000.0, 0.0)

    st.markdown("---")

    # =========================
    # CREATE DATAFRAME
    # =========================
    data = {
        "HomePlanet": home_planet,
        "CryoSleep": cryo_sleep,
        "Destination": destination,
        "Age": age,
        "VIP": vip,
        "Cabin": cabin,
        "RoomService": room,
        "FoodCourt": food,
        "ShoppingMall": shop,
        "Spa": spa,
        "VRDeck": vr
    }

    df = pd.DataFrame([data])

    # =========================
    # PREDICTION
    # =========================
    if st.button("🚀 Predict"):

        try:
            prediction = model.predict(df)[0]

            st.markdown("---")

            if prediction == 1:
                st.success("🎉 Passenger is TRANSPORTED")
            else:
                st.error("❌ Passenger is NOT transported")

        except Exception as e:
            st.error(f"Prediction error: {e}")


# =========================
# RUN APP
# =========================
if __name__ == "__main__":
    main()