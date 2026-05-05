import streamlit as st
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import sys
import os

# Fix import path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from Core.data_loader import DataLoader
from Core.model import LSTMModel


# ---------------- PAGE CONFIG ----------------
st.set_page_config(page_title="StockSense AI", layout="wide")


# ---------------- LOGIN ----------------
def login():
    st.title("🔐 StockSense Login")

    username = st.text_input("Username")
    password = st.text_input("Password", type="password")

    if st.button("Login"):
        if username == "admin" and password == "1234":
            st.session_state["logged_in"] = True
        else:
            st.error("Invalid credentials")


# ---------------- LOAD CONFIG ----------------
def load_config():
    with open("config.json", "r") as file:
        return json.load(file)


# ---------------- DASHBOARD ----------------
def dashboard():
    st.title("📈 StockSense AI Dashboard")

    config = load_config()

    # -------- SIDEBAR CONTROLS --------
    st.sidebar.header("⚙️ Controls")

    epochs = st.sidebar.slider("Epochs", 5, 50, config["training"]["epochs"])
    seq_len = st.sidebar.slider("Sequence Length", 20, 100, config["data"]["sequence_length"])

    config["training"]["epochs"] = epochs
    config["data"]["sequence_length"] = seq_len

    uploaded_file = st.file_uploader("📂 Upload CSV file", type=["csv"])

    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)

        st.subheader("📊 Data Preview")
        st.dataframe(df.head(), use_container_width=True)

        # Rename columns for UI
        df = df.rename(columns={
            "AAPL.Close": "Close Price",
            "AAPL.Volume": "Volume"
        })

        data = df[["Close Price", "Volume"]].values

        # Normalize
        data = (data - data.min(axis=0)) / (data.max(axis=0) - data.min(axis=0))

        if len(data) < seq_len:
            st.error("❌ Not enough data. Increase dataset size.")
            return

        input_seq = data[-seq_len:]
        input_seq = np.expand_dims(input_seq, axis=0)

        # -------- MODEL SAVING --------
        model_path = "models/lstm_model.weights.h5"

        model = LSTMModel(config)
        model.build_model()

        if os.path.exists(model_path):
            st.info("⚡ Loading saved model...")
            model.model.load_weights(model_path)
        else:
            st.info("⏳ Training model...")
            x_train, y_train = DataLoader(config).get_train_data()
            model.train(x_train, y_train)
            model.model.save_weights(model_path)
            st.success("✅ Model saved!")

        # -------- PREDICTION --------
        prediction = model.predict(input_seq)

        close_min = df["Close Price"].min()
        close_max = df["Close Price"].max()

        real_price = prediction[0][0] * (close_max - close_min) + close_min

        st.success(f"💰 Predicted Price: ${real_price:.2f}")

        st.markdown("---")

        # -------- VISUALIZATION --------
        col1, col2 = st.columns(2)

        with col1:
            st.subheader("📈 Close Price Trend")
            fig1, ax1 = plt.subplots()
            ax1.plot(df["Close Price"], label="Close Price")
            ax1.legend()
            st.pyplot(fig1)

        with col2:
            st.subheader("📊 Volume Trend")
            fig2, ax2 = plt.subplots()
            ax2.plot(df["Volume"], color='orange', label="Volume")
            ax2.legend()
            st.pyplot(fig2)

        # -------- EXPLANATION --------
        st.markdown("---")
        st.subheader("📘 What does this mean?")

        st.info("""
📈 Close Price Trend:
Shows how stock price changes over time.

📊 Volume Trend:
Shows how many shares are traded.
High volume = strong interest.
Low volume = weak activity.
""")

        # -------- TREND INSIGHT --------
        price_diff = df["Close Price"].iloc[-1] - df["Close Price"].iloc[0]

        if price_diff > 0:
            st.success("📈 Overall Trend: Upward (Stock is growing)")
        else:
            st.error("📉 Overall Trend: Downward (Stock is declining)")

        # -------- VOLUME INSIGHT --------
        avg_volume = df["Volume"].mean()

        if df["Volume"].iloc[-1] > avg_volume:
            st.success("📊 Volume is above average → High market interest")
        else:
            st.warning("📊 Volume is below average → Low market activity")

        # -------- METRICS --------
        st.markdown("---")
        st.subheader("📊 Metrics")

        col1, col2, col3 = st.columns(3)

        col1.metric("Last Close", f"{df['Close Price'].iloc[-1]:.2f}")
        col2.metric("Predicted", f"{real_price:.2f}")
        col3.metric("Difference", f"{real_price - df['Close Price'].iloc[-1]:.2f}")


# ---------------- MAIN ----------------
if "logged_in" not in st.session_state:
    st.session_state["logged_in"] = False

if st.session_state["logged_in"]:
    dashboard()
else:
    login()