import streamlit as st
import pandas as pd
import numpy as np
import joblib
import yfinance as yf


st.set_page_config(
    page_title="Market Direction Predictor",
    page_icon="📊",
    layout="centered"
)


st.title("📈 5-Day Market Direction Prediction")
st.markdown(
    """
    **Prediction Horizon:** 5 Trading Days  
    **Model Type:** Machine Learning (Random Forest)  
    **Purpose:** Educational & Research Demo
    """
)

# -----------------------------
# Load trained artifacts
# -----------------------------
model = joblib.load("Improved_model.joblib")
scaler = joblib.load("Improved_scaler.joblib")
features = joblib.load("Improved_features.joblib")

# -----------------------------
# Streamlit UI
# -----------------------------
st.set_page_config(page_title="5-Day Market Direction Predictor_3", layout="centered")


st.write(
    "This app predicts whether a stock will move **UP or DOWN over the next 5 trading days** "
    "using a machine learning model trained on historical market data."
)

# -----------------------------
# User Inputs
# -----------------------------
st.markdown("### 🔧 Input Parameters")

with st.container():
    col1, col2 = st.columns(2)

    with col1:
        ticker = st.text_input(
            "Stock Ticker",
            value="AAPL",
            help="Examples: AAPL, MSFT, GOOG, RELIANCE.NS"
        )

    with col2:
        start_date = st.date_input(
            "Start Date",
            pd.to_datetime("2021-01-01")
        )

    end_date = st.date_input(
        "End Date",
        pd.to_datetime("today")
    )


# -----------------------------
# Predict Button
# -----------------------------
if st.button("Predict 5-Day Direction"):

    df = yf.download(ticker, start=start_date, end=end_date)

    if df.empty or len(df) < 25:
        st.warning(
    "Not enough historical data to compute indicators. "
    "Please select at least 6–12 months of data."
           )

    else:
        df = df.reset_index()
        #df.columns = [c.lower() for c in df.columns]

        # Handle MultiIndex columns from yfinance
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)

        df.columns = df.columns.str.lower()


        # -----------------------------
        # Feature Engineering (SAME AS TRAINING)
        # -----------------------------
        df['return_1'] = df['close'].pct_change()
        df['return_5'] = df['close'].pct_change(5)
        df['volatility_5'] = df['return_1'].rolling(5).std()

        # volume_ratio feature (same logic as training)
        df['volume_sma_20'] = df['volume'].rolling(20).mean()
        df['volume_ratio'] = df['volume'] / df['volume_sma_20']


        df['sma_10'] = df['close'].rolling(10).mean()
        df['close_sma_10'] = (df['close'] - df['sma_10']) / df['sma_10']

        delta = df['close'].diff()
        gain = delta.clip(lower=0)
        loss = -delta.clip(upper=0)
        rs = gain.rolling(14).mean() / loss.rolling(14).mean()
        df['rsi_14'] = 100 - (100 / (1 + rs))

        df['trend_regime'] = (df['close'] > df['sma_10']).astype(int)

        df = df.dropna()

        if df.empty:
            st.error("Not enough data after feature calculations.")
        else:
            # -----------------------------
            # Prepare model input
            # -----------------------------
            X_live = df[features].iloc[-1:].values
            X_live = scaler.transform(X_live)

            prob_up = model.predict_proba(X_live)[0][1]

            # -----------------------------
            # Decision Logic
            # -----------------------------
            if prob_up > 0.55:
                signal = "📈 UP"
            elif prob_up < 0.45:
                signal = "📉 DOWN"
            else:
                signal = "⚖️ UNCERTAIN"
            st.markdown("---")    

            # -----------------------------
            # Display Results
            # -----------------------------
            st.subheader(" 📊 Prediction Result")
            st.write(f"**Ticker:** {ticker}")

            if signal == "📈 UP":
                st.success(
                    f"""
                    ### 📈 UPWARD SIGNAL  
                    **Probability of Upward Move:** `{prob_up:.2f}`  

                    The model identifies strong bullish conditions
                    over the next **5 trading days**.
                    """
                )

            elif signal == "📉 DOWN":
                st.error(
                    f"""
                    ### 📉 DOWNWARD SIGNAL  
                    **Probability of Upward Move:** `{prob_up:.2f}`  

                    The model detects bearish conditions
                    over the next **5 trading days**.
                    """
                )

            else:
                st.warning(
                    f"""
                    ### ⚖️ NO CLEAR SIGNAL  
                    **Model Confidence:** `{prob_up:.2f}`  

                    Market conditions are currently **noisy or sideways**.
                    The model avoids making a directional prediction.
                    """
                )

            st.markdown("### 🔍 Model Confidence Level")
            st.progress(int(prob_up * 100))
            st.caption(f"UP Probability: {int(prob_up * 100)}%")


            st.info(
                "This model is designed for educational and research purposes. "
                "Short-term market prediction is inherently noisy."
            )
