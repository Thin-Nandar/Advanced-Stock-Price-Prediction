import streamlit as st
import numpy as np
import yfinance as yf
import matplotlib.pyplot as plt
import math
import os

from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import Dense, LSTM, Dropout, Input

st.set_page_config(page_title="Stock LSTM Predictor", layout="wide")

st.title("📈 Advanced Stock Price Prediction (LSTM)")

# ---------------- Sidebar ----------------
st.sidebar.header("⚙️ Settings")

ticker = st.sidebar.text_input("Stock Ticker", "AAPL")

start_date = st.sidebar.date_input("Start Date", value=None)
end_date = st.sidebar.date_input("End Date", value=None)

epochs = st.sidebar.slider("Epochs", 1, 50, 5)

model_path = f"{ticker}_model.h5"

# ---------------- Main ----------------

if st.button("Run Prediction"):

    if start_date is None or end_date is None:
        st.error("Please select start and end date.")
    else:

        with st.spinner("Downloading data..."):
            data = yf.download(ticker, start=start_date, end=end_date)

        if data.empty:
            st.error("Invalid ticker or date range.")
        else:
            close_prices = data['Close'].values.reshape(-1,1)

            scaler = MinMaxScaler(feature_range=(0,1))
            scaled_data = scaler.fit_transform(close_prices)

            X, y = [], []

            for i in range(60, len(scaled_data)):
                X.append(scaled_data[i-60:i, 0])
                y.append(scaled_data[i, 0])

            X, y = np.array(X), np.array(y)
            X = np.reshape(X, (X.shape[0], X.shape[1], 1))

            split = int(0.8 * len(X))
            X_train, X_test = X[:split], X[split:]
            y_train, y_test = y[:split], y[split:]

            # ---------------- Model Load or Train ----------------
            if os.path.exists(model_path):
                st.info("Loading saved model...")
                model = load_model(model_path)
            else:
                st.info("Training new model...")

                model = Sequential()
                model.add(Input(shape=(X_train.shape[1], 1)))
                model.add(LSTM(50, return_sequences=True))
                model.add(Dropout(0.2))
                model.add(LSTM(50))
                model.add(Dropout(0.2))
                model.add(Dense(1))

                model.compile(optimizer='adam', loss='mean_squared_error')
                model.fit(X_train, y_train, epochs=epochs, batch_size=32, verbose=0)

                model.save(model_path)
                st.success("Model saved!")

            # ---------------- Prediction ----------------
            predictions = model.predict(X_test)
            predictions = scaler.inverse_transform(predictions)
            y_test_scaled = scaler.inverse_transform(y_test.reshape(-1,1))

            rmse = math.sqrt(mean_squared_error(y_test_scaled, predictions))

            st.subheader("📊 Model Performance")
            st.write("RMSE:", round(rmse, 4))

            fig = plt.figure(figsize=(10,5))
            plt.plot(y_test_scaled, label="Actual Price")
            plt.plot(predictions, label="Predicted Price")
            plt.legend()
            plt.title(f"{ticker} Stock Price Prediction")
            plt.xlabel("Time")
            plt.ylabel("Price")

            st.pyplot(fig)