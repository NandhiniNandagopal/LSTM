import streamlit as st
import numpy as np
from tensorflow.keras.models import load_model
from sklearn.preprocessing import MinMaxScaler

st.set_page_config(
    page_title="Stock Price Prediction (LSTM)",
    layout="centered"
)

st.title("📈 Stock Price Prediction")
st.caption("LSTM-based Time Series Forecasting")

# Load trained model
model = load_model("LSTM(eg).h5")

st.divider()

st.subheader("Enter Last 60 Stock Prices")

st.write("Enter **60 previous closing prices** (one per line):")

prices_text = st.text_area(
    "Stock Prices",
    height=200,
    placeholder="Example:\n82.5\n83.1\n81.9\n..."
)

if st.button("Predict Next Price"):
    try:
        prices = [float(x) for x in prices_text.splitlines() if x.strip() != ""]

        if len(prices) != 60:
            st.error("⚠️ Please enter exactly 60 values.")
        else:
            prices_array = np.array(prices).reshape(-1, 1)

            # Scale input
            scaler = MinMaxScaler(feature_range=(0, 1))
            scaled_prices = scaler.fit_transform(prices_array)

            # Reshape for LSTM (1, 60, 1)
            X_input = scaled_prices.reshape(1, 60, 1)

            # Predict
            prediction = model.predict(X_input)

            # Take last predicted value
            predicted_scaled = prediction[0, -1, 0]
            predicted_price = scaler.inverse_transform(
                np.array([[predicted_scaled]])
            )[0][0]

            st.success(f"📊 Predicted Next Stock Price: **{predicted_price:.2f}**")

    except Exception as e:
        st.error("Invalid input. Please enter numeric values only.")

st.divider()
st.caption("LSTM • Streamlit App")
