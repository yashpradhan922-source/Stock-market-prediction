import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.optimizers import Adam
import yfinance as yf
from datetime import datetime, timedelta
import os

# ==================== Page Configuration ====================
st.set_page_config(
    page_title="Stock Price Prediction RNN",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.title("📈 Stock Market RNN Prediction")
st.markdown("Use LSTM neural networks to predict future stock prices")

# ==================== Sidebar Configuration ====================
st.sidebar.header("⚙️ Configuration")

stock_symbol = st.sidebar.text_input("Stock Symbol", value="AAPL", help="e.g., AAPL, MSFT, GOOGL")
days_back = st.sidebar.slider("Historical Days", min_value=30, max_value=730, value=365, step=30)
lookback = st.sidebar.slider("Lookback Period", min_value=10, max_value=120, value=60)
epochs = st.sidebar.slider("Training Epochs", min_value=10, max_value=100, value=50)
batch_size = st.sidebar.slider("Batch Size", min_value=8, max_value=64, value=32, step=8)
train_size = st.sidebar.slider("Train/Test Split", min_value=0.6, max_value=0.95, value=0.8, step=0.05)

st.sidebar.markdown("---")
st.sidebar.info("Model will train on historical data and predict next day's price.")

# ==================== Data Preparation ====================
@st.cache_data
def load_stock_data(symbol, days):
    """Load stock data from Yahoo Finance"""
    start_date = (datetime.now() - timedelta(days=days)).strftime("%Y-%m-%d")
    end_date = datetime.now().strftime("%Y-%m-%d")
    
    try:
        data = yf.download(symbol, start=start_date, end=end_date, progress=False)
        if data.empty:
            st.error(f"No data found for {symbol}. Check the stock symbol.")
            return None
        return data['Close'].values.reshape(-1, 1), (data.index[0], data.index[-1])
    except Exception as e:
        st.error(f"Error loading data: {str(e)}")
        return None

def preprocess_data(data, lookback=60, train_size=0.8):
    """Normalize data and create sequences"""
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaled_data = scaler.fit_transform(data)
    
    X, y = [], []
    for i in range(len(scaled_data) - lookback):
        X.append(scaled_data[i:i + lookback])
        y.append(scaled_data[i + lookback])
    
    X, y = np.array(X), np.array(y)
    
    split_idx = int(len(X) * train_size)
    X_train, X_test = X[:split_idx], X[split_idx:]
    y_train, y_test = y[:split_idx], y[split_idx:]
    
    return X_train, X_test, y_train, y_test, scaler

# ==================== Model Building ====================
def build_model(input_shape):
    """Build LSTM RNN model"""
    model = Sequential([
        LSTM(128, activation='relu', return_sequences=True, input_shape=input_shape),
        Dropout(0.2),
        LSTM(64, activation='relu', return_sequences=False),
        Dropout(0.2),
        Dense(32, activation='relu'),
        Dense(1)
    ])
    model.compile(optimizer=Adam(learning_rate=0.001), loss='mse', metrics=['mae'])
    return model

# ==================== Training with Progress ====================
class StreamlitCallback(tf.keras.callbacks.Callback):
    def __init__(self, progress_bar, status_text, epochs):
        self.progress_bar = progress_bar
        self.status_text = status_text
        self.epochs = epochs
    
    def on_epoch_end(self, epoch, logs=None):
        progress = (epoch + 1) / self.epochs
        self.progress_bar.progress(progress)
        self.status_text.text(f"Training: Epoch {epoch + 1}/{self.epochs} - Loss: {logs['loss']:.4f}")

def train_model(model, X_train, y_train, X_test, y_test, epochs=50, batch_size=32):
    """Train the LSTM model"""
    progress_bar = st.progress(0)
    status_text = st.empty()
    
    callback = StreamlitCallback(progress_bar, status_text, epochs)
    
    history = model.fit(
        X_train, y_train,
        epochs=epochs,
        batch_size=batch_size,
        validation_data=(X_test, y_test),
        callbacks=[callback],
        verbose=0
    )
    return history

# ==================== Prediction & Evaluation ====================
def evaluate_model(model, X_test, y_test, scaler):
    """Evaluate model and inverse transform predictions"""
    y_pred = model.predict(X_test, verbose=0)
    
    y_test_actual = scaler.inverse_transform(y_test)
    y_pred_actual = scaler.inverse_transform(y_pred)
    
    rmse = np.sqrt(mean_squared_error(y_test_actual, y_pred_actual))
    mape = np.mean(np.abs((y_test_actual - y_pred_actual) / y_test_actual)) * 100
    
    return y_test_actual, y_pred_actual, rmse, mape

def predict_next_day(model, X_test, scaler):
    """Predict next day stock price"""
    last_sequence = X_test[-1]
    next_pred = model.predict(last_sequence.reshape(1, len(last_sequence), 1), verbose=0)
    next_price = scaler.inverse_transform(next_pred)
    return next_price[0][0]

# ==================== Visualization ====================
def plot_predictions(y_test, y_pred, stock_symbol):
    """Plot actual vs predicted prices using Plotly"""
    fig = go.Figure()
    
    fig.add_trace(go.Scatter(
        y=y_test.flatten(),
        mode='lines',
        name='Actual Price',
        line=dict(color='blue', width=2)
    ))
    
    fig.add_trace(go.Scatter(
        y=y_pred.flatten(),
        mode='lines',
        name='Predicted Price',
        line=dict(color='red', width=2)
    ))
    
    fig.update_layout(
        title=f'{stock_symbol} - Actual vs Predicted Price',
        xaxis_title='Time Steps',
        yaxis_title='Price ($)',
        hovermode='x unified',
        height=500,
        template='plotly_white'
    )
    
    return fig

def plot_error(y_test, y_pred):
    """Plot prediction error"""
    error = (y_test - y_pred).flatten()
    
    fig = go.Figure()
    
    fig.add_trace(go.Scatter(
        y=error,
        mode='lines',
        fill='tozeroy',
        name='Prediction Error',
        line=dict(color='red', width=1)
    ))
    
    fig.update_layout(
        title='Prediction Error Over Time',
        xaxis_title='Time Steps',
        yaxis_title='Error ($)',
        hovermode='x',
        height=400,
        template='plotly_white'
    )
    
    return fig

# ==================== Main Application ====================
def main():
    col1, col2 = st.columns([3, 1])
    
    with col1:
        st.subheader(f"Analyzing {stock_symbol.upper()}")
    
    with col2:
        train_button = st.button("🚀 Train Model", key="train", use_container_width=True)
    
    # Load data
    st.info(f"📥 Loading {days_back} days of historical data...")
    data_result = load_stock_data(stock_symbol.upper(), days_back)
    
    if data_result is None:
        st.stop()
    
    raw_data, (start_date, end_date) = data_result
    
    st.success(f"✅ Data loaded: {len(raw_data)} trading days ({start_date.date()} to {end_date.date()})")
    
    # Display data info
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Current Price", f"${raw_data[-1][0]:.2f}")
    with col2:
        st.metric("Min Price", f"${raw_data.min():.2f}")
    with col3:
        st.metric("Max Price", f"${raw_data.max():.2f}")
    with col4:
        st.metric("Avg Price", f"${raw_data.mean():.2f}")
    
    # Show historical data
    with st.expander("📊 View Historical Data"):
        df = pd.DataFrame(raw_data, columns=['Close Price'])
        st.line_chart(df)
    
    # Preprocess data
    st.subheader("🔄 Data Preprocessing")
    with st.spinner("Preprocessing data..."):
        X_train, X_test, y_train, y_test, scaler = preprocess_data(raw_data, lookback, train_size)
    
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Training Samples", len(X_train))
    with col2:
        st.metric("Test Samples", len(X_test))
    with col3:
        st.metric("Sequence Length", lookback)
    
    # Train model
    if train_button:
        st.subheader("🤖 Training Model")
        
        with st.spinner("Building model architecture..."):
            model = build_model((lookback, 1))
        
        st.info(f"Model: 2-layer LSTM (128, 64 units) | Epochs: {epochs} | Batch Size: {batch_size}")
        
        with st.spinner("Training..."):
            history = train_model(model, X_train, y_train, X_test, y_test, epochs, batch_size)
        
        st.success("✅ Training completed!")
        
        # Evaluation
        st.subheader("📈 Model Evaluation")
        y_test_actual, y_pred_actual, rmse, mape = evaluate_model(model, X_test, y_test, scaler)
        
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("RMSE", f"${rmse:.2f}")
        with col2:
            st.metric("MAPE", f"{mape:.2f}%")
        with col3:
            st.metric("Test Samples", len(y_test_actual))
        
        # Plot predictions
        st.subheader("📊 Predictions vs Actual")
        fig1 = plot_predictions(y_test_actual, y_pred_actual, stock_symbol.upper())
        st.plotly_chart(fig1, use_container_width=True)
        
        # Plot error
        st.subheader("❌ Prediction Error Analysis")
        fig2 = plot_error(y_test_actual, y_pred_actual)
        st.plotly_chart(fig2, use_container_width=True)
        
        # Next day prediction
        st.subheader("🔮 Next Day Prediction")
        next_day_price = predict_next_day(model, X_test, scaler)
        
        current_price = raw_data[-1][0]
        change = next_day_price - current_price
        change_percent = (change / current_price) * 100
        
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Current Price", f"${current_price:.2f}")
        with col2:
            st.metric("Predicted Next Day", f"${next_day_price:.2f}", f"{change:+.2f} ({change_percent:+.2f}%)")
        with col3:
            st.metric("Expected Change", f"${change:.2f}")
        
        # Save model
        model_path = 'stock_rnn_model.h5'
        model.save(model_path)
        st.success(f"✅ Model saved as '{model_path}'")

if __name__ == "__main__":
    main()
