# Stock Market RNN Prediction

A simple LSTM-based Recurrent Neural Network for stock price prediction.

## Features
- Fetches real stock data using Yahoo Finance
- Normalizes data for training
- Builds LSTM RNN model with 2 layers
- Trains and evaluates on train/test split
- Predicts future stock prices
- Interactive Streamlit web interface
- Visualizes actual vs predicted prices with Plotly
- Calculates RMSE and MAPE error metrics
- Real-time training progress

## Installation

```bash
pip install -r requirements.txt
```

## Usage

### Option 1: Streamlit Web App (Recommended)
```bash
streamlit run app.py
```
This will open an interactive web interface at `http://localhost:8501`

### Option 2: Command Line Script
```bash
python stock_rnn.py
```

## Configuration

### Streamlit App (app.py)
Configure directly in the sidebar:
- **Stock Symbol**: Enter any stock ticker (e.g., AAPL, MSFT, GOOGL)
- **Historical Days**: Select how many days of historical data to use (30-730 days)
- **Lookback Period**: Number of past days for prediction (10-120)
- **Training Epochs**: Number of training iterations (10-100)
- **Batch Size**: Training batch size (8-64)
- **Train/Test Split**: Ratio for splitting data (60%-95%)

### Command Line Script (stock_rnn.py)
Edit the following variables at the top:

- `STOCK_SYMBOL`: Stock symbol (default: "AAPL")
- `LOOKBACK`: Number of past days for prediction (default: 60)
- `EPOCHS`: Training epochs (default: 50)
- `BATCH_SIZE`: Batch size (default: 32)

## Output

- **Streamlit App**: Interactive dashboard with real-time predictions, charts, and metrics
- `stock_prediction.png`: Visualization of predictions (command line version)
- `stock_rnn_model.h5`: Trained model file

## Model Architecture

- LSTM Layer 1: 128 units
- Dropout: 20%
- LSTM Layer 2: 64 units
- Dropout: 20%
- Dense Layer: 32 units
- Output Layer: 1 unit

## Notes

- For better predictions, use at least 2+ years of historical data
- The model predicts normalized prices, which are then inverse-transformed to actual prices
- RMSE (Root Mean Squared Error) and MAPE (Mean Absolute Percentage Error) show prediction accuracy
- The app automatically saves the trained model after training completes

## Streamlit App Features

- **Real-time Data Loading**: Fetch latest stock data from Yahoo Finance
- **Interactive Configuration**: Adjust model parameters via sidebar sliders
- **Live Training Progress**: Monitor training progress with epoch counter
- **Performance Metrics**: RMSE and MAPE error calculations
- **Interactive Charts**: Plotly-based visualizations for zooming and hover information
- **Error Analysis**: View prediction errors over time
- **Next Day Prediction**: Get AI-predicted price for the next trading day
- **Price Change Indicator**: Shows expected price movement percentage
