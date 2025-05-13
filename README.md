# Real-time Forex Forecasting Tool

This application provides real-time forex forecasting and technical analysis for the following currency pairs:
- GBP/JPY
- NZD/USD
- NZD/JPY
- USD/JPY

## Features

- Real-time price data fetching
- Technical indicators including:
  - Simple Moving Average (SMA)
  - Exponential Moving Average (EMA)
  - Relative Strength Index (RSI)
  - Bollinger Bands
- Interactive candlestick charts
- Technical analysis signals and alerts
- User-friendly web interface

## Installation

1. Clone this repository
2. Install the required dependencies:
```bash
pip install -r requirements.txt
```

## Usage

1. Run the Streamlit application:
```bash
streamlit run forex_forecast.py
```

2. Open your web browser and navigate to the URL shown in the terminal (typically http://localhost:8501)

3. Select a currency pair from the sidebar to view its real-time data and analysis

## Technical Indicators

The application uses several technical indicators to provide trading signals:

- **RSI (Relative Strength Index)**: 
  - Overbought: > 70
  - Oversold: < 30

- **Bollinger Bands**:
  - Price above upper band: Potential overbought
  - Price below lower band: Potential oversold

- **Moving Averages**:
  - SMA above EMA: Potential bullish trend
  - SMA below EMA: Potential bearish trend

## Disclaimer

This tool is for educational purposes only. Forex trading involves significant risk of loss and is not suitable for all investors. Always do your own research and consult with a financial advisor before making any trading decisions. 