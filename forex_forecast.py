import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
from sklearn.preprocessing import MinMaxScaler
from sklearn.ensemble import RandomForestRegressor
import plotly.graph_objects as go
from datetime import datetime, timedelta

# Configure Streamlit page
st.set_page_config(page_title="Forex Forecasting Tool", layout="wide")
st.title("Real-time Forex Forecasting Tool")

# Define currency pairs
CURRENCY_PAIRS = {
    # Forex Pairs
    "GBP/JPY": "GBPJPY=X",
    "NZD/USD": "NZDUSD=X",
    "NZD/JPY": "NZDJPY=X",
    "USD/JPY": "USDJPY=X",
    "EUR/USD": "EURUSD=X",
    "GBP/USD": "GBPUSD=X",
    "USD/CHF": "USDCHF=X",
    "AUD/USD": "AUDUSD=X",
    "USD/CAD": "USDCAD=X",
    
    # Cryptocurrencies
    "BTC/USD": "BTC-USD",
    "ETH/USD": "ETH-USD",
    "BNB/USD": "BNB-USD",
    "XRP/USD": "XRP-USD",
    "SOL/USD": "SOL-USD",
    "ADA/USD": "ADA-USD",
    "DOGE/USD": "DOGE-USD",
    "DOT/USD": "DOT-USD",
    "LINK/USD": "LINK-USD",
    "UNI/USD": "UNI-USD"
}

def fetch_forex_data(pair, period="1d", interval="1m"):
    """Fetch real-time forex/crypto data using yfinance"""
    try:
        # Ensure pair is a string
        if not isinstance(pair, str):
            pair = str(pair)
            
        # For forex pairs, ensure proper format
        if pair.endswith('=X'):
            yf_symbol = pair
        else:
            # For crypto pairs, ensure proper format
            yf_symbol = pair.replace('/', '-')
            
        # Download data
        data = yf.download(yf_symbol, period=period, interval=interval)
        
        if data.empty:
            st.error(f"No data available for {yf_symbol}")
            return None
        
        # Ensure we have all required columns
        required_columns = ['Open', 'High', 'Low', 'Close']
        if not all(col in data.columns for col in required_columns):
            st.error(f"Missing required price columns in the data for {yf_symbol}")
            return None
            
        # Create a clean DataFrame with proper index
        df = pd.DataFrame()
        df['Open'] = data['Open']
        df['High'] = data['High']
        df['Low'] = data['Low']
        df['Close'] = data['Close']
        
        # Set the index properly
        df.index = pd.to_datetime(data.index)
        df.index.name = 'Datetime'
            
        return df
    except Exception as e:
        st.error(f"Error fetching data for {pair}: {str(e)}")
        return None

def calculate_technical_indicators(df):
    """Calculate technical indicators for the dataframe"""
    try:
        # Ensure we have the required columns
        required_columns = ['Open', 'High', 'Low', 'Close']
        if not all(col in df.columns for col in required_columns):
            st.error("Missing required price columns in the data")
            return None
        
        # Calculate Simple Moving Average (20 periods)
        df['SMA_20'] = df['Close'].rolling(window=20, min_periods=1).mean()
        
        # Calculate Exponential Moving Average (20 periods)
        df['EMA_20'] = df['Close'].ewm(span=20, adjust=False, min_periods=1).mean()
        
        # Calculate RSI (14 periods)
        delta = df['Close'].diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=14, min_periods=1).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=14, min_periods=1).mean()
        rs = gain / loss
        df['RSI'] = 100 - (100 / (1 + rs))
        
        # Calculate Bollinger Bands
        df['BB_middle'] = df['Close'].rolling(window=20, min_periods=1).mean()
        df['BB_std'] = df['Close'].rolling(window=20, min_periods=1).std()
        df['BB_upper'] = df['BB_middle'] + (df['BB_std'] * 2)
        df['BB_lower'] = df['BB_middle'] - (df['BB_std'] * 2)
        
        return df
    except Exception as e:
        st.error(f"Error calculating technical indicators: {str(e)}")
        return None

def detect_order_blocks(df, window=3):
    """Detect order blocks using price action"""
    try:
        # Create a copy of the DataFrame to avoid SettingWithCopyWarning
        df = df.copy()
        
        # Ensure we have a proper index
        if not isinstance(df.index, pd.DatetimeIndex):
            df.index = pd.to_datetime(df.index)
            df.index.name = 'Datetime'
        
        # Initialize order block columns
        df['Bullish_OB'] = False
        df['Bearish_OB'] = False
        
        # Calculate rolling highs and lows
        high_3 = df['High'].rolling(window=window, min_periods=1).max()
        low_3 = df['Low'].rolling(window=window, min_periods=1).min()
        
        # Get previous candle data
        prev_close = df['Close'].shift(1)
        prev_open = df['Open'].shift(1)
        
        # Fill NaN values in shifted data
        prev_close = prev_close.bfill()
        prev_open = prev_open.bfill()
        
        # Detect bullish order blocks
        bullish_conditions = (
            (df['Close'] > df['Open']) &  # Current candle is bullish
            (df['Low'] == low_3) &        # Current low is the lowest in window
            (prev_close < prev_open)      # Previous candle was bearish
        )
        
        # Detect bearish order blocks
        bearish_conditions = (
            (df['Close'] < df['Open']) &  # Current candle is bearish
            (df['High'] == high_3) &      # Current high is the highest in window
            (prev_close > prev_open)      # Previous candle was bullish
        )
        
        # Apply conditions to DataFrame
        df.loc[bullish_conditions, 'Bullish_OB'] = True
        df.loc[bearish_conditions, 'Bearish_OB'] = True
        
        return df
    except Exception as e:
        st.error(f"Error detecting order blocks: {str(e)}")
        return None

def detect_fair_value_gaps(df):
    """Detect Fair Value Gaps in price action"""
    try:
        # Initialize FVG columns
        df['Bullish_FVG'] = False
        df['Bearish_FVG'] = False
        
        # Detect bullish FVG
        bullish_fvg = (
            (df['Low'].shift(2) > df['High'].shift(1)) & 
            (df['Close'] > df['Open'])
        )
        df.loc[bullish_fvg, 'Bullish_FVG'] = True
        
        # Detect bearish FVG
        bearish_fvg = (
            (df['High'].shift(2) < df['Low'].shift(1)) & 
            (df['Close'] < df['Open'])
        )
        df.loc[bearish_fvg, 'Bearish_FVG'] = True
        
        return df
    except Exception as e:
        st.error(f"Error detecting fair value gaps: {str(e)}")
        return None

def analyze_liquidity(df, window=20):
    """Analyze liquidity levels"""
    try:
        # Calculate previous highs and lows
        df['Prev_High'] = df['High'].rolling(window=window, min_periods=1).max()
        df['Prev_Low'] = df['Low'].rolling(window=window, min_periods=1).min()
        
        # Initialize liquidity sweep columns
        df['Liquidity_Sweep_High'] = False
        df['Liquidity_Sweep_Low'] = False
        
        # Detect liquidity sweeps
        high_sweep = (df['High'] > df['Prev_High']) & (df['Close'] < df['Open'])
        low_sweep = (df['Low'] < df['Prev_Low']) & (df['Close'] > df['Open'])
        
        df.loc[high_sweep, 'Liquidity_Sweep_High'] = True
        df.loc[low_sweep, 'Liquidity_Sweep_Low'] = True
        
        return df
    except Exception as e:
        st.error(f"Error analyzing liquidity: {str(e)}")
        return None

def calculate_trading_levels(df):
    """Calculate trading levels including entry, exit, take profit and stop loss"""
    try:
        # Initialize trading level columns
        df['Entry_Price'] = None
        df['Stop_Loss'] = None
        df['Take_Profit'] = None
        df['Exit_Price'] = None
        df['Signal_Type'] = None  # 'BUY' or 'SELL'
        
        # Calculate Average True Range (ATR) for stop loss and take profit
        df['TR'] = pd.DataFrame({
            'HL': df['High'] - df['Low'],
            'HC': abs(df['High'] - df['Close'].shift(1)),
            'LC': abs(df['Low'] - df['Close'].shift(1))
        }).max(axis=1)
        df['ATR'] = df['TR'].rolling(window=14).mean()
        
        # Calculate recent high and low for the last 20 periods
        df['Recent_High'] = df['High'].rolling(window=20).max()
        df['Recent_Low'] = df['Low'].rolling(window=20).min()
        
        # Generate trading signals with levels
        for i in range(1, len(df)):
            # Bullish Setup
            if (df['Bullish_OB'].iloc[i] and 
                df['RSI'].iloc[i] < 30 and 
                df['Close'].iloc[i] < df['BB_lower'].iloc[i]):
                
                df.loc[df.index[i], 'Signal_Type'] = 'BUY'
                df.loc[df.index[i], 'Entry_Price'] = df['Close'].iloc[i]
                df.loc[df.index[i], 'Stop_Loss'] = df['Low'].iloc[i] - (df['ATR'].iloc[i] * 1.5)
                df.loc[df.index[i], 'Take_Profit'] = df['Close'].iloc[i] + (df['ATR'].iloc[i] * 3)
                
            # Bearish Setup
            elif (df['Bearish_OB'].iloc[i] and 
                  df['RSI'].iloc[i] > 70 and 
                  df['Close'].iloc[i] > df['BB_upper'].iloc[i]):
                
                df.loc[df.index[i], 'Signal_Type'] = 'SELL'
                df.loc[df.index[i], 'Entry_Price'] = df['Close'].iloc[i]
                df.loc[df.index[i], 'Stop_Loss'] = df['High'].iloc[i] + (df['ATR'].iloc[i] * 1.5)
                df.loc[df.index[i], 'Take_Profit'] = df['Close'].iloc[i] - (df['ATR'].iloc[i] * 3)
            
            # Check for exit conditions
            if df['Signal_Type'].iloc[i-1] == 'BUY':
                if (df['Close'].iloc[i] <= df['Stop_Loss'].iloc[i-1] or 
                    df['Close'].iloc[i] >= df['Take_Profit'].iloc[i-1]):
                    df.loc[df.index[i], 'Exit_Price'] = df['Close'].iloc[i]
                    
            elif df['Signal_Type'].iloc[i-1] == 'SELL':
                if (df['Close'].iloc[i] >= df['Stop_Loss'].iloc[i-1] or 
                    df['Close'].iloc[i] <= df['Take_Profit'].iloc[i-1]):
                    df.loc[df.index[i], 'Exit_Price'] = df['Close'].iloc[i]
        
        return df
    except Exception as e:
        st.error(f"Error calculating trading levels: {str(e)}")
        return None

def generate_trading_signals(df):
    """Generate trading signals based on SMC principles"""
    try:
        signals = []
        
        # Calculate trading levels
        df = calculate_trading_levels(df)
        if df is None:
            return []
        
        # Get the latest signal
        latest_signal = df.iloc[-1]
        
        if latest_signal['Signal_Type'] == 'BUY':
            signals.append(f"BUY Signal")
            signals.append(f"Entry: {latest_signal['Entry_Price']:.4f}")
            signals.append(f"Stop Loss: {latest_signal['Stop_Loss']:.4f}")
            signals.append(f"Take Profit: {latest_signal['Take_Profit']:.4f}")
            signals.append(f"Risk: {abs(latest_signal['Entry_Price'] - latest_signal['Stop_Loss']):.4f}")
            signals.append(f"Reward: {abs(latest_signal['Take_Profit'] - latest_signal['Entry_Price']):.4f}")
            signals.append(f"Risk:Reward Ratio: {abs(latest_signal['Take_Profit'] - latest_signal['Entry_Price']) / abs(latest_signal['Entry_Price'] - latest_signal['Stop_Loss']):.2f}")
            
        elif latest_signal['Signal_Type'] == 'SELL':
            signals.append(f"SELL Signal")
            signals.append(f"Entry: {latest_signal['Entry_Price']:.4f}")
            signals.append(f"Stop Loss: {latest_signal['Stop_Loss']:.4f}")
            signals.append(f"Take Profit: {latest_signal['Take_Profit']:.4f}")
            signals.append(f"Risk: {abs(latest_signal['Stop_Loss'] - latest_signal['Entry_Price']):.4f}")
            signals.append(f"Reward: {abs(latest_signal['Entry_Price'] - latest_signal['Take_Profit']):.4f}")
            signals.append(f"Risk:Reward Ratio: {abs(latest_signal['Entry_Price'] - latest_signal['Take_Profit']) / abs(latest_signal['Stop_Loss'] - latest_signal['Entry_Price']):.2f}")
        
        # Check for recent order blocks
        if df['Bullish_OB'].iloc[-1]:
            signals.append("Bullish Order Block detected - Potential buying opportunity")
        if df['Bearish_OB'].iloc[-1]:
            signals.append("Bearish Order Block detected - Potential selling opportunity")
        
        # Check for Fair Value Gaps
        if df['Bullish_FVG'].iloc[-1]:
            signals.append("Bullish Fair Value Gap detected - Price may move up to fill the gap")
        if df['Bearish_FVG'].iloc[-1]:
            signals.append("Bearish Fair Value Gap detected - Price may move down to fill the gap")
        
        # Check for liquidity sweeps
        if df['Liquidity_Sweep_High'].iloc[-1]:
            signals.append("Liquidity sweep at highs - Potential reversal to the downside")
        if df['Liquidity_Sweep_Low'].iloc[-1]:
            signals.append("Liquidity sweep at lows - Potential reversal to the upside")
        
        return signals
    except Exception as e:
        st.error(f"Error generating trading signals: {str(e)}")
        return []

def plot_forex_data(df, pair):
    """Create interactive plot using Plotly"""
    try:
        fig = go.Figure()
        
        # Add candlestick chart
        fig.add_trace(go.Candlestick(
            x=df.index,
            open=df['Open'],
            high=df['High'],
            low=df['Low'],
            close=df['Close'],
            name='Price'
        ))
        
        # Add technical indicators
        fig.add_trace(go.Scatter(x=df.index, y=df['SMA_20'], name='SMA 20', line=dict(color='blue')))
        fig.add_trace(go.Scatter(x=df.index, y=df['EMA_20'], name='EMA 20', line=dict(color='orange')))
        fig.add_trace(go.Scatter(x=df.index, y=df['BB_upper'], name='BB Upper', line=dict(color='gray')))
        fig.add_trace(go.Scatter(x=df.index, y=df['BB_lower'], name='BB Lower', line=dict(color='gray')))
        
        # Add order blocks
        bullish_ob = df[df['Bullish_OB']]
        bearish_ob = df[df['Bearish_OB']]
        
        if not bullish_ob.empty:
            fig.add_trace(go.Scatter(
                x=bullish_ob.index,
                y=bullish_ob['Low'],
                mode='markers',
                marker=dict(color='green', size=10),
                name='Bullish OB'
            ))
        
        if not bearish_ob.empty:
            fig.add_trace(go.Scatter(
                x=bearish_ob.index,
                y=bearish_ob['High'],
                mode='markers',
                marker=dict(color='red', size=10),
                name='Bearish OB'
            ))
        
        fig.update_layout(
            title=f'{pair} Price Chart with SMC Analysis',
            xaxis_title='Date',
            yaxis_title='Price',
            height=600
        )
        
        return fig
    except Exception as e:
        st.error(f"Error creating plot: {str(e)}")
        return None

def predict_price_smc(df, lookback=20):
    """Predict price movement using SMC principles"""
    try:
        # Create features based on SMC concepts
        df['OB_Strength'] = 0
        df['FVG_Strength'] = 0
        df['Liquidity_Strength'] = 0
        
        # Calculate Order Block strength
        df.loc[df['Bullish_OB'], 'OB_Strength'] = 1
        df.loc[df['Bearish_OB'], 'OB_Strength'] = -1
        
        # Calculate FVG strength
        df.loc[df['Bullish_FVG'], 'FVG_Strength'] = 1
        df.loc[df['Bearish_FVG'], 'FVG_Strength'] = -1
        
        # Calculate Liquidity strength
        df.loc[df['Liquidity_Sweep_Low'], 'Liquidity_Strength'] = 1
        df.loc[df['Liquidity_Sweep_High'], 'Liquidity_Strength'] = -1
        
        # Calculate price momentum
        df['Price_Momentum'] = df['Close'].pct_change(periods=lookback)
        
        # Calculate RSI momentum
        df['RSI_Momentum'] = df['RSI'].diff(periods=lookback)
        
        # Create prediction features
        features = ['OB_Strength', 'FVG_Strength', 'Liquidity_Strength', 
                   'Price_Momentum', 'RSI_Momentum', 'RSI']
        
        # Prepare data for prediction
        X = df[features].copy()
        y = df['Close'].shift(-1)  # Next day's price
        
        # Drop NaN values from both X and y
        valid_indices = ~(X.isna().any(axis=1) | y.isna())
        X = X[valid_indices]
        y = y[valid_indices]
        
        # Ensure we have enough data
        if len(X) < 2:
            st.warning("Not enough data for prediction")
            return None, None
        
        # Scale the features
        scaler = MinMaxScaler()
        X_scaled = scaler.fit_transform(X)
        
        # Train Random Forest model
        model = RandomForestRegressor(n_estimators=100, random_state=42)
        model.fit(X_scaled, y)
        
        # Make prediction for the next period
        latest_features = scaler.transform(X.iloc[-1:])
        predicted_price = model.predict(latest_features)[0]
        
        # Calculate prediction confidence
        confidence = model.score(X_scaled, y)
        
        return predicted_price, confidence
        
    except Exception as e:
        st.error(f"Error in price prediction: {str(e)}")
        return None, None

def generate_smc_trading_calls(df):
    """Generate detailed trading calls based on SMC analysis"""
    try:
        calls = []
        
        # Get latest data
        latest = df.iloc[-1]
        
        # Analyze Order Blocks
        if latest['Bullish_OB']:
            calls.append({
                'type': 'BUY',
                'strength': 'Strong',
                'reason': 'Bullish Order Block detected',
                'entry': latest['Close'],
                'stop_loss': latest['Low'] - (latest['ATR'] * 1.5),
                'take_profit': latest['Close'] + (latest['ATR'] * 3)
            })
        elif latest['Bearish_OB']:
            calls.append({
                'type': 'SELL',
                'strength': 'Strong',
                'reason': 'Bearish Order Block detected',
                'entry': latest['Close'],
                'stop_loss': latest['High'] + (latest['ATR'] * 1.5),
                'take_profit': latest['Close'] - (latest['ATR'] * 3)
            })
            
        # Analyze Fair Value Gaps
        if latest['Bullish_FVG']:
            calls.append({
                'type': 'BUY',
                'strength': 'Moderate',
                'reason': 'Bullish Fair Value Gap detected',
                'entry': latest['Close'],
                'stop_loss': latest['Low'] - (latest['ATR'] * 1),
                'take_profit': latest['Close'] + (latest['ATR'] * 2)
            })
        elif latest['Bearish_FVG']:
            calls.append({
                'type': 'SELL',
                'strength': 'Moderate',
                'reason': 'Bearish Fair Value Gap detected',
                'entry': latest['Close'],
                'stop_loss': latest['High'] + (latest['ATR'] * 1),
                'take_profit': latest['Close'] - (latest['ATR'] * 2)
            })
            
        # Analyze Liquidity
        if latest['Liquidity_Sweep_Low']:
            calls.append({
                'type': 'BUY',
                'strength': 'Strong',
                'reason': 'Liquidity sweep at lows - Potential reversal',
                'entry': latest['Close'],
                'stop_loss': latest['Low'] - (latest['ATR'] * 1),
                'take_profit': latest['Close'] + (latest['ATR'] * 2)
            })
        elif latest['Liquidity_Sweep_High']:
            calls.append({
                'type': 'SELL',
                'strength': 'Strong',
                'reason': 'Liquidity sweep at highs - Potential reversal',
                'entry': latest['Close'],
                'stop_loss': latest['High'] + (latest['ATR'] * 1),
                'take_profit': latest['Close'] - (latest['ATR'] * 2)
            })
            
        return calls
        
    except Exception as e:
        st.error(f"Error generating trading calls: {str(e)}")
        return []

def main():
    try:
        # Sidebar for currency pair selection
        selected_pair = st.sidebar.selectbox(
            "Select Currency Pair",
            list(CURRENCY_PAIRS.keys())
        )
        
        # Add time period selection
        time_period = st.sidebar.selectbox(
            "Select Time Period",
            ["1d", "5d", "1mo", "3mo", "6mo", "1y"]
        )
        
        # Add interval selection
        interval = st.sidebar.selectbox(
            "Select Interval",
            ["1m", "5m", "15m", "30m", "1h", "1d"]
        )
        
        # Get the yfinance symbol for the selected pair
        yf_symbol = CURRENCY_PAIRS[selected_pair]
        
        # Fetch data
        data = fetch_forex_data(yf_symbol, period=time_period, interval=interval)
        
        if data is not None and not data.empty:
            # Calculate technical indicators
            data = calculate_technical_indicators(data)
            if data is None:
                return
            
            # Apply SMC analysis
            data = detect_order_blocks(data)
            if data is None:
                return
            
            data = detect_fair_value_gaps(data)
            if data is None:
                return
            
            data = analyze_liquidity(data)
            if data is None:
                return
            
            # Generate trading signals
            signals = generate_trading_signals(data)
            
            # Display current price and indicators
            col1, col2, col3 = st.columns(3)
            with col1:
                current_price = float(data['Close'].iloc[-1])
                st.metric("Current Price", f"{current_price:.4f}")
            with col2:
                rsi_value = float(data['RSI'].iloc[-1])
                st.metric("RSI", f"{rsi_value:.2f}")
            with col3:
                sma_value = float(data['SMA_20'].iloc[-1])
                st.metric("SMA 20", f"{sma_value:.4f}")
            
            # Plot the data
            fig = plot_forex_data(data, selected_pair)
            if fig is not None:
                st.plotly_chart(fig, use_container_width=True)
            
            # Display SMC Analysis
            st.subheader("Smart Money Concepts Analysis")
            
            # Display trading signals
            if signals:
                st.subheader("Trading Signals")
                for signal in signals:
                    if "Bullish" in signal:
                        st.success(signal)
                    elif "Bearish" in signal:
                        st.error(signal)
                    else:
                        st.info(signal)
            
            # Display technical analysis
            st.subheader("Technical Analysis")
            
            # RSI Analysis
            if rsi_value > 70:
                st.warning("RSI indicates overbought conditions")
            elif rsi_value < 30:
                st.info("RSI indicates oversold conditions")
            
            # Bollinger Bands Analysis
            if current_price > float(data['BB_upper'].iloc[-1]):
                st.warning("Price above upper Bollinger Band - potential overbought")
            elif current_price < float(data['BB_lower'].iloc[-1]):
                st.info("Price below lower Bollinger Band - potential oversold")
            
            # Moving Averages Analysis
            if sma_value > float(data['EMA_20'].iloc[-1]):
                st.success("SMA above EMA - potential bullish trend")
            else:
                st.error("SMA below EMA - potential bearish trend")
            
            # Add SMC Price Prediction
            st.subheader("SMC Price Prediction")
            predicted_price, confidence = predict_price_smc(data)
            
            if predicted_price is not None:
                current_price = float(data['Close'].iloc[-1])
                price_change = ((predicted_price - current_price) / current_price) * 100
                
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("Predicted Price", f"{predicted_price:.4f}")
                with col2:
                    st.metric("Expected Change", f"{price_change:.2f}%")
                with col3:
                    st.metric("Prediction Confidence", f"{confidence:.2%}")
            
            # Add SMC Trading Calls
            st.subheader("SMC Trading Calls")
            trading_calls = generate_smc_trading_calls(data)
            
            if trading_calls:
                for call in trading_calls:
                    with st.expander(f"{call['type']} Signal - {call['strength']} Strength"):
                        st.write(f"Reason: {call['reason']}")
                        st.write(f"Entry Price: {call['entry']:.4f}")
                        st.write(f"Stop Loss: {call['stop_loss']:.4f}")
                        st.write(f"Take Profit: {call['take_profit']:.4f}")
                        st.write(f"Risk:Reward Ratio: {abs(call['take_profit'] - call['entry']) / abs(call['stop_loss'] - call['entry']):.2f}")
    except Exception as e:
        st.error(f"An error occurred: {str(e)}")

if __name__ == "__main__":
    main() 