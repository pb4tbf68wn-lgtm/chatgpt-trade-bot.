
import requests
import pandas as pd
import numpy as np
from datetime import datetime

def get_klines(symbol="BTCUSDT", interval="1h", limit=100):
    url = "https://api.binance.com/api/v3/klines"
    params = {"symbol": symbol, "interval": interval, "limit": limit}
    r = requests.get(url, params=params, timeout=10)
    r.raise_for_status()
    data = r.json()
    df = pd.DataFrame(data, columns=[
        "open_time", "open", "high", "low", "close", "volume",
        "close_time", "qav", "trades", "taker_base", "taker_quote", "ignore"
    ])
    df["open_time"] = pd.to_datetime(df["open_time"], unit="ms")
    for col in ["open", "high", "low", "close", "volume"]:
        df[col] = df[col].astype(float)
    return df

def rsi(series, period=14):
    delta = series.diff()
    gain = delta.where(delta > 0, 0).rolling(period).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(period).mean()
    rs = gain / loss
    return 100 - (100 / (1 + rs))

def macd(series, fast=12, slow=26, signal=9):
    ema_fast = series.ewm(span=fast, adjust=False).mean()
    ema_slow = series.ewm(span=slow, adjust=False).mean()
    macd_line = ema_fast - ema_slow
    signal_line = macd_line.ewm(span=signal, adjust=False).mean()
    histogram = macd_line - signal_line
    return macd_line, signal_line, histogram

def ema(series, period):
    return series.ewm(span=period, adjust=False).mean()

def analyze(df, tf_name):
    close = df["close"]
    current = close.iloc[-1]
    
    # Indicateurs
    rsi_val = rsi(close).iloc[-1]
    macd_line, signal_line, hist = macd(close)
    ema20 = ema(close, 20).iloc[-1]
    ema50 = ema(close, 50).iloc[-1]
    sma200 = close.rolling(200).mean().iloc[-1] if len(close) >= 200 else np.nan
    
    # Bollinger
    sma20 = close.rolling(20).mean()
    std20 = close.rolling(20).std()
    bb_upper = (sma20 + 2 * std20).iloc[-1]
    bb_lower = (sma20 - 2 * std20).iloc[-1]
    
    # Signaux
    signals = []
    if rsi_val < 30:
        signals.append("RSI Oversold → Buy")
    elif rsi_val > 70:
        signals.append("RSI Overbought → Sell")
    else:
        signals.append("RSI Neutral")
    
    if macd_line.iloc[-1] > signal_line.iloc[-1] and macd_line.iloc[-2] <= signal_line.iloc[-2]:
        signals.append("MACD Bullish Cross → Buy")
    elif macd_line.iloc[-1] < signal_line.iloc[-1] and macd_line.iloc[-2] >= signal_line.iloc[-2]:
        signals.append("MACD Bearish Cross → Sell")
    
    if current > ema20 > ema50:
        signals.append("Trend Bullish (EMA)")
    elif current < ema20 < ema50:
        signals.append("Trend Bearish (EMA)")
    
    if current > bb_upper:
        signals.append("Above Bollinger → Caution")
    elif current < bb_lower:
        signals.append("Below Bollinger → Possible Buy")
    
    overall = "NEUTRAL"
    buy_count = sum(1 for s in signals if "Buy" in s or "Bullish" in s)
    sell_count = sum(1 for s in signals if "Sell" in s or "Bearish" in s)
    if buy_count > sell_count + 1:
        overall = "BUY"
    elif sell_count > buy_count + 1:
        overall = "SELL"
    
    return {
        "Timeframe": tf_name,
        "Price": round(current, 2),
        "RSI": round(rsi_val, 2),
        "MACD Hist": round(hist.iloc[-1], 4),
        "EMA20": round(ema20, 2),
        "EMA50": round(ema50, 2),
        "Overall": overall,
        "Signals": " | ".join(signals[:3])
    }

def main():
    print(f"=== Tableau de Signaux Crypto - BTC/USDT ===")
    print(f"Mis à jour : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    
    timeframes = [("1h", "1h"), ("4h", "4h"), ("1d", "1d")]
    results = []
    
    for interval, name in timeframes:
        try:
            df = get_klines(interval=interval, limit=200)
            result = analyze(df, name)
            results.append(result)
        except Exception as e:
            print(f"Erreur {name}: {e}")
    
    if results:
        df_signals = pd.DataFrame(results)
        print(df_signals.to_string(index=False))
        print("\n" + "="*80)
        print("Interprétation :")
        print("- BUY  : majorité d'indicateurs haussiers")
        print("- SELL : majorité d'indicateurs baissiers")
        print("- NEUTRAL : signaux mixtes ou faibles")
        print("\n⚠️  Ceci n'est PAS un conseil en investissement. Toujours faire sa propre analyse.")

if __name__ == "__main__":
    main()
