

import os
import asyncio
import logging
import requests
import pandas as pd

from telegram import Update, InlineKeyboardButton, InlineKeyboardMarkup
from telegram.ext import (
    Application,
    CommandHandler,
    CallbackQueryHandler,
    ContextTypes
)

# ==================================================
# CONFIGURATION
# ==================================================

TOKEN = os.getenv("TOKEN")

if not TOKEN:
    raise RuntimeError("La variable TOKEN est absente.")

BINANCE_URL = "https://api.binance.com/api/v3"

CRYPTOS = {
    "BTC": "BTCUSDT",
    "ETH": "ETHUSDT",
    "SOL": "SOLUSDT",
    "XRP": "XRPUSDT"
}

DURATIONS = {
    "1 minute": "1m",
    "5 minutes": "5m",
    "15 minutes": "15m",
    "30 minutes": "30m",
    "1 heure": "1h",
    "2 heures": "2h",
    "4 heures": "4h",
    "12 heures": "12h",
    "24 heures": "1d",
    "7 jours": "1w"
}

logging.basicConfig(level=logging.INFO)


# ==================================================
# BINANCE
# ==================================================

def get_market_data(symbol, interval):

    response = requests.get(
        f"{BINANCE_URL}/klines",
        params={
            "symbol": symbol,
            "interval": interval,
            "limit": 150
        },
        timeout=15
    )

    response.raise_for_status()

    df = pd.DataFrame(
        response.json(),
        columns=[
            "time", "open", "high", "low", "close",
            "volume", "close_time", "quote_volume",
            "trades", "taker_buy_base",
            "taker_buy_quote", "ignore"
        ]
    )

    for column in ["open", "high", "low", "close", "volume"]:
        df[column] = pd.to_numeric(df[column])

    return df


def get_ticker(symbol):

    response = requests.get(
        f"{BINANCE_URL}/ticker/24hr",
        params={"symbol": symbol},
        timeout=15
    )

    response.raise_for_status()

    return response.json()


# ==================================================
# INDICATEURS
# ==================================================

def calculate_indicators(df):

    close = df["close"]

    df["EMA9"] = close.ewm(
        span=9,
        adjust=False
    ).mean()

    df["EMA21"] = close.ewm(
        span=21,
        adjust=False
    ).mean()

    delta = close.diff()

    gains = delta.clip(lower=0)
    losses = -delta.clip(upper=0)

    avg_gain = gains.ewm(
        alpha=1 / 14,
        adjust=False
    ).mean()

    avg_loss = losses.ewm(
        alpha=1 / 14,
        adjust=False
    ).mean()

    rs = avg_gain / avg_loss.replace(0, 1e-10)

    df["RSI"] = 100 - (100 / (1 + rs))

    ema12 = close.ewm(
        span=12,
        adjust=False
    ).mean()

    ema26 = close.ewm(
        span=26,
        adjust=False
    ).mean()

    df["MACD"] = ema12 - ema26

    df["SIGNAL"] = df["MACD"].ewm(
        span=9,
        adjust=False
    ).mean()

    return df


# ==================================================
# CLASSIFICATION TECHNIQUE
# ==================================================

def classify_trend(df):

    last = df.iloc[-1]

    score = 0

    score += 1 if last["EMA9"] > last["EMA21"] else -1
    score += 1 if last["MACD"] > last["SIGNAL"] else -1
    score += 1 if last["RSI"] >= 50 else -1

    direction = "UP" if score >= 0 else "DOWN"

    return direction, score


# ==================================================
# ANALYSE
# ==================================================

def generate_analysis(crypto, duration):

    symbol = CRYPTOS[crypto]
    interval = DURATIONS[duration]

    df = get_market_data(symbol, interval)
    ticker = get_ticker(symbol)

    df = calculate_indicators(df)

    last = df.iloc[-1]

    direction, score = classify_trend(df)

    return {
        "crypto": crypto,
        "duration": duration,
        "price": float(last["close"]),
        "change": float(ticker["priceChangePercent"]),
        "volume": float(last["volume"]),
        "rsi": float(last["RSI"]),
        "ema9": float(last["EMA9"]),
        "ema21": float(last["EMA21"]),
        "macd": float(last["MACD"]),
        "signal": float(last["SIGNAL"]),
        "direction": direction,
        "score": score
    }


# ==================================================
# UNE SEULE GRANDE FLÈCHE
# ==================================================

def create_arrow(direction):

    if direction == "UP":
        return (
            "🟢\n\n"
            "⬆️\n\n"
            "HAUSSIER"
        )

    return (
        "🔴\n\n"
        "⬇️\n\n"
        "BAISSIER"
    )


# ==================================================
# PANNEAU TELEGRAM
# ==================================================

def create_panel(data):

    arrow = create_arrow(data["direction"])

    message = (
        "━━━━━━━━━━━━━━━━━━━━\n"
        "       CHATGPT TRADE BOT\n"
        "━━━━━━━━━━━━━━━━━━━━\n\n"

        f"💎 {data['crypto']} / USDT\n"
        f"⏱ DURÉE : {data['duration']}\n\n"

        "━━━━━━━━━━━━━━━━━━━━\n"
        "         PRIX ACTUEL\n"
        "━━━━━━━━━━━━━━━━━━━━\n\n"

        f"💰 {data['price']:,.4f} USDT\n"
        f"📊 Variation 24h : {data['change']:+.2f}%\n\n"

        "━━━━━━━━━━━━━━━━━━━━\n"
        "       ANALYSE TECHNIQUE\n"
        "━━━━━━━━━━━━━━━━━━━━\n\n"

        f"{arrow}\n\n"

        "━━━━━━━━━━━━━━━━━━━━\n"
        "        INDICATEURS\n"
        "━━━━━━━━━━━━━━━━━━━━\n\n"

        f"📍 RSI 14 : {data['rsi']:.2f}\n"
        f"📈 EMA 9 : {data['ema9']:.4f}\n"
        f"📉 EMA 21 : {data['ema21']:.4f}\n"
        f"〽️ MACD : {data['macd']:.5f}\n"
        f"📊 Signal : {data['signal']:.5f}\n"
        f"📦 Volume : {data['volume']:,.2f}\n\n"

        "━━━━━━━━━━━━━━━━━━━━\n"
        f"Score indicatif : {data['score']:+d}/3\n"
        "━━━━━━━━━━━━━━━━━━━━\n\n"

        "Lecture descriptive des indicateurs.\n"
        "Ce panneau ne prédit pas les prix."
    )

    return message


# ==================================================
# CLAVIER
# ==================================================

def get_keyboard(crypto, duration):

    return InlineKeyboardMarkup([
        [
            InlineKeyboardButton(
                f"💎 {crypto}",
                callback_data="crypto_menu"
            ),
            InlineKeyboardButton(
                f"⏱ {duration}",
                callback_data="duration_menu"
            )
        ],
        [
            InlineKeyboardButton(
                "🔄 ACTUALISER",
                callback_data="refresh"
            )
        ]
    ])


def crypto_keyboard():

    return InlineKeyboardMarkup([
        [
            InlineKeyboardButton(
                crypto,
                callback_data=f"crypto_{crypto}"
            )
            for crypto in CRYPTOS
        ]
    ])


def duration_keyboard():

    items = list(DURATIONS.keys())

    keyboard = []

    for i in range(0, len(items), 2):

        keyboard.append([
            InlineKeyboardButton(
                duration,
                callback_data=f"duration_{duration}"
            )
            for duration in items[i:i + 2]
        ])

    return InlineKeyboardMarkup(keyboard)


# ==================================================
# ENVOI / MODIFICATION DU PANNEAU
# ==================================================

async def send_panel(
    chat_id,
    context,
    crypto,
    duration,
    message_id=None
):

    try:

        data = await asyncio.to_thread(
            generate_analysis,
            crypto,
            duration
        )

        message = create_panel(data)

        keyboard = get_keyboard(
            crypto,
            duration
        )

        if message_id:

            try:

                await context.bot.edit_message_text(
                    chat_id=chat_id,
                    message_id=message_id,
                    text=message,
                    reply_markup=keyboard
                )

                return

            except Exception as error:

                if "Message is not modified" in str(error):
                    return

                logging.warning(
                    "Modification impossible : %s",
                    error
                )

        sent = await context.bot.send_message(
            chat_id=chat_id,
            text=message,
            reply_markup=keyboard
        )

        context.user_data["panel_message_id"] = sent.message_id

    except Exception as error:

        logging.exception("Erreur analyse")

        await context.bot.send_message(
            chat_id=chat_id,
            text=f"❌ Erreur de récupération des données : {error}"
        )


# ==================================================
# START
# ==================================================

async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):

    context.user_data["crypto"] = "BTC"
    context.user_data["duration"] = "5 minutes"

    await send_panel(
        update.effective_chat.id,
        context,
        "BTC",
        "5 minutes"
    )


# ==================================================
# MENU
# ==================================================

async def menu(update: Update, context: ContextTypes.DEFAULT_TYPE):

    crypto = context.user_data.get("crypto", "BTC")
    duration = context.user_data.get("duration", "5 minutes")

    await send_panel(
        update.effective_chat.id,
        context,
        crypto,
        duration
    )


# ==================================================
# BOUTONS
# ==================================================

async def button_handler(update: Update, context: ContextTypes.DEFAULT_TYPE):

    query = update.callback_query

    await query.answer()

    data = query.data

    crypto = context.user_data.get("crypto", "BTC")
    duration = context.user_data.get("duration", "5 minutes")

    if data == "crypto_menu":

        await query.edit_message_reply_markup(
            reply_markup=crypto_keyboard()
        )

        return

    if data == "duration_menu":

        await query.edit_message_reply_markup(
            reply_markup=duration_keyboard()
        )

        return

    if data.startswith("crypto_"):

        crypto = data.replace("crypto_", "")
        context.user_data["crypto"] = crypto

    elif data.startswith("duration_"):

        duration = data.replace("duration_", "")
        context.user_data["duration"] = duration

    elif data != "refresh":

        return

    await send_panel(
        query.message.chat_id,
        context,
        crypto,
        duration,
        message_id=query.message.message_id
    )


# ==================================================
# DÉMARRAGE DU BOT
# ==================================================

def main():

    app = Application.builder().token(TOKEN).build()

    app.add_handler(CommandHandler("start", start))
    app.add_handler(CommandHandler("menu", menu))

    app.add_handler(
        CallbackQueryHandler(button_handler)
    )

    print("CHATGPT TRADE BOT lancé.")

    app.run_polling()


if __name__ == "__main__":
    main()
