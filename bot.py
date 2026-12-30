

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

logging.basicConfig(
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    level=logging.INFO
)


# ==================================================
# DONNÉES BINANCE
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
# INDICATEURS TECHNIQUES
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

    average_gain = gains.ewm(
        alpha=1 / 14,
        adjust=False
    ).mean()

    average_loss = losses.ewm(
        alpha=1 / 14,
        adjust=False
    ).mean()

    rs = average_gain / average_loss.replace(0, 1e-10)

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
# LECTURE TECHNIQUE DES INDICATEURS
# ==================================================

def classify_trend(df):

    last = df.iloc[-1]

    score = 0

    if last["EMA9"] > last["EMA21"]:
        score += 1
    else:
        score -= 1

    if last["MACD"] > last["SIGNAL"]:
        score += 1
    else:
        score -= 1

    if last["RSI"] >= 50:
        score += 1
    else:
        score -= 1

    direction = "UP" if score >= 0 else "DOWN"

    return direction, score


# ==================================================
# ANALYSE COMPLÈTE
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
# GRANDE FLÈCHE UNIQUE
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
# PANNEAU TEXTE
# ==================================================

def create_panel(data):

    arrow = create_arrow(data["direction"])

    message = (
        "━━━━━━━━━━━━━━━━━━━━\n"
        "      CHATGPT TRADE BOT\n"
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
        "La flèche ne constitue pas une prédiction."
    )

    return message


# ==================================================
# MENU DE SÉLECTION INITIAL
# ==================================================

def selection_keyboard(crypto=None, duration=None):

    crypto_label = crypto if crypto else "Choisir crypto"
    duration_label = duration if duration else "Choisir durée"

    keyboard = [

        [
            InlineKeyboardButton(
                f"💎 {crypto_label}",
                callback_data="crypto_menu"
            )
        ],

        [
            InlineKeyboardButton(
                f"⏱ {duration_label}",
                callback_data="duration_menu"
            )
        ]

    ]

    return InlineKeyboardMarkup(keyboard)


# ==================================================
# MENU CRYPTO
# ==================================================

def crypto_keyboard():

    keyboard = []

    row = []

    for crypto in CRYPTOS:

        row.append(
            InlineKeyboardButton(
                crypto,
                callback_data=f"crypto_{crypto}"
            )
        )

    keyboard.append(row)

    return InlineKeyboardMarkup(keyboard)


# ==================================================
# MENU DURÉE
# ==================================================

def duration_keyboard():

    keyboard = []

    items = list(DURATIONS.keys())

    for i in range(0, len(items), 2):

        row = []

        for duration in items[i:i + 2]:

            row.append(
                InlineKeyboardButton(
                    duration,
                    callback_data=f"duration_{duration}"
                )
            )

        keyboard.append(row)

    return InlineKeyboardMarkup(keyboard)


# ==================================================
# CLAVIER DU PANNEAU
# ==================================================

def get_keyboard(crypto, duration):

    keyboard = [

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

    ]

    return InlineKeyboardMarkup(keyboard)


# ==================================================
# MESSAGE AVANT SÉLECTION
# ==================================================

async def show_selection(
    chat_id,
    context,
    message_id=None
):

    crypto = context.user_data.get("crypto")
    duration = context.user_data.get("duration")

    crypto_text = crypto if crypto else "Non sélectionnée"
    duration_text = duration if duration else "Non sélectionnée"

    message = (
        "━━━━━━━━━━━━━━━━━━━━\n"
        "      CHATGPT TRADE BOT\n"
        "━━━━━━━━━━━━━━━━━━━━\n\n"

        "⚙️ CONFIGURATION DE L'ANALYSE\n\n"

        f"💎 Cryptomonnaie : {crypto_text}\n"
        f"⏱ Durée : {duration_text}\n\n"

        "━━━━━━━━━━━━━━━━━━━━\n\n"

        "Choisis ta cryptomonnaie et ta durée.\n\n"

        "La flèche et l'analyse apparaîtront "
        "uniquement après les deux sélections."
    )

    keyboard = selection_keyboard(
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


# ==================================================
# AFFICHAGE DU PANNEAU APRÈS LES DEUX CHOIX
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
            text=(
                "❌ Impossible de récupérer les données Binance.\n"
                f"Erreur : {error}"
            )
        )


# ==================================================
# COMMANDE START
# ==================================================

async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):

    context.user_data.pop("crypto", None)
    context.user_data.pop("duration", None)

    await show_selection(
        update.effective_chat.id,
        context
    )


# ==================================================
# COMMANDE MENU
# ==================================================

async def menu(update: Update, context: ContextTypes.DEFAULT_TYPE):

    context.user_data.pop("crypto", None)
    context.user_data.pop("duration", None)

    await show_selection(
        update.effective_chat.id,
        context
    )


# ==================================================
# GESTION DES BOUTONS
# ==================================================

async def button_handler(
    update: Update,
    context: ContextTypes.DEFAULT_TYPE
):

    query = update.callback_query

    await query.answer()

    data = query.data

    chat_id = query.message.chat_id
    message_id = query.message.message_id

    # OUVRIR LE MENU CRYPTO

    if data == "crypto_menu":

        await query.edit_message_reply_markup(
            reply_markup=crypto_keyboard()
        )

        return

    # OUVRIR LE MENU DURÉE

    if data == "duration_menu":

        await query.edit_message_reply_markup(
            reply_markup=duration_keyboard()
        )

        return

    # CHOIX DE LA CRYPTO

    if data.startswith("crypto_"):

        crypto = data.replace("crypto_", "")

        if crypto not in CRYPTOS:
            return

        context.user_data["crypto"] = crypto

    # CHOIX DE LA DURÉE

    elif data.startswith("duration_"):

        duration = data.replace("duration_", "")

        if duration not in DURATIONS:
            return

        context.user_data["duration"] = duration

    # ACTUALISATION

    elif data == "refresh":

        crypto = context.user_data.get("crypto")
        duration = context.user_data.get("duration")

        if not crypto or not duration:

            await show_selection(
                chat_id,
                context,
                message_id
            )

            return

    else:

        return

    # VÉRIFIER LES DEUX SÉLECTIONS

    crypto = context.user_data.get("crypto")
    duration = context.user_data.get("duration")

    if not crypto or not duration:

        await show_selection(
            chat_id,
            context,
            message_id
        )

        return

    # LES DEUX CHOIX SONT FAITS :
    # AFFICHER L'ANALYSE ET LA FLÈCHE

    await send_panel(
        chat_id,
        context,
        crypto,
        duration,
        message_id
    )


# ==================================================
# LANCEMENT
# ==================================================

def main():

    app = Application.builder().token(TOKEN).build()

    app.add_handler(
        CommandHandler("start", start)
    )

    app.add_handler(
        CommandHandler("menu", menu)
    )

    app.add_handler(
        CallbackQueryHandler(button_handler)
    )

    print("CHATGPT TRADE BOT démarre...")

    app.run_polling()


if __name__ == "__main__":
    main()
