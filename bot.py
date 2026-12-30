

import os
import time
import asyncio
import logging
import requests
import statistics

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
    raise RuntimeError("Variable TOKEN manquante.")

API = "https://api.binance.com/api/v3"

PAGE_SIZE = 8

DURATIONS = {
    "1m": "1 minute",
    "5m": "5 minutes",
    "15m": "15 minutes",
    "30m": "30 minutes",
    "1h": "1 heure",
    "2h": "2 heures",
    "4h": "4 heures",
    "12h": "12 heures",
    "1d": "24 heures",
    "1w": "7 jours"
}

HIGHER_INTERVAL = {
    "1m": "5m",
    "5m": "15m",
    "15m": "1h",
    "30m": "2h",
    "1h": "4h",
    "2h": "12h",
    "4h": "1d",
    "12h": "1d",
    "1d": "1w",
    "1w": "1w"
}

logging.basicConfig(level=logging.INFO)

MARKETS = []
LAST_LOAD = 0


# ==================================================
# API
# ==================================================

def api_get(endpoint, params=None):

    response = requests.get(
        API + endpoint,
        params=params,
        timeout=20
    )

    response.raise_for_status()

    return response.json()


# ==================================================
# CRYPTOS SPOT
# ==================================================

def load_markets():

    global MARKETS, LAST_LOAD

    data = api_get("/exchangeInfo")

    markets = []

    for item in data["symbols"]:

        if item.get("status") != "TRADING":
            continue

        if not item.get("isSpotTradingAllowed", False):
            continue

        if item.get("quoteAsset") != "USDT":
            continue

        base = item.get("baseAsset", "")

        if not base:
            continue

        if base.endswith(("UP", "DOWN", "BULL", "BEAR")):
            continue

        markets.append({
            "symbol": item["symbol"],
            "name": base
        })

    markets.sort(key=lambda x: x["name"])

    MARKETS = markets
    LAST_LOAD = time.time()

    logging.info("%s marchés chargés", len(MARKETS))

    return MARKETS


def get_markets():

    if not MARKETS or time.time() - LAST_LOAD > 1800:
        return load_markets()

    return MARKETS


# ==================================================
# HISTORIQUE
# ==================================================

def get_candles(symbol, interval):

    candles = api_get(
        "/klines",
        {
            "symbol": symbol,
            "interval": interval,
            "limit": 200
        }
    )

    if len(candles) < 70:
        raise ValueError("Historique insuffisant")

    candles = candles[:-1]

    return {
        "high": [float(x[2]) for x in candles],
        "low": [float(x[3]) for x in candles],
        "close": [float(x[4]) for x in candles],
        "volume": [float(x[5]) for x in candles]
    }


# ==================================================
# EMA
# ==================================================

def ema(values, period):

    multiplier = 2 / (period + 1)

    result = [values[0]]

    for value in values[1:]:

        result.append(
            value * multiplier
            + result[-1] * (1 - multiplier)
        )

    return result


# ==================================================
# RSI
# ==================================================

def calculate_rsi(values, period=14):

    changes = [
        values[i] - values[i - 1]
        for i in range(1, len(values))
    ]

    gains = [max(x, 0) for x in changes]
    losses = [max(-x, 0) for x in changes]

    avg_gain = sum(gains[:period]) / period
    avg_loss = sum(losses[:period]) / period

    for i in range(period, len(gains)):

        avg_gain = (
            avg_gain * (period - 1) + gains[i]
        ) / period

        avg_loss = (
            avg_loss * (period - 1) + losses[i]
        ) / period

    if avg_loss == 0:
        return 100

    rs = avg_gain / avg_loss

    return 100 - 100 / (1 + rs)


# ==================================================
# MACD
# ==================================================

def calculate_macd(values):

    fast = ema(values, 12)
    slow = ema(values, 26)

    macd = [
        fast[i] - slow[i]
        for i in range(len(values))
    ]

    signal = ema(macd, 9)

    return macd[-1], signal[-1]


# ==================================================
# ADX
# ==================================================

def calculate_adx(high, low, close, period=14):

    tr = []
    plus_dm = []
    minus_dm = []

    for i in range(1, len(close)):

        up = high[i] - high[i - 1]
        down = low[i - 1] - low[i]

        tr.append(max(
            high[i] - low[i],
            abs(high[i] - close[i - 1]),
            abs(low[i] - close[i - 1])
        ))

        plus_dm.append(
            up if up > down and up > 0 else 0
        )

        minus_dm.append(
            down if down > up and down > 0 else 0
        )

    dx = []

    for i in range(period - 1, len(tr)):

        start = i - period + 1

        atr = sum(tr[start:i + 1])
        plus = sum(plus_dm[start:i + 1])
        minus = sum(minus_dm[start:i + 1])

        if atr == 0:
            continue

        pdi = 100 * plus / atr
        mdi = 100 * minus / atr

        denominator = pdi + mdi

        if denominator == 0:
            dx.append(0)
        else:
            dx.append(
                100 * abs(pdi - mdi) / denominator
            )

    if not dx:
        return 0

    return statistics.mean(dx[-period:])


# ==================================================
# ANALYSE DESCRIPTIVE
# ==================================================

def analyze_timeframe(symbol, interval):

    data = get_candles(symbol, interval)

    close = data["close"]
    high = data["high"]
    low = data["low"]
    volume = data["volume"]

    e9 = ema(close, 9)[-1]
    e21 = ema(close, 21)[-1]
    e50 = ema(close, 50)[-1]

    rsi = calculate_rsi(close)

    macd, signal = calculate_macd(close)

    adx = calculate_adx(high, low, close)

    # Score descriptif, non prédictif
    score = 0

    score += 1 if e9 > e21 else -1
    score += 1 if e21 > e50 else -1
    score += 1 if close[-1] > e21 else -1
    score += 1 if rsi > 50 else -1
    score += 1 if macd > signal else -1

    # Contexte de tendance et volume
    average_volume = statistics.mean(volume[-21:-1])

    return {
        "score": score,
        "rsi": rsi,
        "adx": adx,
        "price": close[-1],
        "volume_ratio": (
            volume[-1] / average_volume
            if average_volume > 0 else 0
        )
    }


# ==================================================
# COMPARAISON MULTI-TEMPORELLE
# ==================================================

def analyze_market(symbol, interval):

    higher = HIGHER_INTERVAL[interval]

    primary = analyze_timeframe(symbol, interval)

    if higher == interval:

        combined = primary["score"]

    else:

        secondary = analyze_timeframe(symbol, higher)

        combined = (
            primary["score"] * 0.60
            + secondary["score"] * 0.40
        )

    if combined >= 2:
        direction = "HAUSSIÈRE"

    elif combined <= -2:
        direction = "BAISSIÈRE"

    else:
        direction = "MIXTE"

    return {
        "direction": direction,
        "score": combined,
        "rsi": primary["rsi"],
        "adx": primary["adx"],
        "price": primary["price"],
        "volume_ratio": primary["volume_ratio"]
    }


# ==================================================
# PANNEAU
# ==================================================

def selection_keyboard():

    return InlineKeyboardMarkup([
        [
            InlineKeyboardButton(
                "🪙 Choisir une crypto",
                callback_data="crypto_menu"
            )
        ],
        [
            InlineKeyboardButton(
                "⏱ Choisir une durée",
                callback_data="duration_menu"
            )
        ]
    ])


def crypto_keyboard(page=0):

    markets = get_markets()

    start = page * PAGE_SIZE
    selected = markets[start:start + PAGE_SIZE]

    keyboard = []
    row = []

    for index, market in enumerate(selected, start):

        row.append(
            InlineKeyboardButton(
                market["name"],
                callback_data=f"crypto_{index}"
            )
        )

        if len(row) == 2:
            keyboard.append(row)
            row = []

    if row:
        keyboard.append(row)

    navigation = []

    if page > 0:
        navigation.append(
            InlineKeyboardButton(
                "⬅️",
                callback_data=f"page_{page - 1}"
            )
        )

    if start + PAGE_SIZE < len(markets):
        navigation.append(
            InlineKeyboardButton(
                "➡️",
                callback_data=f"page_{page + 1}"
            )
        )

    if navigation:
        keyboard.append(navigation)

    keyboard.append([
        InlineKeyboardButton(
            "Retour",
            callback_data="back"
        )
    ])

    return InlineKeyboardMarkup(keyboard)


def duration_keyboard():

    keyboard = []
    row = []

    for key, label in DURATIONS.items():

        row.append(
            InlineKeyboardButton(
                label,
                callback_data=f"duration_{key}"
            )
        )

        if len(row) == 2:
            keyboard.append(row)
            row = []

    if row:
        keyboard.append(row)

    keyboard.append([
        InlineKeyboardButton(
            "Retour",
            callback_data="back"
        )
    ])

    return InlineKeyboardMarkup(keyboard)


def main_keyboard():

    return InlineKeyboardMarkup([
        [
            InlineKeyboardButton(
                "🪙 Changer crypto",
                callback_data="crypto_menu"
            )
        ],
        [
            InlineKeyboardButton(
                "⏱ Changer durée",
                callback_data="duration_menu"
            )
        ],
        [
            InlineKeyboardButton(
                "🔄 Actualiser",
                callback_data="refresh"
            )
        ]
    ])


# ==================================================
# AFFICHAGE
# ==================================================

async def show_selection(message, context):

    crypto = context.user_data.get("crypto")
    duration = context.user_data.get("duration")

    text = "Choisis une crypto et une durée."

    if crypto:
        text += f"\nCrypto : {crypto}"

    if duration:
        text += f"\nDurée : {DURATIONS[duration]}"

    await message.edit_text(
        text,
        reply_markup=selection_keyboard()
    )


async def show_panel(message, context):

    symbol = context.user_data.get("symbol")
    crypto = context.user_data.get("crypto")
    duration = context.user_data.get("duration")

    if not symbol or not duration:
        await show_selection(message, context)
        return

    try:

        result = await asyncio.to_thread(
            analyze_market,
            symbol,
            duration
        )

        direction = result["direction"]

        if direction == "HAUSSIÈRE":
            arrow = "⬆️"
        elif direction == "BAISSIÈRE":
            arrow = "⬇️"
        else:
            arrow = "↔️"

        await message.edit_text(
            arrow,
            reply_markup=main_keyboard()
        )

    except Exception:

        logging.exception("Erreur analyse")

        await message.edit_text(
            "Données indisponibles.",
            reply_markup=main_keyboard()
        )


# ==================================================
# COMMANDES
# ==================================================

async def start(update, context):

    context.user_data.clear()

    await update.message.reply_text(
        "Bienvenue. Choisis une crypto et une durée.",
        reply_markup=selection_keyboard()
    )


async def menu(update, context):

    context.user_data.clear()

    await update.message.reply_text(
        "Choisis une crypto et une durée.",
        reply_markup=selection_keyboard()
    )


# ==================================================
# BOUTONS
# ==================================================

async def button_handler(update, context):

    query = update.callback_query

    await query.answer()

    data = query.data

    if data == "crypto_menu":

        await query.edit_message_text(
            "Choisis une crypto :",
            reply_markup=crypto_keyboard(0)
        )
        return

    if data.startswith("page_"):

        page = int(data.replace("page_", ""))

        await query.edit_message_text(
            "Choisis une crypto :",
            reply_markup=crypto_keyboard(page)
        )
        return

    if data.startswith("crypto_"):

        index = int(data.replace("crypto_", ""))

        markets = get_markets()

        if index < 0 or index >= len(markets):
            return

        selected = markets[index]

        context.user_data["crypto"] = selected["name"]
        context.user_data["symbol"] = selected["symbol"]

        if context.user_data.get("duration"):
            await show_panel(query.message, context)
        else:
            await show_selection(query.message, context)

        return

    if data == "duration_menu":

        await query.edit_message_text(
            "Choisis une durée :",
            reply_markup=duration_keyboard()
        )
        return

    if data.startswith("duration_"):

        duration = data.replace("duration_", "")

        if duration not in DURATIONS:
            return

        context.user_data["duration"] = duration

        if context.user_data.get("symbol"):
            await show_panel(query.message, context)
        else:
            await show_selection(query.message, context)

        return

    if data == "refresh":

        await show_panel(query.message, context)
        return

    if data == "back":

        await show_selection(query.message, context)
        return


# ==================================================
# LANCEMENT
# ==================================================

def main():

    app = Application.builder().token(TOKEN).build()

    app.add_handler(CommandHandler("start", start))
    app.add_handler(CommandHandler("menu", menu))

    app.add_handler(
        CallbackQueryHandler(button_handler)
    )

    logging.info("Bot démarré.")

    app.run_polling()


if __name__ == "__main__":
    main()
