

import os
import asyncio
import logging
import requests

from telegram import Update, InlineKeyboardButton, InlineKeyboardMarkup
from telegram.ext import (
    Application,
    CommandHandler,
    CallbackQueryHandler,
    ContextTypes
)

# ==========================================
# CONFIGURATION
# ==========================================

TOKEN = os.getenv("TOKEN")

if not TOKEN:
    raise RuntimeError("Variable TOKEN manquante.")

BINANCE_URL = "https://api.binance.com/api/v3/klines"

CRYPTOS = {
    "BTC": "BTCUSDT",
    "ETH": "ETHUSDT",
    "SOL": "SOLUSDT",
    "XRP": "XRPUSDT"
}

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


# ==========================================
# DONNÉES BINANCE
# ==========================================

def get_candles(symbol, interval):

    response = requests.get(
        BINANCE_URL,
        params={
            "symbol": symbol,
            "interval": interval,
            "limit": 200
        },
        timeout=20
    )

    response.raise_for_status()

    candles = response.json()

    if len(candles) < 60:
        raise ValueError("Historique insuffisant.")

    # Exclure la bougie en formation
    candles = candles[:-1]

    highs = [float(c[2]) for c in candles]
    lows = [float(c[3]) for c in candles]
    closes = [float(c[4]) for c in candles]
    volumes = [float(c[5]) for c in candles]

    return highs, lows, closes, volumes


# ==========================================
# EMA
# ==========================================

def ema(values, period):

    multiplier = 2 / (period + 1)

    result = [values[0]]

    for value in values[1:]:

        result.append(
            value * multiplier
            + result[-1] * (1 - multiplier)
        )

    return result


# ==========================================
# RSI 14
# ==========================================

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


# ==========================================
# MACD
# ==========================================

def calculate_macd(values):

    fast = ema(values, 12)
    slow = ema(values, 26)

    macd_values = [
        fast[i] - slow[i]
        for i in range(len(values))
    ]

    signal = ema(macd_values, 9)

    return macd_values[-1], signal[-1]


# ==========================================
# ADX
# ==========================================

def calculate_adx(highs, lows, closes, period=14):

    tr = []
    plus_dm = []
    minus_dm = []

    for i in range(1, len(closes)):

        up = highs[i] - highs[i - 1]
        down = lows[i - 1] - lows[i]

        tr.append(max(
            highs[i] - lows[i],
            abs(highs[i] - closes[i - 1]),
            abs(lows[i] - closes[i - 1])
        ))

        plus_dm.append(
            up if up > down and up > 0 else 0
        )

        minus_dm.append(
            down if down > up and down > 0 else 0
        )

    dx_values = []

    for i in range(period - 1, len(tr)):

        start = i - period + 1

        atr = sum(tr[start:i + 1])
        plus = sum(plus_dm[start:i + 1])
        minus = sum(minus_dm[start:i + 1])

        if atr == 0:
            continue

        plus_di = 100 * plus / atr
        minus_di = 100 * minus / atr

        denominator = plus_di + minus_di

        if denominator == 0:
            dx_values.append(0)
        else:
            dx_values.append(
                100 * abs(plus_di - minus_di) / denominator
            )

    if not dx_values:
        return 0

    return sum(dx_values[-period:]) / min(
        period, len(dx_values)
    )


# ==========================================
# ANALYSE TECHNIQUE
# ==========================================

def analyze_timeframe(symbol, interval):

    highs, lows, closes, volumes = get_candles(
        symbol,
        interval
    )

    ema9 = ema(closes, 9)[-1]
    ema21 = ema(closes, 21)[-1]
    ema50 = ema(closes, 50)[-1]

    rsi = calculate_rsi(closes)

    macd, signal = calculate_macd(closes)

    adx = calculate_adx(
        highs,
        lows,
        closes
    )

    score = 0

    if ema9 > ema21:
        score += 1
    else:
        score -= 1

    if ema21 > ema50:
        score += 1
    else:
        score -= 1

    if closes[-1] > ema21:
        score += 1
    else:
        score -= 1

    if rsi > 50:
        score += 1
    else:
        score -= 1

    if macd > signal:
        score += 1
    else:
        score -= 1

    # ADX mesure la force de la tendance
    if adx >= 25:
        score *= 1.15

    # Confirmation du volume
    average_volume = sum(volumes[-21:-1]) / 20

    if average_volume > 0:
        if volumes[-1] > average_volume:
            score *= 1.10

    return score


# ==========================================
# ANALYSE MULTI-TEMPORELLE
# ==========================================

def get_market_direction(symbol, interval):

    higher_interval = HIGHER_INTERVAL[interval]

    primary_score = analyze_timeframe(
        symbol,
        interval
    )

    if higher_interval == interval:

        combined_score = primary_score

    else:

        higher_score = analyze_timeframe(
            symbol,
            higher_interval
        )

        combined_score = (
            primary_score * 0.60
            + higher_score * 0.40
        )

    return "UP" if combined_score > 0 else "DOWN"


# ==========================================
# FLÈCHE
# ==========================================

def create_arrow(direction):

    if direction == "UP":
        return "⬆️"

    return "⬇️"


# ==========================================
# CLAVIER PRINCIPAL
# ==========================================

def main_keyboard(crypto, duration):

    return InlineKeyboardMarkup([
        [
            InlineKeyboardButton(
                f"🪙 {crypto}",
                callback_data="menu_crypto"
            ),
            InlineKeyboardButton(
                f"⏱ {DURATIONS[duration]}",
                callback_data="menu_duration"
            )
        ],
        [
            InlineKeyboardButton(
                "🔄 Actualiser",
                callback_data="refresh"
            )
        ]
    ])


# ==========================================
# CLAVIER CRYPTO
# ==========================================

def crypto_keyboard():

    keyboard = []

    for crypto in CRYPTOS:

        keyboard.append([
            InlineKeyboardButton(
                crypto,
                callback_data=f"crypto_{crypto}"
            )
        ])

    keyboard.append([
        InlineKeyboardButton(
            "⬅️ Retour",
            callback_data="back"
        )
    ])

    return InlineKeyboardMarkup(keyboard)


# ==========================================
# CLAVIER DURÉE
# ==========================================

def duration_keyboard():

    keyboard = []
    row = []

    for duration, label in DURATIONS.items():

        row.append(
            InlineKeyboardButton(
                label,
                callback_data=f"duration_{duration}"
            )
        )

        if len(row) == 2:
            keyboard.append(row)
            row = []

    if row:
        keyboard.append(row)

    keyboard.append([
        InlineKeyboardButton(
            "⬅️ Retour",
            callback_data="back"
        )
    ])

    return InlineKeyboardMarkup(keyboard)


# ==========================================
# SÉLECTION
# ==========================================

def selection_keyboard():

    return InlineKeyboardMarkup([
        [
            InlineKeyboardButton(
                "🪙 Choisir la crypto",
                callback_data="menu_crypto"
            )
        ],
        [
            InlineKeyboardButton(
                "⏱ Choisir la durée",
                callback_data="menu_duration"
            )
        ]
    ])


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


# ==========================================
# PANNEAU PRINCIPAL
# ==========================================

async def show_panel(message, context):

    crypto = context.user_data.get("crypto")
    duration = context.user_data.get("duration")

    if not crypto or not duration:
        await show_selection(message, context)
        return

    symbol = CRYPTOS[crypto]

    try:

        direction = await asyncio.to_thread(
            get_market_direction,
            symbol,
            duration
        )

        arrow = create_arrow(direction)

        await message.edit_text(
            arrow,
            reply_markup=main_keyboard(
                crypto,
                duration
            )
        )

    except Exception:

        logging.exception("Erreur analyse Binance")

        await message.edit_text(
            "Données temporairement indisponibles.",
            reply_markup=main_keyboard(
                crypto,
                duration
            )
        )


# ==========================================
# RÉINITIALISATION
# ==========================================

async def reset_panel(message, context):

    context.user_data.clear()

    await message.edit_text(
        "Choisis une crypto et une durée.",
        reply_markup=selection_keyboard()
    )


# ==========================================
# COMMANDES
# ==========================================

async def start(update, context):

    context.user_data.clear()

    await update.message.reply_text(
        "Choisis une crypto et une durée.",
        reply_markup=selection_keyboard()
    )


async def menu(update, context):

    context.user_data.clear()

    await update.message.reply_text(
        "Choisis une crypto et une durée.",
        reply_markup=selection_keyboard()
    )


# ==========================================
# BOUTONS
# ==========================================

async def button_handler(update, context):

    query = update.callback_query

    await query.answer()

    data = query.data

    if data == "refresh":

        await reset_panel(query.message, context)
        return

    if data == "menu_crypto":

        await query.edit_message_text(
            "Choisis ta crypto :",
            reply_markup=crypto_keyboard()
        )
        return

    if data == "menu_duration":

        await query.edit_message_text(
            "Choisis la durée :",
            reply_markup=duration_keyboard()
        )
        return

    if data == "back":

        crypto = context.user_data.get("crypto")
        duration = context.user_data.get("duration")

        if crypto and duration:
            await show_panel(query.message, context)
        else:
            await show_selection(query.message, context)

        return

    if data.startswith("crypto_"):

        crypto = data.replace("crypto_", "")

        if crypto in CRYPTOS:
            context.user_data["crypto"] = crypto

    elif data.startswith("duration_"):

        duration = data.replace("duration_", "")

        if duration in DURATIONS:
            context.user_data["duration"] = duration

    crypto = context.user_data.get("crypto")
    duration = context.user_data.get("duration")

    if crypto and duration:

        await show_panel(query.message, context)

    else:

        await show_selection(query.message, context)


# ==========================================
# LANCEMENT
# ==========================================

def main():

    app = Application.builder().token(TOKEN).build()

    app.add_handler(CommandHandler("start", start))
    app.add_handler(CommandHandler("menu", menu))

    app.add_handler(
        CallbackQueryHandler(button_handler)
    )

    logging.info("CHATGPT TRADE BOT démarré.")

    app.run_polling()


if __name__ == "__main__":
    main()
