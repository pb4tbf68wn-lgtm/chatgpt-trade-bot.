

import os
import asyncio
import logging
import requests

from telegram import Update, InlineKeyboardButton, InlineKeyboardMarkup
from telegram.ext import (
    Application,
    CommandHandler,
    CallbackQueryHandler,
    ContextTypes,
)

# ==========================================
# CONFIGURATION
# ==========================================

TOKEN = os.getenv("TOKEN")

if not TOKEN:
    raise RuntimeError("La variable TOKEN est manquante.")

BINANCE_URL = "https://api.binance.com"

CLASSIC_CRYPTOS = [
    "BTC", "ETH", "BNB", "SOL", "XRP",
    "ADA", "DOGE", "TRX", "AVAX", "LINK",
    "DOT", "LTC", "BCH", "XLM", "UNI",
    "TON", "SUI", "HBAR", "ETC", "NEAR",
]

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
    "1w": "7 jours",
}

logging.basicConfig(level=logging.INFO)


# ==========================================
# BINANCE
# ==========================================

def get_candles(symbol, interval):
    response = requests.get(
        f"{BINANCE_URL}/api/v3/klines",
        params={
            "symbol": symbol,
            "interval": interval,
            "limit": 100,
        },
        timeout=15,
    )
    response.raise_for_status()

    data = response.json()
    return [float(candle[4]) for candle in data]


# ==========================================
# INDICATEURS HISTORIQUES
# ==========================================

def ema(prices, period):
    if len(prices) < period:
        return prices[-1]

    multiplier = 2 / (period + 1)
    result = sum(prices[:period]) / period

    for price in prices[period:]:
        result = (price * multiplier) + (
            result * (1 - multiplier)
        )

    return result


def calculate_rsi(prices, period=14):
    if len(prices) <= period:
        return 50

    gains = []
    losses = []

    for i in range(1, len(prices)):
        difference = prices[i] - prices[i - 1]
        gains.append(max(difference, 0))
        losses.append(max(-difference, 0))

    average_gain = sum(gains[-period:]) / period
    average_loss = sum(losses[-period:]) / period

    if average_loss == 0:
        return 100

    rs = average_gain / average_loss
    return 100 - (100 / (1 + rs))


def calculate_macd(prices):
    return ema(prices, 12) - ema(prices, 26)


def analyze_market(symbol, interval):
    prices = get_candles(symbol, interval)

    if len(prices) < 50:
        raise ValueError("Données historiques insuffisantes.")

    ema20 = ema(prices, 20)
    ema50 = ema(prices, 50)
    rsi = calculate_rsi(prices)
    macd = calculate_macd(prices)

    score = 0

    if ema20 > ema50:
        score += 1
    elif ema20 < ema50:
        score -= 1

    if prices[-1] > ema20:
        score += 1
    elif prices[-1] < ema20:
        score -= 1

    if rsi > 55:
        score += 1
    elif rsi < 45:
        score -= 1

    if macd > 0:
        score += 1
    elif macd < 0:
        score -= 1

    # Résumé de la tendance historique observée.
    if score >= 2:
        return "⬆️"

    if score <= -2:
        return "⬇️"

    return "↔️"


# ==========================================
# MENUS
# ==========================================

def crypto_keyboard():
    buttons = []

    for i in range(0, len(CLASSIC_CRYPTOS), 2):
        row = []

        for crypto in CLASSIC_CRYPTOS[i:i + 2]:
            row.append(
                InlineKeyboardButton(
                    crypto,
                    callback_data=f"crypto_{crypto}",
                )
            )

        buttons.append(row)

    return InlineKeyboardMarkup(buttons)


def duration_keyboard():
    buttons = []

    items = list(DURATIONS.items())

    for i in range(0, len(items), 2):
        row = []

        for code, label in items[i:i + 2]:
            row.append(
                InlineKeyboardButton(
                    label,
                    callback_data=f"duration_{code}",
                )
            )

        buttons.append(row)

    buttons.append([
        InlineKeyboardButton(
            "🪙 Changer de crypto",
            callback_data="crypto_menu",
        )
    ])

    return InlineKeyboardMarkup(buttons)


def panel_keyboard():
    return InlineKeyboardMarkup([
        [
            InlineKeyboardButton(
                "🪙 Crypto",
                callback_data="crypto_menu",
            ),
            InlineKeyboardButton(
                "⏱️ Durée",
                callback_data="duration_menu",
            ),
        ],
        [
            InlineKeyboardButton(
                "🔄 Réinitialiser",
                callback_data="reset",
            )
        ],
    ])


# ==========================================
# PANNEAU PRINCIPAL
# ==========================================

async def show_panel(message, context):
    symbol = context.user_data.get("symbol")
    duration = context.user_data.get("duration")

    if not symbol or not duration:
        await message.edit_text(
            "Choisis une crypto :",
            reply_markup=crypto_keyboard(),
        )
        return

    try:
        arrow = await asyncio.to_thread(
            analyze_market,
            symbol,
            duration,
        )

        await message.edit_text(
            arrow,
            reply_markup=panel_keyboard(),
        )

    except Exception:
        logging.exception("Erreur analyse Binance")

        await message.edit_text(
            "↔️",
            reply_markup=panel_keyboard(),
        )


# ==========================================
# COMMANDE START
# ==========================================

async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    context.user_data.clear()

    await update.message.reply_text(
        "Choisis une crypto :",
        reply_markup=crypto_keyboard(),
    )


# ==========================================
# BOUTONS
# ==========================================

async def button_handler(
    update: Update,
    context: ContextTypes.DEFAULT_TYPE,
):
    query = update.callback_query
    await query.answer()

    data = query.data

    # Réinitialisation complète
    if data == "reset":
        context.user_data.clear()

        await query.edit_message_text(
            "Choisis une crypto :",
            reply_markup=crypto_keyboard(),
        )
        return

    # Retour au choix des cryptos
    if data == "crypto_menu":
        await query.edit_message_text(
            "Choisis une crypto :",
            reply_markup=crypto_keyboard(),
        )
        return

    # Choix de la crypto
    if data.startswith("crypto_"):
        crypto = data.replace("crypto_", "", 1)

        if crypto not in CLASSIC_CRYPTOS:
            return

        context.user_data["symbol"] = crypto + "USDT"
        context.user_data.pop("duration", None)

        await query.edit_message_text(
            "Choisis une durée :",
            reply_markup=duration_keyboard(),
        )
        return

    # Retour au choix de durée
    if data == "duration_menu":
        if not context.user_data.get("symbol"):
            await query.edit_message_text(
                "Choisis une crypto :",
                reply_markup=crypto_keyboard(),
            )
            return

        await query.edit_message_text(
            "Choisis une durée :",
            reply_markup=duration_keyboard(),
        )
        return

    # Choix de la durée
    if data.startswith("duration_"):
        duration = data.replace("duration_", "", 1)

        if duration not in DURATIONS:
            return

        context.user_data["duration"] = duration

        await query.edit_message_text("⬆️")

        await show_panel(query.message, context)
        return


# ==========================================
# LANCEMENT
# ==========================================

def main():
    application = (
        Application.builder()
        .token(TOKEN)
        .build()
    )

    application.add_handler(
        CommandHandler("start", start)
    )

    application.add_handler(
        CallbackQueryHandler(button_handler)
    )

    application.run_polling()


if __name__ == "__main__":
    main()
