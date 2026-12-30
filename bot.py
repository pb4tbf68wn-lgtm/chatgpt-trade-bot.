

import os
import time
import logging
import asyncio
import requests

from telegram import Update, InlineKeyboardButton, InlineKeyboardMarkup
from telegram.constants import ParseMode
from telegram.ext import (
    Application,
    CommandHandler,
    CallbackQueryHandler,
    ContextTypes,
)

# ==================================================
# CONFIGURATION
# ==================================================

TOKEN = os.getenv("TOKEN")

if not TOKEN:
    raise RuntimeError("La variable TOKEN est absente.")

BINANCE_URL = "https://api.binance.com/api/v3"

logging.basicConfig(
    format="%(asctime)s - %(levelname)s - %(message)s",
    level=logging.INFO,
)

CLASSIC_CRYPTOS = [
    "BTC", "ETH", "BNB", "SOL", "XRP",
    "ADA", "DOGE", "TRX", "AVAX", "LINK",
    "DOT", "LTC", "BCH", "XLM", "UNI",
    "TON", "SUI", "HBAR", "ETC", "NEAR",
]

DURATIONS = [
    ("1m", "1 minute"),
    ("5m", "5 minutes"),
    ("15m", "15 minutes"),
    ("30m", "30 minutes"),
    ("1h", "1 heure"),
    ("2h", "2 heures"),
    ("4h", "4 heures"),
    ("12h", "12 heures"),
    ("1d", "24 heures"),
    ("1w", "7 jours"),
]

MARKETS = []
LAST_LOAD = 0
MARKET_CACHE_SECONDS = 3600
PAGE_SIZE = 8


# ==================================================
# BINANCE API
# ==================================================

def api_get(endpoint, params=None):
    response = requests.get(
        BINANCE_URL + endpoint,
        params=params,
        timeout=15,
    )
    response.raise_for_status()
    return response.json()


def load_markets():
    global MARKETS, LAST_LOAD

    data = api_get("/exchangeInfo")
    available = {}

    for item in data.get("symbols", []):
        if item.get("status") != "TRADING":
            continue

        if not item.get("isSpotTradingAllowed", False):
            continue

        if item.get("quoteAsset") != "USDT":
            continue

        base = item.get("baseAsset", "")

        if base not in CLASSIC_CRYPTOS:
            continue

        available[base] = {
            "symbol": item["symbol"],
            "name": base,
        }

    MARKETS = [
        available[coin]
        for coin in CLASSIC_CRYPTOS
        if coin in available
    ]

    LAST_LOAD = time.time()
    return MARKETS


def get_markets():
    if not MARKETS or time.time() - LAST_LOAD > MARKET_CACHE_SECONDS:
        return load_markets()

    return MARKETS


def get_candles(symbol, interval):
    data = api_get(
        "/klines",
        {
            "symbol": symbol,
            "interval": interval,
            "limit": 200,
        },
    )

    if len(data) < 60:
        raise ValueError("Données insuffisantes.")

    # Exclure la bougie encore en formation.
    return [float(candle[4]) for candle in data[:-1]]


# ==================================================
# INDICATEURS
# ==================================================

def ema(values, period):
    if len(values) < period:
        raise ValueError("Données insuffisantes pour EMA.")

    multiplier = 2 / (period + 1)
    result = sum(values[:period]) / period

    for value in values[period:]:
        result = (
            value * multiplier
            + result * (1 - multiplier)
        )

    return result


def calculate_rsi(values, period=14):
    if len(values) <= period:
        raise ValueError("Données insuffisantes pour RSI.")

    changes = [
        values[i] - values[i - 1]
        for i in range(1, len(values))
    ]

    gains = [max(change, 0) for change in changes]
    losses = [abs(min(change, 0)) for change in changes]

    average_gain = sum(gains[:period]) / period
    average_loss = sum(losses[:period]) / period

    for i in range(period, len(gains)):
        average_gain = (
            average_gain * (period - 1) + gains[i]
        ) / period

        average_loss = (
            average_loss * (period - 1) + losses[i]
        ) / period

    if average_loss == 0:
        return 100.0

    rs = average_gain / average_loss
    return 100 - (100 / (1 + rs))


def calculate_macd(values):
    if len(values) < 35:
        raise ValueError("Données insuffisantes pour MACD.")

    return ema(values, 12) - ema(values, 26)


def analyze_market(symbol, interval):
    prices = get_candles(symbol, interval)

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

    if score >= 2:
        return "UP"

    if score <= -2:
        return "DOWN"

    return "NEUTRAL"


# ==================================================
# MENUS
# ==================================================

def crypto_keyboard(page=0):
    markets = get_markets()

    start = page * PAGE_SIZE
    selected = markets[start:start + PAGE_SIZE]

    keyboard = []

    for market in selected:
        keyboard.append([
            InlineKeyboardButton(
                market["name"],
                callback_data=f"crypto_{market['name']}",
            )
        ])

    navigation = []

    if page > 0:
        navigation.append(
            InlineKeyboardButton(
                "⬅️ Précédent",
                callback_data=f"page_{page - 1}",
            )
        )

    if start + PAGE_SIZE < len(markets):
        navigation.append(
            InlineKeyboardButton(
                "Suivant ➡️",
                callback_data=f"page_{page + 1}",
            )
        )

    if navigation:
        keyboard.append(navigation)

    return InlineKeyboardMarkup(keyboard)


def duration_keyboard():
    keyboard = []

    for code, label in DURATIONS:
        keyboard.append([
            InlineKeyboardButton(
                label,
                callback_data=f"duration_{code}",
            )
        ])

    keyboard.append([
        InlineKeyboardButton(
            "⬅️ Changer de crypto",
            callback_data="crypto_menu",
        )
    ])

    return InlineKeyboardMarkup(keyboard)


def panel_keyboard():
    return InlineKeyboardMarkup([
        [
            InlineKeyboardButton(
                "🪙 Changer crypto",
                callback_data="crypto_menu",
            )
        ],
        [
            InlineKeyboardButton(
                "⏱️ Changer durée",
                callback_data="duration_menu",
            )
        ],
        [
            InlineKeyboardButton(
                "🔄 Actualiser",
                callback_data="refresh",
            )
        ],
    ])


def duration_label(code):
    for duration_code, label in DURATIONS:
        if duration_code == code:
            return label

    return code


# ==================================================
# PANNEAU PRINCIPAL
# ==================================================

async def show_panel(message, context):
    symbol = context.user_data.get("symbol")
    crypto = context.user_data.get("crypto")
    duration = context.user_data.get("duration")

    if not symbol or not crypto or not duration:
        await message.edit_text(
            "🪙 Choisis une crypto :",
            reply_markup=crypto_keyboard(),
        )
        return

    try:
        trend = await asyncio.to_thread(
            analyze_market,
            symbol,
            duration,
        )

        if trend == "UP":
            arrow = "🟢 ⬆️"
            description = "Tendance historique haussière"
        elif trend == "DOWN":
            arrow = "🔴 ⬇️"
            description = "Tendance historique baissière"
        else:
            arrow = "⚪ ↔️"
            description = "Tendance historique mixte"

        # Une seule grande flèche dans le panneau.
        caption = (
            f"<b>{crypto} / USDT</b>\n"
            f"<b>{duration_label(duration)}</b>\n\n"
            f"<tg-emoji emoji-id=\"5368324170671202286\">⬆️</tg-emoji>\n"
            f"<b>{arrow}</b>\n\n"
            f"{description}"
        )

        await message.edit_text(
            caption,
            reply_markup=panel_keyboard(),
            parse_mode=ParseMode.HTML,
        )

    except requests.RequestException:
        logging.exception("Erreur Binance")

        await message.edit_text(
            "Données Binance indisponibles.\n"
            "Réessaie dans quelques instants.",
            reply_markup=panel_keyboard(),
        )

    except Exception:
        logging.exception("Erreur d'analyse")

        await message.edit_text(
            "Données insuffisantes ou analyse indisponible.",
            reply_markup=panel_keyboard(),
        )


# ==================================================
# START
# ==================================================

async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    context.user_data.clear()

    try:
        await asyncio.to_thread(get_markets)

        await update.message.reply_text(
            "🪙 <b>CHATGPT TRADE BOT</b>\n\n"
            "Choisis une crypto :",
            reply_markup=crypto_keyboard(),
            parse_mode=ParseMode.HTML,
        )

    except Exception:
        logging.exception("Chargement des cryptos impossible")

        await update.message.reply_text(
            "Impossible de charger les cryptos depuis Binance."
        )


# ==================================================
# BOUTONS
# ==================================================

async def button_handler(update: Update, context: ContextTypes.DEFAULT_TYPE):
    query = update.callback_query
    await query.answer()

    data = query.data

    if data.startswith("page_"):
        page = int(data.split("_", 1)[1])

        await query.edit_message_text(
            "🪙 Choisis une crypto :",
            reply_markup=crypto_keyboard(page),
        )
        return

    if data == "crypto_menu":
        await query.edit_message_text(
            "🪙 Choisis une crypto :",
            reply_markup=crypto_keyboard(),
        )
        return

    if data.startswith("crypto_"):
        crypto = data.replace("crypto_", "", 1)

        try:
            markets = await asyncio.to_thread(get_markets)

            market = next(
                item for item in markets
                if item["name"] == crypto
            )

        except Exception:
            await query.edit_message_text(
                "Crypto indisponible. Réessaie.",
                reply_markup=crypto_keyboard(),
            )
            return

        context.user_data["crypto"] = crypto
        context.user_data["symbol"] = market["symbol"]

        await query.edit_message_text(
            f"🪙 {crypto} sélectionnée.\n\n"
            "⏱️ Choisis maintenant la durée :",
            reply_markup=duration_keyboard(),
        )
        return

    if data == "duration_menu":
        await query.edit_message_text(
            "⏱️ Choisis une durée :",
            reply_markup=duration_keyboard(),
        )
        return

    if data.startswith("duration_"):
        duration = data.replace("duration_", "", 1)

        allowed = [code for code, _ in DURATIONS]

        if duration not in allowed:
            await query.edit_message_text(
                "Durée invalide.",
                reply_markup=duration_keyboard(),
            )
            return

        context.user_data["duration"] = duration

        if not context.user_data.get("symbol"):
            await query.edit_message_text(
                "🪙 Choisis d'abord une crypto :",
                reply_markup=crypto_keyboard(),
            )
            return

        await query.edit_message_text(
            "Analyse des données historiques..."
        )

        await show_panel(query.message, context)
        return

    if data == "refresh":
        if not context.user_data.get("symbol"):
            await query.edit_message_text(
                "🪙 Choisis une crypto :",
                reply_markup=crypto_keyboard(),
            )
            return

        await show_panel(query.message, context)
        return


# ==================================================
# LANCEMENT
# ==================================================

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

    logging.info("CHATGPT TRADE BOT démarré.")

    application.run_polling(
        drop_pending_updates=True
    )


if __name__ == "__main__":
    main()
