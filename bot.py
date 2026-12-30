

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

# ==================================================
# CONFIGURATION
# ==================================================

TOKEN = os.getenv("TOKEN")

if not TOKEN:
    raise RuntimeError("Variable TOKEN manquante.")

BINANCE_URL = "https://api.binance.com/api/v3"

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

# Devises de cotation proposées
QUOTE_ASSETS = [
    "USDT",
    "USDC",
    "FDUSD",
    "BTC",
    "ETH",
    "BNB",
    "EUR",
    "TRY",
    "BRL"
]

# Exclure les tokens à effet de levier
EXCLUDED_ENDINGS = (
    "UP", "DOWN", "BULL", "BEAR"
)

PAGE_SIZE = 8

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)

MARKETS = []
LAST_MARKET_LOAD = 0


# ==================================================
# REQUÊTES HTTP
# ==================================================

def get_json(url, params=None):

    response = requests.get(
        url,
        params=params,
        timeout=20,
        headers={"User-Agent": "MarketObservationBot/1.0"}
    )

    response.raise_for_status()
    return response.json()


# ==================================================
# CHARGEMENT AUTOMATIQUE DES PAIRES
# ==================================================

def load_markets():

    global MARKETS, LAST_MARKET_LOAD

    data = get_json(
        f"{BINANCE_URL}/exchangeInfo"
    )

    markets = []

    for item in data.get("symbols", []):

        if item.get("status") != "TRADING":
            continue

        if not item.get("isSpotTradingAllowed", False):
            continue

        base = item.get("baseAsset", "")
        quote = item.get("quoteAsset", "")
        symbol = item.get("symbol", "")

        if quote not in QUOTE_ASSETS:
            continue

        if not base or base == quote:
            continue

        if base.endswith(EXCLUDED_ENDINGS):
            continue

        markets.append({
            "symbol": symbol,
            "base": base,
            "quote": quote,
            "label": f"{base}/{quote}"
        })

    markets.sort(
        key=lambda x: (
            QUOTE_ASSETS.index(x["quote"]),
            x["base"]
        )
    )

    if not markets:
        raise ValueError("Aucune paire disponible.")

    MARKETS = markets

    import time
    LAST_MARKET_LOAD = time.time()

    logging.info(
        "%s paires disponibles chargées.",
        len(MARKETS)
    )

    return MARKETS


def get_markets():

    import time

    if not MARKETS or time.time() - LAST_MARKET_LOAD > 1800:
        return load_markets()

    return MARKETS


# ==================================================
# DONNÉES BINANCE
# ==================================================

def get_candles(symbol, interval):

    candles = get_json(
        f"{BINANCE_URL}/klines",
        {
            "symbol": symbol,
            "interval": interval,
            "limit": 200
        }
    )

    if not isinstance(candles, list) or len(candles) < 61:
        raise ValueError("Historique insuffisant.")

    # Exclure la bougie encore en formation
    candles = candles[:-1]

    highs = [float(c[2]) for c in candles]
    lows = [float(c[3]) for c in candles]
    closes = [float(c[4]) for c in candles]
    volumes = [float(c[5]) for c in candles]

    return highs, lows, closes, volumes


# ==================================================
# EMA
# ==================================================

def ema(values, period):

    if len(values) < period:
        raise ValueError("Données EMA insuffisantes.")

    multiplier = 2 / (period + 1)

    result = [values[0]]

    for value in values[1:]:

        result.append(
            value * multiplier
            + result[-1] * (1 - multiplier)
        )

    return result


# ==================================================
# RSI 14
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

    macd_values = [
        fast[i] - slow[i]
        for i in range(len(values))
    ]

    signal = ema(macd_values, 9)

    return macd_values[-1], signal[-1]


# ==================================================
# ADX
# ==================================================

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


# ==================================================
# OBSERVATION DU MARCHÉ
# ==================================================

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

    score += 1 if ema9 > ema21 else -1
    score += 1 if ema21 > ema50 else -1
    score += 1 if closes[-1] > ema21 else -1
    score += 1 if rsi > 50 else -1
    score += 1 if macd > signal else -1

    # Pondération descriptive de la force de tendance
    if adx >= 25:
        score *= 1.15

    average_volume = sum(volumes[-21:-1]) / 20

    if average_volume > 0:
        if volumes[-1] > average_volume:
            score *= 1.10

    return score


# ==================================================
# ANALYSE MULTI-TEMPORELLE
# ==================================================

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

    # Ne pas forcer une direction si les résultats sont mitigés
    if combined_score > 0.5:
        return "UP"

    if combined_score < -0.5:
        return "DOWN"

    return "MIXED"


# ==================================================
# FLÈCHE
# ==================================================

def create_arrow(direction):

    if direction == "UP":
        return "⬆️"

    if direction == "DOWN":
        return "⬇️"

    return "↔️"


# ==================================================
# CLAVIER PRINCIPAL
# ==================================================

def main_keyboard(market, duration):

    return InlineKeyboardMarkup([
        [
            InlineKeyboardButton(
                f"🪙 {market}",
                callback_data="menu_market"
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


# ==================================================
# CLAVIER DES MARCHÉS
# ==================================================

def market_keyboard(page=0):

    markets = get_markets()

    total = len(markets)

    start = page * PAGE_SIZE
    end = start + PAGE_SIZE

    selected = markets[start:end]

    keyboard = []

    row = []

    for index, market in enumerate(selected, start):

        row.append(
            InlineKeyboardButton(
                market["label"],
                callback_data=f"market_{index}"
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
                callback_data=f"marketpage_{page - 1}"
            )
        )

    if end < total:
        navigation.append(
            InlineKeyboardButton(
                "➡️",
                callback_data=f"marketpage_{page + 1}"
            )
        )

    if navigation:
        keyboard.append(navigation)

    keyboard.append([
        InlineKeyboardButton(
            "⬅️ Retour",
            callback_data="back"
        )
    ])

    return InlineKeyboardMarkup(keyboard)


# ==================================================
# CLAVIER DURÉES
# ==================================================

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


# ==================================================
# CLAVIER SÉLECTION
# ==================================================

def selection_keyboard():

    return InlineKeyboardMarkup([
        [
            InlineKeyboardButton(
                "🪙 Choisir une crypto / paire",
                callback_data="menu_market"
            )
        ],
        [
            InlineKeyboardButton(
                "⏱ Choisir la durée",
                callback_data="menu_duration"
            )
        ]
    ])


# ==================================================
# SÉLECTION
# ==================================================

async def show_selection(message, context):

    market = context.user_data.get("market_label")
    duration = context.user_data.get("duration")

    text = "Choisis une paire et une durée."

    if market:
        text += f"\nPaire : {market}"

    if duration:
        text += f"\nDurée : {DURATIONS[duration]}"

    await message.edit_text(
        text,
        reply_markup=selection_keyboard()
    )


# ==================================================
# PANNEAU PRINCIPAL
# ==================================================

async def show_panel(message, context):

    symbol = context.user_data.get("market_symbol")
    market = context.user_data.get("market_label")
    duration = context.user_data.get("duration")

    if not symbol or not market or not duration:
        await show_selection(message, context)
        return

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
                market,
                duration
            )
        )

    except Exception:

        logging.exception(
            "Erreur pendant l'analyse de %s",
            symbol
        )

        await message.edit_text(
            "Données temporairement indisponibles.",
            reply_markup=main_keyboard(
                market,
                duration
            )
        )


# ==================================================
# COMMANDES
# ==================================================

async def start(update, context):

    context.user_data.clear()

    try:
        await asyncio.to_thread(get_markets)
    except Exception:
        logging.exception("Impossible de charger les marchés.")

    await update.message.reply_text(
        "Choisis une paire et une durée.",
        reply_markup=selection_keyboard()
    )


async def menu(update, context):

    context.user_data.clear()

    await update.message.reply_text(
        "Choisis une paire et une durée.",
        reply_markup=selection_keyboard()
    )


# ==================================================
# BOUTONS
# ==================================================

async def button_handler(update, context):

    query = update.callback_query

    await query.answer()

    data = query.data

    # Actualisation du panneau
    if data == "refresh":

        await show_panel(query.message, context)
        return

    # Menu des marchés
    if data == "menu_market":

        try:

            await asyncio.to_thread(get_markets)

            await query.edit_message_text(
                "Choisis une crypto et sa devise :",
                reply_markup=market_keyboard(0)
            )

        except Exception:

            logging.exception("Erreur chargement marchés")

            await query.edit_message_text(
                "Impossible de charger les marchés. Réessaie.",
                reply_markup=selection_keyboard()
            )

        return

    # Pages de marchés
    if data.startswith("marketpage_"):

        page = int(data.replace("marketpage_", ""))

        await query.edit_message_text(
            "Choisis une crypto et sa devise :",
            reply_markup=market_keyboard(page)
        )

        return

    # Sélection d'une paire
    if data.startswith("market_"):

        index = int(data.replace("market_", ""))

        markets = get_markets()

        if index < 0 or index >= len(markets):
            await query.answer("Paire indisponible.", show_alert=True)
            return

        selected = markets[index]

        context.user_data["market_symbol"] = selected["symbol"]
        context.user_data["market_label"] = selected["label"]

        if context.user_data.get("duration"):
            await show_panel(query.message, context)
        else:
            await show_selection(query.message, context)

        return

    # Menu des durées
    if data == "menu_duration":

        await query.edit_message_text(
            "Choisis la durée :",
            reply_markup=duration_keyboard()
        )

        return

    # Sélection d'une durée
    if data.startswith("duration_"):

        duration = data.replace("duration_", "")

        if duration not in DURATIONS:
            return

        context.user_data["duration"] = duration

        if context.user_data.get("market_symbol"):
            await show_panel(query.message, context)
        else:
            await show_selection(query.message, context)

        return

    # Retour
    if data == "back":

        if (
            context.user_data.get("market_symbol")
            and context.user_data.get("duration")
        ):
            await show_panel(query.message, context)
        else:
            await show_selection(query.message, context)

        return


# ==================================================
# ERREURS
# ==================================================

async def error_handler(update, context):

    logging.error(
        "Erreur Telegram : %s",
        context.error,
        exc_info=context.error
    )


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

    app.add_error_handler(error_handler)

    logging.info("CHATGPT TRADE BOT démarré.")

    app.run_polling()


if __name__ == "__main__":
    main()
