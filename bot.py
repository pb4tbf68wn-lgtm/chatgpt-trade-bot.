

import os
import logging
import asyncio
import requests

from telegram import Update, InlineKeyboardButton, InlineKeyboardMarkup
from telegram.ext import (
    Application,
    CommandHandler,
    CallbackQueryHandler,
    ContextTypes
)

TOKEN = os.getenv("TOKEN")

if not TOKEN:
    raise RuntimeError("Variable TOKEN manquante.")

logging.basicConfig(level=logging.INFO)

CG_URL = "https://api.coingecko.com/api/v3"
PAPRIKA_URL = "https://api.coinpaprika.com/v1"
BINANCE_URL = "https://api.binance.com/api/v3"

DURATIONS = {
    "1m": "1 minute",
    "5m": "5 minutes",
    "15m": "15 minutes",
    "30m": "30 minutes",
    "1h": "1 heure",
    "4h": "4 heures",
    "1d": "24 heures"
}

PAGE_SIZE = 8
coin_cache = []
binance_symbols = set()


# ==========================================
# REQUÊTES HTTP
# ==========================================

def get_json(url, params=None):
    response = requests.get(
        url,
        params=params,
        timeout=20,
        headers={"User-Agent": "ChatGPTTradeBot/1.0"}
    )
    response.raise_for_status()
    return response.json()


# ==========================================
# CATALOGUE CRYPTO
# ==========================================

def load_coins():
    global coin_cache

    coins = get_json(
        f"{CG_URL}/coins/markets",
        {
            "vs_currency": "usd",
            "order": "market_cap_desc",
            "per_page": 250,
            "page": 1,
            "sparkline": "false"
        }
    )

    coin_cache = [
        {
            "id": c["id"],
            "name": c["name"],
            "symbol": c["symbol"].upper(),
            "price": c.get("current_price")
        }
        for c in coins
    ]

    return coin_cache


def load_binance_symbols():
    global binance_symbols

    data = get_json(f"{BINANCE_URL}/exchangeInfo")

    binance_symbols = {
        item["symbol"]
        for item in data["symbols"]
        if item.get("status") == "TRADING"
        and item.get("quoteAsset") == "USDT"
    }


# ==========================================
# COMPARAISON DES SOURCES
# ==========================================

def get_source_prices(coin):

    prices = {}

    # CoinGecko
    if coin.get("price") is not None:
        prices["CoinGecko"] = float(coin["price"])

    # CoinPaprika
    try:
        tickers = get_json(
            f"{PAPRIKA_URL}/tickers/{coin['symbol'].lower()}",
            {"quotes": "USD"}
        )

        # Recherche exacte du symbole et du nom
        if (
            tickers.get("symbol", "").upper() == coin["symbol"]
            and tickers.get("name", "").lower()
            == coin["name"].lower()
        ):
            price = tickers.get("quotes", {}).get(
                "USD", {}
            ).get("price")

            if price is not None:
                prices["CoinPaprika"] = float(price)

    except Exception:
        logging.warning("CoinPaprika indisponible pour %s", coin["symbol"])

    return prices


def validate_prices(prices):

    if len(prices) < 2:
        return False

    values = list(prices.values())

    average = sum(values) / len(values)

    if average <= 0:
        return False

    difference = (
        (max(values) - min(values)) / average
    ) * 100

    return difference <= 3


# ==========================================
# ANALYSE HISTORIQUE BINANCE
# ==========================================

def get_market_observation(coin, interval):

    symbol = coin["symbol"] + "USDT"

    if symbol not in binance_symbols:
        raise ValueError("Paire Binance indisponible.")

    candles = get_json(
        f"{BINANCE_URL}/klines",
        {
            "symbol": symbol,
            "interval": interval,
            "limit": 100
        }
    )

    if len(candles) < 30:
        raise ValueError("Historique insuffisant.")

    # Bougies terminées uniquement
    candles = candles[:-1]

    closes = [float(c[4]) for c in candles]

    # EMA
    def calculate_ema(values, period):
        multiplier = 2 / (period + 1)
        result = values[0]

        for value in values[1:]:
            result = (
                value * multiplier
                + result * (1 - multiplier)
            )

        return result

    ema9 = calculate_ema(closes, 9)
    ema21 = calculate_ema(closes, 21)

    # RSI simplifié
    changes = [
        closes[i] - closes[i - 1]
        for i in range(1, len(closes))
    ]

    gains = [max(x, 0) for x in changes[-14:]]
    losses = [max(-x, 0) for x in changes[-14:]]

    avg_gain = sum(gains) / 14
    avg_loss = sum(losses) / 14

    if avg_loss == 0:
        rsi = 100
    else:
        rs = avg_gain / avg_loss
        rsi = 100 - 100 / (1 + rs)

    # Mouvement historique observé
    movement = closes[-1] - closes[-4]

    return {
        "ema9": ema9,
        "ema21": ema21,
        "rsi": rsi,
        "movement": movement
    }


def analyze_coin(coin, interval):

    prices = get_source_prices(coin)

    if not validate_prices(prices):
        raise ValueError(
            "Sources insuffisantes ou prix incohérents."
        )

    observation = get_market_observation(
        coin,
        interval
    )

    # Direction descriptive, avec confirmation EMA et RSI.
    if (
        observation["movement"] > 0
        and observation["ema9"] > observation["ema21"]
        and observation["rsi"] > 50
    ):
        return "UP"

    if (
        observation["movement"] < 0
        and observation["ema9"] < observation["ema21"]
        and observation["rsi"] < 50
    ):
        return "DOWN"

    return "MIXED"


# ==========================================
# CLAVIERS
# ==========================================

def main_keyboard():
    return InlineKeyboardMarkup([
        [
            InlineKeyboardButton(
                "🔎 Choisir une crypto",
                callback_data="coins_0"
            )
        ],
        [
            InlineKeyboardButton(
                "⏱ Choisir la durée",
                callback_data="durations"
            )
        ],
        [
            InlineKeyboardButton(
                "🔄 Réinitialiser",
                callback_data="reset"
            )
        ]
    ])


def coin_keyboard(page):

    start = page * PAGE_SIZE
    selected = coin_cache[start:start + PAGE_SIZE]

    keyboard = []

    for coin in selected:
        keyboard.append([
            InlineKeyboardButton(
                f"{coin['name']} ({coin['symbol']})",
                callback_data=f"coin_{coin['id']}"
            )
        ])

    navigation = []

    if page > 0:
        navigation.append(
            InlineKeyboardButton(
                "⬅️",
                callback_data=f"coins_{page - 1}"
            )
        )

    if start + PAGE_SIZE < len(coin_cache):
        navigation.append(
            InlineKeyboardButton(
                "➡️",
                callback_data=f"coins_{page + 1}"
            )
        )

    if navigation:
        keyboard.append(navigation)

    keyboard.append([
        InlineKeyboardButton(
            "⬅️ Retour",
            callback_data="home"
        )
    ])

    return InlineKeyboardMarkup(keyboard)


def duration_keyboard():

    keyboard = []

    for key, label in DURATIONS.items():
        keyboard.append([
            InlineKeyboardButton(
                label,
                callback_data=f"time_{key}"
            )
        ])

    keyboard.append([
        InlineKeyboardButton(
            "⬅️ Retour",
            callback_data="home"
        )
    ])

    return InlineKeyboardMarkup(keyboard)


# ==========================================
# AFFICHAGE
# ==========================================

async def show_home(message, context):

    await message.edit_text(
        "CHATGPT TRADE BOT\n\nChoisis ton actif et ta durée.",
        reply_markup=main_keyboard()
    )


async def show_arrow(message, context):

    coin_id = context.user_data.get("coin_id")
    interval = context.user_data.get("interval")

    if not coin_id or not interval:
        await show_home(message, context)
        return

    coin = next(
        (c for c in coin_cache if c["id"] == coin_id),
        None
    )

    if coin is None:
        await message.edit_text(
            "Actif introuvable. Réinitialise le menu.",
            reply_markup=main_keyboard()
        )
        return

    try:
        direction = await asyncio.to_thread(
            analyze_coin,
            coin,
            interval
        )

        if direction == "UP":
            display = "⬆️"
        elif direction == "DOWN":
            display = "⬇️"
        else:
            display = "↔️"

        await message.edit_text(
            display,
            reply_markup=InlineKeyboardMarkup([
                [
                    InlineKeyboardButton(
                        "🔄 Nouvelle analyse",
                        callback_data="reset"
                    )
                ]
            ])
        )

    except Exception:
        logging.exception("Erreur analyse")

        await message.edit_text(
            "Données insuffisantes ou indisponibles.",
            reply_markup=main_keyboard()
        )


# ==========================================
# COMMANDES
# ==========================================

async def start(update, context):

    context.user_data.clear()

    await update.message.reply_text(
        "Chargement du catalogue crypto..."
    )

    try:
        await asyncio.to_thread(load_coins)
        await asyncio.to_thread(load_binance_symbols)

    except Exception:
        logging.exception("Chargement du catalogue impossible")

    await update.message.reply_text(
        "CHATGPT TRADE BOT\n\nChoisis ton actif et ta durée.",
        reply_markup=main_keyboard()
    )


# ==========================================
# CALLBACKS
# ==========================================

async def button_handler(update, context):

    query = update.callback_query
    await query.answer()

    data = query.data

    if data == "reset":

        context.user_data.clear()

        await show_home(query.message, context)
        return

    if data == "home":

        await show_home(query.message, context)
        return

    if data.startswith("coins_"):

        if not coin_cache:
            await query.edit_message_text(
                "Catalogue indisponible. Relance /start."
            )
            return

        page = int(data.split("_")[1])

        await query.edit_message_text(
            "Choisis une cryptomonnaie :",
            reply_markup=coin_keyboard(page)
        )
        return

    if data == "durations":

        await query.edit_message_text(
            "Choisis une durée :",
            reply_markup=duration_keyboard()
        )
        return

    if data.startswith("coin_"):

        context.user_data["coin_id"] = data[5:]

        await query.edit_message_text(
            "Choisis maintenant la durée :",
            reply_markup=duration_keyboard()
        )
        return

    if data.startswith("time_"):

        context.user_data["interval"] = data[5:]

        await show_arrow(query.message, context)
        return


# ==========================================
# LANCEMENT
# ==========================================

def main():

    app = Application.builder().token(TOKEN).build()

    app.add_handler(CommandHandler("start", start))
    app.add_handler(CommandHandler("menu", start))

    app.add_handler(
        CallbackQueryHandler(button_handler)
    )

    logging.info("CHATGPT TRADE BOT démarré.")

    app.run_polling()


if __name__ == "__main__":
    main()
