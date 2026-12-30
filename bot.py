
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

# ==========================================
# CONFIGURATION
# ==========================================

TOKEN = os.getenv("TOKEN")

if not TOKEN:
    raise RuntimeError("Variable TOKEN manquante.")

logging.basicConfig(
    format="%(asctime)s - %(levelname)s - %(message)s",
    level=logging.INFO
)

CG_URL = "https://api.coingecko.com/api/v3"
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
        timeout=15,
        headers={
            "User-Agent": "ChatGPTTradeBot/2.0"
        }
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
            "id": coin["id"],
            "name": coin["name"],
            "symbol": coin["symbol"].upper(),
            "price": coin.get("current_price")
        }
        for coin in coins
    ]

    return coin_cache


def load_binance_symbols():

    global binance_symbols

    data = get_json(
        f"{BINANCE_URL}/exchangeInfo"
    )

    binance_symbols = {
        item["symbol"]
        for item in data["symbols"]
        if item.get("status") == "TRADING"
        and item.get("quoteAsset") == "USDT"
    }


# ==========================================
# PRIX COINGECKO
# ==========================================

def get_current_price(coin):

    data = get_json(
        f"{CG_URL}/simple/price",
        {
            "ids": coin["id"],
            "vs_currencies": "usd"
        }
    )

    price = data.get(
        coin["id"], {}
    ).get("usd")

    if price is None or float(price) <= 0:
        raise ValueError("Prix CoinGecko indisponible.")

    return float(price)


# ==========================================
# INDICATEURS
# ==========================================

def calculate_ema(values, period):

    if len(values) < period:
        raise ValueError("Historique EMA insuffisant.")

    multiplier = 2 / (period + 1)

    result = sum(values[:period]) / period

    for value in values[period:]:

        result = (
            value * multiplier
            + result * (1 - multiplier)
        )

    return result


def calculate_rsi(values, period=14):

    if len(values) < period + 1:
        raise ValueError("Historique RSI insuffisant.")

    changes = [
        values[i] - values[i - 1]
        for i in range(1, len(values))
    ]

    recent = changes[-period:]

    gains = [
        max(change, 0)
        for change in recent
    ]

    losses = [
        max(-change, 0)
        for change in recent
    ]

    average_gain = sum(gains) / period
    average_loss = sum(losses) / period

    if average_loss == 0:

        if average_gain == 0:
            return 50

        return 100

    rs = average_gain / average_loss

    return 100 - (100 / (1 + rs))


# ==========================================
# DONNÉES HISTORIQUES BINANCE
# ==========================================

def get_market_observation(coin, interval):

    symbol = coin["symbol"] + "USDT"

    if symbol not in binance_symbols:

        raise ValueError(
            "Paire Binance indisponible pour cet actif."
        )

    candles = get_json(
        f"{BINANCE_URL}/klines",
        {
            "symbol": symbol,
            "interval": interval,
            "limit": 100
        }
    )

    if not candles or len(candles) < 30:

        raise ValueError(
            "Historique insuffisant."
        )

    # On ignore la bougie qui n'est pas encore terminée.
    candles = candles[:-1]

    if len(candles) < 30:
        raise ValueError("Pas assez de bougies terminées.")

    closes = [
        float(candle[4])
        for candle in candles
    ]

    volumes = [
        float(candle[5])
        for candle in candles
    ]

    ema9 = calculate_ema(closes, 9)
    ema21 = calculate_ema(closes, 21)

    rsi = calculate_rsi(closes, 14)

    # Comparaison du mouvement récent.
    movement = closes[-1] - closes[-4]

    # Volume récent comparé à la moyenne précédente.
    recent_volume = sum(volumes[-3:]) / 3

    previous_volumes = volumes[-23:-3]

    average_volume = (
        sum(previous_volumes) / len(previous_volumes)
        if previous_volumes
        else 0
    )

    return {
        "price": closes[-1],
        "ema9": ema9,
        "ema21": ema21,
        "rsi": rsi,
        "movement": movement,
        "volume": recent_volume,
        "average_volume": average_volume
    }


# ==========================================
# OBSERVATION DE TENDANCE
# ==========================================

def analyze_coin(coin, interval):

    # Vérification du prix actuel.
    current_price = get_current_price(coin)

    # Historique Binance.
    observation = get_market_observation(
        coin,
        interval
    )

    if current_price <= 0:
        raise ValueError("Prix invalide.")

    # Tendance haussière observée.
    if (
        observation["movement"] > 0
        and observation["ema9"] > observation["ema21"]
        and observation["rsi"] > 50
    ):

        return "UP"

    # Tendance baissière observée.
    if (
        observation["movement"] < 0
        and observation["ema9"] < observation["ema21"]
        and observation["rsi"] < 50
    ):

        return "DOWN"

    # Indicateurs contradictoires ou tendance incertaine.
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

    selected = coin_cache[
        start:start + PAGE_SIZE
    ]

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


def arrow_keyboard():

    return InlineKeyboardMarkup([

        [
            InlineKeyboardButton(
                "🔎 Changer crypto",
                callback_data="coins_0"
            )
        ],

        [
            InlineKeyboardButton(
                "⏱ Changer durée",
                callback_data="durations"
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
# AFFICHAGE PRINCIPAL
# ==========================================

async def show_home(message, context):

    await message.edit_text(
        "CHATGPT TRADE BOT\n\n"
        "Choisis ton actif et ta durée.",
        reply_markup=main_keyboard()
    )


async def show_arrow(message, context):

    coin_id = context.user_data.get("coin_id")

    interval = context.user_data.get("interval")

    if not coin_id or not interval:

        await show_home(message, context)

        return

    coin = next(
        (
            item
            for item in coin_cache
            if item["id"] == coin_id
        ),
        None
    )

    if coin is None:

        await message.edit_text(
            "Actif introuvable. Relance /start.",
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
            reply_markup=arrow_keyboard()
        )

    except Exception as error:

        logging.exception(
            "Erreur pendant l'analyse"
        )

        await message.edit_text(
            "Données indisponibles pour cet actif "
            "ou cette durée.\n\n"
            "Essaie une autre crypto ou une autre durée.",
            reply_markup=main_keyboard()
        )


# ==========================================
# COMMANDES
# ==========================================

async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):

    context.user_data.clear()

    loading_message = await update.message.reply_text(
        "Chargement du catalogue crypto..."
    )

    try:

        await asyncio.to_thread(load_coins)

        await asyncio.to_thread(load_binance_symbols)

        await loading_message.edit_text(
            "CHATGPT TRADE BOT\n\n"
            "Choisis ton actif et ta durée.",
            reply_markup=main_keyboard()
        )

    except Exception:

        logging.exception(
            "Erreur chargement catalogue"
        )

        await loading_message.edit_text(
            "Impossible de charger les données.\n"
            "Réessaie dans quelques instants."
        )


# ==========================================
# CALLBACKS
# ==========================================

async def button_handler(
    update: Update,
    context: ContextTypes.DEFAULT_TYPE
):

    query = update.callback_query

    await query.answer()

    data = query.data

    # Réinitialisation.
    if data == "reset":

        context.user_data.clear()

        await show_home(
            query.message,
            context
        )

        return

    # Retour au menu.
    if data == "home":

        await show_home(
            query.message,
            context
        )

        return

    # Actualisation.
    if data == "refresh":

        await show_arrow(
            query.message,
            context
        )

        return

    # Pages du catalogue.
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

    # Choix de la durée.
    if data == "durations":

        await query.edit_message_text(
            "Choisis une durée :",
            reply_markup=duration_keyboard()
        )

        return

    # Choix de la crypto.
    if data.startswith("coin_"):

        context.user_data["coin_id"] = data[5:]

        if context.user_data.get("interval"):

            await show_arrow(
                query.message,
                context
            )

        else:

            await query.edit_message_text(
                "Crypto sélectionnée.\n\n"
                "Choisis maintenant la durée :",
                reply_markup=duration_keyboard()
            )

        return

    # Choix du temps.
    if data.startswith("time_"):

        interval = data[5:]

        if interval not in DURATIONS:

            await query.edit_message_text(
                "Durée inconnue.",
                reply_markup=main_keyboard()
            )

            return

        context.user_data["interval"] = interval

        if context.user_data.get("coin_id"):

            await show_arrow(
                query.message,
                context
            )

        else:

            await query.edit_message_text(
                "Durée sélectionnée.\n\n"
                "Choisis maintenant une cryptomonnaie :",
                reply_markup=coin_keyboard(0)
            )

        return


# ==========================================
# LANCEMENT
# ==========================================

def main():

    app = (
        Application
        .builder()
        .token(TOKEN)
        .build()
    )

    app.add_handler(
        CommandHandler("start", start)
    )

    app.add_handler(
        CommandHandler("menu", start)
    )

    app.add_handler(
        CallbackQueryHandler(button_handler)
    )

    logging.info(
        "CHATGPT TRADE BOT démarré."
    )

    app.run_polling()


if __name__ == "__main__":

    main()
