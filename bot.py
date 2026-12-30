

import os
import asyncio
import logging
import requests

from telegram import (
    Update,
    InlineKeyboardButton,
    InlineKeyboardMarkup
)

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
    raise RuntimeError("La variable TOKEN est manquante.")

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

logging.basicConfig(
    format="%(asctime)s - %(levelname)s - %(message)s",
    level=logging.INFO
)

# ==========================================
# BINANCE
# ==========================================

def get_market_direction(symbol, interval):

    params = {
        "symbol": symbol,
        "interval": interval,
        "limit": 4
    }

    response = requests.get(
        BINANCE_URL,
        params=params,
        timeout=15
    )

    response.raise_for_status()

    candles = response.json()

    if len(candles) < 3:
        raise ValueError("Pas assez de données.")

    # On ignore la bougie actuellement en formation.
    previous_close = float(candles[-3][4])
    last_close = float(candles[-2][4])

    if last_close >= previous_close:
        return "UP"

    return "DOWN"


# ==========================================
# GRANDE FLÈCHE
# ==========================================

def create_arrow(direction):

    if direction == "UP":
        return "⬆️"

    return "⬇️"


# ==========================================
# CLAVIER PRINCIPAL
# ==========================================

def main_keyboard(crypto, duration):

    keyboard = [
        [
            InlineKeyboardButton(
                f"🪙 {crypto}",
                callback_data="menu_crypto"
            ),
            InlineKeyboardButton(
                f"⏱ {duration}",
                callback_data="menu_duration"
            )
        ],
        [
            InlineKeyboardButton(
                "🔄 Actualiser",
                callback_data="refresh"
            )
        ]
    ]

    return InlineKeyboardMarkup(keyboard)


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

    for duration in DURATIONS:

        row.append(
            InlineKeyboardButton(
                DURATIONS[duration],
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
# ÉCRAN DE SÉLECTION
# ==========================================

async def show_selection(message, context):

    crypto = context.user_data.get("crypto")
    duration = context.user_data.get("duration")

    text = "Choisis une crypto et une durée."

    keyboard = [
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
    ]

    if crypto:
        text += f"\nCrypto sélectionnée : {crypto}"

    if duration:
        text += f"\nDurée sélectionnée : {DURATIONS[duration]}"

    await message.edit_text(
        text,
        reply_markup=InlineKeyboardMarkup(keyboard)
    )


# ==========================================
# AFFICHAGE DU PANNEAU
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

        logging.exception("Erreur de récupération Binance")

        await message.edit_text(
            "Données temporairement indisponibles.",
            reply_markup=main_keyboard(
                crypto,
                duration
            )
        )


# ==========================================
# COMMANDE START
# ==========================================

async def start(
    update: Update,
    context: ContextTypes.DEFAULT_TYPE
):

    context.user_data.clear()

    await update.message.reply_text(
        "Choisis une crypto et une durée.",
        reply_markup=InlineKeyboardMarkup([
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
    )


# ==========================================
# COMMANDE MENU
# ==========================================

async def menu(
    update: Update,
    context: ContextTypes.DEFAULT_TYPE
):

    context.user_data.clear()

    await update.message.reply_text(
        "Choisis une crypto et une durée.",
        reply_markup=InlineKeyboardMarkup([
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

    # MENU CRYPTO
    if data == "menu_crypto":

        await query.edit_message_text(
            "Choisis ta crypto :",
            reply_markup=crypto_keyboard()
        )

        return

    # MENU DURÉE
    if data == "menu_duration":

        await query.edit_message_text(
            "Choisis ta durée :",
            reply_markup=duration_keyboard()
        )

        return

    # RETOUR
    if data == "back":

        crypto = context.user_data.get("crypto")
        duration = context.user_data.get("duration")

        if crypto and duration:
            await show_panel(query.message, context)
        else:
            await show_selection(query.message, context)

        return

    # CHOIX CRYPTO
    if data.startswith("crypto_"):

        crypto = data.replace("crypto_", "")

        if crypto in CRYPTOS:
            context.user_data["crypto"] = crypto

    # CHOIX DURÉE
    elif data.startswith("duration_"):

        duration = data.replace("duration_", "")

        if duration in DURATIONS:
            context.user_data["duration"] = duration

    # ACTUALISATION
    elif data == "refresh":

        await show_panel(query.message, context)
        return

    # ATTENDRE LES DEUX CHOIX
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
