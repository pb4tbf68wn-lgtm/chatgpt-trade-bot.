
import os
import asyncio
import logging
import requests
import pandas as pd
import numpy as np

from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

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
    raise RuntimeError("Variable TOKEN manquante.")

BINANCE_URL = "https://api.binance.com"

CLASSIC_CRYPTOS = [
    "BTC", "ETH", "BNB", "SOL", "XRP",
    "ADA", "DOGE", "TRX", "AVAX", "LINK",
    "DOT", "LTC", "BCH", "XLM", "UNI",
    "TON", "SUI", "HBAR", "ETC", "NEAR",
]

# Horizon demandé : intervalle des bougies + nombre de bougies futures.
DURATIONS = {
    "1m":  ("1 minute", "1m", 1),
    "5m":  ("5 minutes", "1m", 5),
    "15m": ("15 minutes", "5m", 3),
    "30m": ("30 minutes", "5m", 6),
    "1h":  ("1 heure", "15m", 4),
    "2h":  ("2 heures", "15m", 8),
    "4h":  ("4 heures", "1h", 4),
    "12h": ("12 heures", "1h", 12),
    "1d":  ("24 heures", "1h", 24),
    "1w":  ("7 jours", "4h", 42),
}

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

FEATURES = [
    "return_1",
    "return_3",
    "return_12",
    "ema20_gap",
    "ema50_gap",
    "ema200_gap",
    "rsi",
    "macd",
    "volatility",
    "volume_ratio",
]


# ==========================================
# DONNEES BINANCE
# ==========================================

def get_candles(symbol, interval):

    response = requests.get(
        f"{BINANCE_URL}/api/v3/klines",
        params={
            "symbol": symbol,
            "interval": interval,
            "limit": 1000,
        },
        timeout=20,
    )

    response.raise_for_status()

    data = response.json()

    if not isinstance(data, list) or len(data) < 250:
        raise ValueError("Historique insuffisant.")

    columns = [
        "time", "open", "high", "low", "close",
        "volume", "close_time", "quote_volume",
        "trades", "taker_buy", "taker_quote", "ignore",
    ]

    df = pd.DataFrame(data, columns=columns)

    for column in ["open", "high", "low", "close", "volume"]:
        df[column] = pd.to_numeric(df[column])

    # Ne pas utiliser la bougie actuellement en formation.
    df = df.iloc[:-1].copy()

    if len(df) < 200:
        raise ValueError("Pas assez de bougies complètes.")

    return df.reset_index(drop=True)


# ==========================================
# INDICATEURS
# ==========================================

def calculate_rsi(prices, period=14):

    difference = prices.diff()

    gains = difference.clip(lower=0)
    losses = -difference.clip(upper=0)

    average_gain = gains.ewm(
        alpha=1 / period,
        min_periods=period,
        adjust=False,
    ).mean()

    average_loss = losses.ewm(
        alpha=1 / period,
        min_periods=period,
        adjust=False,
    ).mean()

    rs = average_gain / average_loss.replace(0, np.nan)

    rsi = 100 - (100 / (1 + rs))

    return rsi.fillna(50)


def build_features(df):

    close = df["close"]
    volume = df["volume"]

    ema20 = close.ewm(span=20, adjust=False).mean()
    ema50 = close.ewm(span=50, adjust=False).mean()
    ema200 = close.ewm(span=200, adjust=False).mean()

    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()

    macd = ema12 - ema26

    features = pd.DataFrame(index=df.index)

    features["return_1"] = close.pct_change(1)
    features["return_3"] = close.pct_change(3)
    features["return_12"] = close.pct_change(12)

    features["ema20_gap"] = close / ema20 - 1
    features["ema50_gap"] = close / ema50 - 1
    features["ema200_gap"] = close / ema200 - 1

    features["rsi"] = calculate_rsi(close) / 100

    features["macd"] = macd / close

    features["volatility"] = (
        close.pct_change().rolling(20).std()
    )

    average_volume = volume.rolling(20).mean()

    features["volume_ratio"] = (
        volume / average_volume.replace(0, np.nan)
    )

    return features.replace(
        [np.inf, -np.inf], np.nan
    )


# ==========================================
# MOTEUR PREDICTIF EXPERIMENTAL
# ==========================================

def predict_market(symbol, interval, horizon):

    df = get_candles(symbol, interval)

    features = build_features(df)

    # Direction réellement observée après l'horizon demandé.
    future_close = df["close"].shift(-horizon)

    target = (
        future_close > df["close"]
    ).where(future_close.notna())

    dataset = features.copy()
    dataset["target"] = target

    dataset = dataset.dropna()

    if len(dataset) < 150:
        raise ValueError("Historique exploitable insuffisant.")

    X = dataset[FEATURES]
    y = dataset["target"].astype(int)

    if y.nunique() < 2:
        raise ValueError("Historique trop uniforme.")

    # Modèle statistique entraîné sur les données historiques.
    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            C=0.5,
        ),
    )

    model.fit(X, y)

    # Dernière bougie entièrement terminée.
    latest = features.iloc[[-1]][FEATURES]

    if latest.isna().any().any():
        raise ValueError("Indicateurs incomplets.")

    probabilities = model.predict_proba(latest)[0]

    classes = model.named_steps[
        "logisticregression"
    ].classes_

    probability_up = float(
        probabilities[list(classes).index(1)]
    )

    # Seuils prudents : zone neutre entre les deux.
    if probability_up >= 0.55:
        arrow = "⬆️"
    elif probability_up <= 0.45:
        arrow = "⬇️"
    else:
        arrow = "↔️"

    return arrow


# ==========================================
# MENUS TELEGRAM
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

        for code, values in items[i:i + 2]:

            label = values[0]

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

    label, interval, horizon = DURATIONS[duration]

    try:

        arrow = await asyncio.to_thread(
            predict_market,
            symbol,
            interval,
            horizon,
        )

        # Affichage conservé : uniquement la grande flèche.
        await message.edit_text(
            arrow,
            reply_markup=panel_keyboard(),
        )

    except Exception:

        logger.exception("Erreur moteur prédictif")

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

    # RESET
    if data == "reset":

        context.user_data.clear()

        await query.edit_message_text(
            "Choisis une crypto :",
            reply_markup=crypto_keyboard(),
        )

        return

    # MENU CRYPTO
    if data == "crypto_menu":

        await query.edit_message_text(
            "Choisis une crypto :",
            reply_markup=crypto_keyboard(),
        )

        return

    # CHOIX CRYPTO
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

    # MENU DUREE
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

    # CHOIX DUREE
    if data.startswith("duration_"):

        duration = data.replace("duration_", "", 1)

        if duration not in DURATIONS:
            return

        context.user_data["duration"] = duration

        await query.edit_message_text("Analyse en cours...")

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

    logger.info("ChatGPT Trade Bot démarré.")

    application.run_polling()


if __name__ == "__main__":
    main()
