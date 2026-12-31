

import os
import json
import asyncio
import logging
import sqlite3
import time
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

# Emplacement de la mémoire persistante.
DB_PATH = os.getenv("DB_PATH", "trade_memory.sqlite3")

CLASSIC_CRYPTOS = [
    "BTC", "ETH", "BNB", "SOL", "XRP",
    "ADA", "DOGE", "TRX", "AVAX", "LINK",
    "DOT", "LTC", "BCH", "XLM", "UNI",
    "TON", "SUI", "HBAR", "ETC", "NEAR",
]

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

INTERVAL_MS = {
    "1m": 60_000,
    "5m": 300_000,
    "15m": 900_000,
    "1h": 3_600_000,
    "4h": 14_400_000,
}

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

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)

logger = logging.getLogger(__name__)


# ==========================================
# BASE DE DONNEES : MEMOIRE PERMANENTE
# ==========================================

def db_connect():
    return sqlite3.connect(DB_PATH, timeout=30)


def init_database():
    with db_connect() as db:
        db.execute("""
            CREATE TABLE IF NOT EXISTS observations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                symbol TEXT NOT NULL,
                duration TEXT NOT NULL,
                interval TEXT NOT NULL,
                horizon INTEGER NOT NULL,
                entry_price REAL NOT NULL,
                predicted_probability REAL NOT NULL,
                features_json TEXT NOT NULL,
                due_at INTEGER NOT NULL,
                status TEXT NOT NULL DEFAULT 'pending',
                actual_price REAL,
                actual_direction INTEGER,
                created_at INTEGER NOT NULL,
                verified_at INTEGER
            )
        """)

        db.execute("""
            CREATE INDEX IF NOT EXISTS idx_observations_pending
            ON observations(status, due_at)
        """)

        db.commit()

    logger.info("Base de mémoire initialisée.")


def save_observation(
    symbol,
    duration,
    interval,
    horizon,
    entry_price,
    probability,
    features,
    candle_close_time,
):
    duration_ms = INTERVAL_MS[interval] * horizon
    due_at = int(candle_close_time) + duration_ms

    with db_connect() as db:
        cursor = db.execute("""
            INSERT INTO observations (
                symbol,
                duration,
                interval,
                horizon,
                entry_price,
                predicted_probability,
                features_json,
                due_at,
                status,
                created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'pending', ?)
        """, (
            symbol,
            duration,
            interval,
            horizon,
            float(entry_price),
            float(probability),
            json.dumps(features),
            due_at,
            int(time.time() * 1000),
        ))

        db.commit()
        return cursor.lastrowid


def get_pending_observations():
    with db_connect() as db:
        rows = db.execute("""
            SELECT id, symbol, interval, entry_price, due_at
            FROM observations
            WHERE status = 'pending'
              AND due_at <= ?
            ORDER BY due_at ASC
            LIMIT 100
        """, (int(time.time() * 1000),)).fetchall()

    return rows


def mark_observation_verified(
    observation_id,
    actual_price,
    direction,
):
    with db_connect() as db:
        db.execute("""
            UPDATE observations
            SET status = 'verified',
                actual_price = ?,
                actual_direction = ?,
                verified_at = ?
            WHERE id = ?
              AND status = 'pending'
        """, (
            float(actual_price),
            int(direction),
            int(time.time() * 1000),
            observation_id,
        ))

        db.commit()


def get_verified_examples(symbol, duration):
    with db_connect() as db:
        rows = db.execute("""
            SELECT features_json, actual_direction
            FROM observations
            WHERE symbol = ?
              AND duration = ?
              AND status = 'verified'
            ORDER BY verified_at DESC
            LIMIT 2000
        """, (symbol, duration)).fetchall()

    examples = []

    for features_json, direction in rows:
        try:
            values = json.loads(features_json)

            if all(
                key in values and np.isfinite(values[key])
                for key in FEATURES
            ):
                examples.append((values, int(direction)))

        except (ValueError, TypeError, json.JSONDecodeError):
            continue

    return examples


def get_memory_stats():
    with db_connect() as db:
        total = db.execute(
            "SELECT COUNT(*) FROM observations"
        ).fetchone()[0]

        verified = db.execute(
            "SELECT COUNT(*) FROM observations WHERE status = 'verified'"
        ).fetchone()[0]

        pending = db.execute(
            "SELECT COUNT(*) FROM observations WHERE status = 'pending'"
        ).fetchone()[0]

    return total, verified, pending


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

    df["time"] = pd.to_numeric(df["time"])
    df["close_time"] = pd.to_numeric(df["close_time"])

    # Exclusion de la bougie encore en formation.
    df = df.iloc[:-1].copy()

    if len(df) < 200:
        raise ValueError("Pas assez de bougies complètes.")

    return df.reset_index(drop=True)


def get_price_at_due_time(symbol, interval, due_at):

    interval_ms = INTERVAL_MS[interval]

    response = requests.get(
        f"{BINANCE_URL}/api/v3/klines",
        params={
            "symbol": symbol,
            "interval": interval,
            "startTime": due_at,
            "endTime": due_at + interval_ms * 4,
            "limit": 5,
        },
        timeout=20,
    )

    response.raise_for_status()
    candles = response.json()

    if not candles:
        return None

    # On retient la première bougie ouverte à partir de l'échéance.
    valid = [
        candle for candle in candles
        if int(candle[0]) >= due_at
    ]

    if not valid:
        return None

    return float(valid[0][4])


# ==========================================
# VERIFICATION AUTOMATIQUE
# ==========================================

def verify_pending_observations():

    pending = get_pending_observations()

    for row in pending:

        observation_id, symbol, interval, entry_price, due_at = row

        try:
            actual_price = get_price_at_due_time(
                symbol,
                interval,
                due_at,
            )

            if actual_price is None:
                continue

            direction = int(actual_price > entry_price)

            mark_observation_verified(
                observation_id,
                actual_price,
                direction,
            )

            logger.info(
                "Observation %s vérifiée : %s",
                observation_id,
                symbol,
            )

        except Exception:
            logger.exception(
                "Impossible de vérifier l'observation %s",
                observation_id,
            )


async def memory_monitor(application, stop_event):

    logger.info("Surveillance de la mémoire activée.")

    while not stop_event.is_set():

        try:
            await asyncio.to_thread(
                verify_pending_observations
            )

        except Exception:
            logger.exception("Erreur de surveillance mémoire.")

        try:
            await asyncio.wait_for(
                stop_event.wait(),
                timeout=60,
            )
        except asyncio.TimeoutError:
            pass

    logger.info("Surveillance de la mémoire arrêtée.")


async def post_init(application):

    stop_event = asyncio.Event()

    application.bot_data["memory_stop"] = stop_event

    application.bot_data["memory_task"] = application.create_task(
        memory_monitor(application, stop_event)
    )


async def post_shutdown(application):

    stop_event = application.bot_data.get("memory_stop")
    task = application.bot_data.get("memory_task")

    if stop_event:
        stop_event.set()

    if task:
        try:
            await task
        except asyncio.CancelledError:
            pass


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
# APPRENTISSAGE EXPERIMENTAL
# ==========================================

def predict_market(symbol, duration, interval, horizon):

    df = get_candles(symbol, interval)
    features = build_features(df)

    future_close = df["close"].shift(-horizon)

    target = (
        future_close > df["close"]
    ).where(future_close.notna())

    dataset = features.copy()
    dataset["target"] = target
    dataset = dataset.dropna()

    if len(dataset) < 150:
        raise ValueError("Historique exploitable insuffisant.")

    X = dataset[FEATURES].copy()
    y = dataset["target"].astype(int).copy()

    # Ajout des observations réellement vérifiées en mémoire.
    memory = get_verified_examples(symbol, duration)

    if memory:
        memory_X = pd.DataFrame(
            [item[0] for item in memory],
            columns=FEATURES,
        )

        memory_y = pd.Series(
            [item[1] for item in memory],
            dtype=int,
        )

        X = pd.concat(
            [X, memory_X],
            ignore_index=True,
        )

        y = pd.concat(
            [y, memory_y],
            ignore_index=True,
        )

    if y.nunique() < 2:
        raise ValueError("Historique trop uniforme.")

    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            C=0.5,
        ),
    )

    model.fit(X, y)

    latest = features.iloc[[-1]][FEATURES]

    if latest.isna().any().any():
        raise ValueError("Indicateurs incomplets.")

    probabilities = model.predict_proba(latest)[0]

    classifier = model.named_steps["logisticregression"]
    classes = list(classifier.classes_)

    probability_up = float(
        probabilities[classes.index(1)]
    )

    if probability_up >= 0.55:
        arrow = "⬆️"
    elif probability_up <= 0.45:
        arrow = "⬇️"
    else:
        arrow = "↔️"

    saved_features = {
        key: float(latest.iloc[0][key])
        for key in FEATURES
    }

    entry_price = float(df.iloc[-1]["close"])
    candle_close_time = int(df.iloc[-1]["close_time"])

    return {
        "arrow": arrow,
        "probability": probability_up,
        "features": saved_features,
        "entry_price": entry_price,
        "candle_close_time": candle_close_time,
    }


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

            row.append(
                InlineKeyboardButton(
                    values[0],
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

        result = await asyncio.to_thread(
            predict_market,
            symbol,
            duration,
            interval,
            horizon,
        )

        # Enregistrement permanent de l'observation.
        observation_id = await asyncio.to_thread(
            save_observation,
            symbol,
            duration,
            interval,
            horizon,
            result["entry_price"],
            result["probability"],
            result["features"],
            result["candle_close_time"],
        )

        logger.info(
            "Observation %s enregistrée pour %s (%s).",
            observation_id,
            symbol,
            duration,
        )

        # Interface minimaliste conservée.
        await message.edit_text(
            result["arrow"],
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
# STATISTIQUES DE MEMOIRE
# ==========================================

async def stats(update: Update, context: ContextTypes.DEFAULT_TYPE):

    total, verified, pending = await asyncio.to_thread(
        get_memory_stats
    )

    await update.message.reply_text(
        "🧠 MÉMOIRE DU BOT\n\n"
        f"Observations enregistrées : {total}\n"
        f"Observations vérifiées : {verified}\n"
        f"En attente de vérification : {pending}\n\n"
        "Les observations vérifiées peuvent être "
        "réutilisées lors des prochains entraînements."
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

    if data == "reset":

        context.user_data.clear()

        await query.edit_message_text(
            "Choisis une crypto :",
            reply_markup=crypto_keyboard(),
        )

        return

    if data == "crypto_menu":

        await query.edit_message_text(
            "Choisis une crypto :",
            reply_markup=crypto_keyboard(),
        )

        return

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

    if data.startswith("duration_"):

        duration = data.replace("duration_", "", 1)

        if duration not in DURATIONS:
            return

        context.user_data["duration"] = duration

        await query.edit_message_text(
            "Analyse en cours..."
        )

        await show_panel(query.message, context)

        return


# ==========================================
# LANCEMENT
# ==========================================

def main():

    init_database()

    application = (
        Application.builder()
        .token(TOKEN)
        .post_init(post_init)
        .post_shutdown(post_shutdown)
        .build()
    )

    application.add_handler(
        CommandHandler("start", start)
    )

    application.add_handler(
        CommandHandler("stats", stats)
    )

    application.add_handler(
        CallbackQueryHandler(button_handler)
    )

    logger.info("ChatGPT Trade Bot démarré.")

    application.run_polling()


if __name__ == "__main__":
    main()
