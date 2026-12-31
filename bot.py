

import os
import json
import time
import asyncio
import logging
import sqlite3
import requests
import numpy as np
import pandas as pd

from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.metrics import accuracy_score, brier_score_loss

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
DB_PATH = os.getenv("DB_PATH", "trade_memory.sqlite3")
BINANCE_URL = "https://api.binance.com"

if not TOKEN:
    raise RuntimeError("Variable TOKEN manquante.")

CRYPTOS = [
    "BTC", "ETH", "BNB", "SOL", "XRP",
    "ADA", "DOGE", "TRX", "AVAX", "LINK",
    "DOT", "LTC", "BCH", "XLM", "UNI",
    "TON", "SUI", "HBAR", "ETC", "NEAR",
]

DURATIONS = {
    "1m": ("1 minute", "1m", 1),
    "5m": ("5 minutes", "1m", 5),
    "15m": ("15 minutes", "5m", 3),
    "30m": ("30 minutes", "5m", 6),
    "1h": ("1 heure", "15m", 4),
    "2h": ("2 heures", "15m", 8),
    "4h": ("4 heures", "1h", 4),
    "12h": ("12 heures", "1h", 12),
    "1d": ("24 heures", "1h", 24),
    "1w": ("7 jours", "4h", 42),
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
    "macd_signal",
    "volatility",
    "volume_ratio",
    "bb_position",
    "atr_ratio",
    "momentum",
]

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)

logger = logging.getLogger(__name__)


# ==========================================
# BASE DE DONNEES
# ==========================================

def connect_db():
    return sqlite3.connect(DB_PATH, timeout=30)


def init_database():
    with connect_db() as db:

        db.execute("""
        CREATE TABLE IF NOT EXISTS observations (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            symbol TEXT NOT NULL,
            duration TEXT NOT NULL,
            interval TEXT NOT NULL,
            horizon INTEGER NOT NULL,
            entry_price REAL NOT NULL,
            probability REAL NOT NULL,
            features_json TEXT NOT NULL,
            due_at INTEGER NOT NULL,
            status TEXT DEFAULT 'pending',
            actual_price REAL,
            actual_direction INTEGER,
            created_at INTEGER NOT NULL,
            verified_at INTEGER
        )
        """)

        db.execute("""
        CREATE INDEX IF NOT EXISTS pending_index
        ON observations(status, due_at)
        """)

        db.execute("""
        CREATE TABLE IF NOT EXISTS model_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            symbol TEXT NOT NULL,
            duration TEXT NOT NULL,
            accuracy REAL,
            brier REAL,
            created_at INTEGER NOT NULL
        )
        """)

        db.commit()

    logger.info("Base de données initialisée.")


def save_prediction(
    symbol,
    duration,
    interval,
    horizon,
    price,
    probability,
    features,
    candle_close_time,
):

    due_at = (
        candle_close_time
        + INTERVAL_MS[interval] * horizon
    )

    with connect_db() as db:

        cursor = db.execute("""
        INSERT INTO observations (
            symbol, duration, interval, horizon,
            entry_price, probability, features_json,
            due_at, status, created_at
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'pending', ?)
        """, (
            symbol,
            duration,
            interval,
            horizon,
            price,
            probability,
            json.dumps(features),
            due_at,
            int(time.time() * 1000),
        ))

        db.commit()

        return cursor.lastrowid


def pending_predictions():

    with connect_db() as db:

        return db.execute("""
        SELECT id, symbol, interval, entry_price, due_at
        FROM observations
        WHERE status = 'pending'
        AND due_at <= ?
        ORDER BY due_at
        LIMIT 100
        """, (int(time.time() * 1000),)).fetchall()


def verify_prediction(oid, price, direction):

    with connect_db() as db:

        db.execute("""
        UPDATE observations
        SET status = 'verified',
            actual_price = ?,
            actual_direction = ?,
            verified_at = ?
        WHERE id = ?
        AND status = 'pending'
        """, (
            price,
            direction,
            int(time.time() * 1000),
            oid,
        ))

        db.commit()


def memory_statistics():

    with connect_db() as db:

        total = db.execute(
            "SELECT COUNT(*) FROM observations"
        ).fetchone()[0]

        verified = db.execute(
            "SELECT COUNT(*) FROM observations "
            "WHERE status='verified'"
        ).fetchone()[0]

        pending = db.execute(
            "SELECT COUNT(*) FROM observations "
            "WHERE status='pending'"
        ).fetchone()[0]

        correct = db.execute("""
        SELECT COUNT(*)
        FROM observations
        WHERE status='verified'
        AND (
            (probability >= 0.5 AND actual_direction = 1)
            OR
            (probability < 0.5 AND actual_direction = 0)
        )
        """).fetchone()[0]

    accuracy = correct / verified * 100 if verified else 0

    return total, verified, pending, accuracy


def save_model_metrics(symbol, duration, accuracy, brier):

    with connect_db() as db:

        db.execute("""
        INSERT INTO model_history (
            symbol, duration, accuracy, brier, created_at
        )
        VALUES (?, ?, ?, ?, ?)
        """, (
            symbol,
            duration,
            accuracy,
            brier,
            int(time.time()),
        ))

        db.commit()


# ==========================================
# DONNEES MARCHE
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

    for column in [
        "open", "high", "low", "close", "volume"
    ]:
        df[column] = pd.to_numeric(df[column])

    df["time"] = pd.to_numeric(df["time"])
    df["close_time"] = pd.to_numeric(df["close_time"])

    # Ne jamais analyser une bougie incomplète.
    df = df.iloc[:-1].copy()

    return df.reset_index(drop=True)


# ==========================================
# INDICATEURS
# ==========================================

def calculate_rsi(close, period=14):

    delta = close.diff()

    gains = delta.clip(lower=0)
    losses = -delta.clip(upper=0)

    avg_gain = gains.ewm(
        alpha=1 / period,
        min_periods=period,
        adjust=False,
    ).mean()

    avg_loss = losses.ewm(
        alpha=1 / period,
        min_periods=period,
        adjust=False,
    ).mean()

    rs = avg_gain / avg_loss.replace(0, np.nan)

    return (100 - 100 / (1 + rs)).fillna(50)


def calculate_features(df):

    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    ema20 = close.ewm(span=20, adjust=False).mean()
    ema50 = close.ewm(span=50, adjust=False).mean()
    ema200 = close.ewm(span=200, adjust=False).mean()

    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()

    macd = ema12 - ema26
    macd_signal = macd.ewm(span=9, adjust=False).mean()

    middle = close.rolling(20).mean()
    deviation = close.rolling(20).std()

    upper = middle + 2 * deviation
    lower = middle - 2 * deviation

    bb_position = (
        (close - lower) /
        (upper - lower).replace(0, np.nan)
    )

    previous_close = close.shift(1)

    true_range = pd.concat([
        high - low,
        (high - previous_close).abs(),
        (low - previous_close).abs(),
    ], axis=1).max(axis=1)

    atr = true_range.rolling(14).mean()

    average_volume = volume.rolling(20).mean()

    result = pd.DataFrame(index=df.index)

    result["return_1"] = close.pct_change(1)
    result["return_3"] = close.pct_change(3)
    result["return_12"] = close.pct_change(12)

    result["ema20_gap"] = close / ema20 - 1
    result["ema50_gap"] = close / ema50 - 1
    result["ema200_gap"] = close / ema200 - 1

    result["rsi"] = calculate_rsi(close) / 100
    result["macd"] = macd / close
    result["macd_signal"] = macd_signal / close

    result["volatility"] = (
        close.pct_change().rolling(20).std()
    )

    result["volume_ratio"] = (
        volume / average_volume.replace(0, np.nan)
    )

    result["bb_position"] = bb_position
    result["atr_ratio"] = atr / close
    result["momentum"] = close.pct_change(20)

    return result.replace(
        [np.inf, -np.inf], np.nan
    )


# ==========================================
# APPRENTISSAGE MULTI-MODELES
# ==========================================

def create_models():

    return {
        "logistic": make_pipeline(
            StandardScaler(),
            LogisticRegression(
                max_iter=1500,
                class_weight="balanced",
                C=0.5,
            ),
        ),

        "forest": RandomForestClassifier(
            n_estimators=180,
            max_depth=7,
            min_samples_leaf=5,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        ),

        "extra": ExtraTreesClassifier(
            n_estimators=180,
            max_depth=7,
            min_samples_leaf=5,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        ),
    }


def predict_market(symbol, duration, interval, horizon):

    df = get_candles(symbol, interval)

    features = calculate_features(df)

    future = df["close"].shift(-horizon)

    dataset = features.copy()

    dataset["target"] = (
        future > df["close"]
    ).where(future.notna())

    dataset = dataset.dropna()

    if len(dataset) < 180:
        raise ValueError("Historique exploitable insuffisant.")

    X = dataset[FEATURES]
    y = dataset["target"].astype(int)

    if y.nunique() != 2:
        raise ValueError("Données trop uniformes.")

    # Validation chronologique : pas de mélange futur/passé.
    split = int(len(X) * 0.80)

    if split < 100 or len(X) - split < 20:
        raise ValueError("Validation insuffisante.")

    X_train = X.iloc[:split]
    y_train = y.iloc[:split]

    X_test = X.iloc[split:]
    y_test = y.iloc[split:]

    # Entraînement des différents modèles.
    models = create_models()

    probabilities = []
    predictions = []

    for name, model in models.items():

        model.fit(X_train, y_train)

        probability = model.predict_proba(X_test)[:, 1]

        probabilities.append(probability)

        predictions.append(
            model.predict_proba(
                features.iloc[[-1]][FEATURES]
            )[0][1]
        )

    # Ensemble des trois modèles.
    test_probability = np.mean(
        probabilities, axis=0
    )

    final_probability = float(
        np.mean(predictions)
    )

    validation_accuracy = accuracy_score(
        y_test,
        test_probability >= 0.5,
    )

    brier = brier_score_loss(
        y_test,
        test_probability,
    )

    save_model_metrics(
        symbol,
        duration,
        float(validation_accuracy),
        float(brier),
    )

    # Analyse de stabilité entre modèles.
    disagreement = float(
        np.std(predictions)
    )

    confidence = max(
        0.0,
        100 * (1 - 2 * disagreement)
    )

    if final_probability >= 0.55:
        arrow = "⬆️"
        trend = "Tendance haussière estimée"

    elif final_probability <= 0.45:
        arrow = "⬇️"
        trend = "Tendance baissière estimée"

    else:
        arrow = "↔️"
        trend = "Tendance indéterminée"

    latest = features.iloc[-1]

    if latest[FEATURES].isna().any():
        raise ValueError("Indicateurs incomplets.")

    saved_features = {
        key: float(latest[key])
        for key in FEATURES
    }

    return {
        "arrow": arrow,
        "trend": trend,
        "probability": final_probability,
        "confidence": confidence,
        "accuracy": float(validation_accuracy),
        "brier": float(brier),
        "price": float(df.iloc[-1]["close"]),
        "candle_close_time": int(
            df.iloc[-1]["close_time"]
        ),
        "features": saved_features,
    }


# ==========================================
# VERIFICATION AUTOMATIQUE
# ==========================================

def get_price_at_due_time(symbol, interval, due_at):

    response = requests.get(
        f"{BINANCE_URL}/api/v3/klines",
        params={
            "symbol": symbol,
            "interval": interval,
            "startTime": due_at,
            "limit": 5,
        },
        timeout=20,
    )

    response.raise_for_status()

    candles = response.json()

    valid = [
        candle for candle in candles
        if int(candle[0]) >= due_at
        and int(candle[6]) < int(time.time() * 1000)
    ]

    if not valid:
        return None

    return float(valid[0][4])


def verify_pending():

    for row in pending_predictions():

        oid, symbol, interval, entry, due_at = row

        try:

            price = get_price_at_due_time(
                symbol,
                interval,
                due_at,
            )

            if price is None:
                continue

            direction = int(price > entry)

            verify_prediction(
                oid,
                price,
                direction,
            )

        except Exception:

            logger.exception(
                "Erreur vérification observation %s",
                oid,
            )


async def monitor_memory(application, stop_event):

    while not stop_event.is_set():

        try:
            await asyncio.to_thread(verify_pending)

        except Exception:
            logger.exception("Erreur mémoire.")

        try:
            await asyncio.wait_for(
                stop_event.wait(),
                timeout=60,
            )

        except asyncio.TimeoutError:
            pass


async def post_init(application):

    stop_event = asyncio.Event()

    application.bot_data["stop_event"] = stop_event

    application.bot_data["memory_task"] = (
        application.create_task(
            monitor_memory(application, stop_event)
        )
    )


async def post_shutdown(application):

    stop = application.bot_data.get("stop_event")
    task = application.bot_data.get("memory_task")

    if stop:
        stop.set()

    if task:
        await task


# ==========================================
# INTERFACE TELEGRAM
# ==========================================

def crypto_keyboard():

    buttons = []

    for i in range(0, len(CRYPTOS), 2):

        row = [
            InlineKeyboardButton(
                crypto,
                callback_data=f"crypto_{crypto}",
            )
            for crypto in CRYPTOS[i:i + 2]
        ]

        buttons.append(row)

    return InlineKeyboardMarkup(buttons)


def duration_keyboard():

    buttons = []

    items = list(DURATIONS.items())

    for i in range(0, len(items), 2):

        buttons.append([
            InlineKeyboardButton(
                items[j][1][0],
                callback_data=f"duration_{items[j][0]}",
            )
            for j in range(i, min(i + 2, len(items)))
        ])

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
# PANNEAU PREDICTIF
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

        await asyncio.to_thread(
            save_prediction,
            symbol,
            duration,
            interval,
            horizon,
            result["price"],
            result["probability"],
            result["features"],
            result["candle_close_time"],
        )

        probability = result["probability"] * 100

        text = (
            f"{result['arrow']}\n\n"
            f"📊 {symbol}\n"
            f"⏱️ {label}\n\n"
            f"{result['trend']}\n\n"
            f"Probabilité estimée : {probability:.1f}%\n"
            f"Accord entre modèles : "
            f"{result['confidence']:.1f}%\n\n"
            f"Validation historique : "
            f"{result['accuracy'] * 100:.1f}%\n"
            f"Score Brier : {result['brier']:.3f}\n\n"
            "🧠 Analyse expérimentale\n"
            "Les résultats historiques ne garantissent "
            "pas les mouvements futurs.\n"
            "Simulation informative uniquement."
        )

        await message.edit_text(
            text,
            reply_markup=panel_keyboard(),
        )

    except Exception:

        logger.exception("Erreur prédiction")

        await message.edit_text(
            "↔️\n\nAnalyse indisponible.\n"
            "Données insuffisantes ou source inaccessible.",
            reply_markup=panel_keyboard(),
        )


# ==========================================
# COMMANDES
# ==========================================

async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):

    context.user_data.clear()

    await update.message.reply_text(
        "🧠 IA CRYPTO\n\nChoisis une cryptomonnaie :",
        reply_markup=crypto_keyboard(),
    )


async def stats(update: Update, context: ContextTypes.DEFAULT_TYPE):

    total, verified, pending, accuracy = (
        await asyncio.to_thread(memory_statistics)
    )

    await update.message.reply_text(
        "🧠 MÉMOIRE PERSISTANTE\n\n"
        f"Observations : {total}\n"
        f"Vérifiées : {verified}\n"
        f"En attente : {pending}\n"
        f"Exactitude historique : {accuracy:.1f}%\n\n"
        "Les résultats sont descriptifs et ne "
        "garantissent aucune prédiction future."
    )


# ==========================================
# GESTION DES BOUTONS
# ==========================================

async def button_handler(update, context):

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

        if crypto not in CRYPTOS:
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
            "🧠 Analyse en cours..."
        )

        await show_panel(query.message, context)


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

    logger.info("IA Crypto démarrée.")

    application.run_polling()


if __name__ == "__main__":
    main()
