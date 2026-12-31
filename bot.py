

import os
import time
import json
import sqlite3
import logging
import asyncio
from datetime import datetime, timezone

import requests
import numpy as np
import pandas as pd

from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import (
    RandomForestClassifier,
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
)
from sklearn.metrics import accuracy_score, brier_score_loss

from telegram import (
    Update,
    InlineKeyboardButton,
    InlineKeyboardMarkup,
)
from telegram.ext import (
    Application,
    CommandHandler,
    CallbackQueryHandler,
    ContextTypes,
)

# ==========================================================
# CONFIGURATION
# ==========================================================

TOKEN = os.getenv("TELEGRAM_BOT_TOKEN") or os.getenv("TOKEN")

if not TOKEN:
    raise RuntimeError("Variable TELEGRAM_BOT_TOKEN manquante.")

BINANCE_URL = "https://api.binance.com"
DB_PATH = os.getenv("DB_PATH", "crypto_ai_memory.sqlite3")

CANDLES_LIMIT = 1000
MIN_TRAINING_ROWS = 120
REQUEST_TIMEOUT = 15

logging.basicConfig(
    format="%(asctime)s | %(levelname)s | %(message)s",
    level=logging.INFO,
)

logger = logging.getLogger("CRYPTO_AI_PRO")

# ==========================================================
# CRYPTO LIST
# ==========================================================

CRYPTO = [
    # Principales
    "BTC", "ETH", "BNB", "SOL", "XRP",
    "ADA", "DOGE", "TRX", "AVAX", "LINK",
    "DOT", "LTC", "BCH", "XLM", "UNI",
    "TON", "SUI", "HBAR", "ETC", "NEAR",

    # Altcoins
    "ATOM", "APT", "ARB", "OP", "INJ",
    "FIL", "ICP", "SEI", "TIA", "ALGO",
    "VET", "AAVE", "CRV", "GRT", "RUNE",
    "LDO", "JUP", "ENA", "ONDO",

    # Memecoins
    "SHIB", "PEPE", "BONK", "FLOKI", "WIF",

    # Stablecoins : affichées séparément dans la liste
    "USDC", "FDUSD", "TUSD", "DAI",
]

DURATIONS = {
    "1m": {"interval": "1m", "horizon": 1},
    "5m": {"interval": "5m", "horizon": 1},
    "15m": {"interval": "15m", "horizon": 1},
    "30m": {"interval": "30m", "horizon": 1},
    "1h": {"interval": "1h", "horizon": 1},
    "2h": {"interval": "2h", "horizon": 1},
    "4h": {"interval": "4h", "horizon": 1},
    "12h": {"interval": "12h", "horizon": 1},
    "24h": {"interval": "1d", "horizon": 1},
    "7 jours": {"interval": "1d", "horizon": 7},
}

DEFAULT_CRYPTO = "BTC"
DEFAULT_DURATION = "15m"

# ==========================================================
# DATABASE
# ==========================================================

def db_connection():
    connection = sqlite3.connect(DB_PATH)
    connection.row_factory = sqlite3.Row
    return connection


def init_database():
    with db_connection() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER,
                symbol TEXT,
                duration TEXT,
                prediction TEXT,
                probability REAL,
                reference_price REAL,
                created_at INTEGER,
                verified INTEGER DEFAULT 0,
                actual_direction TEXT
            )
        """)

        conn.execute("""
            CREATE TABLE IF NOT EXISTS observations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                symbol TEXT,
                duration TEXT,
                features TEXT,
                target INTEGER,
                created_at INTEGER
            )
        """)

        conn.commit()


def save_prediction(
    user_id,
    symbol,
    duration,
    prediction,
    probability,
    price,
):
    with db_connection() as conn:
        conn.execute("""
            INSERT INTO predictions (
                user_id, symbol, duration, prediction,
                probability, reference_price, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?)
        """, (
            user_id,
            symbol,
            duration,
            prediction,
            float(probability),
            float(price),
            int(time.time()),
        ))
        conn.commit()


def save_observations(symbol, duration, X, y):
    now = int(time.time())

    with db_connection() as conn:
        for features, target in zip(X, y):
            conn.execute("""
                INSERT INTO observations (
                    symbol, duration, features, target, created_at
                )
                VALUES (?, ?, ?, ?, ?)
            """, (
                symbol,
                duration,
                json.dumps(
                    [float(v) for v in features],
                    allow_nan=False,
                ),
                int(target),
                now,
            ))

        conn.commit()


def get_saved_observations(symbol, duration):
    with db_connection() as conn:
        rows = conn.execute("""
            SELECT features, target
            FROM observations
            WHERE symbol = ? AND duration = ?
            ORDER BY id DESC
            LIMIT 3000
        """, (symbol, duration)).fetchall()

    if not rows:
        return None, None

    X = []
    y = []

    for row in rows:
        try:
            values = json.loads(row["features"])

            if len(values) != len(FEATURE_NAMES):
                continue

            if not np.all(np.isfinite(values)):
                continue

            X.append(values)
            y.append(int(row["target"]))

        except (ValueError, TypeError):
            continue

    if not X:
        return None, None

    return np.asarray(X), np.asarray(y)


def get_statistics(user_id):
    with db_connection() as conn:
        total = conn.execute("""
            SELECT COUNT(*) AS n
            FROM predictions
            WHERE user_id = ?
        """, (user_id,)).fetchone()["n"]

        verified = conn.execute("""
            SELECT COUNT(*) AS n
            FROM predictions
            WHERE user_id = ? AND verified = 1
        """, (user_id,)).fetchone()["n"]

        correct = conn.execute("""
            SELECT COUNT(*) AS n
            FROM predictions
            WHERE user_id = ?
            AND verified = 1
            AND prediction = actual_direction
        """, (user_id,)).fetchone()["n"]

    accuracy = (correct / verified * 100) if verified else 0

    return total, verified, correct, accuracy


# ==========================================================
# BINANCE MARKET DATA
# ==========================================================

_symbol_cache = None
_symbol_cache_time = 0


def get_available_symbols():
    global _symbol_cache, _symbol_cache_time

    if _symbol_cache and time.time() - _symbol_cache_time < 3600:
        return _symbol_cache

    response = requests.get(
        f"{BINANCE_URL}/api/v3/exchangeInfo",
        timeout=REQUEST_TIMEOUT,
    )
    response.raise_for_status()

    data = response.json()

    available = set()

    for item in data.get("symbols", []):
        if (
            item.get("status") == "TRADING"
            and item.get("quoteAsset") == "USDT"
            and item.get("isSpotTradingAllowed", True)
        ):
            available.add(item["symbol"])

    _symbol_cache = available
    _symbol_cache_time = time.time()

    return available


def get_candles(symbol, interval):
    pair = symbol + "USDT"

    available = get_available_symbols()

    if pair not in available:
        raise ValueError(
            f"La paire {pair} n'est pas disponible "
            "sur Binance Spot."
        )

    response = requests.get(
        f"{BINANCE_URL}/api/v3/klines",
        params={
            "symbol": pair,
            "interval": interval,
            "limit": CANDLES_LIMIT,
        },
        timeout=REQUEST_TIMEOUT,
    )

    response.raise_for_status()

    data = response.json()

    if not isinstance(data, list) or len(data) < 100:
        raise ValueError("Pas assez de données disponibles.")

    columns = [
        "open_time",
        "open",
        "high",
        "low",
        "close",
        "volume",
        "close_time",
        "quote_volume",
        "trades",
        "taker_buy_base",
        "taker_buy_quote",
        "ignore",
    ]

    df = pd.DataFrame(data, columns=columns)

    numeric_columns = [
        "open", "high", "low", "close",
        "volume", "quote_volume", "trades",
    ]

    for column in numeric_columns:
        df[column] = pd.to_numeric(
            df[column],
            errors="coerce",
        )

    df["open_time"] = pd.to_datetime(
        df["open_time"],
        unit="ms",
        utc=True,
    )

    df["close_time"] = pd.to_datetime(
        df["close_time"],
        unit="ms",
        utc=True,
    )

    # Exclusion de la bougie qui n'est pas encore terminée.
    now = pd.Timestamp.now(tz="UTC")
    df = df[df["close_time"] < now]

    df = df.dropna().reset_index(drop=True)

    if len(df) < 100:
        raise ValueError("Historique insuffisant.")

    return df


# ==========================================================
# TECHNICAL INDICATORS
# ==========================================================

FEATURE_NAMES = [
    "return_1",
    "return_3",
    "return_5",
    "return_10",
    "ema_gap_9",
    "ema_gap_21",
    "ema_gap_50",
    "rsi",
    "macd",
    "macd_signal_gap",
    "bollinger_position",
    "bollinger_width",
    "atr_percent",
    "volatility",
    "volume_ratio",
    "momentum",
]


def calculate_rsi(series, period=14):
    delta = series.diff()

    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = gain.ewm(
        alpha=1 / period,
        adjust=False,
    ).mean()

    avg_loss = loss.ewm(
        alpha=1 / period,
        adjust=False,
    ).mean()

    rs = avg_gain / avg_loss.replace(0, np.nan)

    rsi = 100 - (100 / (1 + rs))

    return rsi.fillna(50)


def calculate_features(df):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    features = pd.DataFrame(index=df.index)

    features["return_1"] = close.pct_change(1)
    features["return_3"] = close.pct_change(3)
    features["return_5"] = close.pct_change(5)
    features["return_10"] = close.pct_change(10)

    ema9 = close.ewm(span=9, adjust=False).mean()
    ema21 = close.ewm(span=21, adjust=False).mean()
    ema50 = close.ewm(span=50, adjust=False).mean()

    features["ema_gap_9"] = close / ema9 - 1
    features["ema_gap_21"] = close / ema21 - 1
    features["ema_gap_50"] = close / ema50 - 1

    features["rsi"] = calculate_rsi(close) / 100

    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()

    macd = ema12 - ema26
    macd_signal = macd.ewm(
        span=9,
        adjust=False,
    ).mean()

    features["macd"] = macd / close
    features["macd_signal_gap"] = (
        macd - macd_signal
    ) / close

    middle = close.rolling(20).mean()
    std = close.rolling(20).std()

    upper = middle + 2 * std
    lower = middle - 2 * std

    width = (upper - lower).replace(0, np.nan)

    features["bollinger_position"] = (
        (close - lower) / width
    )

    features["bollinger_width"] = width / middle

    previous_close = close.shift(1)

    tr = pd.concat([
        high - low,
        (high - previous_close).abs(),
        (low - previous_close).abs(),
    ], axis=1).max(axis=1)

    atr = tr.rolling(14).mean()

    features["atr_percent"] = atr / close

    features["volatility"] = (
        close.pct_change()
        .rolling(20)
        .std()
    )

    average_volume = volume.rolling(20).mean()

    features["volume_ratio"] = (
        volume / average_volume.replace(0, np.nan)
    )

    features["momentum"] = close / close.shift(14) - 1

    features = features.replace(
        [np.inf, -np.inf],
        np.nan,
    )

    return features


# ==========================================================
# TRAINING DATASET
# ==========================================================

def build_dataset(df, duration):
    config = DURATIONS[duration]

    horizon = config["horizon"]

    features = calculate_features(df)

    future_close = df["close"].shift(-horizon)

    target = (future_close > df["close"]).astype(int)

    valid = (
        features.notna().all(axis=1)
        & future_close.notna()
    )

    X = features.loc[valid].copy()
    y = target.loc[valid].copy()

    if len(X) < MIN_TRAINING_ROWS:
        raise ValueError("Pas assez de données pour entraîner.")

    return X, y, features


# ==========================================================
# MACHINE LEARNING MODELS
# ==========================================================

def create_models():
    return {
        "LogisticRegression": make_pipeline(
            StandardScaler(),
            LogisticRegression(
                max_iter=1000,
                class_weight="balanced",
            ),
        ),

        "RandomForest": RandomForestClassifier(
            n_estimators=180,
            max_depth=8,
            min_samples_leaf=4,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        ),

        "ExtraTrees": ExtraTreesClassifier(
            n_estimators=180,
            max_depth=8,
            min_samples_leaf=4,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        ),

        "HistGradientBoosting": HistGradientBoostingClassifier(
            max_iter=120,
            max_leaf_nodes=15,
            learning_rate=0.06,
            l2_regularization=1.0,
            random_state=42,
        ),
    }


def train_models(X, y):
    if len(np.unique(y)) < 2:
        raise ValueError("Les données ne contiennent qu'une classe.")

    split = int(len(X) * 0.8)

    if split < 50 or len(X) - split < 20:
        raise ValueError("Historique insuffisant pour validation.")

    X_train = X.iloc[:split]
    y_train = y.iloc[:split]

    X_test = X.iloc[split:]
    y_test = y.iloc[split:]

    if len(np.unique(y_train)) < 2:
        raise ValueError("Données d'entraînement insuffisantes.")

    models = create_models()

    results = []
    predictions = []

    for name, model in models.items():
        try:
            model.fit(X_train, y_train)

            probabilities = model.predict_proba(X_test)

            classes = list(model.classes_)

            if 1 not in classes:
                continue

            positive_index = classes.index(1)

            probabilities_up = probabilities[:, positive_index]

            predicted = (
                probabilities_up >= 0.5
            ).astype(int)

            accuracy = accuracy_score(
                y_test,
                predicted,
            )

            brier = brier_score_loss(
                y_test,
                probabilities_up,
            )

            results.append({
                "name": name,
                "accuracy": float(accuracy),
                "brier": float(brier),
            })

            predictions.append(model)

        except Exception as error:
            logger.warning(
                "Modèle %s ignoré : %s",
                name,
                error,
            )

    if not predictions:
        raise ValueError("Aucun modèle n'a pu être entraîné.")

    # Réentraînement sur toutes les données disponibles.
    final_models = []

    for model in predictions:
        model.fit(X, y)
        final_models.append(model)

    return final_models, results


def predict_direction(models, latest_features):
    probabilities = []

    for model in models:
        result = model.predict_proba(
            latest_features
        )[0]

        classes = list(model.classes_)

        if 1 not in classes:
            continue

        probabilities.append(
            float(result[classes.index(1)])
        )

    if not probabilities:
        raise ValueError("Prédiction impossible.")

    average_probability = float(
        np.mean(probabilities)
    )

    return average_probability


# ==========================================================
# COMPLETE ANALYSIS
# ==========================================================

def analyse_market(symbol, duration):
    interval = DURATIONS[duration]["interval"]

    df = get_candles(symbol, interval)

    X, y, features = build_dataset(
        df,
        duration,
    )

    # Sauvegarde des observations historiques.
    save_observations(
        symbol,
        duration,
        X.values,
        y.values,
    )

    models, validation = train_models(X, y)

    latest = features.iloc[[-1]]

    if latest.isna().any().any():
        raise ValueError("Indicateurs incomplets.")

    probability_up = predict_direction(
        models,
        latest,
    )

    price = float(df["close"].iloc[-1])

    # Seuil neutre pour éviter de présenter
    # chaque petite variation comme une tendance claire.
    if probability_up >= 0.55:
        direction = "UP"
        arrow = "⬆️"
    elif probability_up <= 0.45:
        direction = "DOWN"
        arrow = "⬇️"
    else:
        direction = "NEUTRAL"
        arrow = "↔️"

    confidence = (
        probability_up
        if direction == "UP"
        else 1 - probability_up
        if direction == "DOWN"
        else max(probability_up, 1 - probability_up)
    )

    return {
        "symbol": symbol,
        "duration": duration,
        "price": price,
        "direction": direction,
        "arrow": arrow,
        "probability_up": probability_up,
        "confidence": confidence,
        "validation": validation,
        "models": len(models),
    }


# ==========================================================
# TELEGRAM USER SETTINGS
# ==========================================================

def get_user_settings(context):
    if "symbol" not in context.user_data:
        context.user_data["symbol"] = DEFAULT_CRYPTO

    if "duration" not in context.user_data:
        context.user_data["duration"] = DEFAULT_DURATION

    return (
        context.user_data["symbol"],
        context.user_data["duration"],
    )


# ==========================================================
# KEYBOARDS
# ==========================================================

def main_keyboard():
    return InlineKeyboardMarkup([
        [
            InlineKeyboardButton(
                "🪙 Choisir crypto",
                callback_data="menu_crypto",
            ),
            InlineKeyboardButton(
                "⏱ Durée",
                callback_data="menu_duration",
            ),
        ],
        [
            InlineKeyboardButton(
                "🔍 Analyser",
                callback_data="analyse",
            ),
            InlineKeyboardButton(
                "📊 Statistiques",
                callback_data="stats",
            ),
        ],
        [
            InlineKeyboardButton(
                "📚 Historique",
                callback_data="history",
            ),
            InlineKeyboardButton(
                "🔄 Réinitialiser",
                callback_data="reset",
            ),
        ],
    ])


def crypto_keyboard():
    buttons = []

    for index in range(0, len(CRYPTO), 3):
        row = []

        for symbol in CRYPTO[index:index + 3]:
            row.append(
                InlineKeyboardButton(
                    symbol,
                    callback_data=f"crypto_{symbol}",
                )
            )

        buttons.append(row)

    buttons.append([
        InlineKeyboardButton(
            "⬅️ Retour",
            callback_data="home",
        )
    ])

    return InlineKeyboardMarkup(buttons)


def duration_keyboard():
    buttons = []

    for duration in DURATIONS:
        buttons.append([
            InlineKeyboardButton(
                duration,
                callback_data=f"duration_{duration}",
            )
        ])

    buttons.append([
        InlineKeyboardButton(
            "⬅️ Retour",
            callback_data="home",
        )
    ])

    return InlineKeyboardMarkup(buttons)


def panel_keyboard():
    return main_keyboard()


# ==========================================================
# TELEGRAM COMMANDS
# ==========================================================

async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    get_user_settings(context)

    message = (
        "🚀 CRYPTO AI PRO\n\n"
        "Analyse expérimentale des tendances du marché.\n\n"
        "Choisis une crypto et une durée, puis lance "
        "une analyse basée sur plusieurs modèles "
        "d'apprentissage automatique.\n\n"
        "Les résultats sont éducatifs et ne constituent "
        "pas des conseils financiers."
    )

    await update.message.reply_text(
        message,
        reply_markup=main_keyboard(),
    )


async def help_command(
    update: Update,
    context: ContextTypes.DEFAULT_TYPE,
):
    await update.message.reply_text(
        "CRYPTO AI PRO\n\n"
        "/start - Menu principal\n"
        "/analyse - Lancer une analyse\n"
        "/stats - Statistiques\n"
        "/aide - Aide\n\n"
        "Le bot utilise les données publiques de Binance. "
        "Il ne réalise aucune transaction."
    )


async def analyse_command(
    update: Update,
    context: ContextTypes.DEFAULT_TYPE,
):
    await run_analysis(
        update,
        context,
        from_callback=False,
    )


async def stats_command(
    update: Update,
    context: ContextTypes.DEFAULT_TYPE,
):
    total, verified, correct, accuracy = get_statistics(
        update.effective_user.id
    )

    await update.message.reply_text(
        "📊 STATISTIQUES\n\n"
        f"Analyses enregistrées : {total}\n"
        f"Observations vérifiées : {verified}\n"
        f"Concordances : {correct}\n"
        f"Taux de concordance : {accuracy:.1f}%\n\n"
        "Ces statistiques décrivent les résultats passés "
        "et ne garantissent pas les résultats futurs."
    )


# ==========================================================
# RUN ANALYSIS
# ==========================================================

async def run_analysis(
    update,
    context,
    from_callback=True,
):
    symbol, duration = get_user_settings(context)

    if from_callback:
        query = update.callback_query
        await query.answer()

        await query.edit_message_text(
            "⏳ Analyse expérimentale en cours..."
        )

    else:
        query = None

        await update.message.reply_text(
            "⏳ Analyse expérimentale en cours..."
        )

    try:
        result = await asyncio.to_thread(
            analyse_market,
            symbol,
            duration,
        )

        save_prediction(
            update.effective_user.id,
            symbol,
            duration,
            result["direction"],
            result["probability_up"],
            result["price"],
        )

        # Flèche seule, sans texte sous celle-ci.
        arrow = result["arrow"]

        if query:
            await query.message.reply_text(
                arrow,
                reply_markup=panel_keyboard(),
            )
        else:
            await update.message.reply_text(
                arrow,
                reply_markup=panel_keyboard(),
            )

        logger.info(
            "Analyse terminée : %s %s",
            symbol,
            duration,
        )

    except Exception as error:
        logger.exception("Erreur analyse")

        error_message = (
            "Impossible de terminer l'analyse.\n"
            "Vérifie la disponibilité de la paire "
            "et réessaie."
        )

        if query:
            await query.message.reply_text(
                error_message,
                reply_markup=main_keyboard(),
            )
        else:
            await update.message.reply_text(
                error_message,
                reply_markup=main_keyboard(),
            )


# ==========================================================
# HISTORY
# ==========================================================

async def show_history(
    update,
    context,
):
    query = update.callback_query
    await query.answer()

    with db_connection() as conn:
        rows = conn.execute("""
            SELECT symbol, duration, prediction,
                   probability, created_at
            FROM predictions
            WHERE user_id = ?
            ORDER BY id DESC
            LIMIT 10
        """, (update.effective_user.id,)).fetchall()

    if not rows:
        await query.edit_message_text(
            "Aucune analyse enregistrée.",
            reply_markup=main_keyboard(),
        )
        return

    lines = ["📚 DERNIÈRES ANALYSES\n"]

    for row in rows:
        date = datetime.fromtimestamp(
            row["created_at"],
            tz=timezone.utc,
        ).strftime("%d/%m %H:%M")

        symbol = row["symbol"]
        duration = row["duration"]
        direction = row["prediction"]

        if direction == "UP":
            arrow = "⬆️"
        elif direction == "DOWN":
            arrow = "⬇️"
        else:
            arrow = "↔️"

        lines.append(
            f"{date} | {symbol} | {duration} | {arrow}"
        )

    await query.edit_message_text(
        "\n".join(lines),
        reply_markup=main_keyboard(),
    )


# ==========================================================
# CALLBACK HANDLER
# ==========================================================

async def button_handler(
    update: Update,
    context: ContextTypes.DEFAULT_TYPE,
):
    query = update.callback_query

    data = query.data

    if data == "home":
        await query.answer()

        await query.edit_message_text(
            "🚀 CRYPTO AI PRO\n\n"
            "Choisis une action.",
            reply_markup=main_keyboard(),
        )

    elif data == "menu_crypto":
        await query.answer()

        await query.edit_message_text(
            "🪙 Choisis une cryptomonnaie :",
            reply_markup=crypto_keyboard(),
        )

    elif data == "menu_duration":
        await query.answer()

        await query.edit_message_text(
            "⏱ Choisis une durée :",
            reply_markup=duration_keyboard(),
        )

    elif data.startswith("crypto_"):
        symbol = data.replace("crypto_", "", 1)

        if symbol not in CRYPTO:
            await query.answer(
                "Crypto inconnue.",
                show_alert=True,
            )
            return

        context.user_data["symbol"] = symbol

        await query.answer(
            f"{symbol} sélectionnée."
        )

        await query.edit_message_text(
            f"🪙 Crypto sélectionnée : {symbol}",
            reply_markup=main_keyboard(),
        )

    elif data.startswith("duration_"):
        duration = data.replace("duration_", "", 1)

        if duration not in DURATIONS:
            await query.answer(
                "Durée inconnue.",
                show_alert=True,
            )
            return

        context.user_data["duration"] = duration

        await query.answer(
            f"Durée : {duration}"
        )

        await query.edit_message_text(
            f"⏱ Durée sélectionnée : {duration}",
            reply_markup=main_keyboard(),
        )

    elif data == "analyse":
        await run_analysis(
            update,
            context,
            from_callback=True,
        )

    elif data == "stats":
        await query.answer()

        total, verified, correct, accuracy = get_statistics(
            update.effective_user.id
        )

        await query.edit_message_text(
            "📊 STATISTIQUES\n\n"
            f"Analyses enregistrées : {total}\n"
            f"Observations vérifiées : {verified}\n"
            f"Concordances : {correct}\n"
            f"Taux de concordance : {accuracy:.1f}%\n\n"
            "Les performances passées ne garantissent "
            "pas les résultats futurs.",
            reply_markup=main_keyboard(),
        )

    elif data == "history":
        await show_history(
            update,
            context,
        )

    elif data == "reset":
        await query.answer()

        context.user_data.clear()

        get_user_settings(context)

        await query.edit_message_text(
            "🔄 Paramètres réinitialisés.",
            reply_markup=main_keyboard(),
        )


# ==========================================================
# ERROR HANDLER
# ==========================================================

async def error_handler(
    update: object,
    context: ContextTypes.DEFAULT_TYPE,
):
    logger.exception(
        "Erreur Telegram :",
        exc_info=context.error,
    )


# ==========================================================
# MAIN
# ==========================================================

def main():
    init_database()

    logger.info("Démarrage de CRYPTO AI PRO...")

    application = (
        Application.builder()
        .token(TOKEN)
        .build()
    )

    application.add_handler(
        CommandHandler("start", start)
    )

    application.add_handler(
        CommandHandler("aide", help_command)
    )

    application.add_handler(
        CommandHandler("analyse", analyse_command)
    )

    application.add_handler(
        CommandHandler("stats", stats_command)
    )

    application.add_handler(
        CallbackQueryHandler(button_handler)
    )

    application.add_error_handler(error_handler)

    logger.info("Bot prêt.")

    application.run_polling(
        drop_pending_updates=True,
    )


if __name__ == "__main__":
    main()
