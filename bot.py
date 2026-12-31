

import os
import json
import time
import sqlite3
import logging
import asyncio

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

from telegram import Update, InlineKeyboardButton, InlineKeyboardMarkup
from telegram.ext import (
    Application,
    CommandHandler,
    CallbackQueryHandler,
    ContextTypes,
)


# ============================================================
# CONFIGURATION
# ============================================================

TOKEN = os.getenv("TOKEN")
DB_PATH = os.getenv("DB_PATH", "trade_memory.sqlite3")

BINANCE_URL = "https://api.binance.com/api/v3/klines"
TICKER_URL = "https://api.binance.com/api/v3/ticker/24hr"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)

CRYPTO = [
    "BTC", "ETH", "BNB", "SOL", "XRP",
    "ADA", "DOGE", "TRX", "AVAX", "LINK",
    "DOT", "LTC", "BCH", "XLM", "UNI",
    "TON", "SUI", "HBAR", "ETC", "NEAR",
]

DURATIONS = {
    "1m": ("1m", 1),
    "5m": ("5m", 1),
    "15m": ("15m", 1),
    "30m": ("30m", 1),
    "1h": ("1h", 1),
    "2h": ("2h", 1),
    "4h": ("4h", 1),
    "12h": ("12h", 1),
    "24h": ("1h", 24),
    "7 jours": ("1d", 7),
}

INTERVAL_MS = {
    "1m": 60_000,
    "5m": 300_000,
    "15m": 900_000,
    "30m": 1_800_000,
    "1h": 3_600_000,
    "2h": 7_200_000,
    "4h": 14_400_000,
    "12h": 43_200_000,
    "1d": 86_400_000,
}

FEATURE_COLUMNS = [
    "return_1", "return_3", "return_5",
    "return_12", "return_24",
    "ema_gap_9", "ema_gap_20",
    "ema_gap_50", "ema_gap_100",
    "rsi", "macd", "macd_signal", "macd_hist",
    "bb_position", "bb_width", "atr_ratio",
    "volatility_10", "volatility_20",
    "volume_ratio", "momentum_10",
    "momentum_20", "momentum_50",
]


# ============================================================
# DATABASE
# ============================================================

def db_connection():
    db = sqlite3.connect(DB_PATH, timeout=30)
    db.row_factory = sqlite3.Row
    return db


def init_database():
    with db_connection() as db:
        db.execute("""
            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                symbol TEXT NOT NULL,
                duration TEXT NOT NULL,
                entry_price REAL NOT NULL,
                probability REAL NOT NULL,
                features_json TEXT NOT NULL,
                due_open INTEGER NOT NULL,
                status TEXT DEFAULT 'pending',
                actual_price REAL,
                actual_direction INTEGER,
                created_at INTEGER NOT NULL,
                verified_at INTEGER
            )
        """)

        db.execute("""
            CREATE TABLE IF NOT EXISTS model_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                symbol TEXT NOT NULL,
                duration TEXT NOT NULL,
                accuracy REAL,
                brier REAL,
                sample_size INTEGER,
                created_at INTEGER NOT NULL
            )
        """)

        db.execute("""
            CREATE INDEX IF NOT EXISTS idx_pending
            ON predictions(status, due_open)
        """)

        db.commit()


def save_prediction(
    symbol, duration, entry_price,
    probability, features, due_open
):
    with db_connection() as db:
        db.execute("""
            INSERT INTO predictions (
                symbol, duration, entry_price,
                probability, features_json,
                due_open, status, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, 'pending', ?)
        """, (
            symbol,
            duration,
            float(entry_price),
            float(probability),
            json.dumps(features),
            int(due_open),
            int(time.time()),
        ))
        db.commit()


def get_verified_examples(symbol, duration):
    with db_connection() as db:
        rows = db.execute("""
            SELECT features_json, actual_direction
            FROM predictions
            WHERE symbol = ?
            AND duration = ?
            AND status = 'verified'
            AND actual_direction IS NOT NULL
            ORDER BY verified_at DESC
            LIMIT 2000
        """, (symbol, duration)).fetchall()

    examples = []

    for row in rows:
        try:
            values = json.loads(row["features_json"])

            if len(values) == len(FEATURE_COLUMNS):
                examples.append((
                    values,
                    int(row["actual_direction"]),
                ))
        except Exception:
            continue

    return examples


def save_model_history(symbol, duration, accuracy, brier, count):
    with db_connection() as db:
        db.execute("""
            INSERT INTO model_history (
                symbol, duration, accuracy,
                brier, sample_size, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?)
        """, (
            symbol,
            duration,
            float(accuracy),
            float(brier),
            int(count),
            int(time.time()),
        ))
        db.commit()


# ============================================================
# MARKET DATA
# ============================================================

def get_candles(symbol, interval, limit=1000):
    response = requests.get(
        BINANCE_URL,
        params={
            "symbol": symbol + "USDT",
            "interval": interval,
            "limit": limit,
        },
        timeout=20,
    )
    response.raise_for_status()

    data = response.json()

    if not isinstance(data, list) or len(data) < 150:
        raise ValueError("Historique insuffisant.")

    columns = [
        "open_time", "open", "high", "low", "close",
        "volume", "close_time", "quote_volume",
        "trades", "taker_buy_base",
        "taker_buy_quote", "ignore",
    ]

    df = pd.DataFrame(data, columns=columns)

    for column in ["open", "high", "low", "close", "volume"]:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    df["open_time"] = pd.to_numeric(
        df["open_time"], errors="coerce"
    )
    df["close_time"] = pd.to_numeric(
        df["close_time"], errors="coerce"
    )

    df = df.dropna().reset_index(drop=True)

    now_ms = int(time.time() * 1000)
    df = df[df["close_time"] < now_ms]

    if len(df) < 150:
        raise ValueError("Pas assez de bougies terminées.")

    return df.reset_index(drop=True)


# ============================================================
# INDICATORS
# ============================================================

def calculate_rsi(close, period=14):
    delta = close.diff()

    gains = delta.clip(lower=0)
    losses = -delta.clip(upper=0)

    avg_gain = gains.ewm(
        alpha=1 / period,
        adjust=False,
    ).mean()

    avg_loss = losses.ewm(
        alpha=1 / period,
        adjust=False,
    ).mean()

    rs = avg_gain / avg_loss.replace(0, np.nan)

    return 100 - (100 / (1 + rs))


def build_features(df):
    data = df.copy()

    close = data["close"]
    high = data["high"]
    low = data["low"]
    volume = data["volume"]

    data["return_1"] = close.pct_change(1)
    data["return_3"] = close.pct_change(3)
    data["return_5"] = close.pct_change(5)
    data["return_12"] = close.pct_change(12)
    data["return_24"] = close.pct_change(24)

    for period in [9, 20, 50, 100]:
        ema = close.ewm(
            span=period,
            adjust=False,
        ).mean()
        data[f"ema_gap_{period}"] = close / ema - 1

    data["rsi"] = calculate_rsi(close)

    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()

    macd = ema12 - ema26
    signal = macd.ewm(span=9, adjust=False).mean()

    data["macd"] = macd / close
    data["macd_signal"] = signal / close
    data["macd_hist"] = (macd - signal) / close

    middle = close.rolling(20).mean()
    std = close.rolling(20).std()

    upper = middle + 2 * std
    lower = middle - 2 * std
    width = (upper - lower).replace(0, np.nan)

    data["bb_position"] = (close - lower) / width
    data["bb_width"] = width / middle

    previous_close = close.shift(1)

    true_range = pd.concat([
        high - low,
        (high - previous_close).abs(),
        (low - previous_close).abs(),
    ], axis=1).max(axis=1)

    atr = true_range.rolling(14).mean()
    data["atr_ratio"] = atr / close

    returns = close.pct_change()

    data["volatility_10"] = returns.rolling(10).std()
    data["volatility_20"] = returns.rolling(20).std()

    average_volume = volume.rolling(20).mean()
    data["volume_ratio"] = (
        volume / average_volume.replace(0, np.nan)
    )

    data["momentum_10"] = close / close.shift(10) - 1
    data["momentum_20"] = close / close.shift(20) - 1
    data["momentum_50"] = close / close.shift(50) - 1

    return data.replace([np.inf, -np.inf], np.nan)


# ============================================================
# AI MODELS
# ============================================================

def create_models():
    return {
        "Régression logistique": make_pipeline(
            StandardScaler(),
            LogisticRegression(
                max_iter=1000,
                class_weight="balanced",
                random_state=42,
            ),
        ),

        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            max_depth=8,
            min_samples_leaf=5,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        ),

        "Extra Trees": ExtraTreesClassifier(
            n_estimators=200,
            max_depth=8,
            min_samples_leaf=5,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        ),

        "Gradient Boosting": HistGradientBoostingClassifier(
            max_iter=150,
            learning_rate=0.05,
            max_leaf_nodes=15,
            l2_regularization=1.0,
            random_state=42,
        ),
    }


def build_dataset(df, horizon):
    features = build_features(df)
    future = features["close"].shift(-horizon)

    features["target"] = np.where(
        future.notna(),
        (future > features["close"]).astype(float),
        np.nan,
    )

    features = features.dropna(
        subset=FEATURE_COLUMNS + ["target"]
    ).reset_index(drop=True)

    X = features[FEATURE_COLUMNS].astype(float)
    y = features["target"].astype(int)

    return X, y


def train_and_predict(symbol, duration):
    interval, horizon = DURATIONS[duration]
    df = get_candles(symbol, interval)

    X, y = build_dataset(df, horizon)

    if len(X) < 250:
        raise ValueError("Pas assez de données pour entraîner l'IA.")

    split = int(len(X) * 0.80)
    train_end = split - horizon

    if train_end < 150 or len(X) - split < 30:
        raise ValueError("Validation historique insuffisante.")

    X_train = X.iloc[:train_end]
    y_train = y.iloc[:train_end]

    X_test = X.iloc[split:]
    y_test = y.iloc[split:]

    models = create_models()
    test_probabilities = []

    for model in models.values():
        model.fit(X_train, y_train)
        test_probabilities.append(
            model.predict_proba(X_test)[:, 1]
        )

    ensemble_test = np.mean(
        np.array(test_probabilities),
        axis=0,
    )

    accuracy = accuracy_score(
        y_test,
        (ensemble_test >= 0.5).astype(int),
    )

    brier = brier_score_loss(
        y_test,
        ensemble_test,
    )

    save_model_history(
        symbol, duration, accuracy, brier, len(y_test)
    )

    X_final = X.copy()
    y_final = y.copy()

    memory = get_verified_examples(symbol, duration)

    if memory:
        memory_X = pd.DataFrame(
            [item[0] for item in memory],
            columns=FEATURE_COLUMNS,
        )
        memory_y = pd.Series(
            [item[1] for item in memory]
        )

        X_final = pd.concat(
            [X_final, memory_X],
            ignore_index=True,
        )
        y_final = pd.concat(
            [y_final, memory_y],
            ignore_index=True,
        )

    if len(X_final) > 5000:
        X_final = X_final.iloc[-5000:]
        y_final = y_final.iloc[-5000:]

    latest = (
        build_features(df)
        .dropna(subset=FEATURE_COLUMNS)
        .iloc[-1]
    )

    current_X = pd.DataFrame(
        [latest[FEATURE_COLUMNS].to_dict()],
        columns=FEATURE_COLUMNS,
    ).astype(float)

    individual = {}

    for name, model in models.items():
        model.fit(X_final, y_final)
        individual[name] = float(
            model.predict_proba(current_X)[0, 1]
        )

    probability = float(np.mean(list(individual.values())))

    up_votes = sum(p >= 0.5 for p in individual.values())
    agreement = max(
        up_votes,
        len(individual) - up_votes,
    ) / len(individual)

    last_open = int(df["open_time"].iloc[-1])
    due_open = last_open + INTERVAL_MS[interval] * horizon

    return {
        "probability": probability,
        "individual": individual,
        "accuracy": float(accuracy),
        "brier": float(brier),
        "agreement": float(agreement),
        "price": float(df["close"].iloc[-1]),
        "due_open": int(due_open),
        "features": latest[FEATURE_COLUMNS].to_dict(),
        "sample_size": len(y_test),
    }


# ============================================================
# AUTOMATIC VERIFICATION
# ============================================================

def verify_pending_observations():
    now_ms = int(time.time() * 1000)

    with db_connection() as db:
        rows = db.execute("""
            SELECT *
            FROM predictions
            WHERE status = 'pending'
            AND due_open <= ?
            LIMIT 100
        """, (now_ms,)).fetchall()

    for row in rows:
        try:
            interval, _ = DURATIONS[row["duration"]]

            response = requests.get(
                BINANCE_URL,
                params={
                    "symbol": row["symbol"] + "USDT",
                    "interval": interval,
                    "startTime": row["due_open"],
                    "limit": 1,
                },
                timeout=15,
            )
            response.raise_for_status()

            candles = response.json()

            if not candles:
                continue

            candle = candles[0]

            if int(candle[0]) != int(row["due_open"]):
                continue

            if int(candle[6]) >= now_ms:
                continue

            actual_price = float(candle[4])
            actual_direction = int(
                actual_price > float(row["entry_price"])
            )

            with db_connection() as db:
                db.execute("""
                    UPDATE predictions
                    SET status = 'verified',
                        actual_price = ?,
                        actual_direction = ?,
                        verified_at = ?
                    WHERE id = ?
                    AND status = 'pending'
                """, (
                    actual_price,
                    actual_direction,
                    int(time.time()),
                    row["id"],
                ))
                db.commit()

        except Exception as error:
            logger.warning("Vérification : %s", error)


async def verification_loop(application):
    while True:
        try:
            await asyncio.to_thread(
                verify_pending_observations
            )
        except Exception:
            logger.exception("Erreur de vérification")

        await asyncio.sleep(60)


# ============================================================
# KEYBOARDS
# ============================================================

def main_keyboard():
    return InlineKeyboardMarkup([
        [
            InlineKeyboardButton(
                "📊 Performances IA",
                callback_data="feature:performance",
            ),
            InlineKeyboardButton(
                "🧠 Entraîner l'IA",
                callback_data="feature:train",
            ),
        ],
        [
            InlineKeyboardButton(
                "📚 Historique",
                callback_data="feature:history",
            ),
            InlineKeyboardButton(
                "📈 Marché en direct",
                callback_data="feature:market",
            ),
        ],
        [
            InlineKeyboardButton(
                "⚖️ Comparer les IA",
                callback_data="feature:compare",
            ),
            InlineKeyboardButton(
                "⚙️ Paramètres",
                callback_data="feature:settings",
            ),
        ],
    ])


def crypto_keyboard(mode="coin"):
    buttons = []

    for i in range(0, len(CRYPTO), 2):
        row = [
            InlineKeyboardButton(
                CRYPTO[i],
                callback_data=f"{mode}:{CRYPTO[i]}",
            )
        ]

        if i + 1 < len(CRYPTO):
            row.append(
                InlineKeyboardButton(
                    CRYPTO[i + 1],
                    callback_data=f"{mode}:{CRYPTO[i + 1]}",
                )
            )

        buttons.append(row)

    buttons.append([
        InlineKeyboardButton(
            "⬅️ Menu principal",
            callback_data="menu",
        )
    ])

    return InlineKeyboardMarkup(buttons)


def duration_keyboard(symbol, mode="dur"):
    buttons = []

    for duration in DURATIONS:
        buttons.append([
            InlineKeyboardButton(
                duration,
                callback_data=f"{mode}:{symbol}:{duration}",
            )
        ])

    buttons.append([
        InlineKeyboardButton(
            "⬅️ Retour",
            callback_data="menu",
        )
    ])

    return InlineKeyboardMarkup(buttons)


# ============================================================
# TELEGRAM COMMANDS
# ============================================================

async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text(
        "CRYPTO AI\n\n"
        "Choisis une fonctionnalité :",
        reply_markup=main_keyboard(),
    )


async def predict_command(
    update: Update,
    context: ContextTypes.DEFAULT_TYPE,
):
    await update.message.reply_text(
        "Choisis une cryptomonnaie :",
        reply_markup=crypto_keyboard("coin"),
    )


async def help_command(
    update: Update,
    context: ContextTypes.DEFAULT_TYPE,
):
    await update.message.reply_text(
        "/start : menu principal\n"
        "/predict : nouvelle analyse\n"
        "/stats : statistiques\n"
        "/help : aide\n\n"
        "Outil expérimental d'analyse de marché. "
        "Aucune transaction n'est exécutée."
    )


# ============================================================
# FEATURE 1 — PERFORMANCES IA
# ============================================================

async def show_performance(query):
    with db_connection() as db:
        rows = db.execute("""
            SELECT
                COUNT(*) AS count,
                AVG(accuracy) AS accuracy,
                AVG(brier) AS brier
            FROM model_history
        """).fetchone()

        verified = db.execute("""
            SELECT COUNT(*) AS total,
                   SUM(
                     CASE
                       WHEN (
                         (probability >= 0.5 AND actual_direction = 1)
                         OR
                         (probability < 0.5 AND actual_direction = 0)
                       )
                       THEN 1 ELSE 0
                     END
                   ) AS correct
            FROM predictions
            WHERE status = 'verified'
        """).fetchone()

    total = verified["total"] or 0
    correct = verified["correct"] or 0

    historical_rate = (
        correct / total * 100 if total else 0
    )

    accuracy = rows["accuracy"]
    brier = rows["brier"]

    message = (
        "📊 PERFORMANCES IA\n\n"
        f"Évaluations historiques : {rows['count']}\n"
        f"Précision moyenne des tests : "
        f"{accuracy * 100:.1f} %\n" if accuracy is not None
        else "📊 PERFORMANCES IA\n\n"
        f"Évaluations historiques : {rows['count']}\n"
        "Précision moyenne des tests : indisponible\n"
    )

    message += (
        f"Erreur Brier moyenne : "
        f"{brier:.4f}\n" if brier is not None
        else "Erreur Brier moyenne : indisponible\n"
    )

    message += (
        f"\nPrédictions vérifiées : {total}\n"
        f"Concordance observée : {historical_rate:.1f} %\n\n"
        "Les résultats passés ne garantissent pas "
        "les résultats futurs."
    )

    await query.message.reply_text(
        message,
        reply_markup=main_keyboard(),
    )


# ============================================================
# FEATURE 2 — ENTRAÎNER L'IA
# ============================================================

async def run_training(query, symbol, duration):
    await query.message.reply_text(
        f"🧠 Réentraînement de l'IA : {symbol} / {duration}\n"
        "Analyse des données historiques en cours..."
    )

    try:
        result = await asyncio.to_thread(
            train_and_predict,
            symbol,
            duration,
        )

        await query.message.reply_text(
            "✅ Entraînement terminé\n\n"
            f"Crypto : {symbol}\n"
            f"Durée : {duration}\n"
            f"Échantillons de validation : {result['sample_size']}\n"
            f"Précision historique : "
            f"{result['accuracy'] * 100:.1f} %\n"
            f"Erreur Brier : {result['brier']:.4f}\n\n"
            "Les modèles ont été réentraînés pour cette analyse.",
            reply_markup=main_keyboard(),
        )

    except Exception as error:
        logger.exception("Erreur entraînement")
        await query.message.reply_text(
            f"Entraînement impossible : {error}",
            reply_markup=main_keyboard(),
        )


# ============================================================
# FEATURE 3 — HISTORIQUE
# ============================================================

async def show_history(query):
    with db_connection() as db:
        rows = db.execute("""
            SELECT symbol, duration, probability,
                   status, actual_direction, created_at
            FROM predictions
            ORDER BY id DESC
            LIMIT 15
        """).fetchall()

    if not rows:
        message = "📚 HISTORIQUE\n\nAucune prédiction enregistrée."
    else:
        lines = ["📚 HISTORIQUE DES PRÉDICTIONS\n"]

        for row in rows:
            direction = (
                "HAUSSE" if row["probability"] >= 0.5
                else "BAISSE"
            )

            if row["status"] == "verified":
                result = (
                    "concordante"
                    if int(row["actual_direction"]) ==
                    int(row["probability"] >= 0.5)
                    else "non concordante"
                )
            else:
                result = "en attente"

            date = time.strftime(
                "%d/%m %H:%M",
                time.localtime(row["created_at"]),
            )

            lines.append(
                f"{date} | {row['symbol']} | {row['duration']}\n"
                f"{direction} | {result}"
            )

        message = "\n\n".join(lines)

    await query.message.reply_text(
        message,
        reply_markup=main_keyboard(),
    )


# ============================================================
# FEATURE 4 — MARCHÉ EN DIRECT
# ============================================================

def get_live_market():
    response = requests.get(
        TICKER_URL,
        timeout=20,
    )
    response.raise_for_status()

    data = response.json()
    wanted = {symbol + "USDT" for symbol in CRYPTO}

    selected = [
        item for item in data
        if item.get("symbol") in wanted
    ]

    selected.sort(
        key=lambda item: abs(float(item["priceChangePercent"])),
        reverse=True,
    )

    return selected[:12]


async def show_live_market(query):
    try:
        data = await asyncio.to_thread(get_live_market)

        lines = ["📈 MARCHÉ CRYPTO EN DIRECT\n"]

        for item in data:
            symbol = item["symbol"].replace("USDT", "")
            price = float(item["lastPrice"])
            change = float(item["priceChangePercent"])

            arrow = "⬆️" if change >= 0 else "⬇️"

            lines.append(
                f"{arrow} {symbol} : {price:.6g} USDT "
                f"({change:+.2f} % sur 24 h)"
            )

        await query.message.reply_text(
            "\n".join(lines),
            reply_markup=main_keyboard(),
        )

    except Exception as error:
        logger.exception("Erreur marché")
        await query.message.reply_text(
            f"Données de marché indisponibles : {error}",
            reply_markup=main_keyboard(),
        )


# ============================================================
# FEATURE 5 — COMPARER LES IA
# ============================================================

async def compare_models(query, symbol, duration):
    await query.message.reply_text(
        f"⚖️ Comparaison des modèles : {symbol} / {duration}\n"
        "Calcul en cours..."
    )

    try:
        result = await asyncio.to_thread(
            train_and_predict,
            symbol,
            duration,
        )

        lines = [
            f"⚖️ COMPARAISON DES IA",
            f"{symbol} — {duration}",
            "",
        ]

        for name, probability in result["individual"].items():
            direction = "HAUSSE" if probability >= 0.5 else "BAISSE"

            lines.append(
                f"{name}\n"
                f"{direction} — estimation : {probability * 100:.1f} %"
            )

        lines.extend([
            "",
            f"Consensus moyen : {result['probability'] * 100:.1f} %",
            f"Accord entre modèles : {result['agreement'] * 100:.0f} %",
            "",
            "Ces estimations sont expérimentales.",
        ])

        await query.message.reply_text(
            "\n".join(lines),
            reply_markup=main_keyboard(),
        )

    except Exception as error:
        logger.exception("Comparaison impossible")
        await query.message.reply_text(
            f"Comparaison impossible : {error}",
            reply_markup=main_keyboard(),
        )


# ============================================================
# FEATURE 6 — PARAMÈTRES
# ============================================================

async def show_settings(query):
    message = (
        "⚙️ PARAMÈTRES\n\n"
        "Source des données : Binance public\n"
        "Modèles : 4\n"
        "Mémoire : SQLite\n"
        "Vérification automatique : activée\n"
        "Apprentissage persistant : activé\n"
        "Exécution d'ordres : désactivée\n\n"
        "Les paramètres techniques sont actuellement "
        "définis dans le code."
    )

    await query.message.reply_text(
        message,
        reply_markup=main_keyboard(),
    )


# ============================================================
# PREDICTION
# ============================================================

async def show_prediction(query, symbol, duration):
    await query.message.reply_text(
        f"Analyse de {symbol} sur {duration}..."
    )

    try:
        result = await asyncio.to_thread(
            train_and_predict,
            symbol,
            duration,
        )

        probability = result["probability"]

        if probability > 0.5:
            arrow = "⬆️"
        elif probability < 0.5:
            arrow = "⬇️"
        else:
            arrow = "↔️"

        save_prediction(
            symbol,
            duration,
            result["price"],
            probability,
            result["features"],
            result["due_open"],
        )

        # La grande flèche reste seule dans le message.
        await query.message.reply_text(
            arrow,
            reply_markup=main_keyboard(),
        )

    except Exception as error:
        logger.exception("Erreur de prédiction")
        await query.message.reply_text(
            "Analyse indisponible pour le moment. Réessaie plus tard.",
            reply_markup=main_keyboard(),
        )


# ============================================================
# CALLBACKS
# ============================================================

async def callbacks(
    update: Update,
    context: ContextTypes.DEFAULT_TYPE,
):
    query = update.callback_query
    data = query.data

    await query.answer()

    if data == "menu":
        await query.message.reply_text(
            "CRYPTO AI — MENU PRINCIPAL",
            reply_markup=main_keyboard(),
        )
        return

    if data == "feature:performance":
        await show_performance(query)
        return

    if data == "feature:train":
        await query.message.reply_text(
            "Choisis la crypto à réentraîner :",
            reply_markup=crypto_keyboard("traincoin"),
        )
        return

    if data == "feature:history":
        await show_history(query)
        return

    if data == "feature:market":
        await show_live_market(query)
        return

    if data == "feature:compare":
        await query.message.reply_text(
            "Choisis une crypto à comparer :",
            reply_markup=crypto_keyboard("comparecoin"),
        )
        return

    if data == "feature:settings":
        await show_settings(query)
        return

    if data.startswith("coin:"):
        symbol = data.split(":", 1)[1]

        if symbol not in CRYPTO:
            return

        await query.message.reply_text(
            f"{symbol} — choisis une durée :",
            reply_markup=duration_keyboard(symbol, "dur"),
        )
        return

    if data.startswith("dur:"):
        parts = data.split(":", 2)

        if len(parts) != 3:
            return

        symbol, duration = parts[1], parts[2]

        if symbol in CRYPTO and duration in DURATIONS:
            await show_prediction(query, symbol, duration)
        return

    if data.startswith("traincoin:"):
        symbol = data.split(":", 1)[1]

        if symbol not in CRYPTO:
            return

        await query.message.reply_text(
            f"Choisis la durée d'entraînement pour {symbol} :",
            reply_markup=duration_keyboard(symbol, "traindur"),
        )
        return

    if data.startswith("traindur:"):
        parts = data.split(":", 2)

        if len(parts) != 3:
            return

        symbol, duration = parts[1], parts[2]

        if symbol in CRYPTO and duration in DURATIONS:
            await run_training(query, symbol, duration)
        return

    if data.startswith("comparecoin:"):
        symbol = data.split(":", 1)[1]

        if symbol not in CRYPTO:
            return

        await query.message.reply_text(
            f"Choisis la durée de comparaison pour {symbol} :",
            reply_markup=duration_keyboard(symbol, "comparedur"),
        )
        return

    if data.startswith("comparedur:"):
        parts = data.split(":", 2)

        if len(parts) != 3:
            return

        symbol, duration = parts[1], parts[2]

        if symbol in CRYPTO and duration in DURATIONS:
            await compare_models(query, symbol, duration)
        return


# ============================================================
# COMMANDES STATISTIQUES
# ============================================================

async def stats_command(
    update: Update,
    context: ContextTypes.DEFAULT_TYPE,
):
    with db_connection() as db:
        total = db.execute("""
            SELECT COUNT(*) AS n
            FROM predictions
            WHERE status = 'verified'
        """).fetchone()["n"]

        correct = db.execute("""
            SELECT COUNT(*) AS n
            FROM predictions
            WHERE status = 'verified'
            AND (
                (probability >= 0.5 AND actual_direction = 1)
                OR
                (probability < 0.5 AND actual_direction = 0)
            )
        """).fetchone()["n"]

        pending = db.execute("""
            SELECT COUNT(*) AS n
            FROM predictions
            WHERE status = 'pending'
        """).fetchone()["n"]

    rate = correct / total * 100 if total else 0

    await update.message.reply_text(
        "📊 STATISTIQUES\n\n"
        f"Prédictions vérifiées : {total}\n"
        f"Prédictions en attente : {pending}\n"
        f"Prédictions concordantes : {correct}\n"
        f"Concordance observée : {rate:.1f} %"
    )


# ============================================================
# START / SHUTDOWN
# ============================================================

async def post_init(application):
    application.bot_data["verification_task"] = (
        application.create_task(
            verification_loop(application)
        )
    )


async def post_shutdown(application):
    task = application.bot_data.get("verification_task")

    if task:
        task.cancel()

        try:
            await task
        except asyncio.CancelledError:
            pass


def main():
    if not TOKEN:
        raise RuntimeError("La variable TOKEN est absente.")

    init_database()

    application = (
        Application.builder()
        .token(TOKEN)
        .post_init(post_init)
        .post_shutdown(post_shutdown)
        .build()
    )

    application.add_handler(CommandHandler("start", start))
    application.add_handler(CommandHandler("predict", predict_command))
    application.add_handler(CommandHandler("stats", stats_command))
    application.add_handler(CommandHandler("help", help_command))
    application.add_handler(CallbackQueryHandler(callbacks))

    logger.info("CRYPTO AI démarré.")

    application.run_polling()


if __name__ == "__main__":
    main()
