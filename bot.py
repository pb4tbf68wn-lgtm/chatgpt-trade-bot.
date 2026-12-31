

import os
import json
import time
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

BINANCE_URL = "https://api.binance.com/api/v3/klines"
BINANCE_TICKER_URL = "https://api.binance.com/api/v3/ticker/24hr"

DB_PATH = os.getenv("DB_PATH", "trade_memory.sqlite3")

logging.basicConfig(
    format="%(asctime)s | %(levelname)s | %(message)s",
    level=logging.INFO,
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
    "return_1",
    "return_3",
    "return_5",
    "return_12",
    "return_24",
    "ema_gap_9",
    "ema_gap_20",
    "ema_gap_50",
    "ema_gap_100",
    "rsi",
    "macd",
    "macd_signal",
    "macd_hist",
    "bb_position",
    "bb_width",
    "atr_ratio",
    "volatility_10",
    "volatility_20",
    "volume_ratio",
    "momentum_10",
    "momentum_20",
    "momentum_50",
]


# ============================================================
# DATABASE
# ============================================================

def db_connection():
    connection = sqlite3.connect(DB_PATH, timeout=30)
    connection.row_factory = sqlite3.Row
    return connection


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
    symbol,
    duration,
    entry_price,
    probability,
    features,
    due_open,
):
    with db_connection() as db:
        db.execute("""
            INSERT INTO predictions (
                symbol,
                duration,
                entry_price,
                probability,
                features_json,
                due_open,
                status,
                created_at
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
            features = json.loads(row["features_json"])

            if len(features) != len(FEATURE_COLUMNS):
                continue

            examples.append((
                features,
                int(row["actual_direction"]),
            ))

        except Exception:
            continue

    return examples


def save_model_history(symbol, duration, accuracy, brier, sample_size):
    with db_connection() as db:
        db.execute("""
            INSERT INTO model_history (
                symbol,
                duration,
                accuracy,
                brier,
                sample_size,
                created_at
            )
            VALUES (?, ?, ?, ?, ?, ?)
        """, (
            symbol,
            duration,
            float(accuracy),
            float(brier),
            int(sample_size),
            int(time.time()),
        ))

        db.commit()


# ============================================================
# BINANCE DATA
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
        raise ValueError("Pas assez de données disponibles.")

    columns = [
        "open_time", "open", "high", "low", "close",
        "volume", "close_time", "quote_volume",
        "trades", "taker_buy_base", "taker_buy_quote", "ignore",
    ]

    df = pd.DataFrame(data, columns=columns)

    numeric_columns = [
        "open", "high", "low", "close", "volume"
    ]

    for column in numeric_columns:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    df["open_time"] = pd.to_numeric(
        df["open_time"], errors="coerce"
    )

    df["close_time"] = pd.to_numeric(
        df["close_time"], errors="coerce"
    )

    df = df.dropna().reset_index(drop=True)

    now_ms = int(time.time() * 1000)
    df = df[df["close_time"] < now_ms].copy()

    if len(df) < 150:
        raise ValueError("Historique insuffisant.")

    return df.reset_index(drop=True)


# ============================================================
# INDICATEURS TECHNIQUES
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
    macd_signal = macd.ewm(span=9, adjust=False).mean()

    data["macd"] = macd / close
    data["macd_signal"] = macd_signal / close
    data["macd_hist"] = (macd - macd_signal) / close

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

    data = data.replace(
        [np.inf, -np.inf],
        np.nan,
    )

    return data


# ============================================================
# DATASET ET APPRENTISSAGE
# ============================================================

def build_dataset(df, horizon):
    features = build_features(df)

    future_close = features["close"].shift(-horizon)

    features["target"] = np.where(
        future_close.notna(),
        (future_close > features["close"]).astype(float),
        np.nan,
    )

    features = features.dropna(
        subset=FEATURE_COLUMNS + ["target"]
    ).reset_index(drop=True)

    X = features[FEATURE_COLUMNS].astype(float)
    y = features["target"].astype(int)

    return X, y, features


def create_models():
    return {
        "logistic": make_pipeline(
            StandardScaler(),
            LogisticRegression(
                max_iter=1000,
                class_weight="balanced",
                random_state=42,
            ),
        ),

        "random_forest": RandomForestClassifier(
            n_estimators=250,
            max_depth=8,
            min_samples_leaf=5,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        ),

        "extra_trees": ExtraTreesClassifier(
            n_estimators=250,
            max_depth=8,
            min_samples_leaf=5,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        ),

        "gradient_boosting": HistGradientBoostingClassifier(
            max_iter=150,
            learning_rate=0.05,
            max_leaf_nodes=15,
            l2_regularization=1.0,
            random_state=42,
        ),
    }


def calculate_market_regime(df):
    close = df["close"]

    ema20 = close.ewm(span=20, adjust=False).mean().iloc[-1]
    ema50 = close.ewm(span=50, adjust=False).mean().iloc[-1]

    change = close.pct_change(20).iloc[-1]

    if close.iloc[-1] > ema20 > ema50 and change > 0.002:
        return "HAUSSIER"

    if close.iloc[-1] < ema20 < ema50 and change < -0.002:
        return "BAISSIER"

    return "STABLE / INCERTAIN"


def train_and_predict(symbol, duration):
    interval, horizon = DURATIONS[duration]

    df = get_candles(symbol, interval)

    X, y, dataset = build_dataset(df, horizon)

    if len(X) < 250:
        raise ValueError("Historique insuffisant pour entraîner les modèles.")

    split = int(len(X) * 0.80)
    train_end = split - horizon

    if train_end < 150 or len(X) - split < 30:
        raise ValueError("Pas assez de données pour valider le modèle.")

    X_train = X.iloc[:train_end]
    y_train = y.iloc[:train_end]

    X_test = X.iloc[split:]
    y_test = y.iloc[split:]

    models = create_models()

    test_predictions = []
    model_test_scores = {}

    for name, model in models.items():
        model.fit(X_train, y_train)

        probabilities = model.predict_proba(X_test)[:, 1]
        test_predictions.append(probabilities)

        model_classes = (probabilities >= 0.5).astype(int)

        model_test_scores[name] = float(
            accuracy_score(y_test, model_classes)
        )

    ensemble_test = np.mean(
        np.array(test_predictions),
        axis=0,
    )

    test_classes = (ensemble_test >= 0.5).astype(int)

    accuracy = accuracy_score(y_test, test_classes)

    brier = brier_score_loss(
        y_test,
        ensemble_test,
    )

    save_model_history(
        symbol,
        duration,
        accuracy,
        brier,
        len(y_test),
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
            [item[1] for item in memory],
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

    latest_features = (
        build_features(df)
        .dropna(subset=FEATURE_COLUMNS)
        .iloc[-1]
    )

    current_X = pd.DataFrame(
        [latest_features[FEATURE_COLUMNS].to_dict()],
        columns=FEATURE_COLUMNS,
    ).astype(float)

    current_predictions = {}

    for name, model in models.items():
        model.fit(X_final, y_final)

        probability = model.predict_proba(
            current_X
        )[0, 1]

        current_predictions[name] = float(probability)

    probability = float(
        np.mean(list(current_predictions.values()))
    )

    votes_up = sum(
        p >= 0.5 for p in current_predictions.values()
    )

    agreement = max(
        votes_up,
        len(current_predictions) - votes_up,
    ) / len(current_predictions)

    regime = calculate_market_regime(df)

    entry_price = float(df["close"].iloc[-1])
    last_open = int(df["open_time"].iloc[-1])

    due_open = (
        last_open
        + INTERVAL_MS[interval] * horizon
    )

    current_features = latest_features[
        FEATURE_COLUMNS
    ].to_dict()

    return {
        "probability": probability,
        "accuracy": float(accuracy),
        "brier": float(brier),
        "agreement": float(agreement),
        "regime": regime,
        "price": entry_price,
        "due_open": int(due_open),
        "features": current_features,
        "sample_size": len(X_test),
        "model_predictions": current_predictions,
        "model_test_scores": model_test_scores,
    }


# ============================================================
# VÉRIFICATION AUTOMATIQUE DES PRÉDICTIONS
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

            close_time = int(candle[6])

            if close_time >= now_ms:
                continue

            actual_price = float(candle[4])
            entry_price = float(row["entry_price"])

            actual_direction = int(
                actual_price > entry_price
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

            logger.info(
                "Prédiction vérifiée : %s %s",
                row["symbol"],
                row["duration"],
            )

        except Exception as error:
            logger.warning(
                "Erreur de vérification : %s",
                error,
            )


async def verification_loop(application):
    while True:
        try:
            await asyncio.to_thread(
                verify_pending_observations
            )
        except Exception:
            logger.exception(
                "Erreur dans la boucle de vérification"
            )

        await asyncio.sleep(60)


# ============================================================
# CLAVIERS TELEGRAM
# ============================================================

def crypto_keyboard():
    buttons = []

    for i in range(0, len(CRYPTO), 2):
        row = [
            InlineKeyboardButton(
                CRYPTO[i],
                callback_data=f"coin:{CRYPTO[i]}",
            )
        ]

        if i + 1 < len(CRYPTO):
            row.append(
                InlineKeyboardButton(
                    CRYPTO[i + 1],
                    callback_data=f"coin:{CRYPTO[i + 1]}",
                )
            )

        buttons.append(row)

    buttons.append([
        InlineKeyboardButton(
            "Statistiques",
            callback_data="stats",
        ),
        InlineKeyboardButton(
            "Réinitialiser",
            callback_data="reset",
        ),
    ])

    buttons.extend(feature_button_rows())

    return InlineKeyboardMarkup(buttons)


def duration_keyboard(symbol):
    buttons = []

    for duration in DURATIONS:
        buttons.append([
            InlineKeyboardButton(
                duration,
                callback_data=f"dur:{symbol}:{duration}",
            )
        ])

    buttons.append([
        InlineKeyboardButton(
            "Retour",
            callback_data="menu",
        )
    ])

    return InlineKeyboardMarkup(buttons)


def feature_button_rows():
    return [
        [
            InlineKeyboardButton(
                "Performances IA",
                callback_data="feature:performance",
            ),
            InlineKeyboardButton(
                "Entraîner l'IA",
                callback_data="feature:train",
            ),
        ],
        [
            InlineKeyboardButton(
                "Historique",
                callback_data="feature:history",
            ),
            InlineKeyboardButton(
                "Marché en direct",
                callback_data="feature:market",
            ),
        ],
        [
            InlineKeyboardButton(
                "Comparer les IA",
                callback_data="feature:compare",
            ),
            InlineKeyboardButton(
                "Paramètres",
                callback_data="feature:settings",
            ),
        ],
    ]


def panel_keyboard():
    buttons = [
        [
            InlineKeyboardButton(
                "Nouvelle analyse",
                callback_data="menu",
            )
        ],
        [
            InlineKeyboardButton(
                "Statistiques",
                callback_data="stats",
            ),
            InlineKeyboardButton(
                "Réinitialiser",
                callback_data="reset",
            ),
        ],
    ]

    buttons.extend(feature_button_rows())

    return InlineKeyboardMarkup(buttons)


def feature_coin_keyboard(action):
    buttons = []

    for i in range(0, len(CRYPTO), 2):
        row = [
            InlineKeyboardButton(
                CRYPTO[i],
                callback_data=f"featurecoin:{action}:{CRYPTO[i]}",
            )
        ]

        if i + 1 < len(CRYPTO):
            row.append(
                InlineKeyboardButton(
                    CRYPTO[i + 1],
                    callback_data=f"featurecoin:{action}:{CRYPTO[i + 1]}",
                )
            )

        buttons.append(row)

    buttons.append([
        InlineKeyboardButton(
            "Retour",
            callback_data="menu",
        )
    ])

    return InlineKeyboardMarkup(buttons)


def feature_duration_keyboard(action, symbol):
    buttons = []

    for duration in DURATIONS:
        buttons.append([
            InlineKeyboardButton(
                duration,
                callback_data=f"featuredur:{action}:{symbol}:{duration}",
            )
        ])

    buttons.append([
        InlineKeyboardButton(
            "Retour",
            callback_data=f"feature:{action}",
        )
    ])

    return InlineKeyboardMarkup(buttons)


# ============================================================
# FONCTIONS DES SIX BOUTONS
# ============================================================

async def show_performance(query):
    with db_connection() as db:
        history = db.execute("""
            SELECT symbol, duration, accuracy, brier,
                   sample_size, created_at
            FROM model_history
            ORDER BY created_at DESC
            LIMIT 10
        """).fetchall()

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

    rate = correct / total * 100 if total else 0

    message = (
        "PERFORMANCES IA\n\n"
        f"Prédictions vérifiées : {total}\n"
        f"Résultats concordants : {correct}\n"
        f"Taux de concordance : {rate:.1f} %\n\n"
        "DERNIÈRES VALIDATIONS DES MODÈLES\n"
    )

    if not history:
        message += "\nAucune validation enregistrée pour le moment."
    else:
        for item in history:
            date = datetime.fromtimestamp(
                item["created_at"]
            ).strftime("%d/%m %H:%M")

            message += (
                f"\n{item['symbol']} · {item['duration']}\n"
                f"Précision test : {item['accuracy'] * 100:.1f} %\n"
                f"Brier : {item['brier']:.4f}\n"
                f"Échantillon : {item['sample_size']}\n"
                f"Date : {date}\n"
            )

    message += (
        "\nLes résultats historiques ne garantissent "
        "pas les performances futures."
    )

    await query.edit_message_text(
        message,
        reply_markup=panel_keyboard(),
    )


async def show_history(query):
    with db_connection() as db:
        rows = db.execute("""
            SELECT symbol, duration, probability,
                   status, actual_direction,
                   entry_price, actual_price, created_at
            FROM predictions
            ORDER BY id DESC
            LIMIT 15
        """).fetchall()

    if not rows:
        message = "HISTORIQUE\n\nAucune prédiction enregistrée."
    else:
        message = "HISTORIQUE DES PRÉDICTIONS\n"

        for row in rows:
            date = datetime.fromtimestamp(
                row["created_at"]
            ).strftime("%d/%m %H:%M")

            direction = (
                "⬆️" if row["probability"] > 0.5
                else "⬇️" if row["probability"] < 0.5
                else "↔️"
            )

            if row["status"] == "verified":
                result = (
                    "Concordante"
                    if (
                        (row["probability"] >= 0.5
                         and row["actual_direction"] == 1)
                        or
                        (row["probability"] < 0.5
                         and row["actual_direction"] == 0)
                    )
                    else "Non concordante"
                )
            else:
                result = "En attente"

            message += (
                f"\n{date} | {row['symbol']} | {row['duration']}\n"
                f"{direction} Estimation : "
                f"{row['probability'] * 100:.1f} %\n"
                f"Résultat : {result}\n"
            )

    await query.edit_message_text(
        message,
        reply_markup=panel_keyboard(),
    )


async def show_live_market(query):
    try:
        response = await asyncio.to_thread(
            requests.get,
            BINANCE_TICKER_URL,
            timeout=20,
        )

        response.raise_for_status()
        tickers = response.json()

        allowed = {
            symbol + "USDT": symbol
            for symbol in CRYPTO
        }

        selected = []

        for ticker in tickers:
            symbol = ticker.get("symbol")

            if symbol not in allowed:
                continue

            change = float(ticker.get("priceChangePercent", 0))
            price = float(ticker.get("lastPrice", 0))

            selected.append((
                allowed[symbol],
                change,
                price,
            ))

        selected.sort(
            key=lambda item: abs(item[1]),
            reverse=True,
        )

        message = "MARCHÉ EN DIRECT\n\n"

        for symbol, change, price in selected[:15]:
            sign = "+" if change >= 0 else ""

            message += (
                f"{symbol} : {price:.8g} USDT\n"
                f"Variation 24h : {sign}{change:.2f} %\n\n"
            )

        message += (
            "Données indicatives issues du marché au comptant. "
            "Cette vue sert uniquement à observer le marché."
        )

    except Exception:
        logger.exception("Erreur marché en direct")
        message = "Impossible de récupérer les données du marché."

    await query.edit_message_text(
        message,
        reply_markup=panel_keyboard(),
    )


async def show_settings(query):
    message = (
        "PARAMÈTRES\n\n"
        "Configuration actuelle du bot :\n\n"
        "• Source des données : Binance\n"
        "• Marché observé : paires USDT\n"
        "• Modèles : 4 modèles d'apprentissage\n"
        "• Mémoire : SQLite persistante\n"
        "• Vérification : automatique toutes les 60 secondes\n"
        "• Historique : conservé dans la base locale\n\n"
        "Les durées et cryptomonnaies sont sélectionnées "
        "au moment de chaque analyse.\n\n"
        "Cette section affiche la configuration actuelle. "
        "Elle ne modifie pas les paramètres."
    )

    await query.edit_message_text(
        message,
        reply_markup=panel_keyboard(),
    )


async def run_training(query, symbol, duration):
    await query.edit_message_text(
        f"Entraînement en cours : {symbol} · {duration}\n\n"
        "Les modèles analysent les données historiques..."
    )

    try:
        result = await asyncio.to_thread(
            train_and_predict,
            symbol,
            duration,
        )

        message = (
            "ENTRAÎNEMENT TERMINÉ\n\n"
            f"Cryptomonnaie : {symbol}\n"
            f"Durée : {duration}\n"
            f"Échantillon de validation : {result['sample_size']}\n"
            f"Précision de l'ensemble : "
            f"{result['accuracy'] * 100:.1f} %\n"
            f"Score Brier : {result['brier']:.4f}\n"
            f"Accord des modèles : "
            f"{result['agreement'] * 100:.1f} %\n\n"
            "La validation a été enregistrée dans la mémoire."
        )

    except Exception as error:
        logger.exception("Erreur entraînement")
        message = (
            "L'entraînement n'a pas pu être terminé.\n"
            f"Erreur : {str(error)[:250]}"
        )

    await query.edit_message_text(
        message,
        reply_markup=panel_keyboard(),
    )


async def run_comparison(query, symbol, duration):
    await query.edit_message_text(
        f"Comparaison en cours : {symbol} · {duration}\n\n"
        "Les quatre modèles sont en cours d'analyse..."
    )

    try:
        result = await asyncio.to_thread(
            train_and_predict,
            symbol,
            duration,
        )

        names = {
            "logistic": "Régression logistique",
            "random_forest": "Random Forest",
            "extra_trees": "Extra Trees",
            "gradient_boosting": "Gradient Boosting",
        }

        message = (
            f"COMPARAISON DES IA\n\n"
            f"Marché : {symbol}\n"
            f"Durée : {duration}\n\n"
            "ESTIMATIONS DES MODÈLES\n"
        )

        for key, probability in result["model_predictions"].items():
            arrow = "⬆️" if probability >= 0.5 else "⬇️"

            message += (
                f"\n{names[key]}\n"
                f"{arrow} {probability * 100:.1f} %\n"
                f"Précision test : "
                f"{result['model_test_scores'][key] * 100:.1f} %\n"
            )

        message += (
            f"\nENSEMBLE DES MODÈLES\n"
            f"Estimation moyenne : "
            f"{result['probability'] * 100:.1f} %\n"
            f"Accord : {result['agreement'] * 100:.1f} %\n\n"
            "Comparaison expérimentale uniquement : "
            "les scores passés ne prédisent pas avec certitude "
            "les résultats futurs."
        )

    except Exception as error:
        logger.exception("Erreur comparaison")
        message = (
            "Impossible de comparer les modèles pour le moment.\n"
            f"Erreur : {str(error)[:250]}"
        )

    await query.edit_message_text(
        message,
        reply_markup=panel_keyboard(),
    )


# ============================================================
# INTERFACE PRINCIPALE
# ============================================================

async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text(
        "Choisis une cryptomonnaie :",
        reply_markup=crypto_keyboard(),
    )


async def show_stats(update: Update, context: ContextTypes.DEFAULT_TYPE):
    query = update.callback_query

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

    accuracy = (
        correct / total * 100
        if total else 0
    )

    await query.edit_message_text(
        "STATISTIQUES\n\n"
        f"Prédictions vérifiées : {total}\n"
        f"Prédictions en attente : {pending}\n"
        f"Résultats concordants : {correct}\n"
        f"Taux de concordance : {accuracy:.1f} %\n\n"
        "Ces statistiques décrivent les résultats passés "
        "et ne garantissent pas les résultats futurs.",
        reply_markup=panel_keyboard(),
    )


async def reset_memory(update: Update, context: ContextTypes.DEFAULT_TYPE):
    query = update.callback_query

    with db_connection() as db:
        db.execute("DELETE FROM predictions")
        db.execute("DELETE FROM model_history")
        db.commit()

    await query.edit_message_text(
        "Mémoire réinitialisée.",
        reply_markup=panel_keyboard(),
    )


async def show_prediction(
    update: Update,
    context: ContextTypes.DEFAULT_TYPE,
    symbol,
    duration,
):
    query = update.callback_query

    await query.answer()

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
            symbol=symbol,
            duration=duration,
            entry_price=result["price"],
            probability=probability,
            features=result["features"],
            due_open=result["due_open"],
        )

        await query.message.reply_text(
            arrow,
            reply_markup=panel_keyboard(),
        )

        logger.info(
            "%s %s : %.4f | accord %.2f | validation %.2f",
            symbol,
            duration,
            probability,
            result["agreement"],
            result["accuracy"],
        )

    except Exception:
        logger.exception("Erreur de prédiction")

        await query.message.reply_text(
            "Impossible de réaliser l'analyse pour le moment.\n"
            "Réessaie dans quelques instants.",
            reply_markup=panel_keyboard(),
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

    if data == "menu":
        await query.answer()

        await query.edit_message_text(
            "Choisis une cryptomonnaie :",
            reply_markup=crypto_keyboard(),
        )
        return

    if data == "stats":
        await query.answer()
        await show_stats(update, context)
        return

    if data == "reset":
        await query.answer()
        await reset_memory(update, context)
        return

    if data.startswith("feature:"):
        await query.answer()

        feature = data.split(":", 1)[1]

        if feature == "performance":
            await show_performance(query)

        elif feature == "history":
            await show_history(query)

        elif feature == "market":
            await show_live_market(query)

        elif feature == "settings":
            await show_settings(query)

        elif feature in ("train", "compare"):
            title = (
                "Choisis une cryptomonnaie à entraîner :"
                if feature == "train"
                else "Choisis une cryptomonnaie à comparer :"
            )

            await query.edit_message_text(
                title,
                reply_markup=feature_coin_keyboard(feature),
            )

        return

    if data.startswith("featurecoin:"):
        await query.answer()

        parts = data.split(":")

        if len(parts) != 3:
            return

        action = parts[1]
        symbol = parts[2]

        if action not in ("train", "compare") or symbol not in CRYPTO:
            await query.answer("Choix invalide.")
            return

        await query.edit_message_text(
            f"{symbol} : choisis une durée.",
            reply_markup=feature_duration_keyboard(action, symbol),
        )
        return

    if data.startswith("featuredur:"):
        await query.answer()

        parts = data.split(":", 3)

        if len(parts) != 4:
            return

        action = parts[1]
        symbol = parts[2]
        duration = parts[3]

        if (
            action not in ("train", "compare")
            or symbol not in CRYPTO
            or duration not in DURATIONS
        ):
            await query.answer("Choix invalide.")
            return

        if action == "train":
            await run_training(query, symbol, duration)
        else:
            await run_comparison(query, symbol, duration)

        return

    if data.startswith("coin:"):
        await query.answer()

        symbol = data.split(":", 1)[1]

        if symbol not in CRYPTO:
            await query.answer("Cryptomonnaie invalide.")
            return

        await query.edit_message_text(
            f"{symbol} : choisis une durée.",
            reply_markup=duration_keyboard(symbol),
        )
        return

    if data.startswith("dur:"):
        parts = data.split(":", 2)

        if len(parts) != 3:
            await query.answer("Choix invalide.")
            return

        symbol = parts[1]
        duration = parts[2]

        if symbol not in CRYPTO or duration not in DURATIONS:
            await query.answer("Choix invalide.")
            return

        await show_prediction(
            update,
            context,
            symbol,
            duration,
        )


# ============================================================
# COMMANDES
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
        "STATISTIQUES\n\n"
        f"Vérifiées : {total}\n"
        f"En attente : {pending}\n"
        f"Concordantes : {correct}\n"
        f"Taux de concordance : {rate:.1f} %"
    )


async def help_command(
    update: Update,
    context: ContextTypes.DEFAULT_TYPE,
):
    await update.message.reply_text(
        "/start : ouvrir le menu\n"
        "/stats : voir les statistiques\n"
        "/help : afficher l'aide\n\n"
        "Bot d'analyse expérimentale. "
        "Aucune transaction n'est exécutée."
    )


# ============================================================
# DÉMARRAGE ET ARRÊT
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
        raise RuntimeError(
            "La variable TOKEN est absente."
        )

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
        CommandHandler("stats", stats_command)
    )

    application.add_handler(
        CommandHandler("help", help_command)
    )

    application.add_handler(
        CallbackQueryHandler(callbacks)
    )

    logger.info("Bot démarré.")

    application.run_polling()


if __name__ == "__main__":
    main()
