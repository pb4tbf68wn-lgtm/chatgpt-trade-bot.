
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


# ============================================================
# CONFIGURATION
# ============================================================

TOKEN = os.getenv("TOKEN")
BINANCE_URL = "https://api.binance.com/api/v3/klines"
DB_PATH = os.getenv("DB_PATH", "trade_memory.sqlite3")

LABEL_VERSION = 11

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
    "5m": ("1m", 5),
    "15m": ("1m", 15),
    "30m": ("1m", 30),
    "1h": ("5m", 12),
    "2h": ("5m", 24),
    "4h": ("5m", 48),
    "12h": ("15m", 48),
    "24h": ("1h", 24),
    "7 jours": ("1h", 168),
}

MIN_MOVE = {
    "1m": 0.12,
    "5m": 0.22,
    "15m": 0.32,
    "30m": 0.45,
    "1h": 0.60,
    "2h": 0.80,
    "4h": 1.10,
    "12h": 1.60,
    "24h": 2.20,
    "7 jours": 4.20,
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
    "return_1", "return_3", "return_5", "return_12", "return_24",
    "ema_gap_9", "ema_gap_20", "ema_gap_50", "ema_gap_100",
    "rsi", "macd", "macd_signal", "macd_hist",
    "bb_position", "bb_width",
    "atr_ratio", "volatility_10", "volatility_20",
    "volume_ratio",
    "momentum_10", "momentum_20", "momentum_50",
    "slope_10", "slope_20", "slope_50",
    "curvature_20",
    "dist_high_20", "dist_low_20",
    "higher_highs", "lower_lows",
    "price_position_range",
    "regime_score", "trend_strength",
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
                verified_at INTEGER,
                label_version INTEGER DEFAULT 1
            )
        """)

        columns = {
            row["name"]
            for row in db.execute("PRAGMA table_info(predictions)").fetchall()
        }

        if "label_version" not in columns:
            db.execute("""
                ALTER TABLE predictions
                ADD COLUMN label_version INTEGER DEFAULT 1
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

        db.execute("""
            CREATE INDEX IF NOT EXISTS idx_verified_memory
            ON predictions(symbol, duration, status, label_version)
        """)

        db.commit()


def save_prediction(symbol, duration, entry_price, probability, features, due_open):
    clean_features = {k: float(v) for k, v in features.items()}

    with db_connection() as db:
        db.execute("""
            INSERT INTO predictions (
                symbol, duration, entry_price, probability,
                features_json, due_open, status, created_at, label_version
            ) VALUES (?, ?, ?, ?, ?, ?, 'pending', ?, ?)
        """, (
            symbol, duration, float(entry_price), float(probability),
            json.dumps(clean_features), int(due_open),
            int(time.time()), LABEL_VERSION,
        ))
        db.commit()


def get_verified_examples(symbol, duration):
    with db_connection() as db:
        rows = db.execute("""
            SELECT features_json, actual_direction
            FROM predictions
            WHERE symbol = ? AND duration = ?
            AND status = 'verified'
            AND actual_direction IS NOT NULL
            AND label_version = ?
            ORDER BY verified_at DESC
            LIMIT 2000
        """, (symbol, duration, LABEL_VERSION)).fetchall()

    examples = []
    for row in rows:
        try:
            features = json.loads(row["features_json"])
            if set(features.keys()) != set(FEATURE_COLUMNS):
                continue
            values = [float(features[c]) for c in FEATURE_COLUMNS]
            if not np.all(np.isfinite(values)):
                continue
            examples.append((
                dict(zip(FEATURE_COLUMNS, values)),
                int(row["actual_direction"]),
            ))
        except Exception:
            continue
    return examples


def save_model_history(symbol, duration, accuracy, brier, sample_size):
    with db_connection() as db:
        db.execute("""
            INSERT INTO model_history (
                symbol, duration, accuracy, brier, sample_size, created_at
            ) VALUES (?, ?, ?, ?, ?, ?)
        """, (symbol, duration, float(accuracy), float(brier),
              int(sample_size), int(time.time())))
        db.commit()


# ============================================================
# BINANCE DATA
# ============================================================

def get_candles(symbol, interval, limit=1000):
    response = requests.get(
        BINANCE_URL,
        params={"symbol": symbol + "USDT", "interval": interval, "limit": limit},
        timeout=20,
    )
    response.raise_for_status()
    data = response.json()

    if not isinstance(data, list) or len(data) < 100:
        raise ValueError("Pas assez de données disponibles.")

    columns = [
        "open_time", "open", "high", "low", "close", "volume",
        "close_time", "quote_volume", "trades",
        "taker_buy_base", "taker_buy_quote", "ignore",
    ]
    df = pd.DataFrame(data, columns=columns)

    for col in ["open", "high", "low", "close", "volume", "open_time", "close_time"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna().reset_index(drop=True)
    now_ms = int(time.time() * 1000)
    df = df[df["close_time"] < now_ms].copy()

    if len(df) < 100:
        raise ValueError("Historique insuffisant après filtrage.")

    return df.reset_index(drop=True)


# ============================================================
# INDICATEURS
# ============================================================

def calculate_rsi(close, period=14):
    delta = close.diff()
    gains = delta.clip(lower=0)
    losses = -delta.clip(upper=0)
    avg_gain = gains.ewm(alpha=1/period, adjust=False).mean()
    avg_loss = losses.ewm(alpha=1/period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def linear_slope(series, window):
    if len(series) < window:
        return np.nan
    y = series.iloc[-window:].values
    x = np.arange(window)
    slope = np.polyfit(x, y, 1)[0]
    return slope / series.iloc[-1]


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
        ema = close.ewm(span=period, adjust=False).mean()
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

    prev_close = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(14).mean()
    data["atr_ratio"] = atr / close

    returns = close.pct_change()
    data["volatility_10"] = returns.rolling(10).std()
    data["volatility_20"] = returns.rolling(20).std()
    avg_vol = volume.rolling(20).mean()
    data["volume_ratio"] = volume / avg_vol.replace(0, np.nan)

    data["momentum_10"] = close / close.shift(10) - 1
    data["momentum_20"] = close / close.shift(20) - 1
    data["momentum_50"] = close / close.shift(50) - 1

    data["slope_10"] = close.rolling(10).apply(
        lambda x: linear_slope(pd.Series(x), 10), raw=False
    )
    data["slope_20"] = close.rolling(20).apply(
        lambda x: linear_slope(pd.Series(x), 20), raw=False
    )
    data["slope_50"] = close.rolling(50).apply(
        lambda x: linear_slope(pd.Series(x), 50), raw=False
    )
    data["curvature_20"] = data["slope_10"] - data["slope_20"]

    high_20 = high.rolling(20).max()
    low_20 = low.rolling(20).min()
    data["dist_high_20"] = (close - high_20) / close
    data["dist_low_20"] = (close - low_20) / close
    data["price_position_range"] = (close - low_20) / (high_20 - low_20).replace(0, np.nan)

    data["higher_highs"] = (high > high.shift(1)).rolling(10).mean()
    data["lower_lows"] = (low < low.shift(1)).rolling(10).mean()

    ema20 = close.ewm(span=20, adjust=False).mean()
    ema50 = close.ewm(span=50, adjust=False).mean()
    data["regime_score"] = np.where(
        (close > ema20) & (ema20 > ema50), 1.0,
        np.where((close < ema20) & (ema20 < ema50), -1.0, 0.0)
    )
    data["trend_strength"] = (ema20 - ema50) / close

    data = data.replace([np.inf, -np.inf], np.nan)
    return data


# ============================================================
# DATASET
# ============================================================

def build_dataset(df, horizon, duration):
    features = build_features(df)
    close = features["close"]

    features["future_close"] = close.shift(-horizon)
    complete = features["future_close"].notna()

    move_pct = (features["future_close"] / close - 1) * 100
    min_move = MIN_MOVE.get(duration, 0.35)

    features["target"] = np.where(
        move_pct > min_move, 1.0,
        np.where(move_pct < -min_move, 0.0, np.nan)
    )
    features.loc[~complete, "target"] = np.nan

    features = features.dropna(subset=FEATURE_COLUMNS + ["target"]).reset_index(drop=True)

    X = features[FEATURE_COLUMNS].astype(float)
    y = features["target"].astype(int)
    return X, y, features


# ============================================================
# MODÈLES
# ============================================================

def create_models():
    return {
        "logistic": make_pipeline(
            StandardScaler(),
            LogisticRegression(
                max_iter=1000,
                class_weight="balanced",
                C=1.0,
                random_state=42,
            ),
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=400,
            max_depth=12,
            min_samples_leaf=3,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        ),
        "extra_trees": ExtraTreesClassifier(
            n_estimators=400,
            max_depth=12,
            min_samples_leaf=3,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        ),
        "gradient_boosting": HistGradientBoostingClassifier(
            max_iter=250,
            learning_rate=0.04,
            max_leaf_nodes=25,
            l2_regularization=0.3,
            random_state=42,
        ),
    }


def predict_up_probability(model, X):
    proba = model.predict_proba(X)[0]
    classes = list(model.classes_)
    if 1 not in classes:
        return 0.0
    return float(proba[classes.index(1)])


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


# ============================================================
# ENTRAÎNEMENT ET PRÉDICTION
# ============================================================

def train_and_predict(symbol, duration):
    interval, horizon = DURATIONS[duration]
    df = get_candles(symbol, interval)

    X, y, _ = build_dataset(df, horizon, duration)

    if len(X) < 60:
        raise ValueError(f"Pas assez de données après filtrage ({len(X)}).")
    if y.nunique() < 2:
        raise ValueError("Pas assez de mouvements significatifs dans les deux sens.")

    split = int(len(X) * 0.75)
    train_end = max(split - max(horizon, 3), int(len(X) * 0.4))
    if train_end < 30 or len(X) - split < 5:
        raise ValueError("Pas assez de données pour valider le modèle.")

    X_train, y_train = X.iloc[:train_end], y.iloc[:train_end]
    X_test, y_test = X.iloc[split:], y.iloc[split:]

    if y_train.nunique() < 2:
        raise ValueError("Échantillon d'entraînement insuffisant.")

    models = create_models()
    test_preds = []

    for model in models.values():
        model.fit(X_train, y_train)
        proba = model.predict_proba(X_test)
        classes = list(model.classes_)
        if 1 in classes:
            idx = classes.index(1)
            test_preds.append(proba[:, idx])
        else:
            test_preds.append(np.zeros(len(X_test)))

    ensemble_test = np.mean(test_preds, axis=0)
    test_classes = (ensemble_test >= 0.5).astype(int)
    accuracy = accuracy_score(y_test, test_classes)
    brier = brier_score_loss(y_test, ensemble_test)

    save_model_history(symbol, duration, accuracy, brier, len(y_test))

    # Apprentissage final + mémoire
    X_final = X.copy()
    y_final = y.copy()

    memory = get_verified_examples(symbol, duration)
    if memory:
        mem_X = pd.DataFrame([item[0] for item in memory], columns=FEATURE_COLUMNS)
        mem_y = pd.Series([item[1] for item in memory], dtype=int)
        X_final = pd.concat([X_final, mem_X], ignore_index=True)
        y_final = pd.concat([y_final, mem_y], ignore_index=True)

    if len(X_final) > 5000:
        X_final = X_final.iloc[-5000:]
        y_final = y_final.iloc[-5000:]

    if y_final.nunique() < 2:
        raise ValueError("Pas assez de classes pour la prédiction.")

    latest = build_features(df).dropna(subset=FEATURE_COLUMNS).iloc[-1]
    current_X = pd.DataFrame([latest[FEATURE_COLUMNS].to_dict()], columns=FEATURE_COLUMNS).astype(float)

    current_preds = []
    for model in models.values():
        model.fit(X_final, y_final)
        current_preds.append(predict_up_probability(model, current_X))

    probability = float(np.mean(current_preds))
    votes_up = sum(p >= 0.5 for p in current_preds)
    agreement = max(votes_up, len(current_preds) - votes_up) / len(current_preds)

    regime = calculate_market_regime(df)
    entry_price = float(df["close"].iloc[-1])
    last_open = int(df["open_time"].iloc[-1])
    due_open = last_open + INTERVAL_MS[interval]

    current_features = {c: float(latest[c]) for c in FEATURE_COLUMNS}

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
        "horizon": horizon,
        "interval": interval,
    }


# ============================================================
# VÉRIFICATION
# ============================================================

def verify_pending_observations():
    now_ms = int(time.time() * 1000)

    with db_connection() as db:
        rows = db.execute("""
            SELECT * FROM predictions
            WHERE status = 'pending'
            AND label_version = ?
            AND due_open <= ?
            LIMIT 100
        """, (LABEL_VERSION, now_ms)).fetchall()

    for row in rows:
        try:
            interval, horizon = DURATIONS[row["duration"]]
            response = requests.get(
                BINANCE_URL,
                params={
                    "symbol": row["symbol"] + "USDT",
                    "interval": interval,
                    "startTime": int(row["due_open"]),
                    "limit": horizon,
                },
                timeout=20,
            )
            response.raise_for_status()
            candles = response.json()

            if not isinstance(candles, list) or len(candles) < horizon:
                continue
            candles = candles[:horizon]
            if int(candles[0][0]) != int(row["due_open"]):
                continue
            if int(candles[-1][6]) >= now_ms:
                continue

            entry_price = float(row["entry_price"])
            actual_price = float(candles[-1][4])
            move_pct = (actual_price / entry_price - 1) * 100
            min_move = MIN_MOVE.get(row["duration"], 0.35)

            if move_pct > min_move:
                actual_direction = 1
            elif move_pct < -min_move:
                actual_direction = 0
            else:
                continue

            with db_connection() as db:
                db.execute("""
                    UPDATE predictions
                    SET status = 'verified',
                        actual_price = ?,
                        actual_direction = ?,
                        verified_at = ?
                    WHERE id = ? AND status = 'pending' AND label_version = ?
                """, (actual_price, actual_direction, int(time.time()),
                      row["id"], LABEL_VERSION))
                db.commit()

            logger.info(
                "Vérifié : %s %s | Final: %.4f | Move: %.2f%% | %s",
                row["symbol"], row["duration"], actual_price, move_pct,
                "HAUSSE" if actual_direction else "BAISSE",
            )
        except Exception as e:
            logger.warning("Erreur vérification : %s", e)


async def verification_loop(application):
    while True:
        try:
            await asyncio.to_thread(verify_pending_observations)
        except Exception:
            logger.exception("Erreur boucle vérification")
        await asyncio.sleep(60)


# ============================================================
# STATISTIQUES
# ============================================================

def get_statistics():
    with db_connection() as db:
        total = db.execute("""
            SELECT COUNT(*) AS n FROM predictions
            WHERE status = 'verified' AND label_version = ?
        """, (LABEL_VERSION,)).fetchone()["n"]

        correct = db.execute("""
            SELECT COUNT(*) AS n FROM predictions
            WHERE status = 'verified' AND label_version = ?
            AND ((probability >= 0.5 AND actual_direction = 1)
                 OR (probability < 0.5 AND actual_direction = 0))
        """, (LABEL_VERSION,)).fetchone()["n"]

        pending = db.execute("""
            SELECT COUNT(*) AS n FROM predictions
            WHERE status = 'pending' AND label_version = ?
        """, (LABEL_VERSION,)).fetchone()["n"]

    accuracy = (correct / total * 100) if total else 0
    return total, correct, pending, accuracy


# ============================================================
# INTERFACE TELEGRAM
# ============================================================

def main_keyboard():
    return InlineKeyboardMarkup([
        [InlineKeyboardButton("🤖 Analyse IA", callback_data="analyse_menu")],
        [
            InlineKeyboardButton("Statistiques", callback_data="stats"),
            InlineKeyboardButton("Réinitialiser", callback_data="reset"),
        ],
    ])


def crypto_keyboard():
    buttons = []
    for i in range(0, len(CRYPTO), 2):
        row = [InlineKeyboardButton(CRYPTO[i], callback_data=f"coin:{CRYPTO[i]}")]
        if i + 1 < len(CRYPTO):
            row.append(InlineKeyboardButton(CRYPTO[i + 1], callback_data=f"coin:{CRYPTO[i + 1]}"))
        buttons.append(row)
    buttons.append([InlineKeyboardButton("Retour au menu", callback_data="menu")])
    return InlineKeyboardMarkup(buttons)


def duration_keyboard(symbol):
    buttons = [[InlineKeyboardButton(d, callback_data=f"dur:{symbol}:{d}")] for d in DURATIONS]
    buttons.append([InlineKeyboardButton("Retour", callback_data="analyse_menu")])
    return InlineKeyboardMarkup(buttons)


def panel_keyboard():
    return InlineKeyboardMarkup([
        [InlineKeyboardButton("Nouvelle analyse", callback_data="analyse_menu")],
        [InlineKeyboardButton("Menu principal", callback_data="menu")],
        [
            InlineKeyboardButton("Statistiques", callback_data="stats"),
            InlineKeyboardButton("Réinitialiser", callback_data="reset"),
        ],
    ])


async def start(update, context):
    await update.message.reply_text(
        "Bienvenue ! Choisis une fonctionnalité :",
        reply_markup=main_keyboard(),
    )


async def show_stats(update, context):
    query = update.callback_query
    total, correct, pending, accuracy = get_statistics()
    await query.edit_message_text(
        "STATISTIQUES\n\n"
        f"Prédictions vérifiées : {total}\n"
        f"Prédictions en attente : {pending}\n"
        f"Résultats concordants : {correct}\n"
        f"Taux de concordance : {accuracy:.1f} %\n\n"
        "Mouvements significatifs uniquement.\n\n"
        "Les statistiques passées ne garantissent pas les résultats futurs.",
        reply_markup=panel_keyboard(),
    )


async def reset_memory(update, context):
    query = update.callback_query
    with db_connection() as db:
        db.execute("DELETE FROM predictions")
        db.execute("DELETE FROM model_history")
        db.commit()
    await query.edit_message_text(
        "Mémoire réinitialisée.",
        reply_markup=panel_keyboard(),
    )


# ============================================================
# AFFICHAGE VISUEL (TEXTE STYLE NÉON)
# ============================================================

async def show_prediction(update, context, symbol, duration):
    query = update.callback_query
    await query.answer()

    try:
        result = await asyncio.to_thread(train_and_predict, symbol, duration)
        probability = result["probability"]

        is_up = probability >= 0.5
        direction = "HAUSSE" if is_up else "BAISSE"
        arrow = "⬆️" if is_up else "⬇️"

        message = (
            f"<b>🤖 TRADE BOT</b>\n"
            f"<code>{symbol} | {duration}</code>\n\n"
            f"{arrow} <b>{direction}</b>\n"
            f"<i>LECTURE DU MARCHÉ</i>\n\n"
            f"━━━━━━━━━━━━━━━━━━\n"
            f"💰 <b>Prix :</b> <code>{result['price']:,.2f} USDT</code>\n"
            f"📊 <b>Probabilité :</b> <code>{probability:.1%}</code>\n"
            f"📈 <b>Régime :</b> <code>{result['regime']}</code>\n"
            f"━━━━━━━━━━━━━━━━━━\n\n"
            f"<b>ANALYSE TECHNIQUE</b>\n"
            f"RSI : <code>{result['features'].get('rsi', 0):.1f}</code>\n"
            f"MACD : <code>{result['features'].get('macd', 0)*10000:.2f}</code>\n"
            f"EMA 9 : <code>{result['features'].get('ema_gap_9', 0)*100:.2f}%</code>\n"
            f"Volatilité : <code>{result['features'].get('volatility_20', 0)*100:.2f}%</code>\n\n"
            f"<i>Données Binance • Lecture descriptive</i>"
        )

        save_prediction(
            symbol=symbol,
            duration=duration,
            entry_price=result["price"],
            probability=probability,
            features=result["features"],
            due_open=result["due_open"],
        )

        await query.message.reply_text(
            message,
            parse_mode="HTML",
            reply_markup=panel_keyboard(),
        )

        logger.info(
            "%s %s | proba %.4f | accord %.2f",
            symbol, duration, probability, result["agreement"],
        )

    except Exception as e:
        logger.exception("Erreur de prédiction : %s", e)
        await query.message.reply_text(
            "Impossible de réaliser l'analyse pour le moment.\nRéessaie dans quelques instants.",
            reply_markup=panel_keyboard(),
        )


# ============================================================
# CALLBACKS
# ============================================================

async def callbacks(update, context):
    query = update.callback_query
    data = query.data

    if data == "menu":
        await query.answer()
        await query.edit_message_text(
            "Choisis une fonctionnalité :",
            reply_markup=main_keyboard(),
        )
        return

    if data == "analyse_menu":
        await query.answer()
        await query.edit_message_text(
            "Choisis une cryptomonnaie pour l'analyse IA :",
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

    if data.startswith("coin:"):
        await query.answer()
        symbol = data.split(":", 1)[1]
        if symbol not in CRYPTO:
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
        symbol, duration = parts[1], parts[2]
        if symbol not in CRYPTO or duration not in DURATIONS:
            await query.answer("Choix invalide.")
            return
        await show_prediction(update, context, symbol, duration)
        return

    await query.answer("Commande inconnue.")


async def stats_command(update, context):
    total, correct, pending, accuracy = get_statistics()
    await update.message.reply_text(
        "STATISTIQUES\n\n"
        f"Vérifiées : {total}\n"
        f"En attente : {pending}\n"
        f"Concordantes : {correct}\n"
        f"Taux de concordance : {accuracy:.1f} %\n\n"
        "Résultats historiques (mouvements significatifs)."
    )


async def help_command(update, context):
    await update.message.reply_text(
        "/start : ouvrir le menu\n"
        "/stats : voir les statistiques\n"
        "/help : afficher l'aide\n\n"
        "Bot d'analyse expérimentale des marchés.\n"
        "Aucune transaction n'est exécutée."
    )


# ============================================================
# DÉMARRAGE
# ============================================================

async def post_init(application):
    application.bot_data["verification_task"] = application.create_task(
        verification_loop(application)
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
    application.add_handler(CommandHandler("stats", stats_command))
    application.add_handler(CommandHandler("help", help_command))
    application.add_handler(CallbackQueryHandler(callbacks))

    logger.info("Bot d'analyse démarré.")
    application.run_polling()


if __name__ == "__main__":
    main()
