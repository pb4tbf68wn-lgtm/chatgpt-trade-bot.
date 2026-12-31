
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

    for col in ["
