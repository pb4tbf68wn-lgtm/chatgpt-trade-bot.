

import os
import json
import time
import sqlite3
import logging
import asyncio
from io import BytesIO

import requests
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.patches import Rectangle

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
    InputMediaPhoto,
)
from telegram.error import BadRequest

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

LABEL_VERSION = 2
CHART_REFRESH_SECONDS = 5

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
                verified_at INTEGER,
                label_version INTEGER DEFAULT 1
            )
        """)

        columns = {
            row["name"]
            for row in db.execute(
                "PRAGMA table_info(predictions)"
            ).fetchall()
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
            ON predictions(
                symbol,
                duration,
                status,
                label_version
            )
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
    clean_features = {
        key: float(value)
        for key, value in features.items()
    }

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
                created_at,
                label_version
            )
            VALUES (?, ?, ?, ?, ?, ?, 'pending', ?, ?)
        """, (
            symbol,
            duration,
            float(entry_price),
            float(probability),
            json.dumps(clean_features),
            int(due_open),
            int(time.time()),
            LABEL_VERSION,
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
            AND label_version = ?
            ORDER BY verified_at DESC
            LIMIT 2000
        """, (
            symbol,
            duration,
            LABEL_VERSION,
        )).fetchall()

    examples = []

    for row in rows:
        try:
            features = json.loads(row["features_json"])

            if set(features.keys()) != set(FEATURE_COLUMNS):
                continue

            values = [
                float(features[column])
                for column in FEATURE_COLUMNS
            ]

            if not np.all(np.isfinite(values)):
                continue

            examples.append((
                dict(zip(FEATURE_COLUMNS, values)),
                int(row["actual_direction"]),
            ))

        except Exception:
            continue

    return examples


def save_model_history(
    symbol,
    duration,
    accuracy,
    brier,
    sample_size,
):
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
        "open",
        "high",
        "low",
        "close",
        "volume",
        "open_time",
        "close_time",
    ]

    for column in numeric_columns:
        df[column] = pd.to_numeric(
            df[column],
            errors="coerce",
        )

    df = df.dropna().reset_index(drop=True)

    now_ms = int(time.time() * 1000)

    df = df[
        df["close_time"] < now_ms
    ].copy()

    if len(df) < 150:
        raise ValueError(
            "Historique insuffisant après filtrage."
        )

    return df.reset_index(drop=True)


# ============================================================
# GRAPHIQUE EN DIRECT
# ============================================================

def get_live_chart_data(symbol):
    response = requests.get(
        BINANCE_URL,
        params={
            "symbol": symbol + "USDT",
            "interval": "1m",
            "limit": 100,
        },
        timeout=15,
    )

    response.raise_for_status()
    raw = response.json()

    if not isinstance(raw, list) or len(raw) < 10:
        raise ValueError("Données du graphique indisponibles.")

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

    df = pd.DataFrame(raw, columns=columns)

    for column in [
        "open_time",
        "open",
        "high",
        "low",
        "close",
        "volume",
        "close_time",
    ]:
        df[column] = pd.to_numeric(
            df[column],
            errors="coerce",
        )

    df = df.dropna()

    # On garde les bougies terminées.
    now_ms = int(time.time() * 1000)

    df = df[
        df["close_time"] < now_ms
    ].copy()

    if df.empty:
        raise ValueError("Aucune bougie clôturée disponible.")

    df["date"] = pd.to_datetime(
        df["open_time"],
        unit="ms",
    )

    return df.reset_index(drop=True)


def create_live_chart(symbol):
    df = get_live_chart_data(symbol)

    fig, (ax, volume_ax) = plt.subplots(
        2,
        1,
        figsize=(12, 7),
        gridspec_kw={
            "height_ratios": [4, 1],
        },
        sharex=True,
    )

    fig.patch.set_facecolor("#111827")

    for axis in [ax, volume_ax]:
        axis.set_facecolor("#111827")
        axis.tick_params(colors="white")
        axis.grid(
            True,
            alpha=0.15,
            color="white",
        )

        for spine in axis.spines.values():
            spine.set_color("#374151")

    # Bougies japonaises.
    for index, candle in df.iterrows():
        open_price = float(candle["open"])
        close_price = float(candle["close"])
        high_price = float(candle["high"])
        low_price = float(candle["low"])

        bullish = close_price >= open_price

        color = "#22c55e" if bullish else "#ef4444"

        ax.plot(
            [index, index],
            [low_price, high_price],
            color=color,
            linewidth=1,
        )

        body_bottom = min(open_price, close_price)
        body_height = abs(close_price - open_price)

        if body_height == 0:
            body_height = max(
                abs(open_price) * 0.00005,
                0.00000001,
            )

        rectangle = Rectangle(
            (index - 0.3, body_bottom),
            0.6,
            body_height,
            facecolor=color,
            edgecolor=color,
            linewidth=0.7,
        )

        ax.add_patch(rectangle)

        volume_ax.bar(
            index,
            float(candle["volume"]),
            color=color,
            width=0.65,
        )

    latest = float(df["close"].iloc[-1])
    first = float(df["close"].iloc[0])

    change = (
        (latest / first) - 1
    ) * 100

    change_color = (
        "#22c55e" if change >= 0 else "#ef4444"
    )

    ax.axhline(
        latest,
        color="#facc15",
        linestyle="--",
        linewidth=0.8,
        alpha=0.8,
    )

    ax.set_title(
        f"{symbol}/USDT  |  {latest:.8g} USDT",
        color="white",
        fontsize=15,
        pad=15,
    )

    ax.text(
        0.99,
        0.94,
        f"{change:+.2f} % sur le graphique",
        transform=ax.transAxes,
        ha="right",
        color=change_color,
        fontsize=10,
    )

    ax.set_ylabel(
        "Prix",
        color="white",
    )

    volume_ax.set_ylabel(
        "Volume",
        color="white",
    )

    volume_ax.set_xlabel(
        "Heure",
        color="white",
    )

    tick_positions = np.linspace(
        0,
        len(df) - 1,
        min(8, len(df)),
        dtype=int,
    )

    tick_labels = [
        df["date"].iloc[position].strftime("%H:%M")
        for position in tick_positions
    ]

    volume_ax.set_xticks(tick_positions)
    volume_ax.set_xticklabels(
        tick_labels,
        rotation=25,
        color="white",
    )

    ax.set_xlim(-1, len(df))
    ax.set_ylabel("Prix USDT", color="white")

    fig.tight_layout()

    buffer = BytesIO()

    fig.savefig(
        buffer,
        format="png",
        dpi=110,
        facecolor=fig.get_facecolor(),
        bbox_inches="tight",
    )

    plt.close(fig)

    buffer.seek(0)
    buffer.name = f"{symbol}_graphique.png"

    return buffer


def chart_keyboard():
    return InlineKeyboardMarkup([
        [
            InlineKeyboardButton(
                "🔄 Changer de crypto",
                callback_data="chart_change",
            )
        ],
        [
            InlineKeyboardButton(
                "⏹ Arrêter le direct",
                callback_data="chart_stop",
            )
        ],
    ])


async def stop_chart_task(chat_id, application):
    tasks = application.bot_data.setdefault(
        "chart_tasks",
        {},
    )

    task = tasks.pop(chat_id, None)

    if task and not task.done():
        task.cancel()


async def live_chart_loop(
    application,
    chat_id,
    message_id,
    symbol,
):
    while True:
        await asyncio.sleep(CHART_REFRESH_SECONDS)

        try:
            buffer = await asyncio.to_thread(
                create_live_chart,
                symbol,
            )

            media = InputMediaPhoto(
                media=buffer,
                caption=(
                    f"📊 {symbol}/USDT — Graphique en direct\n"
                    f"Actualisation toutes les "
                    f"{CHART_REFRESH_SECONDS} secondes"
                ),
            )

            await application.bot.edit_message_media(
                chat_id=chat_id,
                message_id=message_id,
                media=media,
                reply_markup=chart_keyboard(),
            )

        except asyncio.CancelledError:
            raise

        except BadRequest as error:
            if "message is not modified" in str(error).lower():
                continue

            logger.warning(
                "Modification du graphique impossible : %s",
                error,
            )

            if "message to edit not found" in str(error).lower():
                break

        except Exception:
            logger.exception(
                "Erreur d'actualisation du graphique %s",
                symbol,
            )


async def start_live_chart(
    update,
    context,
    symbol,
):
    query = update.callback_query
    chat_id = query.message.chat_id

    await stop_chart_task(
        chat_id,
        context.application,
    )

    await query.answer(
        "Chargement du graphique..."
    )

    try:
        buffer = await asyncio.to_thread(
            create_live_chart,
            symbol,
        )

        message = await query.message.reply_photo(
            photo=buffer,
            caption=(
                f"📊 {symbol}/USDT — Graphique en direct\n"
                f"Actualisation toutes les "
                f"{CHART_REFRESH_SECONDS} secondes"
            ),
            reply_markup=chart_keyboard(),
        )

        task = context.application.create_task(
            live_chart_loop(
                context.application,
                chat_id,
                message.message_id,
                symbol,
            )
        )

        context.application.bot_data.setdefault(
            "chart_tasks",
            {},
        )[chat_id] = task

    except Exception:
        logger.exception(
            "Impossible de créer le graphique."
        )

        await query.message.reply_text(
            "Impossible de charger ce graphique pour le moment.",
            reply_markup=main_keyboard(),
        )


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

    ema12 = close.ewm(
        span=12,
        adjust=False,
    ).mean()

    ema26 = close.ewm(
        span=26,
        adjust=False,
    ).mean()

    macd = ema12 - ema26

    macd_signal = macd.ewm(
        span=9,
        adjust=False,
    ).mean()

    data["macd"] = macd / close
    data["macd_signal"] = macd_signal / close
    data["macd_hist"] = (
        macd - macd_signal
    ) / close

    middle = close.rolling(20).mean()
    std = close.rolling(20).std()

    upper = middle + 2 * std
    lower = middle - 2 * std

    width = (
        upper - lower
    ).replace(0, np.nan)

    data["bb_position"] = (
        close - lower
    ) / width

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
# DATASET : DIRECTION SUR TOUTE LA DURÉE
# ============================================================

def build_dataset(df, horizon):
    features = build_features(df)
    close = features["close"]

    future_returns = []

    for step in range(1, horizon + 1):
        previous_close = close.shift(-(step - 1))
        next_close = close.shift(-step)

        future_returns.append(
            next_close / previous_close - 1
        )

    future_moves = pd.concat(
        future_returns,
        axis=1,
    )

    complete_path = future_moves.notna().all(axis=1)

    bullish_count = (
        future_moves > 0
    ).sum(axis=1)

    bearish_count = (
        future_moves < 0
    ).sum(axis=1)

    features["target"] = np.where(
        bullish_count > bearish_count,
        1.0,
        np.where(
            bearish_count > bullish_count,
            0.0,
            np.nan,
        ),
    )

    features.loc[
        ~complete_path,
        "target",
    ] = np.nan

    features = features.dropna(
        subset=FEATURE_COLUMNS + ["target"]
    ).reset_index(drop=True)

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


def predict_up_probability(model, X):
    probabilities = model.predict_proba(X)[0]
    classes = list(model.classes_)

    if 1 not in classes:
        return 0.0

    return float(
        probabilities[classes.index(1)]
    )


def calculate_market_regime(df):
    close = df["close"]

    ema20 = close.ewm(
        span=20,
        adjust=False,
    ).mean().iloc[-1]

    ema50 = close.ewm(
        span=50,
        adjust=False,
    ).mean().iloc[-1]

    change = close.pct_change(20).iloc[-1]

    if (
        close.iloc[-1] > ema20 > ema50
        and change > 0.002
    ):
        return "HAUSSIER"

    if (
        close.iloc[-1] < ema20 < ema50
        and change < -0.002
    ):
        return "BAISSIER"

    return "STABLE / INCERTAIN"


# ============================================================
# ENTRAÎNEMENT ET PRÉDICTION
# ============================================================

def train_and_predict(symbol, duration):
    interval, horizon = DURATIONS[duration]

    df = get_candles(symbol, interval)

    X, y, dataset = build_dataset(
        df,
        horizon,
    )

    if len(X) < 250:
        raise ValueError(
            "Historique insuffisant pour entraîner les modèles."
        )

    if y.nunique() < 2:
        raise ValueError(
            "Les données ne contiennent pas assez de "
            "variations pour apprendre les deux directions."
        )

    split = int(len(X) * 0.80)
    train_end = split - horizon

    if train_end < 150 or len(X) - split < 30:
        raise ValueError(
            "Pas assez de données pour valider le modèle."
        )

    X_train = X.iloc[:train_end]
    y_train = y.iloc[:train_end]

    X_test = X.iloc[split:]
    y_test = y.iloc[split:]

    if y_train.nunique() < 2:
        raise ValueError(
            "Échantillon d'entraînement insuffisant."
        )

    models = create_models()
    test_predictions = []

    for model in models.values():
        model.fit(X_train, y_train)

        probabilities = model.predict_proba(X_test)
        classes = list(model.classes_)

        if 1 in classes:
            up_index = classes.index(1)
            up_probabilities = probabilities[:, up_index]
        else:
            up_probabilities = np.zeros(len(X_test))

        test_predictions.append(up_probabilities)

    ensemble_test = np.mean(
        np.array(test_predictions),
        axis=0,
    )

    test_classes = (
        ensemble_test >= 0.5
    ).astype(int)

    accuracy = accuracy_score(
        y_test,
        test_classes,
    )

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

    # Apprentissage persistant.
    X_final = X.copy()
    y_final = y.copy()

    memory = get_verified_examples(
        symbol,
        duration,
    )

    if memory:
        memory_X = pd.DataFrame(
            [item[0] for item in memory],
            columns=FEATURE_COLUMNS,
        )

        memory_y = pd.Series(
            [item[1] for item in memory],
            dtype=int,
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

    if y_final.nunique() < 2:
        raise ValueError(
            "Pas assez de classes pour effectuer la prédiction."
        )

    latest_features = (
        build_features(df)
        .dropna(subset=FEATURE_COLUMNS)
        .iloc[-1]
    )

    current_X = pd.DataFrame(
        [latest_features[FEATURE_COLUMNS].to_dict()],
        columns=FEATURE_COLUMNS,
    ).astype(float)

    current_predictions = []

    for model in models.values():
        model.fit(X_final, y_final)

        probability = predict_up_probability(
            model,
            current_X,
        )

        current_predictions.append(probability)

    probability = float(
        np.mean(current_predictions)
    )

    votes_up = sum(
        p >= 0.5
        for p in current_predictions
    )

    agreement = max(
        votes_up,
        len(current_predictions) - votes_up,
    ) / len(current_predictions)

    regime = calculate_market_regime(df)

    entry_price = float(
        df["close"].iloc[-1]
    )

    last_open = int(
        df["open_time"].iloc[-1]
    )

    due_open = (
        last_open + INTERVAL_MS[interval]
    )

    current_features = {
        column: float(latest_features[column])
        for column in FEATURE_COLUMNS
    }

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
# VÉRIFICATION DES PRÉDICTIONS
# ============================================================

def verify_pending_observations():
    now_ms = int(time.time() * 1000)

    with db_connection() as db:
        rows = db.execute("""
            SELECT *
            FROM predictions
            WHERE status = 'pending'
            AND label_version = ?
            AND due_open <= ?
            LIMIT 100
        """, (
            LABEL_VERSION,
            now_ms,
        )).fetchall()

    for row in rows:
        try:
            interval, horizon = DURATIONS[
                row["duration"]
            ]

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

            if not isinstance(candles, list):
                continue

            if len(candles) < horizon:
                continue

            candles = candles[:horizon]

            if int(candles[0][0]) != int(row["due_open"]):
                continue

            if int(candles[-1][6]) >= now_ms:
                continue

            entry_price = float(row["entry_price"])
            previous_close = entry_price

            bullish_count = 0
            bearish_count = 0

            for candle in candles:
                candle_close = float(candle[4])

                if candle_close > previous_close:
                    bullish_count += 1
                elif candle_close < previous_close:
                    bearish_count += 1

                previous_close = candle_close

            actual_direction = int(
                bullish_count > bearish_count
            )

            actual_price = float(
                candles[-1][4]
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
                    AND label_version = ?
                """, (
                    actual_price,
                    actual_direction,
                    int(time.time()),
                    row["id"],
                    LABEL_VERSION,
                ))

                db.commit()

            logger.info(
                "Période vérifiée : %s %s | "
                "Bougies positives : %s | "
                "Bougies négatives : %s",
                row["symbol"],
                row["duration"],
                bullish_count,
                bearish_count,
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
# STATISTIQUES
# ============================================================

def get_statistics():
    with db_connection() as db:
        total = db.execute("""
            SELECT COUNT(*) AS n
            FROM predictions
            WHERE status = 'verified'
            AND label_version = ?
        """, (LABEL_VERSION,)).fetchone()["n"]

        correct = db.execute("""
            SELECT COUNT(*) AS n
            FROM predictions
            WHERE status = 'verified'
            AND label_version = ?
            AND (
                (probability >= 0.5 AND actual_direction = 1)
                OR
                (probability < 0.5 AND actual_direction = 0)
            )
        """, (LABEL_VERSION,)).fetchone()["n"]

        pending = db.execute("""
            SELECT COUNT(*) AS n
            FROM predictions
            WHERE status = 'pending'
            AND label_version = ?
        """, (LABEL_VERSION,)).fetchone()["n"]

    accuracy = (
        correct / total * 100
        if total
        else 0
    )

    return total, correct, pending, accuracy


# ============================================================
# INTERFACE TELEGRAM
# ============================================================

def main_keyboard():
    return InlineKeyboardMarkup([
        [
            InlineKeyboardButton(
                "🤖 Analyse IA",
                callback_data="analyse_menu",
            )
        ],
        [
            InlineKeyboardButton(
                "📊 Graphique en direct",
                callback_data="chart_menu",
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
    ])


def crypto_keyboard(mode="prediction"):
    buttons = []

    prefix = (
        "coin:" if mode == "prediction"
        else "chart_coin:"
    )

    for i in range(0, len(CRYPTO), 2):
        row = [
            InlineKeyboardButton(
                CRYPTO[i],
                callback_data=f"{prefix}{CRYPTO[i]}",
            )
        ]

        if i + 1 < len(CRYPTO):
            row.append(
                InlineKeyboardButton(
                    CRYPTO[i + 1],
                    callback_data=f"{prefix}{CRYPTO[i + 1]}",
                )
            )

        buttons.append(row)

    buttons.append([
        InlineKeyboardButton(
            "Retour au menu",
            callback_data="menu",
        )
    ])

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
            callback_data="analyse_menu",
        )
    ])

    return InlineKeyboardMarkup(buttons)


def panel_keyboard():
    return InlineKeyboardMarkup([
        [
            InlineKeyboardButton(
                "Nouvelle analyse",
                callback_data="analyse_menu",
            )
        ],
        [
            InlineKeyboardButton(
                "Menu principal",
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
    ])


# ============================================================
# COMMANDES TELEGRAM
# ============================================================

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
        "Les résultats sont calculés sur la direction "
        "majoritaire des bougies de chaque période.\n\n"
        "Les statistiques passées ne garantissent "
        "pas les résultats futurs.",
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
# AFFICHAGE DE LA PRÉDICTION
# ============================================================

async def show_prediction(
    update,
    context,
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
        agreement = result["agreement"]

        if probability >= 0.55 and agreement >= 0.75:
            arrow = "⬆️"

        elif probability <= 0.45 and agreement >= 0.75:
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
            "%s %s | probabilité %.4f | "
            "accord %.2f | validation %.2f",
            symbol,
            duration,
            probability,
            agreement,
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

async def callbacks(update, context):
    query = update.callback_query
    data = query.data

    # Menu principal.
    if data == "menu":
        await query.answer()

        await query.edit_message_text(
            "Choisis une fonctionnalité :",
            reply_markup=main_keyboard(),
        )
        return

    # Menu de sélection pour l'IA.
    if data == "analyse_menu":
        await query.answer()

        await query.edit_message_text(
            "Choisis une cryptomonnaie pour l'analyse IA :",
            reply_markup=crypto_keyboard("prediction"),
        )
        return

    # Menu de sélection du graphique.
    if data == "chart_menu":
        await query.answer()

        await query.edit_message_text(
            "📊 Choisis la crypto dont tu veux voir "
            "le graphique en direct :",
            reply_markup=crypto_keyboard("chart"),
        )
        return

    # Sélection d'une crypto pour le graphique.
    if data.startswith("chart_coin:"):
        symbol = data.split(":", 1)[1]

        if symbol not in CRYPTO:
            await query.answer("Crypto invalide.")
            return

        await start_live_chart(
            update,
            context,
            symbol,
        )
        return

    # Changer de crypto depuis le graphique.
    if data == "chart_change":
        chat_id = query.message.chat_id

        await stop_chart_task(
            chat_id,
            context.application,
        )

        await query.answer()

        await query.edit_message_caption(
            caption="📊 Choisis une autre cryptomonnaie :",
            reply_markup=crypto_keyboard("chart"),
        )
        return

    # Arrêter l'actualisation.
    if data == "chart_stop":
        chat_id = query.message.chat_id

        await stop_chart_task(
            chat_id,
            context.application,
        )

        await query.answer("Actualisation arrêtée.")

        await query.edit_message_caption(
            caption="⏹ Graphique arrêté.",
            reply_markup=InlineKeyboardMarkup([
                [
                    InlineKeyboardButton(
                        "📊 Choisir une autre crypto",
                        callback_data="chart_change",
                    )
                ],
                [
                    InlineKeyboardButton(
                        "Menu principal",
                        callback_data="menu",
                    )
                ],
            ]),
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

    # Sélection crypto pour prédiction.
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

    # Sélection de durée.
    if data.startswith("dur:"):
        parts = data.split(":", 2)

        if len(parts) != 3:
            await query.answer("Choix invalide.")
            return

        symbol = parts[1]
        duration = parts[2]

        if (
            symbol not in CRYPTO
            or duration not in DURATIONS
        ):
            await query.answer("Choix invalide.")
            return

        await show_prediction(
            update,
            context,
            symbol,
            duration,
        )


# ============================================================
# COMMANDES SUPPLÉMENTAIRES
# ============================================================

async def stats_command(update, context):
    total, correct, pending, accuracy = get_statistics()

    await update.message.reply_text(
        "STATISTIQUES\n\n"
        f"Vérifiées : {total}\n"
        f"En attente : {pending}\n"
        f"Concordantes : {correct}\n"
        f"Taux de concordance : {accuracy:.1f} %\n\n"
        "Résultats historiques uniquement."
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
# DÉMARRAGE ET ARRÊT
# ============================================================

async def post_init(application):
    application.bot_data["chart_tasks"] = {}

    application.bot_data["verification_task"] = (
        application.create_task(
            verification_loop(application)
        )
    )


async def post_shutdown(application):
    verification_task = application.bot_data.get(
        "verification_task"
    )

    if verification_task:
        verification_task.cancel()

        try:
            await verification_task
        except asyncio.CancelledError:
            pass

    chart_tasks = application.bot_data.get(
        "chart_tasks",
        {},
    )

    for task in list(chart_tasks.values()):
        task.cancel()

    for task in list(chart_tasks.values()):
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

    logger.info("Bot d'analyse démarré.")

    application.run_polling()


if __name__ == "__main__":
    main()
