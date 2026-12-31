

import os
import io
import json
import time
import sqlite3
import logging
import asyncio

import requests
import numpy as np
import pandas as pd

from PIL import Image, ImageDraw, ImageFont

from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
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


# ==================================================
# CONFIGURATION
# ==================================================

TOKEN = os.getenv("TOKEN")

BINANCE_URL = "https://api.binance.com/api/v3/klines"
DB_PATH = "trade_memory.sqlite3"

logging.basicConfig(
    format="%(asctime)s - %(levelname)s - %(message)s",
    level=logging.INFO,
)

logger = logging.getLogger(__name__)

CRYPTOS = [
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
    "macd_signal",
    "volatility",
    "volume_ratio",
    "bollinger_position",
    "atr_ratio",
    "momentum",
]


# ==================================================
# DATABASE
# ==================================================

def db_connection():
    connection = sqlite3.connect(DB_PATH)
    connection.row_factory = sqlite3.Row
    return connection


def init_database():
    with db_connection() as db:
        db.execute("""
            CREATE TABLE IF NOT EXISTS observations (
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

        db.commit()


def save_observation(
    symbol,
    duration,
    entry_price,
    probability,
    features,
    due_open,
):
    with db_connection() as db:
        db.execute("""
            INSERT INTO observations (
                symbol,
                duration,
                entry_price,
                probability,
                features_json,
                due_open,
                created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?)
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


def save_model_metrics(symbol, duration, accuracy, brier, sample_size):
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


# ==================================================
# MARKET DATA
# ==================================================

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
    candles = response.json()

    if not candles:
        raise ValueError("Aucune donnée reçue.")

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

    df = pd.DataFrame(candles, columns=columns)

    numeric_columns = [
        "open_time",
        "open",
        "high",
        "low",
        "close",
        "volume",
        "close_time",
    ]

    for column in numeric_columns:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    df = df.dropna().reset_index(drop=True)

    # La dernière bougie peut être encore en formation.
    now_ms = int(time.time() * 1000)
    df = df[df["close_time"] < now_ms]

    if len(df) < 300:
        raise ValueError("Pas assez de données historiques.")

    return df.reset_index(drop=True)


# ==================================================
# TECHNICAL FEATURES
# ==================================================

def calculate_rsi(close, period=14):
    delta = close.diff()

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

    return 100 - (100 / (1 + rs))


def build_features(df):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    features = pd.DataFrame(index=df.index)

    features["return_1"] = close.pct_change(1)
    features["return_3"] = close.pct_change(3)
    features["return_12"] = close.pct_change(12)

    ema20 = close.ewm(span=20, adjust=False).mean()
    ema50 = close.ewm(span=50, adjust=False).mean()
    ema200 = close.ewm(span=200, adjust=False).mean()

    features["ema20_gap"] = close / ema20 - 1
    features["ema50_gap"] = close / ema50 - 1
    features["ema200_gap"] = close / ema200 - 1

    features["rsi"] = calculate_rsi(close)

    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()

    macd = ema12 - ema26
    signal = macd.ewm(span=9, adjust=False).mean()

    features["macd"] = macd / close
    features["macd_signal"] = signal / close

    features["volatility"] = (
        close.pct_change().rolling(20).std()
    )

    average_volume = volume.rolling(20).mean()

    features["volume_ratio"] = (
        volume / average_volume.replace(0, np.nan)
    )

    middle = close.rolling(20).mean()
    deviation = close.rolling(20).std()

    upper = middle + 2 * deviation
    lower = middle - 2 * deviation

    features["bollinger_position"] = (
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

    features["atr_ratio"] = atr / close

    features["momentum"] = close / close.shift(10) - 1

    return features.replace(
        [np.inf, -np.inf],
        np.nan,
    )


# ==================================================
# MACHINE LEARNING
# ==================================================

def create_models():
    return [
        make_pipeline(
            StandardScaler(),
            LogisticRegression(
                max_iter=1000,
                class_weight="balanced",
            ),
        ),

        RandomForestClassifier(
            n_estimators=180,
            max_depth=7,
            min_samples_leaf=5,
            random_state=42,
            class_weight="balanced",
            n_jobs=-1,
        ),

        ExtraTreesClassifier(
            n_estimators=180,
            max_depth=7,
            min_samples_leaf=5,
            random_state=42,
            class_weight="balanced",
            n_jobs=-1,
        ),
    ]


def load_persistent_examples(symbol, duration):
    with db_connection() as db:
        rows = db.execute("""
            SELECT features_json, actual_direction
            FROM observations
            WHERE symbol = ?
            AND duration = ?
            AND status = 'verified'
            AND actual_direction IS NOT NULL
            ORDER BY created_at DESC
            LIMIT 1500
        """, (symbol, duration)).fetchall()

    examples = []

    for row in rows:
        try:
            values = json.loads(row["features_json"])

            if all(
                key in values and
                np.isfinite(float(values[key]))
                for key in FEATURES
            ):
                examples.append((
                    [float(values[key]) for key in FEATURES],
                    int(row["actual_direction"]),
                ))

        except (ValueError, TypeError, json.JSONDecodeError):
            continue

    return examples


def predict_market(symbol, duration):
    label, interval, horizon = DURATIONS[duration]

    df = get_candles(symbol, interval)
    features = build_features(df)

    future_close = df["close"].shift(-horizon)

    dataset = features.copy()

    dataset["target"] = (
        future_close > df["close"]
    ).astype(float)

    dataset.loc[future_close.isna(), "target"] = np.nan

    dataset = dataset.dropna().reset_index(drop=True)

    if len(dataset) < 300:
        raise ValueError("Historique insuffisant pour l'analyse.")

    X = dataset[FEATURES].astype(float)
    y = dataset["target"].astype(int)

    if y.nunique() < 2:
        raise ValueError("Données trop uniformes pour entraîner les modèles.")

    # Validation chronologique avec une zone de séparation.
    split = int(len(dataset) * 0.80)
    train_end = max(0, split - horizon)

    accuracy = 0.0
    brier = 0.25
    sample_size = 0

    if train_end >= 150 and len(dataset) - split >= 30:
        X_train = X.iloc[:train_end]
        y_train = y.iloc[:train_end]

        X_test = X.iloc[split:]
        y_test = y.iloc[split:]

        validation_probabilities = []

        for model in create_models():
            model.fit(X_train, y_train)

            probability = model.predict_proba(X_test)[:, 1]
            validation_probabilities.append(probability)

        average_probability = np.mean(
            validation_probabilities,
            axis=0,
        )

        predictions = (average_probability >= 0.5).astype(int)

        accuracy = accuracy_score(y_test, predictions)
        brier = brier_score_loss(y_test, average_probability)
        sample_size = len(y_test)

    # Réentraînement avec les données historiques disponibles.
    X_final = X.copy()
    y_final = y.copy()

    persistent = load_persistent_examples(symbol, duration)

    if persistent:
        memory_X = pd.DataFrame(
            [item[0] for item in persistent],
            columns=FEATURES,
        )

        memory_y = pd.Series(
            [item[1] for item in persistent],
        )

        X_final = pd.concat(
            [X_final, memory_X],
            ignore_index=True,
        )

        y_final = pd.concat(
            [y_final, memory_y],
            ignore_index=True,
        )

    latest_features = features.iloc[-1][FEATURES]

    if latest_features.isna().any():
        raise ValueError("Indicateurs incomplets.")

    current_X = pd.DataFrame(
        [latest_features.values],
        columns=FEATURES,
    )

    probabilities = []

    for model in create_models():
        model.fit(X_final, y_final)

        probabilities.append(
            model.predict_proba(current_X)[0][1]
        )

    probability = float(np.mean(probabilities))

    # Accord entre les modèles : indicateur de dispersion,
    # pas une probabilité de réussite.
    disagreement = float(np.std(probabilities))

    agreement = max(
        0.0,
        min(100.0, (1 - disagreement * 2) * 100),
    )

    if probability >= 0.53:
        arrow = "UP"
        trend = "Tendance estimée à la hausse"
    elif probability <= 0.47:
        arrow = "DOWN"
        trend = "Tendance estimée à la baisse"
    else:
        arrow = "NEUTRAL"
        trend = "Tendance incertaine"

    current_price = float(df.iloc[-1]["close"])

    interval_ms = INTERVAL_MS[interval]

    # Ouverture de la bougie correspondant à l'horizon.
    due_open = (
        int(df.iloc[-1]["open_time"]) +
        interval_ms * horizon
    )

    save_observation(
        symbol,
        duration,
        current_price,
        probability,
        latest_features.to_dict(),
        due_open,
    )

    if sample_size:
        save_model_metrics(
            symbol,
            duration,
            accuracy,
            brier,
            sample_size,
        )

    return {
        "arrow": arrow,
        "trend": trend,
        "probability": probability * 100,
        "agreement": agreement,
        "accuracy": accuracy * 100,
        "brier": brier,
        "sample_size": sample_size,
        "price": current_price,
        "label": label,
    }


# ==================================================
# PERSISTENT VERIFICATION
# ==================================================

def verify_pending_observations():
    now_ms = int(time.time() * 1000)

    with db_connection() as db:
        rows = db.execute("""
            SELECT *
            FROM observations
            WHERE status = 'pending'
            AND due_open <= ?
            LIMIT 100
        """, (now_ms,)).fetchall()

    verified = 0

    for row in rows:
        try:
            duration = row["duration"]
            symbol = row["symbol"]

            interval = DURATIONS[duration][1]
            interval_ms = INTERVAL_MS[interval]

            response = requests.get(
                BINANCE_URL,
                params={
                    "symbol": symbol + "USDT",
                    "interval": interval,
                    "startTime": row["due_open"],
                    "endTime": row["due_open"] + interval_ms,
                    "limit": 2,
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

            actual_price = float(candle[4])

            # La bougie doit être terminée avant validation.
            if int(candle[6]) >= now_ms:
                continue

            entry_price = float(row["entry_price"])

            if actual_price > entry_price:
                actual_direction = 1
            elif actual_price < entry_price:
                actual_direction = 0
            else:
                # Mouvement nul : on ne classe pas le résultat.
                with db_connection() as db:
                    db.execute("""
                        UPDATE observations
                        SET status = 'neutral',
                            actual_price = ?,
                            verified_at = ?
                        WHERE id = ?
                    """, (
                        actual_price,
                        int(time.time()),
                        row["id"],
                    ))
                    db.commit()

                continue

            with db_connection() as db:
                db.execute("""
                    UPDATE observations
                    SET status = 'verified',
                        actual_price = ?,
                        actual_direction = ?,
                        verified_at = ?
                    WHERE id = ?
                """, (
                    actual_price,
                    actual_direction,
                    int(time.time()),
                    row["id"],
                ))

                db.commit()

            verified += 1

        except Exception as error:
            logger.warning(
                "Erreur de vérification : %s",
                error,
            )

    return verified


def get_statistics():
    with db_connection() as db:
        total = db.execute("""
            SELECT COUNT(*)
            FROM observations
            WHERE status = 'verified'
        """).fetchone()[0]

        correct = db.execute("""
            SELECT COUNT(*)
            FROM observations
            WHERE status = 'verified'
            AND (
                (probability >= 0.5 AND actual_direction = 1)
                OR
                (probability < 0.5 AND actual_direction = 0)
            )
        """).fetchone()[0]

        pending = db.execute("""
            SELECT COUNT(*)
            FROM observations
            WHERE status = 'pending'
        """).fetchone()[0]

        neutral = db.execute("""
            SELECT COUNT(*)
            FROM observations
            WHERE status = 'neutral'
        """).fetchone()[0]

    accuracy = (correct / total * 100) if total else 0

    return {
        "total": total,
        "correct": correct,
        "pending": pending,
        "neutral": neutral,
        "accuracy": accuracy,
    }


# ==================================================
# BIG ARROW IMAGE
# ==================================================

def load_font(size):
    font_paths = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation2/LiberationSans-Bold.ttf",
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    ]

    for path in font_paths:
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            continue

    return ImageFont.load_default()


def create_arrow_image(direction):
    width = 900
    height = 650

    image = Image.new(
        "RGB",
        (width, height),
        (12, 17, 25),
    )

    draw = ImageDraw.Draw(image)

    if direction == "UP":
        color = (0, 235, 120)
        points = [
            (450, 55),
            (790, 390),
            (605, 390),
            (605, 590),
            (295, 590),
            (295, 390),
            (110, 390),
        ]
        title = "HAUSSE"

    elif direction == "DOWN":
        color = (255, 65, 75)
        points = [
            (295, 60),
            (605, 60),
            (605, 260),
            (790, 260),
            (450, 595),
            (110, 260),
            (295, 260),
        ]
        title = "BAISSE"

    else:
        color = (180, 190, 205)
        points = [
            (110, 235),
            (590, 235),
            (590, 145),
            (790, 325),
            (590, 505),
            (590, 415),
            (110, 415),
        ]
        title = "INCERTAIN"

    draw.rounded_rectangle(
        (25, 25, 875, 625),
        radius=45,
        outline=(45, 55, 70),
        width=4,
    )

    draw.polygon(
        points,
        fill=color,
    )

    font = load_font(48)

    bbox = draw.textbbox((0, 0), title, font=font)

    text_width = bbox[2] - bbox[0]

    draw.text(
        ((width - text_width) / 2, 565),
        title,
        fill=(235, 240, 250),
        font=font,
    )

    output = io.BytesIO()

    image.save(
        output,
        format="PNG",
        optimize=True,
    )

    output.seek(0)

    return output


# ==================================================
# TELEGRAM INTERFACE
# ==================================================

def crypto_keyboard():
    buttons = []

    for i in range(0, len(CRYPTOS), 3):
        row = [
            InlineKeyboardButton(
                crypto,
                callback_data=f"crypto:{crypto}",
            )
            for crypto in CRYPTOS[i:i + 3]
        ]

        buttons.append(row)

    return InlineKeyboardMarkup(buttons)


def duration_keyboard():
    buttons = []

    items = list(DURATIONS.items())

    for i in range(0, len(items), 2):
        row = []

        for key, value in items[i:i + 2]:
            row.append(
                InlineKeyboardButton(
                    value[0],
                    callback_data=f"duration:{key}",
                )
            )

        buttons.append(row)

    buttons.append([
        InlineKeyboardButton(
            "⬅️ Changer de crypto",
            callback_data="back:crypto",
        )
    ])

    return InlineKeyboardMarkup(buttons)


def panel_keyboard():
    return InlineKeyboardMarkup([
        [
            InlineKeyboardButton(
                "🔄 Nouvelle analyse",
                callback_data="back:crypto",
            )
        ],
        [
            InlineKeyboardButton(
                "📊 Statistiques",
                callback_data="stats",
            ),
            InlineKeyboardButton(
                "♻️ Réinitialiser",
                callback_data="reset",
            )
        ],
    ])


async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    context.user_data.clear()

    await update.message.reply_text(
        "📊 ANALYSE CRYPTO IA\n\n"
        "Choisis une cryptomonnaie :",
        reply_markup=crypto_keyboard(),
    )


async def show_statistics(update: Update):
    stats = get_statistics()

    text = (
        "📊 STATISTIQUES\n\n"
        f"Analyses vérifiées : {stats['total']}\n"
        f"Estimations correctes : {stats['correct']}\n"
        f"Taux historique : {stats['accuracy']:.1f}%\n"
        f"En attente : {stats['pending']}\n"
        f"Mouvements neutres : {stats['neutral']}\n\n"
        "Ces statistiques décrivent les résultats passés "
        "du modèle. Elles ne garantissent pas les résultats futurs."
    )

    await update.callback_query.message.reply_text(
        text,
        reply_markup=panel_keyboard(),
    )


async def show_prediction(update, context, symbol, duration):
    query = update.callback_query

    await query.edit_message_text(
        "🧠 Analyse des données en cours...\n"
        "Entraînement des modèles et comparaison des résultats."
    )

    try:
        result = await asyncio.to_thread(
            predict_market,
            symbol,
            duration,
        )

        image = create_arrow_image(result["arrow"])

        if result["arrow"] == "UP":
            direction_text = "ESTIMATION : HAUSSE"
        elif result["arrow"] == "DOWN":
            direction_text = "ESTIMATION : BAISSE"
        else:
            direction_text = "ESTIMATION : INCERTAINE"

        caption = (
            f"📊 {symbol}/USDT\n"
            f"⏱️ Horizon : {result['label']}\n\n"
            f"{direction_text}\n\n"
            f"Probabilité estimée : "
            f"{result['probability']:.1f}%\n"
            f"Accord entre modèles : "
            f"{result['agreement']:.1f}%\n\n"
            f"Validation historique : "
            f"{result['accuracy']:.1f}%\n"
            f"Score Brier : {result['brier']:.3f}\n"
            f"Échantillon de validation : "
            f"{result['sample_size']}\n\n"
            "🧠 Analyse expérimentale\n"
            "Les résultats sont des estimations statistiques, "
            "pas des garanties."
        )

        await query.message.reply_photo(
            photo=image,
            caption=caption,
            reply_markup=panel_keyboard(),
        )

    except Exception as error:
        logger.exception("Erreur pendant l'analyse")

        await query.message.reply_text(
            "⚠️ Analyse indisponible.\n\n"
            "Cause possible : données insuffisantes, "
            "problème de connexion ou modèle indisponible.\n\n"
            f"Détail : {str(error)[:250]}",
            reply_markup=panel_keyboard(),
        )


async def callback_handler(
    update: Update,
    context: ContextTypes.DEFAULT_TYPE,
):
    query = update.callback_query
    await query.answer()

    data = query.data

    if data == "back:crypto":
        context.user_data.clear()

        await query.edit_message_text(
            "📊 Choisis une cryptomonnaie :",
            reply_markup=crypto_keyboard(),
        )

        return

    if data == "reset":
        context.user_data.clear()

        await query.edit_message_text(
            "♻️ Interface réinitialisée.\n\n"
            "Choisis une cryptomonnaie :",
            reply_markup=crypto_keyboard(),
        )

        return

    if data == "stats":
        await asyncio.to_thread(
            verify_pending_observations
        )

        await show_statistics(update)
        return

    if data.startswith("crypto:"):
        symbol = data.split(":", 1)[1]

        if symbol not in CRYPTOS:
            return

        context.user_data["symbol"] = symbol

        await query.edit_message_text(
            f"📊 Crypto sélectionnée : {symbol}\n\n"
            "Choisis maintenant l'horizon de l'analyse :",
            reply_markup=duration_keyboard(),
        )

        return

    if data.startswith("duration:"):
        duration = data.split(":", 1)[1]

        if duration not in DURATIONS:
            return

        symbol = context.user_data.get("symbol")

        if not symbol:
            await query.edit_message_text(
                "Choisis d'abord une cryptomonnaie.",
                reply_markup=crypto_keyboard(),
            )
            return

        await show_prediction(
            update,
            context,
            symbol,
            duration,
        )


# ==================================================
# COMMANDS
# ==================================================

async def stats_command(
    update: Update,
    context: ContextTypes.DEFAULT_TYPE,
):
    await asyncio.to_thread(
        verify_pending_observations
    )

    stats = get_statistics()

    await update.message.reply_text(
        "📊 STATISTIQUES\n\n"
        f"Analyses vérifiées : {stats['total']}\n"
        f"Estimations correctes : {stats['correct']}\n"
        f"Taux historique : {stats['accuracy']:.1f}%\n"
        f"En attente : {stats['pending']}\n"
        f"Mouvements neutres : {stats['neutral']}\n\n"
        "Les performances passées ne prédisent pas "
        "les performances futures."
    )


async def help_command(
    update: Update,
    context: ContextTypes.DEFAULT_TYPE,
):
    await update.message.reply_text(
        "Commandes disponibles :\n\n"
        "/start - Ouvrir le menu\n"
        "/stats - Voir les statistiques\n"
        "/help - Aide"
    )


# ==================================================
# MAIN
# ==================================================

def main():
    if not TOKEN:
        raise RuntimeError(
            "La variable d'environnement TOKEN est absente."
        )

    init_database()

    application = (
        Application.builder()
        .token(TOKEN)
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
        CallbackQueryHandler(callback_handler)
    )

    logger.info("Bot démarré.")

    application.run_polling()


if __name__ == "__main__":
    main()
