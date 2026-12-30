

import os
import asyncio
import logging
import requests

from io import BytesIO
from datetime import datetime, timezone

from PIL import Image, ImageDraw, ImageFont
from telegram import Update, InlineKeyboardButton, InlineKeyboardMarkup
from telegram.ext import (
    Application,
    CommandHandler,
    CallbackQueryHandler,
    ContextTypes
)

# ---------------- CONFIGURATION ----------------

TOKEN = os.getenv("TOKEN")

if not TOKEN:
    raise RuntimeError("La variable TOKEN est absente.")

BINANCE_URL = "https://api.binance.com/api/v3/klines"

PAIRS = {
    "BTC": "BTCUSDT",
    "ETH": "ETHUSDT",
    "SOL": "SOLUSDT",
    "XRP": "XRPUSDT"
}

HORIZONS = {
    "1 minute": "1m",
    "5 minutes": "5m",
    "15 minutes": "15m",
    "30 minutes": "30m",
    "1 heure": "1h",
    "2 heures": "2h",
    "4 heures": "4h",
    "12 heures": "12h",
    "24 heures": "1d",
    "7 jours": "1w"
}

logging.basicConfig(level=logging.INFO)

# ---------------- POLICES ----------------

def get_font(size, bold=False):
    paths = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
        if bold else
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",

        "/usr/share/fonts/truetype/liberation2/LiberationSans-Bold.ttf"
        if bold else
        "/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf"
    ]

    for path in paths:
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            pass

    return ImageFont.load_default()


# ---------------- DONNEES BINANCE ----------------

def get_market_data(pair, interval):

    response = requests.get(
        BINANCE_URL,
        params={
            "symbol": pair,
            "interval": interval,
            "limit": 200
        },
        timeout=20
    )

    response.raise_for_status()
    candles = response.json()

    if not isinstance(candles, list) or len(candles) < 30:
        raise ValueError("Données de marché insuffisantes.")

    return candles


# ---------------- INDICATEURS ----------------

def calculate_ema(values, period):

    multiplier = 2 / (period + 1)
    ema = values[0]

    for value in values[1:]:
        ema = (value * multiplier) + (ema * (1 - multiplier))

    return ema


def calculate_rsi(values, period=14):

    changes = [
        values[i] - values[i - 1]
        for i in range(1, len(values))
    ]

    gains = [max(change, 0) for change in changes]
    losses = [max(-change, 0) for change in changes]

    average_gain = sum(gains[-period:]) / period
    average_loss = sum(losses[-period:]) / period

    if average_loss == 0:
        return 100.0 if average_gain > 0 else 50.0

    rs = average_gain / average_loss
    return 100 - (100 / (1 + rs))


def calculate_analysis(candles):

    closes = [float(candle[4]) for candle in candles]
    volumes = [float(candle[5]) for candle in candles]

    price = closes[-1]
    previous_price = closes[-2]

    ema9 = calculate_ema(closes[-100:], 9)
    ema21 = calculate_ema(closes[-100:], 21)

    rsi = calculate_rsi(closes)

    ema12 = calculate_ema(closes[-100:], 12)
    ema26 = calculate_ema(closes[-100:], 26)

    macd = ema12 - ema26

    # Signal MACD calculé sur une série de valeurs historiques
    macd_values = []

    for index in range(25, len(closes)):
        short_ema = calculate_ema(closes[:index + 1], 12)
        long_ema = calculate_ema(closes[:index + 1], 26)
        macd_values.append(short_ema - long_ema)

    macd_signal = calculate_ema(macd_values[-50:], 9)

    variation = ((price - previous_price) / previous_price) * 100

    score = 0

    if ema9 > ema21:
        score += 1
    else:
        score -= 1

    if macd > macd_signal:
        score += 1
    else:
        score -= 1

    if variation > 0:
        score += 1
    elif variation < 0:
        score -= 1

    # Affichage binaire demandé : aucune catégorie NEUTRE.
    # Ce classement est indicatif, pas une prédiction.
    direction = "UP" if score >= 0 else "DOWN"

    return {
        "price": price,
        "variation": variation,
        "volume": volumes[-1],
        "ema9": ema9,
        "ema21": ema21,
        "rsi": rsi,
        "macd": macd,
        "macd_signal": macd_signal,
        "direction": direction,
        "score": score,
        "timestamp": int(candles[-1][6])
    }


# ---------------- FLECHE GEOMETRIQUE ----------------

def draw_arrow(draw, direction, center_x=550):

    if direction == "UP":

        points = [
            (center_x, 285),
            (center_x - 190, 500),
            (center_x - 95, 500),
            (center_x - 95, 760),
            (center_x + 95, 760),
            (center_x + 95, 500),
            (center_x + 190, 500)
        ]

        accent = (30, 255, 115)
        outline = (190, 255, 210)

    else:

        points = [
            (center_x, 760),
            (center_x - 190, 545),
            (center_x - 95, 545),
            (center_x - 95, 285),
            (center_x + 95, 285),
            (center_x + 95, 545),
            (center_x + 190, 545)
        ]

        accent = (255, 45, 65)
        outline = (255, 190, 195)

    # Halo et contour lumineux
    draw.polygon(
        points,
        fill=(accent[0] // 4, accent[1] // 4, accent[2] // 4)
    )

    draw.line(
        points + [points[0]],
        fill=accent,
        width=24,
        joint="curve"
    )

    draw.polygon(
        points,
        fill=accent,
        outline=outline,
        width=8
    )


# ---------------- CREATION DU PANNEAU ----------------

def create_panel_image(result, pair, horizon):

    width = 1100
    height = 1450

    direction = result["direction"]

    if direction == "UP":
        background = (5, 24, 17)
        accent = (30, 255, 115)
        title = "HAUSSE"
    else:
        background = (30, 7, 12)
        accent = (255, 45, 65)
        title = "BAISSE"

    image = Image.new("RGB", (width, height), background)
    draw = ImageDraw.Draw(image)

    font_small = get_font(25)
    font_medium = get_font(32, True)
    font_large = get_font(76, True)
    font_arrow = get_font(45, True)

    # Bordure extérieure
    draw.rounded_rectangle(
        (25, 25, 1075, 1425),
        radius=35,
        outline=accent,
        width=5
    )

    # En-tête
    draw.text(
        (width // 2, 75),
        "CHATGPT TRADE BOT",
        font=font_medium,
        fill=(245, 245, 245),
        anchor="mm"
    )

    draw.text(
        (width // 2, 135),
        f"{pair}  |  {horizon}",
        font=font_medium,
        fill=accent,
        anchor="mm"
    )

    draw.line(
        (90, 185, 1010, 185),
        fill=accent,
        width=3
    )

    # Grande flèche dessinée
    draw_arrow(draw, direction)

    # HAUSSE / BAISSE
    draw.text(
        (width // 2, 850),
        title,
        font=font_large,
        fill=accent,
        anchor="mm"
    )

    draw.line(
        (90, 925, 1010, 925),
        fill=accent,
        width=3
    )

    # Prix
    draw.text(
        (width // 2, 980),
        "PRIX OBSERVE",
        font=font_small,
        fill=(180, 180, 180),
        anchor="mm"
    )

    draw.text(
        (width // 2, 1030),
        f"{result['price']:,.4f} USDT",
        font=font_medium,
        fill=(255, 255, 255),
        anchor="mm"
    )

    # Indicateurs
    left_x = 110
    right_x = 600

    rows = [
        ("EMA 9", f"{result['ema9']:.4f}"),
        ("EMA 21", f"{result['ema21']:.4f}"),
        ("RSI 14", f"{result['rsi']:.2f}"),
        ("MACD", f"{result['macd']:.5f}"),
        ("SIGNAL MACD", f"{result['macd_signal']:.5f}"),
        ("VARIATION", f"{result['variation']:+.3f}%")
    ]

    y = 1100

    for index, (label, value) in enumerate(rows):

        x = left_x if index % 2 == 0 else right_x
        row_y = y + (index // 2) * 65

        draw.text(
            (x, row_y),
            label,
            font=font_small,
            fill=(170, 170, 170)
        )

        draw.text(
            (x, row_y + 30),
            value,
            font=font_medium,
            fill=(255, 255, 255)
        )

    # Volume
    draw.text(
        (width // 2, 1320),
        f"Volume dernière bougie : {result['volume']:,.2f}",
        font=font_small,
        fill=(190, 190, 190),
        anchor="mm"
    )

    # Date de la dernière bougie
    candle_time = datetime.fromtimestamp(
        result["timestamp"] / 1000,
        timezone.utc
    ).strftime("%d/%m/%Y %H:%M UTC")

    draw.text(
        (width // 2, 1360),
        candle_time,
        font=get_font(20),
        fill=(150, 150, 150),
        anchor="mm"
    )

    draw.text(
        (width // 2, 1395),
        "CLASSEMENT TECHNIQUE INDICATIF - NON PREDICTIF",
        font=get_font(16, True),
        fill=accent,
        anchor="mm"
    )

    output = BytesIO()
    image.save(output, format="PNG")
    output.seek(0)

    return output


# ---------------- MENUS TELEGRAM ----------------

async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):

    keyboard = []

    for crypto in PAIRS:

        keyboard.append([
            InlineKeyboardButton(
                crypto,
                callback_data=f"crypto_{crypto}"
            )
        ])

    await update.message.reply_text(
        "CHATGPT TRADE BOT\n\nChoisis une cryptomonnaie :",
        reply_markup=InlineKeyboardMarkup(keyboard)
    )


async def handle_buttons(update: Update, context: ContextTypes.DEFAULT_TYPE):

    query = update.callback_query
    await query.answer()

    data = query.data

    # Choix crypto
    if data.startswith("crypto_"):

        crypto = data.replace("crypto_", "")
        context.user_data["crypto"] = crypto

        keyboard = []

        for horizon in HORIZONS:

            keyboard.append([
                InlineKeyboardButton(
                    horizon,
                    callback_data=f"time_{horizon}"
                )
            ])

        await query.edit_message_text(
            f"Crypto sélectionnée : {crypto}\n\nChoisis la durée d'observation :",
            reply_markup=InlineKeyboardMarkup(keyboard)
        )

        return

    # Choix durée
    if data.startswith("time_"):

        crypto = context.user_data.get("crypto")

        if crypto not in PAIRS:
            await query.edit_message_text(
                "Sélection invalide. Relance /start."
            )
            return

        horizon = data.replace("time_", "")
        interval = HORIZONS.get(horizon)

        if not interval:
            await query.edit_message_text(
                "Durée invalide. Relance /start."
            )
            return

        await query.edit_message_text(
            f"Analyse des données Binance...\n{crypto} / {horizon}"
        )

        try:

            candles = await asyncio.to_thread(
                get_market_data,
                PAIRS[crypto],
                interval
            )

            result = calculate_analysis(candles)

            image = create_panel_image(
                result,
                PAIRS[crypto],
                horizon
            )

            await query.message.reply_photo(
                photo=image,
                caption=(
                    "Analyse descriptive des dernières données Binance.\n"
                    "La flèche représente un classement technique simplifié, "
                    "pas une prévision du prix."
                )
            )

        except Exception as error:

            logging.exception("Erreur analyse Binance")

            await query.message.reply_text(
                "Impossible de récupérer les données pour le moment. "
                "Réessaie dans quelques instants."
            )


# ---------------- LANCEMENT ----------------

def main():

    app = Application.builder().token(TOKEN).build()

    app.add_handler(CommandHandler("start", start))
    app.add_handler(CallbackQueryHandler(handle_buttons))

    print("CHATGPT TRADE BOT démarré.")

    app.run_polling()


if __name__ == "__main__":
    main()

