

import os
import io
import asyncio
import logging
import requests
import pandas as pd

from PIL import Image, ImageDraw, ImageFont
from telegram import Update, InlineKeyboardButton, InlineKeyboardMarkup
from telegram.ext import (
    Application,
    CommandHandler,
    CallbackQueryHandler,
    ContextTypes
)

# ==================================================
# CONFIGURATION
# ==================================================

TOKEN = os.getenv("TOKEN")

if not TOKEN:
    raise RuntimeError("La variable TOKEN est absente.")

BINANCE_URL = "https://api.binance.com/api/v3"

CRYPTOS = {
    "BTC": "BTCUSDT",
    "ETH": "ETHUSDT",
    "SOL": "SOLUSDT",
    "XRP": "XRPUSDT"
}

DURATIONS = {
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

logging.basicConfig(
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    level=logging.INFO
)

# ==================================================
# OUTILS GRAPHIQUES
# ==================================================

def get_font(size, bold=False):
    paths = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
        if bold else
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "arialbd.ttf" if bold else "arial.ttf"
    ]

    for path in paths:
        try:
            return ImageFont.truetype(path, size)
        except Exception:
            pass

    return ImageFont.load_default()


def draw_centered(draw, text, y, font, fill, width=1100):
    box = draw.textbbox((0, 0), str(text), font=font)
    x = (width - (box[2] - box[0])) // 2
    draw.text((x, y), str(text), font=font, fill=fill)


def draw_big_arrow(draw, direction):
    green = (0, 255, 145)
    red = (255, 55, 75)

    color = green if direction == "UP" else red

    # Cadre de la flèche
    draw.rounded_rectangle(
        (235, 475, 865, 1030),
        radius=45,
        fill=(13, 23, 36),
        outline=color,
        width=5
    )

    # Forme géométrique de la flèche
    if direction == "UP":
        points = [
            (550, 535),
            (790, 775),
            (660, 775),
            (660, 960),
            (440, 960),
            (440, 775),
            (310, 775)
        ]
    else:
        points = [
            (440, 545),
            (660, 545),
            (660, 730),
            (790, 730),
            (550, 970),
            (310, 730),
            (440, 730)
        ]

    # Ombre et contour
    shadow = [(x + 9, y + 9) for x, y in points]
    draw.polygon(shadow, fill=(20, 20, 25))

    draw.polygon(points, fill=color)

    # Reflet intérieur
    if direction == "UP":
        inner = [
            (550, 570),
            (740, 760),
            (620, 760),
            (620, 920),
            (480, 920),
            (480, 760),
            (360, 760)
        ]
    else:
        inner = [
            (480, 575),
            (620, 575),
            (620, 710),
            (740, 710),
            (550, 900),
            (360, 710),
            (480, 710)
        ]

    draw.polygon(inner, fill=(255, 255, 255, 35))


# ==================================================
# DONNÉES BINANCE
# ==================================================

def get_market_data(symbol, interval):
    response = requests.get(
        f"{BINANCE_URL}/klines",
        params={
            "symbol": symbol,
            "interval": interval,
            "limit": 150
        },
        timeout=15
    )

    response.raise_for_status()
    data = response.json()

    df = pd.DataFrame(data, columns=[
        "time", "open", "high", "low", "close",
        "volume", "close_time", "quote_volume",
        "trades", "taker_buy_base",
        "taker_buy_quote", "ignore"
    ])

    for column in ["open", "high", "low", "close", "volume"]:
        df[column] = pd.to_numeric(df[column])

    return df


def get_ticker(symbol):
    response = requests.get(
        f"{BINANCE_URL}/ticker/24hr",
        params={"symbol": symbol},
        timeout=15
    )

    response.raise_for_status()
    return response.json()


# ==================================================
# INDICATEURS TECHNIQUES
# ==================================================

def calculate_indicators(df):
    close = df["close"]

    df["EMA9"] = close.ewm(span=9, adjust=False).mean()
    df["EMA21"] = close.ewm(span=21, adjust=False).mean()

    delta = close.diff()

    gains = delta.clip(lower=0)
    losses = -delta.clip(upper=0)

    average_gain = gains.ewm(
        alpha=1 / 14,
        adjust=False
    ).mean()

    average_loss = losses.ewm(
        alpha=1 / 14,
        adjust=False
    ).mean()

    rs = average_gain / average_loss.replace(0, 1e-10)

    df["RSI"] = 100 - (100 / (1 + rs))

    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()

    df["MACD"] = ema12 - ema26
    df["SIGNAL"] = df["MACD"].ewm(
        span=9,
        adjust=False
    ).mean()

    return df


def classify_trend(df):
    last = df.iloc[-1]

    score = 0

    if last["EMA9"] > last["EMA21"]:
        score += 1
    else:
        score -= 1

    if last["MACD"] > last["SIGNAL"]:
        score += 1
    else:
        score -= 1

    if last["RSI"] >= 50:
        score += 1
    else:
        score -= 1

    return "UP" if score >= 0 else "DOWN", score


# ==================================================
# CRÉATION DU PANNEAU
# ==================================================

def create_panel(crypto, duration, df, ticker):
    width, height = 1100, 1450

    image = Image.new(
        "RGB",
        (width, height),
        (7, 12, 23)
    )

    draw = ImageDraw.Draw(image)

    last = df.iloc[-1]

    price = float(last["close"])
    change = float(ticker["priceChangePercent"])
    volume = float(last["volume"])
    rsi = float(last["RSI"])
    ema9 = float(last["EMA9"])
    ema21 = float(last["EMA21"])
    macd = float(last["MACD"])
    signal = float(last["SIGNAL"])

    direction, score = classify_trend(df)

    green = (0, 255, 145)
    red = (255, 65, 80)
    white = (245, 248, 255)
    grey = (145, 160, 180)

    color = green if direction == "UP" else red

    # En-tête
    draw_centered(
        draw,
        "CHATGPT TRADE BOT",
        45,
        get_font(48, True),
        white
    )

    draw_centered(
        draw,
        "MARKET ANALYSIS PANEL",
        110,
        get_font(22, True),
        grey
    )

    draw.line(
        (100, 165, 1000, 165),
        fill=(45, 60, 80),
        width=3
    )

    # Crypto et durée
    draw_centered(
        draw,
        crypto,
        205,
        get_font(65, True),
        white
    )

    draw_centered(
        draw,
        duration,
        290,
        get_font(30, True),
        grey
    )

    # Prix
    draw_centered(
        draw,
        f"{price:,.4f} USDT",
        365,
        get_font(53, True),
        white
    )

    change_text = f"24H : {change:+.2f}%"

    draw_centered(
        draw,
        change_text,
        430,
        get_font(27, True),
        green if change >= 0 else red
    )

    # Grande flèche
    draw_big_arrow(draw, direction)

    # Libellé de lecture
    label = (
        "MOMENTUM HAUSSIER"
        if direction == "UP"
        else "MOMENTUM BAISSIER"
    )

    draw_centered(
        draw,
        label,
        1060,
        get_font(31, True),
        color
    )

    # Indicateurs
    draw.rounded_rectangle(
        (85, 1120, 1015, 1350),
        radius=28,
        fill=(14, 23, 38),
        outline=(45, 60, 80),
        width=3
    )

    draw.text(
        (125, 1150),
        f"RSI 14 : {rsi:.2f}",
        font=get_font(25, True),
        fill=white
    )

    draw.text(
        (580, 1150),
        f"EMA 9 : {ema9:.4f}",
        font=get_font(23),
        fill=white
    )

    draw.text(
        (125, 1210),
        f"MACD : {macd:.5f}",
        font=get_font(23),
        fill=white
    )

    draw.text(
        (580, 1210),
        f"EMA 21 : {ema21:.4f}",
        font=get_font(23),
        fill=white
    )

    draw.text(
        (125, 1270),
        f"Signal MACD : {signal:.5f}",
        font=get_font(23),
        fill=grey
    )

    draw.text(
        (580, 1270),
        f"Volume : {volume:,.2f}",
        font=get_font(23),
        fill=grey
    )

    draw_centered(
        draw,
        "Lecture technique descriptive - pas une prediction",
        1380,
        get_font(17),
        grey
    )

    output = io.BytesIO()

    image.save(output, format="PNG")
    output.seek(0)

    return output, direction, score, price, change


# ==================================================
# GÉNÉRATION COMPLÈTE
# ==================================================

def generate_panel(crypto, duration):
    symbol = CRYPTOS[crypto]
    interval = DURATIONS[duration]

    df = get_market_data(symbol, interval)
    ticker = get_ticker(symbol)

    df = calculate_indicators(df)

    return create_panel(
        crypto,
        duration,
        df,
        ticker
    )


# ==================================================
# MENUS TELEGRAM
# ==================================================

def get_keyboard(crypto, duration):
    keyboard = []

    keyboard.append([
        InlineKeyboardButton(
            f"₿ {crypto}",
            callback_data="crypto_menu"
        ),
        InlineKeyboardButton(
            f"⏱ {duration}",
            callback_data="duration_menu"
        )
    ])

    keyboard.append([
        InlineKeyboardButton(
            "🔄 Actualiser le panneau",
            callback_data="refresh"
        )
    ])

    return InlineKeyboardMarkup(keyboard)


def crypto_keyboard():
    keyboard = []

    row = []

    for crypto in CRYPTOS:
        row.append(
            InlineKeyboardButton(
                crypto,
                callback_data=f"crypto_{crypto}"
            )
        )

    keyboard.append(row)

    return InlineKeyboardMarkup(keyboard)


def duration_keyboard():
    keyboard = []

    items = list(DURATIONS.keys())

    for i in range(0, len(items), 2):
        row = []

        for duration in items[i:i + 2]:
            row.append(
                InlineKeyboardButton(
                    duration,
                    callback_data=f"duration_{duration}"
                )
            )

        keyboard.append(row)

    return InlineKeyboardMarkup(keyboard)


# ==================================================
# ENVOI DIRECT DU PANNEAU
# ==================================================

async def send_panel(chat_id, context, crypto, duration):
    try:
        panel, direction, score, price, change = (
            await asyncio.to_thread(
                generate_panel,
                crypto,
                duration
            )
        )

        caption = (
            f"📊 {crypto} / {duration}\n"
            f"💰 Prix : {price:,.4f} USDT\n"
            f"📈 Variation 24h : {change:+.2f}%\n"
            f"🔎 Score indicatif : {score:+d}/3\n\n"
            "Lecture technique descriptive, "
            "sans recommandation d'achat ou de vente."
        )

        await context.bot.send_photo(
            chat_id=chat_id,
            photo=panel,
            caption=caption,
            reply_markup=get_keyboard(
                crypto,
                duration
            )
        )

    except Exception as error:
        logging.exception("Erreur de génération du panneau")

        await context.bot.send_message(
            chat_id=chat_id,
            text=(
                "❌ Impossible de générer le panneau.\n"
                f"Erreur : {error}"
            )
        )


# ==================================================
# COMMANDES
# ==================================================

async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    context.user_data["crypto"] = "BTC"
    context.user_data["duration"] = "5 minutes"

    await update.message.reply_text(
        "🚀 Bienvenue sur CHATGPT TRADE BOT\n\n"
        "Choisis une crypto et une durée pour afficher "
        "son panneau d'analyse technique."
    )

    await send_panel(
        update.effective_chat.id,
        context,
        "BTC",
        "5 minutes"
    )


async def menu(update: Update, context: ContextTypes.DEFAULT_TYPE):
    crypto = context.user_data.get("crypto", "BTC")
    duration = context.user_data.get("duration", "5 minutes")

    await send_panel(
        update.effective_chat.id,
        context,
        crypto,
        duration
    )


# ==================================================
# GESTION DES BOUTONS
# ==================================================

async def button_handler(
    update: Update,
    context: ContextTypes.DEFAULT_TYPE
):
    query = update.callback_query
    await query.answer()

    data = query.data

    crypto = context.user_data.get("crypto", "BTC")
    duration = context.user_data.get("duration", "5 minutes")

    if data == "crypto_menu":
        await query.message.reply_text(
            "Choisis une crypto :",
            reply_markup=crypto_keyboard()
        )
        return

    if data == "duration_menu":
        await query.message.reply_text(
            "Choisis une durée :",
            reply_markup=duration_keyboard()
        )
        return

    if data.startswith("crypto_"):
        crypto = data.replace("crypto_", "")
        context.user_data["crypto"] = crypto

    elif data.startswith("duration_"):
        duration = data.replace("duration_", "")
        context.user_data["duration"] = duration

    elif data == "refresh":
        pass

    else:
        return

    await send_panel(
        query.message.chat_id,
        context,
        crypto,
        duration
    )


# ==================================================
# LANCEMENT
# ==================================================

def main():
    app = Application.builder().token(TOKEN).build()

    app.add_handler(CommandHandler("start", start))
    app.add_handler(CommandHandler("menu", menu))

    app.add_handler(
        CallbackQueryHandler(button_handler)
    )

    print("CHATGPT TRADE BOT démarre...")

    app.run_polling()


if __name__ == "__main__":
    main()
