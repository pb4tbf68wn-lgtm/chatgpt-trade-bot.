

import os
import io
import asyncio
import requests
import pandas as pd

from datetime import datetime
from PIL import Image, ImageDraw, ImageFont

from telegram import Update, InlineKeyboardButton, InlineKeyboardMarkup
from telegram.ext import (
    Application,
    CommandHandler,
    CallbackQueryHandler,
    ContextTypes
)

# =====================================================
# CONFIGURATION
# =====================================================

TOKEN = os.getenv("TOKEN")

if not TOKEN:
    raise RuntimeError("La variable TOKEN est manquante.")

BINANCE = "https://api.binance.com/api/v3"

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

COMPARE_INTERVALS = [
    ("5m", "5 MIN"),
    ("15m", "15 MIN"),
    ("1h", "1 HEURE"),
    ("4h", "4 HEURES"),
    ("1d", "1 JOUR")
]

BG = (5, 9, 19)
CARD = (14, 23, 40)
WHITE = (239, 245, 255)
MUTED = (137, 153, 177)
GREEN = (0, 255, 135)
RED = (255, 55, 75)
BLUE = (55, 145, 255)
PURPLE = (165, 105, 255)


# =====================================================
# OUTILS GRAPHIQUES
# =====================================================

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
        if os.path.exists(path):
            return ImageFont.truetype(path, size)

    return ImageFont.load_default()


def rounded(draw, coords, radius=20, fill=CARD, outline=None, width=1):
    draw.rounded_rectangle(
        coords,
        radius=radius,
        fill=fill,
        outline=outline,
        width=width
    )


def text(draw, position, value, size=22, color=WHITE, bold=False):
    draw.text(
        position,
        str(value),
        font=get_font(size, bold),
        fill=color
    )


def format_price(value):
    value = float(value)

    if value >= 1000:
        return f"{value:,.2f} $".replace(",", " ")

    if value >= 1:
        return f"{value:.4f} $"

    return f"{value:.6f} $"


def shorten(value):
    value = float(value)

    if value >= 1_000_000_000:
        return f"{value / 1_000_000_000:.2f} Md $"

    if value >= 1_000_000:
        return f"{value / 1_000_000:.2f} M $"

    if value >= 1000:
        return f"{value / 1000:.2f} K $"

    return f"{value:.2f} $"


# =====================================================
# BINANCE
# =====================================================

def binance_get(endpoint, params=None):
    response = requests.get(
        BINANCE + endpoint,
        params=params,
        timeout=15
    )

    response.raise_for_status()
    return response.json()


def get_market_data(symbol, interval):
    raw = binance_get(
        "/klines",
        {
            "symbol": symbol,
            "interval": interval,
            "limit": 150
        }
    )

    columns = [
        "open_time", "open", "high", "low", "close",
        "volume", "close_time", "quote_volume",
        "trades", "taker_buy_base", "taker_buy_quote", "ignore"
    ]

    df = pd.DataFrame(raw, columns=columns)

    for column in ["open", "high", "low", "close", "volume"]:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    df = df.dropna()

    if len(df) < 30:
        raise ValueError("Pas assez de données disponibles.")

    return df


def get_ticker(symbol):
    return binance_get(
        "/ticker/24hr",
        {"symbol": symbol}
    )


# =====================================================
# INDICATEURS
# =====================================================

def calculate_indicators(df):
    close = df["close"]

    ema9 = close.ewm(span=9, adjust=False).mean()
    ema21 = close.ewm(span=21, adjust=False).mean()

    delta = close.diff()

    gains = delta.clip(lower=0)
    losses = -delta.clip(upper=0)

    avg_gain = gains.ewm(
        alpha=1 / 14,
        min_periods=14,
        adjust=False
    ).mean()

    avg_loss = losses.ewm(
        alpha=1 / 14,
        min_periods=14,
        adjust=False
    ).mean()

    rs = avg_gain / avg_loss.replace(0, float("nan"))
    rsi = 100 - (100 / (1 + rs))

    rsi_value = rsi.iloc[-1]

    if pd.isna(rsi_value):
        rsi_value = 50

    macd_line = (
        close.ewm(span=12, adjust=False).mean()
        - close.ewm(span=26, adjust=False).mean()
    )

    signal_line = macd_line.ewm(
        span=9,
        adjust=False
    ).mean()

    return {
        "ema9": float(ema9.iloc[-1]),
        "ema21": float(ema21.iloc[-1]),
        "rsi": float(rsi_value),
        "macd": float(macd_line.iloc[-1]),
        "signal": float(signal_line.iloc[-1])
    }


def classify_trend(indicators):
    score = 0

    if indicators["ema9"] > indicators["ema21"]:
        score += 1
    else:
        score -= 1

    if indicators["macd"] > indicators["signal"]:
        score += 1
    else:
        score -= 1

    if indicators["rsi"] >= 50:
        score += 1
    else:
        score -= 1

    return score, score >= 0


# =====================================================
# COMPARAISON DES DUREES
# =====================================================

def get_comparison(symbol):
    results = []

    for interval, label in COMPARE_INTERVALS:
        try:
            df = get_market_data(symbol, interval)
            indicators = calculate_indicators(df)

            score, upward = classify_trend(indicators)

            results.append({
                "label": label,
                "upward": upward,
                "score": score
            })

        except Exception:
            results.append({
                "label": label,
                "upward": None,
                "score": None
            })

    return results


# =====================================================
# GRANDE FLECHE GEOMETRIQUE
# =====================================================

def draw_big_arrow(draw, upward, center_x=550, center_y=815):
    color = GREEN if upward else RED

    if upward:
        points = [
            (center_x, center_y - 145),
            (center_x - 190, center_y + 40),
            (center_x - 95, center_y + 40),
            (center_x - 95, center_y + 175),
            (center_x + 95, center_y + 175),
            (center_x + 95, center_y + 40),
            (center_x + 190, center_y + 40)
        ]
    else:
        points = [
            (center_x - 95, center_y - 175),
            (center_x + 95, center_y - 175),
            (center_x + 95, center_y - 40),
            (center_x + 190, center_y - 40),
            (center_x, center_y + 145),
            (center_x - 190, center_y - 40),
            (center_x - 95, center_y - 40)
        ]

    # Couches lumineuses
    for expansion, shade in [
        (28, (15, 55, 48) if upward else (65, 25, 38)),
        (16, (15, 110, 75) if upward else (130, 35, 55)),
        (7, color)
    ]:
        expanded = []

        for x, y in points:
            dx = x - center_x
            dy = y - center_y

            length = max((dx * dx + dy * dy) ** 0.5, 1)

            expanded.append((
                int(x + dx / length * expansion),
                int(y + dy / length * expansion)
            ))

        draw.polygon(expanded, fill=shade)

    draw.polygon(points, fill=color)


# =====================================================
# PANNEAU PRINCIPAL
# =====================================================

def create_panel(crypto, duration, df, ticker, indicators, comparison):
    width, height = 1100, 1450

    image = Image.new("RGB", (width, height), BG)
    draw = ImageDraw.Draw(image)

    price = float(ticker["lastPrice"])
    change = float(ticker["priceChangePercent"])

    score, upward = classify_trend(indicators)

    accent = GREEN if upward else RED
    dark_accent = (8, 38, 31) if upward else (45, 12, 22)

    # HEADER
    rounded(
        draw,
        (35, 35, 1065, 145),
        25,
        fill=(14, 21, 37),
        outline=(35, 48, 69),
        width=2
    )

    text(draw, (70, 55), "CHATGPT TRADE BOT", 30, WHITE, True)
    text(draw, (72, 105), "BINANCE • MARKET ANALYSIS", 17, MUTED)

    # CRYPTO
    text(draw, (65, 185), f"{crypto}/USDT", 42, WHITE, True)
    text(draw, (68, 245), duration.upper(), 21, BLUE, True)

    # PRICE
    text(draw, (65, 315), "PRIX ACTUEL", 19, MUTED, True)
    text(draw, (60, 350), format_price(price), 65, WHITE, True)

    rounded(
        draw,
        (65, 445, 450, 510),
        18,
        fill=dark_accent
    )

    text(
        draw,
        (90, 462),
        f"{change:+.2f}% / 24H",
        25,
        accent,
        True
    )

    # CENTRAL ARROW
    rounded(
        draw,
        (65, 550, 1035, 1080),
        35,
        fill=(10, 17, 29),
        outline=accent,
        width=3
    )

    draw_big_arrow(draw, upward, 550, 815)

    # INDICATEURS
    rounded(
        draw,
        (65, 1110, 1035, 1285),
        25,
        fill=(14, 23, 40),
        outline=(38, 53, 76),
        width=2
    )

    text(
        draw,
        (95, 1130),
        "INDICATEURS TECHNIQUES",
        19,
        MUTED,
        True
    )

    text(
        draw,
        (95, 1175),
        f"RSI  {indicators['rsi']:.1f}",
        22,
        WHITE,
        True
    )

    text(
        draw,
        (360, 1175),
        f"EMA 9  {format_price(indicators['ema9'])}",
        19,
        WHITE
    )

    text(
        draw,
        (95, 1225),
        f"EMA 21  {format_price(indicators['ema21'])}",
        19,
        WHITE
    )

    text(
        draw,
        (600, 1225),
        f"MACD  {indicators['macd']:.5f}",
        19,
        WHITE
    )

    # FOOTER
    now = datetime.now().strftime("%d/%m/%Y • %H:%M:%S")

    text(
        draw,
        (65, 1320),
        f"MISE A JOUR : {now}",
        16,
        MUTED
    )

    text(
        draw,
        (65, 1360),
        "Source : données publiques Binance",
        16,
        MUTED
    )

    output = io.BytesIO()
    image.save(output, format="PNG")
    output.seek(0)

    return output


# =====================================================
# GENERATION DU PANNEAU
# =====================================================

def generate_panel(crypto, duration):
    symbol = CRYPTOS[crypto]
    interval = DURATIONS[duration]

    df = get_market_data(symbol, interval)
    ticker = get_ticker(symbol)

    indicators = calculate_indicators(df)
    comparison = get_comparison(symbol)

    return create_panel(
        crypto,
        duration,
        df,
        ticker,
        indicators,
        comparison
    )


# =====================================================
# MENUS TELEGRAM
# =====================================================

def main_keyboard(crypto, duration):
    keyboard = [
        [
            InlineKeyboardButton(
                f"₿ {crypto}",
                callback_data="choose_crypto"
            ),
            InlineKeyboardButton(
                f"⏱ {duration}",
                callback_data="choose_duration"
            )
        ],
        [
            InlineKeyboardButton(
                "🔄 ACTUALISER",
                callback_data="refresh"
            )
        ]
    ]

    return InlineKeyboardMarkup(keyboard)


def crypto_keyboard():
    keyboard = []

    for name in CRYPTOS:
        keyboard.append([
            InlineKeyboardButton(
                name,
                callback_data=f"crypto:{name}"
            )
        ])

    keyboard.append([
        InlineKeyboardButton(
            "⬅ Retour",
            callback_data="back"
        )
    ])

    return InlineKeyboardMarkup(keyboard)


def duration_keyboard():
    keyboard = []
    names = list(DURATIONS.keys())

    for i in range(0, len(names), 2):
        row = []

        for name in names[i:i + 2]:
            row.append(
                InlineKeyboardButton(
                    name,
                    callback_data=f"duration:{name}"
                )
            )

        keyboard.append(row)

    keyboard.append([
        InlineKeyboardButton(
            "⬅ Retour",
            callback_data="back"
        )
    ])

    return InlineKeyboardMarkup(keyboard)


# =====================================================
# ENVOI DU PANNEAU
# =====================================================

async def send_panel(
    chat_id,
    context,
    crypto,
    duration,
    message_id=None
):
    try:
        panel = await asyncio.to_thread(
            generate_panel,
            crypto,
            duration
        )

        caption = (
            f"📊 {crypto}/USDT — {duration}\n"
            "Données publiques Binance."
        )

        keyboard = main_keyboard(crypto, duration)

        if message_id:
            try:
                await context.bot.delete_message(
                    chat_id=chat_id,
                    message_id=message_id
                )
            except Exception:
                pass

        await context.bot.send_photo(
            chat_id=chat_id,
            photo=panel,
            caption=caption,
            reply_markup=keyboard
        )

    except Exception as error:
        await context.bot.send_message(
            chat_id=chat_id,
            text=(
                "❌ Impossible de récupérer les données.\n"
                f"Détail : {str(error)[:250]}"
            )
        )


# =====================================================
# COMMANDES
# =====================================================

async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    context.user_data["crypto"] = "BTC"
    context.user_data["duration"] = "1 heure"

    await update.message.reply_text(
        "🚀 CHATGPT TRADE BOT\n\n"
        "Choisis une crypto et une durée "
        "pour afficher son panneau."
    )

    await send_panel(
        update.effective_chat.id,
        context,
        "BTC",
        "1 heure"
    )


async def menu(update: Update, context: ContextTypes.DEFAULT_TYPE):
    crypto = context.user_data.get("crypto", "BTC")
    duration = context.user_data.get("duration", "1 heure")

    await send_panel(
        update.effective_chat.id,
        context,
        crypto,
        duration
    )


# =====================================================
# CALLBACKS
# =====================================================

async def callback_handler(
    update: Update,
    context: ContextTypes.DEFAULT_TYPE
):
    query = update.callback_query
    await query.answer()

    data = query.data

    crypto = context.user_data.get("crypto", "BTC")
    duration = context.user_data.get("duration", "1 heure")

    if data == "choose_crypto":
        await query.edit_message_reply_markup(
            reply_markup=crypto_keyboard()
        )
        return

    if data == "choose_duration":
        await query.edit_message_reply_markup(
            reply_markup=duration_keyboard()
        )
        return

    if data.startswith("crypto:"):
        crypto = data.split(":", 1)[1]
        context.user_data["crypto"] = crypto

    elif data.startswith("duration:"):
        duration = data.split(":", 1)[1]
        context.user_data["duration"] = duration

    elif data in ("back", "refresh"):
        pass

    else:
        return

    await send_panel(
        query.message.chat_id,
        context,
        crypto,
        duration,
        message_id=query.message.message_id
    )


# =====================================================
# DEMARRAGE
# =====================================================

def main():
    app = Application.builder().token(TOKEN).build()

    app.add_handler(CommandHandler("start", start))
    app.add_handler(CommandHandler("menu", menu))
    app.add_handler(CallbackQueryHandler(callback_handler))

    print("CHATGPT TRADE BOT demarre.")

    app.run_polling()


if __name__ == "__main__":
    main()
