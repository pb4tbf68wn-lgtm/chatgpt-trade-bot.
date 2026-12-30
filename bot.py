

import os
import io
import asyncio
import requests
import pandas as pd

from datetime import datetime
from PIL import Image, ImageDraw, ImageFont, ImageFilter

from telegram import (
    Update,
    InlineKeyboardButton,
    InlineKeyboardMarkup
)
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

BG = (8, 13, 27)
CARD = (17, 26, 45)
CARD_LIGHT = (23, 35, 57)
WHITE = (239, 245, 255)
MUTED = (137, 153, 177)
GREEN = (0, 235, 145)
RED = (255, 65, 92)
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
# DONNÉES BINANCE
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

    rsi_value = float(rsi_value)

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
        "rsi": rsi_value,
        "macd": float(macd_line.iloc[-1]),
        "signal": float(signal_line.iloc[-1])
    }


def classify_trend(indicators):
    # Classement descriptif à deux états uniquement.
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
# COMPARAISON DES DURÉES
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
# MINI GRAPHIQUE
# =====================================================

def draw_chart(draw, df, x1, y1, x2, y2):
    rounded(
        draw,
        (x1, y1, x2, y2),
        radius=22,
        fill=(12, 20, 36)
    )

    text(
        draw,
        (x1 + 22, y1 + 15),
        "EVOLUTION DU PRIX",
        17,
        MUTED,
        True
    )

    values = df["close"].tail(45).tolist()

    if len(values) < 2:
        return

    minimum = min(values)
    maximum = max(values)

    if maximum == minimum:
        maximum += 1

    left = x1 + 25
    right = x2 - 25
    top = y1 + 65
    bottom = y2 - 25

    points = []

    for i, value in enumerate(values):
        px = left + i * (right - left) / (len(values) - 1)
        py = bottom - (
            (value - minimum) / (maximum - minimum)
        ) * (bottom - top)

        points.append((int(px), int(py)))

    line_color = GREEN if values[-1] >= values[0] else RED

    draw.line(
        points,
        fill=line_color,
        width=5,
        joint="curve"
    )

    last_x, last_y = points[-1]

    draw.ellipse(
        (last_x - 8, last_y - 8, last_x + 8, last_y + 8),
        fill=line_color
    )


# =====================================================
# GRANDE FLECHE GEOMETRIQUE
# =====================================================

def draw_big_arrow(draw, upward, center_x=550, center_y=850):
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

    # Effet lumineux par couches successives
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
# CREATION DU PANNEAU
# =====================================================

def create_panel(
    crypto,
    duration,
    df,
    ticker,
    indicators,
    comparison
):
    width = 1100
    height = 1900

    image = Image.new("RGB", (width, height), BG)
    draw = ImageDraw.Draw(image)

    price = float(ticker["lastPrice"])
    change = float(ticker["priceChangePercent"])
    volume = float(ticker["quoteVolume"])

    score, upward = classify_trend(indicators)
    accent = GREEN if upward else RED

    # Bande supérieure
    rounded(
        draw,
        (35, 35, 1065, 155),
        28,
        fill=(14, 23, 42),
        outline=(39, 57, 82),
        width=2
    )

    text(draw, (70, 58), "CHATGPT TRADE BOT", 30, WHITE, True)
    text(
        draw,
        (72, 108),
        "MARKET ANALYSIS  •  LIVE BINANCE DATA",
        16,
        MUTED
    )

    # Crypto et durée
    text(draw, (65, 190), f"{crypto}/USDT", 42, WHITE, True)
    text(draw, (67, 250), f"PERIODE : {duration.upper()}", 20, BLUE, True)

    # Prix principal
    text(draw, (65, 315), "PRIX ACTUEL", 18, MUTED, True)
    text(draw, (60, 350), format_price(price), 66, WHITE, True)

    change_color = GREEN if change >= 0 else RED
    change_text = f"{change:+.2f}% sur 24 h"

    rounded(
        draw,
        (65, 445, 450, 510),
        18,
        fill=(22, 43, 48) if change >= 0 else (48, 25, 39)
    )

    text(draw, (90, 462), change_text, 24, change_color, True)

    # Graphique
    draw_chart(draw, df, 65, 545, 1035, 790)

    # Flèche principale
    draw_big_arrow(draw, upward, 550, 1000)

    # Score descriptif
    rounded(
        draw,
        (260, 1210, 840, 1285),
        20,
        fill=CARD,
        outline=accent,
        width=2
    )

    text(
        draw,
        (315, 1230),
        f"CONCORDANCE : {score:+d} / 3",
        26,
        accent,
        True
    )

    text(
        draw,
        (300, 1305),
        "Lecture des indicateurs techniques",
        19,
        MUTED
    )

    # Cartes indicateurs
    cards = [
        ("RSI 14", f"{indicators['rsi']:.1f}", BLUE),
        ("EMA 9", format_price(indicators["ema9"]), PURPLE),
        ("EMA 21", format_price(indicators["ema21"]), PURPLE),
        ("MACD", f"{indicators['macd']:.5f}", BLUE)
    ]

    positions = [
        (65, 1370, 520, 1490),
        (580, 1370, 1035, 1490),
        (65, 1510, 520, 1630),
        (580, 1510, 1035, 1630)
    ]

    for (title_value, value, color), coords in zip(cards, positions):
        rounded(
            draw,
            coords,
            20,
            fill=CARD,
            outline=(43, 57, 82),
            width=2
        )

        x1, y1, x2, y2 = coords

        text(draw, (x1 + 22, y1 + 17), title_value, 18, MUTED, True)
        text(draw, (x1 + 22, y1 + 55), value, 27, color, True)

    # Volume
    rounded(
        draw,
        (65, 1650, 1035, 1720),
        18,
        fill=CARD
    )

    text(draw, (90, 1672), "VOLUME 24H", 18, MUTED, True)
    text(draw, (340, 1670), shorten(volume), 23, WHITE, True)

    # Comparaison des durées
    text(
        draw,
        (65, 1750),
        "COMPARAISON DES DUREES",
        20,
        WHITE,
        True
    )

    start_x = 65
    gap = 190

    for index, item in enumerate(comparison):
        x = start_x + index * gap

        rounded(
            draw,
            (x, 1790, x + 170, 1850),
            14,
            fill=CARD_LIGHT
        )

        text(draw, (x + 12, 1800), item["label"], 15, MUTED, True)

        if item["upward"] is None:
            status = "N/D"
            status_color = MUTED
        else:
            status = "↑" if item["upward"] else "↓"
            status_color = GREEN if item["upward"] else RED

        text(
            draw,
            (x + 125, 1798),
            status,
            30,
            status_color,
            True
        )

    # Pied de page
    now = datetime.now().strftime("%d/%m/%Y  •  %H:%M:%S")

    text(
        draw,
        (65, 1865),
        f"Actualise : {now}  |  Source : Binance",
        15,
        MUTED
    )

    text(
        draw,
        (65, 1885),
        "Indicateurs historiques : ne constituent pas une prediction.",
        13,
        MUTED
    )

    output = io.BytesIO()
    image.save(output, format="PNG")
    output.seek(0)

    return output


# =====================================================
# GENERATION DES DONNEES ET PANNEAU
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
# MENU TELEGRAM
# =====================================================

def main_keyboard(crypto, duration):
    keyboard = []

    keyboard.append([
        InlineKeyboardButton(
            f"₿ {crypto}",
            callback_data="choose_crypto"
        ),
        InlineKeyboardButton(
            f"⏱ {duration}",
            callback_data="choose_duration"
        )
    ])

    keyboard.append([
        InlineKeyboardButton(
            "🔄 ACTUALISER",
            callback_data="refresh"
        )
    ])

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
            "Données de marché publiques Binance."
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
        "Choisis une crypto et une durée pour afficher "
        "son panneau d'analyse de marché."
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

    elif data == "back":
        pass

    elif data == "refresh":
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
