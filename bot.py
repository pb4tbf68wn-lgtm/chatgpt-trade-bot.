
import os
import asyncio
import requests
import pandas as pd

from io import BytesIO
from PIL import Image, ImageDraw, ImageFont

from telegram import Update, InlineKeyboardButton, InlineKeyboardMarkup
from telegram.ext import (
    Application,
    CommandHandler,
    CallbackQueryHandler,
    ContextTypes
)

TOKEN = os.getenv("TOKEN")

if not TOKEN:
    raise RuntimeError("La variable TOKEN est manquante.")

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


def main_keyboard():
    return InlineKeyboardMarkup([
        [InlineKeyboardButton("₿ Bitcoin", callback_data="pair:BTC")],
        [InlineKeyboardButton("Ξ Ethereum", callback_data="pair:ETH")],
        [InlineKeyboardButton("◎ Solana", callback_data="pair:SOL")],
        [InlineKeyboardButton("XRP", callback_data="pair:XRP")]
    ])


def horizon_keyboard():
    labels = list(HORIZONS.keys())
    buttons = []

    for i in range(0, len(labels), 2):
        buttons.append([
            InlineKeyboardButton(
                label,
                callback_data=f"horizon:{label}"
            )
            for label in labels[i:i + 2]
        ])

    buttons.append([
        InlineKeyboardButton(
            "↩ Retour",
            callback_data="back"
        )
    ])

    return InlineKeyboardMarkup(buttons)


def get_market_data(symbol, interval):
    response = requests.get(
        BINANCE_URL,
        params={
            "symbol": symbol,
            "interval": interval,
            "limit": 150
        },
        timeout=20
    )

    response.raise_for_status()
    raw = response.json()

    if not isinstance(raw, list) or len(raw) < 30:
        raise ValueError("Données de marché insuffisantes.")

    df = pd.DataFrame(raw, columns=[
        "time", "open", "high", "low", "close",
        "volume", "close_time", "quote_volume",
        "trades", "buy_volume", "buy_quote", "ignore"
    ])

    for column in ["open", "high", "low", "close", "volume"]:
        df[column] = pd.to_numeric(df[column])

    df["time"] = pd.to_datetime(
        df["time"],
        unit="ms",
        utc=True
    )

    return df


def calculate_analysis(df):
    close = df["close"]

    df["EMA9"] = close.ewm(
        span=9,
        adjust=False
    ).mean()

    df["EMA21"] = close.ewm(
        span=21,
        adjust=False
    ).mean()

    delta = close.diff()
    gains = delta.clip(lower=0)
    losses = -delta.clip(upper=0)

    avg_gain = gains.rolling(14).mean()
    avg_loss = losses.rolling(14).mean()

    rs = avg_gain / avg_loss.replace(0, float("nan"))

    df["RSI"] = 100 - (100 / (1 + rs))

    ema12 = close.ewm(
        span=12,
        adjust=False
    ).mean()

    ema26 = close.ewm(
        span=26,
        adjust=False
    ).mean()

    df["MACD"] = ema12 - ema26

    df["SIGNAL"] = df["MACD"].ewm(
        span=9,
        adjust=False
    ).mean()

    last = df.iloc[-1]
    previous = df.iloc[-2]

    score = 0

    if last["EMA9"] > last["EMA21"]:
        score += 1
    elif last["EMA9"] < last["EMA21"]:
        score -= 1

    if last["MACD"] > last["SIGNAL"]:
        score += 1
    elif last["MACD"] < last["SIGNAL"]:
        score -= 1

    if last["close"] > previous["close"]:
        score += 1
    elif last["close"] < previous["close"]:
        score -= 1

    if score >= 2:
        movement = "HAUSSIER"
        direction = "UP"
    elif score <= -2:
        movement = "BAISSIER"
        direction = "DOWN"
    else:
        movement = "NEUTRE"
        direction = "NEUTRE"

    return {
        "price": float(last["close"]),
        "change": float(
            (last["close"] - previous["close"])
            / previous["close"] * 100
        ),
        "rsi": float(last["RSI"]),
        "ema9": float(last["EMA9"]),
        "ema21": float(last["EMA21"]),
        "macd": float(last["MACD"]),
        "signal": float(last["SIGNAL"]),
        "movement": movement,
        "direction": direction,
        "time": last["time"]
    }


def create_arrow_image(direction, pair, horizon):
    width, height = 1100, 650

    image = Image.new(
        "RGB",
        (width, height),
        (13, 18, 30)
    )

    draw = ImageDraw.Draw(image)

    try:
        font_arrow = ImageFont.truetype(
            "DejaVuSans.ttf", 340
        )
        font_title = ImageFont.truetype(
            "DejaVuSans.ttf", 65
        )
        font_small = ImageFont.truetype(
            "DejaVuSans.ttf", 35
        )
    except OSError:
        font_arrow = ImageFont.load_default()
        font_title = ImageFont.load_default()
        font_small = ImageFont.load_default()

    if direction == "UP":
        symbol = "↑"
        color = (34, 220, 125)
        label = "HAUSSIER"
    elif direction == "DOWN":
        symbol = "↓"
        color = (245, 70, 85)
        label = "BAISSIER"
    else:
        symbol = "→"
        color = (180, 190, 205)
        label = "NEUTRE"

    draw.rounded_rectangle(
        (20, 20, width - 20, height - 20),
        radius=35,
        outline=color,
        width=5
    )

    draw.text(
        (width // 2, 285),
        symbol,
        font=font_arrow,
        fill=color,
        anchor="mm"
    )

    draw.text(
        (width // 2, 510),
        label,
        font=font_title,
        fill=color,
        anchor="mm"
    )

    draw.text(
        (width // 2, 575),
        f"{pair}/USDT  |  {horizon}",
        font=font_small,
        fill=(220, 225, 235),
        anchor="mm"
    )

    output = BytesIO()
    image.save(output, format="PNG")
    output.seek(0)

    return output


async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    context.user_data.clear()

    await update.message.reply_text(
        "◈ CHATGPT TRADE BOT\n\n"
        "Analyse descriptive du marché en données réelles.\n\n"
        "Choisis une cryptomonnaie :",
        reply_markup=main_keyboard()
    )


async def handle_buttons(update, context):
    query = update.callback_query
    await query.answer()

    data = query.data

    if data == "back":
        context.user_data.clear()

        await query.edit_message_text(
            "Choisis une cryptomonnaie :",
            reply_markup=main_keyboard()
        )
        return

    if data.startswith("pair:"):
        pair = data.split(":", 1)[1]

        if pair not in PAIRS:
            return

        context.user_data["pair"] = pair

        await query.edit_message_text(
            f"◈ {pair}/USDT\n\n"
            "Choisis ta durée d'observation :",
            reply_markup=horizon_keyboard()
        )
        return

    if data.startswith("horizon:"):
        horizon = data.split(":", 1)[1]

        if horizon not in HORIZONS:
            return

        pair = context.user_data.get("pair")

        if not pair:
            await query.edit_message_text(
                "Sélectionne d'abord une cryptomonnaie.",
                reply_markup=main_keyboard()
            )
            return

        await query.edit_message_text(
            "Récupération des données réelles..."
        )

        try:
            symbol = PAIRS[pair]
            interval = HORIZONS[horizon]

            df = await asyncio.to_thread(
                get_market_data,
                symbol,
                interval
            )

            result = calculate_analysis(df)

            # PREMIER MESSAGE : GRANDE FLÈCHE
            arrow_image = create_arrow_image(
                result["direction"],
                pair,
                horizon
            )

            await query.message.reply_photo(
                photo=arrow_image,
                caption="◈ LECTURE DU MARCHÉ"
            )

            # DEUXIÈME MESSAGE : PANNEAU D'ANALYSE
            panel = (
                "━━━━━━━━━━━━━━━━━━\n"
                "◈ CHATGPT TRADE BOT\n"
                "━━━━━━━━━━━━━━━━━━\n\n"
                f"Crypto : {pair}/USDT\n"
                f"Durée : {horizon}\n\n"
                "📊 DONNÉES RÉELLES\n\n"
                f"Prix : {result['price']:.8f} USDT\n"
                f"Variation : {result['change']:+.3f}%\n\n"
                "📈 INDICATEURS\n\n"
                f"RSI 14 : {result['rsi']:.2f}\n"
                f"EMA 9 : {result['ema9']:.8f}\n"
                f"EMA 21 : {result['ema21']:.8f}\n"
                f"MACD : {result['macd']:.8f}\n"
                f"Signal MACD : {result['signal']:.8f}\n\n"
                f"Lecture : {result['movement']}\n"
                f"Dernière bougie : "
                f"{result['time'].strftime('%d/%m/%Y %H:%M UTC')}\n\n"
                "━━━━━━━━━━━━━━━━━━\n"
                "Source : Binance API\n"
                "Lecture descriptive, non prédictive.\n"
                "Aucune garantie de mouvement futur."
            )

            await query.message.reply_text(
                panel,
                reply_markup=InlineKeyboardMarkup([
                    [
                        InlineKeyboardButton(
                            "↻ Nouvelle analyse",
                            callback_data="back"
                        )
                    ]
                ])
            )

        except Exception as error:
            await query.message.reply_text(
                "⚠️ Erreur de récupération des données.\n"
                "Réessaie dans quelques instants.\n\n"
                f"Détail : {str(error)[:200]}"
            )


def main():
    app = Application.builder().token(TOKEN).build()

    app.add_handler(CommandHandler("start", start))
    app.add_handler(
        CallbackQueryHandler(handle_buttons)
    )

    print("CHATGPT TRADE BOT démarré.")

    app.run_polling(drop_pending_updates=True)


if __name__ == "__main__":
    main()
