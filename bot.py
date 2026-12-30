import os
import logging
import asyncio
import requests
import pandas as pd
import numpy as np

from telegram import Update, InlineKeyboardButton, InlineKeyboardMarkup
from telegram.ext import (
    Application,
    CommandHandler,
    CallbackQueryHandler,
    ContextTypes
)

TOKEN = os.getenv("TOKEN")

if not TOKEN:
    raise RuntimeError("La variable TOKEN est manquante sur Render.")

logging.basicConfig(level=logging.INFO)

PAIRS = {
    "Bitcoin": "BTC-USD",
    "Ethereum": "ETH-USD",
    "Solana": "SOL-USD",
    "XRP": "XRP-USD",
    "EUR/USD": "EURUSD=X",
    "GBP/USD": "GBPUSD=X",
    "USD/JPY": "JPY=X"
}

HISTORY = {}


def market_data(symbol):
    url = (
        "https://query1.finance.yahoo.com/v8/finance/chart/"
        f"{symbol}?range=5d&interval=15m"
    )

    response = requests.get(
        url,
        headers={"User-Agent": "Mozilla/5.0"},
        timeout=20
    )
    response.raise_for_status()

    result = response.json()["chart"]["result"][0]
    values = result["indicators"]["quote"][0]["close"]

    return pd.Series(values).dropna()


def analyze(symbol):
    prices = market_data(symbol)

    if len(prices) < 30:
        raise ValueError("Données insuffisantes")

    ema9 = prices.ewm(span=9, adjust=False).mean()
    ema21 = prices.ewm(span=21, adjust=False).mean()

    delta = prices.diff()
    gains = delta.clip(lower=0).rolling(14).mean()
    losses = -delta.clip(upper=0).rolling(14).mean()

    rs = gains / losses.replace(0, np.nan)
    rsi = 100 - (100 / (1 + rs))

    checks = [
        ("Tendance EMA", ema9.iloc[-1] > ema21.iloc[-1]),
        ("Momentum", prices.iloc[-1] > prices.iloc[-5]),
        ("RSI", rsi.iloc[-1] > 50),
        ("Moyenne courte", prices.iloc[-1] > ema9.iloc[-1]),
        ("Moyenne longue", prices.iloc[-1] > ema21.iloc[-1]),
        ("Structure", prices.iloc[-1] > prices.iloc[-3]),
        ("Variation", prices.pct_change().iloc[-1] > 0),
        (
            "Volatilité modérée",
            prices.pct_change().tail(10).std() < 0.02
        )
    ]

    score = sum(bool(value) for _, value in checks)

    if score >= 5:
        direction = "⬆️ TENDANCE À LA HAUSSE"
    elif score <= 3:
        direction = "⬇️ TENDANCE À LA BAISSE"
    else:
        direction = "↔️ TENDANCE NEUTRE"

    return direction, score, checks, prices.iloc[-1]


def menu():
    keyboard = [
        [
            InlineKeyboardButton("₿ Bitcoin", callback_data="Bitcoin"),
            InlineKeyboardButton("Ξ Ethereum", callback_data="Ethereum")
        ],
        [
            InlineKeyboardButton("Solana", callback_data="Solana"),
            InlineKeyboardButton("XRP", callback_data="XRP")
        ],
        [
            InlineKeyboardButton("EUR/USD", callback_data="EUR/USD"),
            InlineKeyboardButton("GBP/USD", callback_data="GBP/USD")
        ],
        [
            InlineKeyboardButton("USD/JPY", callback_data="USD/JPY")
        ],
        [
            InlineKeyboardButton("📜 Historique", callback_data="HISTORY")
        ]
    ]

    return InlineKeyboardMarkup(keyboard)


async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text(
        "🤖 CHATGPT TRADE BOT\n"
        "━━━━━━━━━━━━━━━━━━\n\n"
        "Bienvenue dans ton assistant d'analyse de marché !\n\n"
        "📊 Choisis un marché ci-dessous.\n"
        "🔬 Analyse basée sur 8 indicateurs.\n"
        "📜 Consulte ton historique.\n\n"
        "⚠️ Outil éducatif et simulation uniquement.",
        reply_markup=menu()
    )


async def buttons(update: Update, context: ContextTypes.DEFAULT_TYPE):
    query = update.callback_query
    await query.answer()

    if query.data == "HISTORY":
        records = HISTORY.get(query.from_user.id, [])
        message = "\n".join(records[-10:]) or "Aucune analyse disponible."

        await query.edit_message_text(
            "📜 HISTORIQUE\n\n" + message,
            reply_markup=menu()
        )
        return

    pair = query.data

    await query.edit_message_text(
        f"🔎 Analyse pédagogique de {pair} en cours..."
    )

    try:
        direction, score, checks, price = await asyncio.to_thread(
            analyze, PAIRS[pair]
        )

        details = "\n".join(
            ("✅ " if value else "▫️ ") + name
            for name, value in checks
        )

        message = (
            "🤖 CHATGPT TRADE BOT\n"
            "━━━━━━━━━━━━━━━━━━\n\n"
            f"📊 Marché : {pair}\n"
            f"💲 Dernier cours : {price:.5f}\n\n"
            f"{direction}\n"
            f"Score indicatif : {score}/8\n\n"
            "🔬 LES 8 INDICATEURS\n"
            f"{details}\n\n"
            "⚠️ Cette analyse est pédagogique. "
            "Elle ne prédit pas avec certitude les mouvements "
            "du marché et ne constitue pas un signal de transaction."
        )

        HISTORY.setdefault(query.from_user.id, []).append(
            f"{pair} : {direction} ({score}/8)"
        )

        await query.edit_message_text(
            message,
            reply_markup=menu()
        )

    except Exception:
        logging.exception("Erreur pendant l'analyse")

        await query.edit_message_text(
            "❌ Données indisponibles pour le moment.\n"
            "Réessaie plus tard.",
            reply_markup=menu()
        )


async def main():
    app = Application.builder().token(TOKEN).build()

    app.add_handler(CommandHandler("start", start))
    app.add_handler(CallbackQueryHandler(buttons))

    logging.info("CHATGPT TRADE BOT démarré")

    await app.initialize()
    await app.start()
    await app.updater.start_polling()

    await asyncio.Event().wait()


if __name__ == "__main__":
    asyncio.run(main())
