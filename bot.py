

def create_panel(crypto, duration, df, ticker, indicators, comparison):
    width, height = 1100, 1450

    image = Image.new("RGB", (width, height), (5, 9, 19))
    draw = ImageDraw.Draw(image)

    price = float(ticker["lastPrice"])
    change = float(ticker["priceChangePercent"])

    score, upward = classify_trend(indicators)

    accent = (0, 255, 135) if upward else (255, 55, 75)
    dark_accent = (8, 38, 31) if upward else (45, 12, 22)

    # HEADER
    rounded(draw, (35, 35, 1065, 145), 25,
            fill=(14, 21, 37), outline=(35, 48, 69), width=2)

    text(draw, (70, 55), "CHATGPT TRADE BOT", 30, WHITE, True)
    text(draw, (72, 105), "BINANCE • MARKET ANALYSIS", 17, MUTED)

    # CRYPTO
    text(draw, (65, 185), f"{crypto}/USDT", 42, WHITE, True)
    text(draw, (68, 245), duration.upper(), 21, BLUE, True)

    # PRICE
    text(draw, (65, 315), "PRIX ACTUEL", 19, MUTED, True)
    text(draw, (60, 350), format_price(price), 65, WHITE, True)

    rounded(draw, (65, 445, 450, 510), 18, fill=dark_accent)
    text(draw, (90, 462), f"{change:+.2f}% / 24H", 25, accent, True)

    # CENTRAL ARROW
    rounded(draw, (65, 550, 1035, 1080), 35,
            fill=(10, 17, 29), outline=accent, width=3)

    draw_big_arrow(draw, upward, 550, 815)

    # INDICATOR SUMMARY
    rounded(draw, (65, 1110, 1035, 1285), 25,
            fill=(14, 23, 40), outline=(38, 53, 76), width=2)

    text(draw, (95, 1130), "INDICATEURS TECHNIQUES", 19, MUTED, True)

    text(draw, (95, 1175), f"RSI  {indicators['rsi']:.1f}", 22, WHITE, True)
    text(draw, (360, 1175), f"EMA 9  {format_price(indicators['ema9'])}", 19, WHITE)
    text(draw, (95, 1225), f"EMA 21  {format_price(indicators['ema21'])}", 19, WHITE)
    text(draw, (600, 1225), f"MACD  {indicators['macd']:.5f}", 19, WHITE)

    # FOOTER
    now = datetime.now().strftime("%d/%m/%Y • %H:%M:%S")

    text(draw, (65, 1320), f"MISE A JOUR : {now}", 16, MUTED)
    text(draw, (65, 1360), "Source : données publiques Binance", 16, MUTED)

    output = io.BytesIO()
    image.save(output, format="PNG")
    output.seek(0)

    return output
