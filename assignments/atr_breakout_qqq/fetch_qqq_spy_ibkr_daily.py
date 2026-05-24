from pathlib import Path
import pandas as pd
from ib_insync import IB, Stock, util


HOST = "127.0.0.1"
PORT = 7497
CLIENT_ID = 21

OUTPUT_DIR = Path("assignments/atr_breakout_qqq/data/raw")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SYMBOLS = ["QQQ", "SPY"]

DURATION = "10 Y"
BAR_SIZE = "1 day"
WHAT_TO_SHOW = "TRADES"
USE_RTH = True


def bars_to_dataframe(bars):
    df = util.df(bars)

    if df is None or df.empty:
        return pd.DataFrame()

    df = df.copy()

    rename_map = {
        "date": "Date",
        "open": "Open",
        "high": "High",
        "low": "Low",
        "close": "Close",
        "volume": "Volume",
        "average": "Average",
        "barCount": "BarCount",
    }
    df = df.rename(columns=rename_map)

    keep_cols = ["Date", "Open", "High", "Low", "Close", "Volume"]
    existing_cols = [c for c in keep_cols if c in df.columns]
    df = df[existing_cols]

    df["Date"] = pd.to_datetime(df["Date"]).dt.strftime("%Y-%m-%d")

    df = df.sort_values("Date").drop_duplicates(subset=["Date"]).reset_index(drop=True)

    return df


def fetch_daily(ib, symbol):
    print("=" * 80)
    print(f"Fetching {symbol} daily data from IBKR...")
    print(f"Host={HOST}, Port={PORT}, ClientId={CLIENT_ID}")
    print(f"Duration={DURATION}, BarSize={BAR_SIZE}, WhatToShow={WHAT_TO_SHOW}, UseRTH={USE_RTH}")
    print("=" * 80)

    contract = Stock(symbol, "SMART", "USD")
    ib.qualifyContracts(contract)

    bars = ib.reqHistoricalData(
        contract,
        endDateTime="",
        durationStr=DURATION,
        barSizeSetting=BAR_SIZE,
        whatToShow=WHAT_TO_SHOW,
        useRTH=USE_RTH,
        formatDate=1,
        keepUpToDate=False,
    )

    df = bars_to_dataframe(bars)

    if df.empty:
        print(f"[WARNING] No data returned for {symbol}")
        return df

    output_path = OUTPUT_DIR / f"{symbol} Daily.csv"
    df.to_csv(output_path, index=False, encoding="utf-8-sig")

    print(f"[OK] Saved {symbol}: {output_path}")
    print(f"Rows: {len(df)}")
    print(f"First date: {df['Date'].iloc[0]}")
    print(f"Last date : {df['Date'].iloc[-1]}")
    print()
    print(df.head())
    print()
    print(df.tail())
    print()

    return df


def main():
    ib = IB()

    try:
        print("Connecting to IBKR...")
        ib.connect(HOST, PORT, clientId=CLIENT_ID, timeout=15)
        print("[OK] Connected to IBKR")

        for symbol in SYMBOLS:
            fetch_daily(ib, symbol)

        print("=" * 80)
        print("Done. Files should be saved under:")
        print(OUTPUT_DIR)
        print("=" * 80)

    finally:
        if ib.isConnected():
            ib.disconnect()
            print("Disconnected from IBKR")


if __name__ == "__main__":
    main()
