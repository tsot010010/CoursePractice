from ib_insync import IB, Stock, util
import pandas as pd
from datetime import timedelta
import time
import os


HOST = "127.0.0.1"
PORT = 7497
CLIENT_ID = 1

SYMBOL = "BIL"
EXCHANGE = "SMART"
CURRENCY = "USD"

BAR_SIZE = "1 day"
WHAT_TO_SHOW = "TRADES"
USE_RTH = True

DURATION_STR = "1 Y"
MAX_LOOPS = 50
SLEEP_SECONDS = 2

OUTPUT_CSV = f"{SYMBOL}_IBKR_daily_{WHAT_TO_SHOW}.csv"


def normalize_bar_date(x):
    return pd.to_datetime(x)


def make_end_datetime_from_earliest(earliest_date):
    prev_day = pd.to_datetime(earliest_date).date() - timedelta(days=1)
    return prev_day.strftime("%Y%m%d 23:59:59 US/Eastern")


def main():
    ib = IB()

    print("Connecting to IBKR...")
    ib.connect(HOST, PORT, clientId=CLIENT_ID)
    print("Connected:", ib.isConnected())

    try:
        contract = Stock(SYMBOL, EXCHANGE, CURRENCY)

        print(f"Qualifying contract: {SYMBOL}...")
        qualified = ib.qualifyContracts(contract)

        if not qualified:
            raise RuntimeError(f"無法解析合約：{SYMBOL}")

        contract = qualified[0]

        print("Qualified contract:")
        print(contract)

        all_dfs = []
        end_datetime = ""
        previous_earliest = None

        for i in range(1, MAX_LOOPS + 1):
            print("=" * 60)
            print(f"Request loop {i}/{MAX_LOOPS}")
            print(f"endDateTime = {end_datetime if end_datetime else '[latest]'}")

            bars = ib.reqHistoricalData(
                contract,
                endDateTime=end_datetime,
                durationStr=DURATION_STR,
                barSizeSetting=BAR_SIZE,
                whatToShow=WHAT_TO_SHOW,
                useRTH=USE_RTH,
                formatDate=1,
                keepUpToDate=False
            )

            if not bars:
                print("IBKR 沒有回傳更多資料，停止。")
                break

            df = util.df(bars)

            if df is None or df.empty:
                print("回傳資料為空，停止。")
                break

            df["date"] = df["date"].apply(normalize_bar_date)

            keep_cols = [
                col for col in
                ["date", "open", "high", "low", "close", "volume", "average", "barCount"]
                if col in df.columns
            ]

            df = df[keep_cols].copy()
            df = df.sort_values("date").reset_index(drop=True)

            batch_start = df["date"].min()
            batch_end = df["date"].max()

            print(f"本次取得筆數：{len(df)}")
            print(f"本次日期範圍：{batch_start.date()} ~ {batch_end.date()}")

            all_dfs.append(df)

            current_earliest = batch_start

            if previous_earliest is not None and current_earliest >= previous_earliest:
                print("最早日期沒有繼續往前，停止。")
                break

            previous_earliest = current_earliest
            end_datetime = make_end_datetime_from_earliest(current_earliest)

            time.sleep(SLEEP_SECONDS)

        if not all_dfs:
            print("沒有取得任何資料。")
            return

        result = pd.concat(all_dfs, ignore_index=True)
        result = result.drop_duplicates(subset=["date"], keep="last")
        result = result.sort_values("date").reset_index(drop=True)

        result.insert(0, "symbol", SYMBOL)

        result.to_csv(OUTPUT_CSV, index=False)

        print("=" * 60)
        print("完成！")
        print(f"Symbol: {SYMBOL}")
        print(f"WhatToShow: {WHAT_TO_SHOW}")
        print(f"總筆數: {len(result)}")
        print(f"最早日期: {result['date'].min().date()}")
        print(f"最新日期: {result['date'].max().date()}")
        print(f"輸出檔案: {os.path.abspath(OUTPUT_CSV)}")

        print("")
        print("資料預覽：")
        print(result.head())
        print(result.tail())

    finally:
        print("Disconnecting...")
        ib.disconnect()
        print("Disconnected.")


if __name__ == "__main__":
    main()

