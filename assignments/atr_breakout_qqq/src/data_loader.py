"""
資料載入模組 / Data Loader
- QQQ: 本機 CSV，未調整
- SPY: 本機 CSV，未調整 (基準用)
- BIL: 本機 OHLC + yfinance Adj Close 混合
"""
import pandas as pd
import numpy as np
import yfinance as yf
from pathlib import Path


def _smart_read_csv(path: str) -> pd.DataFrame:
    """容錯讀取 CSV，處理多種日期欄位命名。"""
    df = pd.read_csv(path)
    # 標準化欄位名為小寫
    df.columns = [c.strip().lower().replace(' ', '_') for c in df.columns]
    # 找日期欄
    date_col = None
    for cand in ['date', 'datetime', 'timestamp', 'time']:
        if cand in df.columns:
            date_col = cand
            break
    if date_col is None:
        raise ValueError(f"找不到日期欄位於 {path}, 欄位有: {df.columns.tolist()}")
    df['date'] = pd.to_datetime(df[date_col])
    df = df.sort_values('date').drop_duplicates('date').reset_index(drop=True)
    return df


def load_qqq(path: str, start: str, end: str) -> pd.DataFrame:
    df = _smart_read_csv(path)
    needed = ['open', 'high', 'low', 'close']
    for c in needed:
        if c not in df.columns:
            raise ValueError(f"QQQ 缺少欄位: {c}")
    df = df[(df['date'] >= start) & (df['date'] <= end)].reset_index(drop=True)
    return df[['date', 'open', 'high', 'low', 'close']].copy()


def load_spy(path: str, start: str, end: str) -> pd.DataFrame:
    df = _smart_read_csv(path)
    df = df[(df['date'] >= start) & (df['date'] <= end)].reset_index(drop=True)
    return df[['date', 'open', 'high', 'low', 'close']].copy()


def load_bil(path: str, start: str, end: str, use_yfinance_adj: bool = True) -> pd.DataFrame:
    """
    BIL 處理: 本機 OHLC + yfinance Adj Close
    - 如果 use_yfinance_adj=True: 從 yfinance 抓 Adj Close 對齊
    - 否則: 使用月初跳空偵測法自建 Total Return 序列
    """
    df_local = _smart_read_csv(path)
    df_local = df_local[(df_local['date'] >= start) & (df_local['date'] <= end)].copy()
    df_local = df_local[['date', 'open', 'high', 'low', 'close']].rename(
        columns={'close': 'bil_close_raw'}
    )

    if use_yfinance_adj:
        print("  → 從 yfinance 抓取 BIL Adj Close ...")
        yf_df = yf.download('BIL', start=start, end=end, auto_adjust=False, progress=False)
        if isinstance(yf_df.columns, pd.MultiIndex):
            yf_df.columns = yf_df.columns.get_level_values(0)
        yf_df = yf_df.reset_index().rename(columns={
            'Date': 'date', 'Adj Close': 'bil_adj_close'
        })
        yf_df['date'] = pd.to_datetime(yf_df['date'])
        yf_df = yf_df[['date', 'bil_adj_close']]
        df = df_local.merge(yf_df, on='date', how='left')
        df['bil_adj_close'] = df['bil_adj_close'].ffill().bfill()
    else:
        # 月初跳空偵測法
        df = df_local.copy()
        df['ret_raw'] = df['bil_close_raw'].pct_change()
        # 偵測月初除息日: 跨月 + 跌幅 > 0.2%
        df['is_new_month'] = df['date'].dt.month != df['date'].dt.month.shift(1)
        df['is_ex_div'] = df['is_new_month'] & (df['ret_raw'] < -0.002)
        df.loc[df['is_ex_div'], 'ret_raw'] = 0.0  # 跳空缺口視為配息再投資
        df['bil_adj_close'] = (1 + df['ret_raw'].fillna(0)).cumprod() * df['bil_close_raw'].iloc[0]

    df['bil_daily_return'] = df['bil_adj_close'].pct_change().fillna(0)
    return df.reset_index(drop=True)


def align_data(qqq: pd.DataFrame, spy: pd.DataFrame, bil: pd.DataFrame) -> pd.DataFrame:
    """三檔資料按交易日對齊 (inner join on date)。"""
    merged = qqq.rename(columns={
        'open': 'qqq_open', 'high': 'qqq_high', 'low': 'qqq_low', 'close': 'qqq_close'
    })
    merged = merged.merge(
        spy[['date', 'close']].rename(columns={'close': 'spy_close'}),
        on='date', how='inner'
    )
    merged = merged.merge(
        bil[['date', 'bil_adj_close', 'bil_daily_return']],
        on='date', how='inner'
    )
    merged = merged.sort_values('date').reset_index(drop=True)
    return merged


def sanity_check(df: pd.DataFrame) -> dict:
    """資料完整性檢查。"""
    rep = {
        'rows': len(df),
        'date_range': f"{df['date'].min().date()} → {df['date'].max().date()}",
        'qqq_nan': int(df[['qqq_open', 'qqq_high', 'qqq_low', 'qqq_close']].isna().sum().sum()),
        'spy_nan': int(df['spy_close'].isna().sum()),
        'bil_nan': int(df['bil_adj_close'].isna().sum()),
        'qqq_first_close': float(df['qqq_close'].iloc[0]),
        'qqq_last_close': float(df['qqq_close'].iloc[-1]),
        'qqq_total_return': float(df['qqq_close'].iloc[-1] / df['qqq_close'].iloc[0] - 1),
        'bil_annualized_return': float(
            (df['bil_adj_close'].iloc[-1] / df['bil_adj_close'].iloc[0]) ** (252 / len(df)) - 1
        ),
    }
    return rep
