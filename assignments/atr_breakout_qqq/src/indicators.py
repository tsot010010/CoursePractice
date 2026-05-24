"""
技術指標 / Indicators
"""
import pandas as pd
import numpy as np


def true_range(high: pd.Series, low: pd.Series, close: pd.Series) -> pd.Series:
    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def atr(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
    """ATR with Wilder's smoothing (RMA)."""
    tr = true_range(high, low, close)
    # Wilder's RMA: alpha = 1/period
    return tr.ewm(alpha=1/period, adjust=False, min_periods=period).mean()


def rolling_high(high: pd.Series, lookback: int) -> pd.Series:
    """
    過去 N 根 K 棒的最高價 (不含當日)，避免 look-ahead。
    """
    return high.shift(1).rolling(lookback, min_periods=lookback).max()


def add_signals(df: pd.DataFrame, N: int, p: int, k: float) -> pd.DataFrame:
    """加上突破訊號欄位。"""
    out = df.copy()
    out['atr'] = atr(out['qqq_high'], out['qqq_low'], out['qqq_close'], period=p)
    out['roll_high'] = rolling_high(out['qqq_high'], lookback=N)
    out['breakout_level'] = out['roll_high'] + k * out['atr']
    out['entry_signal'] = (out['qqq_close'] > out['breakout_level']) & out['breakout_level'].notna()
    return out
