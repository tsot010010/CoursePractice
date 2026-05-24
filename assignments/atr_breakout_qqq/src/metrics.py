"""
績效指標 / Performance Metrics
"""
import pandas as pd
import numpy as np


TRADING_DAYS = 252


def compute_metrics(equity_df: pd.DataFrame, trades_df: pd.DataFrame, equity_col: str = 'equity') -> dict:
    eq = equity_df[equity_col].values
    returns = equity_df['daily_return'].values if equity_col == 'equity' else \
              pd.Series(eq).pct_change().fillna(0).values

    n_days = len(eq)
    years = n_days / TRADING_DAYS
    cagr = eq[-1] ** (1 / years) - 1 if eq[-1] > 0 else -1

    mu = returns.mean() * TRADING_DAYS
    sigma = returns.std(ddof=1) * np.sqrt(TRADING_DAYS)
    sharpe = mu / sigma if sigma > 0 else np.nan

    downside = returns[returns < 0]
    sortino = (mu / (downside.std(ddof=1) * np.sqrt(TRADING_DAYS))) if len(downside) > 1 else np.nan

    rolling_max = pd.Series(eq).cummax()
    dd = pd.Series(eq) / rolling_max - 1
    mdd = dd.min()

    calmar = cagr / abs(mdd) if mdd < 0 else np.nan

    n_trades = len(trades_df) if trades_df is not None else 0
    if n_trades > 0:
        wins = (trades_df['net_return'] > 0).sum()
        win_rate = wins / n_trades
        avg_win = trades_df.loc[trades_df['net_return'] > 0, 'net_return'].mean() if wins > 0 else 0
        avg_loss = trades_df.loc[trades_df['net_return'] <= 0, 'net_return'].mean() if (n_trades - wins) > 0 else 0
        profit_factor = (
            trades_df.loc[trades_df['net_return'] > 0, 'net_return'].sum() /
            abs(trades_df.loc[trades_df['net_return'] <= 0, 'net_return'].sum())
        ) if (n_trades - wins) > 0 else np.nan
        avg_hold = trades_df['hold_days'].mean()
    else:
        win_rate = avg_win = avg_loss = profit_factor = avg_hold = np.nan

    exposure = (equity_df['position'] == 'QQQ').mean() if 'position' in equity_df.columns else np.nan

    return {
        'CAGR': cagr,
        'Sharpe': sharpe,
        'Sortino': sortino,
        'MaxDrawdown': mdd,
        'Calmar': calmar,
        'WinRate': win_rate,
        'NumTrades': n_trades,
        'AvgWin': avg_win,
        'AvgLoss': avg_loss,
        'ProfitFactor': profit_factor,
        'AvgHoldDays': avg_hold,
        'ExposurePct': exposure,
        'FinalEquity': eq[-1],
    }


def metrics_to_df(metrics_list: list, labels: list) -> pd.DataFrame:
    rows = []
    for label, m in zip(labels, metrics_list):
        row = {'Strategy': label}
        row.update(m)
        rows.append(row)
    return pd.DataFrame(rows)
