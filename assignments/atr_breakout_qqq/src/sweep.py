"""
參數掃描 / Parameter Sweep (320 combos)
"""
import pandas as pd
import numpy as np
from itertools import product
from tqdm import tqdm
from .backtest import run_backtest
from .metrics import compute_metrics


def parameter_sweep(data: pd.DataFrame, sweep_cfg: dict, k_stop: float, cost_per_side: float,
                    desc: str = "Sweep") -> pd.DataFrame:
    combos = list(product(sweep_cfg['N'], sweep_cfg['p'], sweep_cfg['k'], sweep_cfg['H']))
    rows = []
    for N, p, k, H in tqdm(combos, desc=desc):
        try:
            res = run_backtest(data, N=N, p=p, k=k, H=H, k_stop=k_stop, cost_per_side=cost_per_side)
            m = compute_metrics(res['equity_df'], res['trades_df'])
            rows.append({'N': N, 'p': p, 'k': k, 'H': H, **m})
        except Exception as e:
            rows.append({'N': N, 'p': p, 'k': k, 'H': H, 'error': str(e)})
    return pd.DataFrame(rows)


def best_params(sweep_df: pd.DataFrame, metric: str = 'Sharpe', min_trades: int = 5) -> dict:
    valid = sweep_df[sweep_df['NumTrades'] >= min_trades].copy()
    if len(valid) == 0:
        valid = sweep_df.copy()
    valid = valid.dropna(subset=[metric])
    if len(valid) == 0:
        return None
    best = valid.sort_values(metric, ascending=False).iloc[0]
    return {'N': int(best['N']), 'p': int(best['p']), 'k': float(best['k']), 'H': int(best['H']),
            'score': float(best[metric])}
