"""
Parameter Sweep utilities.
"""
import pandas as pd
from itertools import product
from tqdm import tqdm
from .backtest import run_backtest
from .metrics import compute_metrics


def parameter_sweep(
    data: pd.DataFrame,
    sweep_cfg: dict,
    k_stop: float,
    cost_per_side: float,
    desc: str = "Sweep"
) -> pd.DataFrame:
    """
    Run parameter sweep over N, p, k, H combinations.

    Parameters
    ----------
    data : pd.DataFrame
        Market data used by the backtest.
    sweep_cfg : dict
        Sweep configuration with keys: N, p, k, H.
    k_stop : float
        Stop-loss ATR multiplier.
    cost_per_side : float
        Trading cost per side.
    desc : str
        Progress bar description.

    Returns
    -------
    pd.DataFrame
        Sweep results, including parameters and performance metrics.
    """
    combos = list(product(sweep_cfg['N'], sweep_cfg['p'], sweep_cfg['k'], sweep_cfg['H']))
    rows = []

    for N, p, k, H in tqdm(combos, desc=desc):
        try:
            res = run_backtest(
                data,
                N=N,
                p=p,
                k=k,
                H=H,
                k_stop=k_stop,
                cost_per_side=cost_per_side
            )
            m = compute_metrics(res['equity_df'], res['trades_df'])
            rows.append({'N': N, 'p': p, 'k': k, 'H': H, **m})
        except Exception as e:
            rows.append({'N': N, 'p': p, 'k': k, 'H': H, 'error': str(e)})

    return pd.DataFrame(rows)


def filter_valid_sweep_results(
    sweep_df: pd.DataFrame,
    metric: str = 'Sharpe',
    min_trades: int = 10,
    min_exposure: float = 0.01
) -> pd.DataFrame:
    """
    Filter sweep results to remove invalid or statistically weak parameter sets.

    This is important because zero-trade parameter sets can still show high Sharpe
    or Calmar if the strategy earns return from cash-like assets such as BIL.
    Those rows should not be used for ATR breakout parameter selection.

    Parameters
    ----------
    sweep_df : pd.DataFrame
        Raw sweep results.
    metric : str
        Metric used for optimization, e.g. Sharpe, Calmar, CAGR.
    min_trades : int
        Minimum number of trades required.
    min_exposure : float
        Minimum exposure required, e.g. 0.01 means 1%.

    Returns
    -------
    pd.DataFrame
        Filtered valid sweep results.
    """
    if sweep_df is None or sweep_df.empty:
        return pd.DataFrame()

    df = sweep_df.copy()

    required_cols = ['NumTrades', 'ExposurePct', metric]
    missing_cols = [col for col in required_cols if col not in df.columns]
    if missing_cols:
        raise KeyError(f"Missing required columns in sweep results: {missing_cols}")

    for col in required_cols:
        df[col] = pd.to_numeric(df[col], errors='coerce')

    valid = df[
        (df['NumTrades'] >= min_trades) &
        (df['ExposurePct'] >= min_exposure) &
        (df[metric].notna())
    ].copy()

    return valid


def best_params(
    sweep_df: pd.DataFrame,
    metric: str = 'Sharpe',
    min_trades: int = 10,
    min_exposure: float = 0.01
) -> dict:
    """
    Select the best parameter set after filtering invalid rows.

    Unlike the previous implementation, this function does NOT fall back to the
    unfiltered sweep results when no rows pass the constraints. Falling back would
    allow zero-trade rows to be selected.

    Parameters
    ----------
    sweep_df : pd.DataFrame
        Raw sweep results.
    metric : str
        Metric to maximize.
    min_trades : int
        Minimum number of trades required.
    min_exposure : float
        Minimum exposure required.

    Returns
    -------
    dict or None
        Best parameters and score. Returns None if no valid parameter set exists.
    """
    valid = filter_valid_sweep_results(
        sweep_df=sweep_df,
        metric=metric,
        min_trades=min_trades,
        min_exposure=min_exposure
    )

    if valid.empty:
        return None

    best = valid.sort_values(metric, ascending=False).iloc[0]

    return {
        'N': int(best['N']),
        'p': int(best['p']),
        'k': float(best['k']),
        'H': int(best['H']),
        'score': float(best[metric]),
        'NumTrades': int(best['NumTrades']),
        'ExposurePct': float(best['ExposurePct'])
    }
