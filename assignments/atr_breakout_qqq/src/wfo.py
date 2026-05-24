"""
Walk-Forward Optimization utilities.

Rolling WFO:
- In-sample window: configurable, usually 4 years
- Out-of-sample window: configurable, usually 1 year
- Step size: configurable, usually 1 year
"""
import pandas as pd
import numpy as np

from .sweep import parameter_sweep, best_params
from .backtest import run_backtest
from .metrics import compute_metrics


def build_folds(
    data: pd.DataFrame,
    is_years: int,
    oos_years: int,
    step_years: int
) -> list:
    """
    Build rolling walk-forward folds.

    Parameters
    ----------
    data : pd.DataFrame
        Input market data with a date column.
    is_years : int
        In-sample period length in years.
    oos_years : int
        Out-of-sample period length in years.
    step_years : int
        Rolling step length in years.

    Returns
    -------
    list
        List of fold dictionaries.
    """
    start = data['date'].min()
    end = data['date'].max()

    folds = []
    cursor = start
    fold_id = 1

    while True:
        is_start = cursor
        is_end = is_start + pd.DateOffset(years=is_years)
        oos_start = is_end
        oos_end = oos_start + pd.DateOffset(years=oos_years)

        if oos_end > end + pd.Timedelta(days=1):
            if oos_start >= end:
                break
            oos_end = end + pd.Timedelta(days=1)

        folds.append({
            'fold': fold_id,
            'is_start': is_start,
            'is_end': is_end,
            'oos_start': oos_start,
            'oos_end': oos_end,
        })

        cursor = cursor + pd.DateOffset(years=step_years)
        fold_id += 1

        if oos_end >= end + pd.Timedelta(days=1):
            break

    return folds


def run_wfo(
    data: pd.DataFrame,
    sweep_cfg: dict,
    wfo_cfg: dict,
    k_stop: float,
    cost_per_side: float,
    objective: str = 'Sharpe'
) -> dict:
    """
    Run walk-forward optimization.

    Each fold:
    1. Runs parameter sweep on the in-sample period.
    2. Selects best parameters after validity filtering.
    3. Applies selected parameters to the out-of-sample period.
    4. Records IS/OOS metrics.

    The selection filter prevents zero-trade or near-zero-exposure parameter sets
    from being selected just because they have artificially high Sharpe/Calmar.
    """
    folds = build_folds(
        data,
        wfo_cfg['is_years'],
        wfo_cfg['oos_years'],
        wfo_cfg['step_years']
    )

    min_trades = int(wfo_cfg.get('min_trades_filter', 10))
    min_exposure = float(wfo_cfg.get('min_exposure_filter', 0.01))

    print(f"\n=== WFO ({objective}-optimized): {len(folds)} folds ===")
    print(
        f"Selection filter: NumTrades >= {min_trades}, "
        f"ExposurePct >= {min_exposure:.2%}"
    )

    fold_results = []
    oos_equity_pieces = []
    oos_trades_pieces = []

    for f in folds:
        is_data = data[
            (data['date'] >= f['is_start']) &
            (data['date'] < f['is_end'])
        ].reset_index(drop=True)

        oos_data = data[
            (data['date'] >= f['oos_start']) &
            (data['date'] < f['oos_end'])
        ].reset_index(drop=True)

        if len(is_data) < 252 or len(oos_data) < 60:
            print(
                f"Fold {f['fold']}: skipped because data is insufficient "
                f"(IS rows={len(is_data)}, OOS rows={len(oos_data)})"
            )

            fold_results.append({
                'fold': f['fold'],
                'status': 'skipped_insufficient_data',
                'is_start': f['is_start'].date(),
                'is_end': f['is_end'].date(),
                'oos_start': f['oos_start'].date(),
                'oos_end': f['oos_end'].date(),
                'best_N': np.nan,
                'best_p': np.nan,
                'best_k': np.nan,
                'best_H': np.nan,
                'selection_score': np.nan,
                'selection_trades': np.nan,
                'selection_exposure': np.nan,
                'is_sharpe': np.nan,
                'oos_sharpe': np.nan,
                'is_calmar': np.nan,
                'oos_calmar': np.nan,
                'oos_cagr': np.nan,
                'oos_mdd': np.nan,
                'oos_winrate': np.nan,
                'oos_trades': np.nan,
                'degradation_sharpe': np.nan,
            })
            continue

        print(
            f"\nFold {f['fold']}: "
            f"IS {f['is_start'].date()} ~ {f['is_end'].date()} | "
            f"OOS {f['oos_start'].date()} ~ {f['oos_end'].date()}"
        )

        is_sweep = parameter_sweep(
            is_data,
            sweep_cfg,
            k_stop,
            cost_per_side,
            desc=f"  Fold {f['fold']} IS"
        )

        bp = best_params(
            is_sweep,
            metric=objective,
            min_trades=min_trades,
            min_exposure=min_exposure
        )

        if bp is None:
            print(
                f"  Fold {f['fold']}: skipped because no valid parameter set "
                f"passed the selection filter."
            )

            fold_results.append({
                'fold': f['fold'],
                'status': 'skipped_no_valid_params',
                'is_start': f['is_start'].date(),
                'is_end': f['is_end'].date(),
                'oos_start': f['oos_start'].date(),
                'oos_end': f['oos_end'].date(),
                'best_N': np.nan,
                'best_p': np.nan,
                'best_k': np.nan,
                'best_H': np.nan,
                'selection_score': np.nan,
                'selection_trades': np.nan,
                'selection_exposure': np.nan,
                'is_sharpe': np.nan,
                'oos_sharpe': np.nan,
                'is_calmar': np.nan,
                'oos_calmar': np.nan,
                'oos_cagr': np.nan,
                'oos_mdd': np.nan,
                'oos_winrate': np.nan,
                'oos_trades': np.nan,
                'degradation_sharpe': np.nan,
            })
            continue

        print(
            f"  Selected params: "
            f"N={bp['N']}, p={bp['p']}, k={bp['k']}, H={bp['H']}, "
            f"{objective}={bp['score']:.4f}, "
            f"NumTrades={bp['NumTrades']}, "
            f"ExposurePct={bp['ExposurePct']:.2%}"
        )

        # Re-run IS using the selected parameters for comparable metrics.
        is_res = run_backtest(
            is_data,
            N=bp['N'],
            p=bp['p'],
            k=bp['k'],
            H=bp['H'],
            k_stop=k_stop,
            cost_per_side=cost_per_side
        )
        is_metrics = compute_metrics(is_res['equity_df'], is_res['trades_df'])

        # Apply IS-selected parameters to OOS.
        oos_res = run_backtest(
            oos_data,
            N=bp['N'],
            p=bp['p'],
            k=bp['k'],
            H=bp['H'],
            k_stop=k_stop,
            cost_per_side=cost_per_side
        )
        oos_metrics = compute_metrics(oos_res['equity_df'], oos_res['trades_df'])

        degradation_sharpe = (
            (is_metrics['Sharpe'] - oos_metrics['Sharpe']) / is_metrics['Sharpe']
            if is_metrics['Sharpe'] and is_metrics['Sharpe'] > 0
            else np.nan
        )

        fold_results.append({
            'fold': f['fold'],
            'status': 'ok',
            'is_start': f['is_start'].date(),
            'is_end': f['is_end'].date(),
            'oos_start': f['oos_start'].date(),
            'oos_end': f['oos_end'].date(),
            'best_N': bp['N'],
            'best_p': bp['p'],
            'best_k': bp['k'],
            'best_H': bp['H'],
            'selection_score': bp['score'],
            'selection_trades': bp['NumTrades'],
            'selection_exposure': bp['ExposurePct'],
            'is_sharpe': is_metrics['Sharpe'],
            'oos_sharpe': oos_metrics['Sharpe'],
            'is_calmar': is_metrics['Calmar'],
            'oos_calmar': oos_metrics['Calmar'],
            'oos_cagr': oos_metrics['CAGR'],
            'oos_mdd': oos_metrics['MaxDrawdown'],
            'oos_winrate': oos_metrics['WinRate'],
            'oos_trades': oos_metrics['NumTrades'],
            'degradation_sharpe': degradation_sharpe,
        })

        # Collect OOS equity curve.
        eq_piece = oos_res['equity_df'].copy()
        eq_piece['fold'] = f['fold']
        oos_equity_pieces.append(eq_piece)

        # Collect OOS trades.
        if len(oos_res['trades_df']) > 0:
            tp = oos_res['trades_df'].copy()
            tp['fold'] = f['fold']
            oos_trades_pieces.append(tp)

    fold_df = pd.DataFrame(fold_results)

    if oos_equity_pieces:
        oos_eq = pd.concat(oos_equity_pieces, ignore_index=True)
        oos_eq['equity_continuous'] = (1 + oos_eq['daily_return']).cumprod()
    else:
        oos_eq = pd.DataFrame()

    if oos_trades_pieces:
        oos_trades = pd.concat(oos_trades_pieces, ignore_index=True)
    else:
        oos_trades = pd.DataFrame()

    return {
        'fold_df': fold_df,
        'oos_equity': oos_eq,
        'oos_trades': oos_trades,
        'objective': objective,
    }
