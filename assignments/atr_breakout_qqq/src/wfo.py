"""
Walk-Forward Optimization
Rolling, IS=4yr, OOS=1yr, step=1yr
"""
import pandas as pd
import numpy as np
from .sweep import parameter_sweep, best_params
from .backtest import run_backtest
from .metrics import compute_metrics


def build_folds(data: pd.DataFrame, is_years: int, oos_years: int, step_years: int) -> list:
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
            # 截斷最後 fold 的 OOS
            if oos_start >= end:
                break
            oos_end = end + pd.Timedelta(days=1)
        folds.append({
            'fold': fold_id,
            'is_start': is_start, 'is_end': is_end,
            'oos_start': oos_start, 'oos_end': oos_end,
        })
        cursor = cursor + pd.DateOffset(years=step_years)
        fold_id += 1
        if oos_end >= end + pd.Timedelta(days=1):
            break
    return folds


def run_wfo(data: pd.DataFrame, sweep_cfg: dict, wfo_cfg: dict, k_stop: float,
            cost_per_side: float, objective: str = 'Sharpe') -> dict:
    folds = build_folds(data, wfo_cfg['is_years'], wfo_cfg['oos_years'], wfo_cfg['step_years'])
    print(f"\n=== WFO ({objective}-optimized) — {len(folds)} folds ===")

    fold_results = []
    oos_equity_pieces = []
    oos_trades_pieces = []

    for f in folds:
        is_data = data[(data['date'] >= f['is_start']) & (data['date'] < f['is_end'])].reset_index(drop=True)
        oos_data = data[(data['date'] >= f['oos_start']) & (data['date'] < f['oos_end'])].reset_index(drop=True)
        if len(is_data) < 252 or len(oos_data) < 60:
            print(f"Fold {f['fold']}: 資料不足，跳過")
            continue

        print(f"\nFold {f['fold']}: IS {f['is_start'].date()}~{f['is_end'].date()} | OOS {f['oos_start'].date()}~{f['oos_end'].date()}")
        is_sweep = parameter_sweep(is_data, sweep_cfg, k_stop, cost_per_side,
                                   desc=f"  Fold{f['fold']} IS")
        bp = best_params(is_sweep, metric=objective, min_trades=wfo_cfg['min_trades_filter'])
        if bp is None:
            print(f"  → IS 找不到合格參數，跳過")
            continue

        # OOS 用 IS 最佳參數跑
        oos_res = run_backtest(oos_data, N=bp['N'], p=bp['p'], k=bp['k'], H=bp['H'],
                               k_stop=k_stop, cost_per_side=cost_per_side)
        oos_metrics = compute_metrics(oos_res['equity_df'], oos_res['trades_df'])

        # IS 績效 (用最佳參數重跑)
        is_res = run_backtest(is_data, N=bp['N'], p=bp['p'], k=bp['k'], H=bp['H'],
                              k_stop=k_stop, cost_per_side=cost_per_side)
        is_metrics = compute_metrics(is_res['equity_df'], is_res['trades_df'])

        fold_results.append({
            'fold': f['fold'],
            'is_start': f['is_start'].date(), 'is_end': f['is_end'].date(),
            'oos_start': f['oos_start'].date(), 'oos_end': f['oos_end'].date(),
            'best_N': bp['N'], 'best_p': bp['p'], 'best_k': bp['k'], 'best_H': bp['H'],
            'is_sharpe': is_metrics['Sharpe'], 'oos_sharpe': oos_metrics['Sharpe'],
            'is_calmar': is_metrics['Calmar'], 'oos_calmar': oos_metrics['Calmar'],
            'oos_cagr': oos_metrics['CAGR'], 'oos_mdd': oos_metrics['MaxDrawdown'],
            'oos_winrate': oos_metrics['WinRate'], 'oos_trades': oos_metrics['NumTrades'],
            'degradation_sharpe': (is_metrics['Sharpe'] - oos_metrics['Sharpe']) / is_metrics['Sharpe']
                                  if is_metrics['Sharpe'] and is_metrics['Sharpe'] > 0 else np.nan,
        })

        # 拼接 OOS equity
        eq_piece = oos_res['equity_df'].copy()
        eq_piece['fold'] = f['fold']
        oos_equity_pieces.append(eq_piece)
        if len(oos_res['trades_df']) > 0:
            tp = oos_res['trades_df'].copy()
            tp['fold'] = f['fold']
            oos_trades_pieces.append(tp)

    fold_df = pd.DataFrame(fold_results)
    # 拼接 OOS 資金曲線
    if oos_equity_pieces:
        oos_eq = pd.concat(oos_equity_pieces, ignore_index=True)
        # 重新計算連續權益
        oos_eq['equity_continuous'] = (1 + oos_eq['daily_return']).cumprod()
    else:
        oos_eq = pd.DataFrame()
    oos_trades = pd.concat(oos_trades_pieces, ignore_index=True) if oos_trades_pieces else pd.DataFrame()

    return {
        'fold_df': fold_df,
        'oos_equity': oos_eq,
        'oos_trades': oos_trades,
        'objective': objective,
    }
