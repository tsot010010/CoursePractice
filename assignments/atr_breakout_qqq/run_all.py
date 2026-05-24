"""
ATR Breakout QQQ full pipeline.
Usage: python run_all.py
"""
import yaml
import pandas as pd
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

from src.data_loader import load_qqq, load_spy, load_bil, align_data, sanity_check
from src.backtest import run_backtest
from src.metrics import compute_metrics, metrics_to_df
from src.sweep import parameter_sweep, best_params, filter_valid_sweep_results
from src.wfo import run_wfo
from src.report import (
    setup_chinese_font,
    plot_equity_curves,
    plot_drawdown,
    plot_param_heatmap,
    plot_wfo_stability,
    plot_is_oos_comparison,
    write_summary_md
)


MIN_TRADES_FOR_SELECTION = 10
MIN_EXPOSURE_FOR_SELECTION = 0.01


def main():
    cfg = yaml.safe_load(open('config.yaml', encoding='utf-8'))
    out_dir = Path(cfg['reporting']['output_dir'])
    out_dir.mkdir(exist_ok=True)
    setup_chinese_font(cfg['reporting']['font_zh'])

    # ===== Step 1: Load data =====
    print("=" * 60)
    print("Step 1: Loading data")
    print("=" * 60)

    qqq = load_qqq(
        cfg['data']['qqq_path'],
        cfg['data']['start_date'],
        cfg['data']['end_date']
    )
    spy = load_spy(
        cfg['data']['spy_path'],
        cfg['data']['start_date'],
        cfg['data']['end_date']
    )
    bil = load_bil(
        cfg['data']['bil_path'],
        cfg['data']['start_date'],
        cfg['data']['end_date'],
        use_yfinance_adj=cfg['data']['bil_use_yfinance_adj']
    )

    data = align_data(qqq, spy, bil)
    sanity = sanity_check(data)

    print("\nSanity Check:")
    for k, v in sanity.items():
        print(f"  {k}: {v}")

    data.to_parquet(out_dir / 'aligned_data.parquet', index=False)

    # ===== Step 2: Default backtest =====
    print("\n" + "=" * 60)
    print("Step 2: Default backtest")
    print("=" * 60)

    s = cfg['strategy']
    cps = cfg['execution']['cost_per_side']

    res = run_backtest(
        data,
        N=s['N'],
        p=s['p'],
        k=s['k'],
        H=s['H'],
        k_stop=s['k_stop'],
        cost_per_side=cps
    )

    m_strat = compute_metrics(res['equity_df'], res['trades_df'], 'equity')

    m_qqq = compute_metrics(
        res['equity_df'].assign(
            daily_return=res['equity_df']['qqq_bh_equity'].pct_change().fillna(0)
        ),
        None,
        'qqq_bh_equity'
    )

    m_spy = compute_metrics(
        res['equity_df'].assign(
            daily_return=res['equity_df']['spy_bh_equity'].pct_change().fillna(0)
        ),
        None,
        'spy_bh_equity'
    )

    # Buy & Hold benchmarks are fully invested by definition.
    # This avoids misleading ExposurePct = 0 when no trades_df is provided.
    m_qqq['ExposurePct'] = 1.0
    m_spy['ExposurePct'] = 1.0

    metrics_table = metrics_to_df(
        [m_strat, m_qqq, m_spy],
        ['ATR Strategy', 'QQQ B&H', 'SPY B&H']
    )

    metrics_table.to_csv(out_dir / 'default_metrics.csv', index=False)
    res['equity_df'].to_csv(out_dir / 'default_equity.csv', index=False)
    res['trades_df'].to_csv(out_dir / 'default_trades.csv', index=False)

    print("\nDefault metrics:")
    print(metrics_table.to_string(index=False))

    plot_equity_curves(
        res['equity_df'],
        out_dir / 'fig_equity_default.png',
        title_suffix=' Default Params',
        dpi=cfg['reporting']['figure_dpi']
    )

    plot_drawdown(
        res['equity_df'],
        out_dir / 'fig_drawdown_default.png',
        dpi=cfg['reporting']['figure_dpi']
    )

    # ===== Step 3: Parameter Sweep =====
    print("\n" + "=" * 60)
    print("Step 3: Parameter Sweep")
    print("=" * 60)

    sweep_df = parameter_sweep(
        data,
        cfg['sweep'],
        s['k_stop'],
        cps,
        desc='Full Sweep'
    )

    sweep_df.to_csv(out_dir / 'sweep_full.csv', index=False)
    print(f"\n  Raw sweep completed: {len(sweep_df)} rows")

    sweep_df_valid_sharpe = filter_valid_sweep_results(
        sweep_df,
        metric='Sharpe',
        min_trades=MIN_TRADES_FOR_SELECTION,
        min_exposure=MIN_EXPOSURE_FOR_SELECTION
    )

    sweep_df_valid_calmar = filter_valid_sweep_results(
        sweep_df,
        metric='Calmar',
        min_trades=MIN_TRADES_FOR_SELECTION,
        min_exposure=MIN_EXPOSURE_FOR_SELECTION
    )

    # For heatmaps, use the union of valid rows under common metrics.
    # In practice Sharpe-valid and Calmar-valid should usually be very similar,
    # but saving both helps with diagnostics.
    sweep_df_valid_sharpe.to_csv(out_dir / 'sweep_valid_sharpe.csv', index=False)
    sweep_df_valid_calmar.to_csv(out_dir / 'sweep_valid_calmar.csv', index=False)

    print(
        f"  Valid Sharpe rows: {len(sweep_df_valid_sharpe)} "
        f"(NumTrades >= {MIN_TRADES_FOR_SELECTION}, "
        f"ExposurePct >= {MIN_EXPOSURE_FOR_SELECTION:.2%})"
    )
    print(
        f"  Valid Calmar rows: {len(sweep_df_valid_calmar)} "
        f"(NumTrades >= {MIN_TRADES_FOR_SELECTION}, "
        f"ExposurePct >= {MIN_EXPOSURE_FOR_SELECTION:.2%})"
    )

    bp_sharpe = best_params(
        sweep_df,
        metric='Sharpe',
        min_trades=MIN_TRADES_FOR_SELECTION,
        min_exposure=MIN_EXPOSURE_FOR_SELECTION
    )

    bp_calmar = best_params(
        sweep_df,
        metric='Calmar',
        min_trades=MIN_TRADES_FOR_SELECTION,
        min_exposure=MIN_EXPOSURE_FOR_SELECTION
    )

    print(f"  Sharpe-best after validity filter: {bp_sharpe}")
    print(f"  Calmar-best after validity filter: {bp_calmar}")

    if bp_sharpe is None:
        print("  WARNING: No valid Sharpe-best parameter set found after filtering.")
    if bp_calmar is None:
        print("  WARNING: No valid Calmar-best parameter set found after filtering.")

    heatmap_sources = {
        'Sharpe': sweep_df_valid_sharpe,
        'Calmar': sweep_df_valid_calmar
    }

    for metric, heatmap_df in heatmap_sources.items():
        if heatmap_df.empty:
            print(f"  WARNING: Skip {metric} heatmaps because no valid rows passed the filter.")
            continue

        plot_param_heatmap(
            heatmap_df,
            x_param='k',
            y_param='N',
            metric=metric,
            out_path=out_dir / f'fig_heatmap_NxK_{metric}.png',
            dpi=cfg['reporting']['figure_dpi']
        )

        plot_param_heatmap(
            heatmap_df,
            x_param='H',
            y_param='p',
            metric=metric,
            out_path=out_dir / f'fig_heatmap_pxH_{metric}.png',
            dpi=cfg['reporting']['figure_dpi']
        )

    # ===== Step 4: Walk-Forward Optimization =====
    print("\n" + "=" * 60)
    print("Step 4: Walk-Forward Optimization")
    print("=" * 60)

    wfo_sharpe = run_wfo(
        data,
        cfg['sweep'],
        cfg['wfo'],
        s['k_stop'],
        cps,
        objective='Sharpe'
    )

    wfo_calmar = run_wfo(
        data,
        cfg['sweep'],
        cfg['wfo'],
        s['k_stop'],
        cps,
        objective='Calmar'
    )

    wfo_sharpe['fold_df'].to_csv(out_dir / 'wfo_sharpe.csv', index=False)
    wfo_calmar['fold_df'].to_csv(out_dir / 'wfo_calmar.csv', index=False)

    if len(wfo_sharpe['oos_equity']) > 0:
        wfo_sharpe['oos_equity'].to_csv(out_dir / 'wfo_sharpe_oos_equity.csv', index=False)

    if len(wfo_calmar['oos_equity']) > 0:
        wfo_calmar['oos_equity'].to_csv(out_dir / 'wfo_calmar_oos_equity.csv', index=False)

    plot_wfo_stability(
        wfo_sharpe['fold_df'],
        out_dir / 'fig_wfo_stability_sharpe.png',
        dpi=cfg['reporting']['figure_dpi']
    )

    plot_wfo_stability(
        wfo_calmar['fold_df'],
        out_dir / 'fig_wfo_stability_calmar.png',
        dpi=cfg['reporting']['figure_dpi']
    )

    plot_is_oos_comparison(
        wfo_sharpe['fold_df'],
        out_dir / 'fig_is_oos_sharpe.png',
        dpi=cfg['reporting']['figure_dpi']
    )

    plot_is_oos_comparison(
        wfo_calmar['fold_df'],
        out_dir / 'fig_is_oos_calmar.png',
        dpi=cfg['reporting']['figure_dpi']
    )


if __name__ == '__main__':
    main()
