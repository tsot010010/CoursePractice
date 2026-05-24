"""
報告產出 / Reporting
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
import seaborn as sns
from pathlib import Path


def setup_chinese_font(font_name: str = "Microsoft JhengHei"):
    mpl.rcParams['font.sans-serif'] = [font_name, 'Arial Unicode MS', 'SimHei']
    mpl.rcParams['axes.unicode_minus'] = False


def plot_equity_curves(equity_df: pd.DataFrame, out_path: Path, title_suffix: str = "",
                       dpi: int = 130):
    fig, ax = plt.subplots(figsize=(13, 6.5))
    dates = pd.to_datetime(equity_df['date'])
    ax.plot(dates, equity_df['equity'], label='ATR Breakout 策略 / Strategy', linewidth=1.8, color='#d62728')
    ax.plot(dates, equity_df['qqq_bh_equity'], label='QQQ Buy & Hold', linewidth=1.3, color='#1f77b4', alpha=0.85)
    ax.plot(dates, equity_df['spy_bh_equity'], label='SPY Buy & Hold', linewidth=1.3, color='#2ca02c', alpha=0.85)
    ax.set_yscale('log')
    ax.set_title(f'資金曲線 / Equity Curves (Log Scale){title_suffix}', fontsize=14, weight='bold')
    ax.set_xlabel('日期 / Date')
    ax.set_ylabel('累積權益 / Cumulative Equity (log)')
    ax.legend(loc='upper left', fontsize=11)
    ax.grid(True, alpha=0.3, which='both')
    plt.tight_layout()
    plt.savefig(out_path, dpi=dpi)
    plt.close()


def plot_drawdown(equity_df: pd.DataFrame, out_path: Path, dpi: int = 130):
    fig, ax = plt.subplots(figsize=(13, 4.5))
    eq = equity_df['equity']
    dd = eq / eq.cummax() - 1
    dates = pd.to_datetime(equity_df['date'])
    ax.fill_between(dates, dd * 100, 0, color='#d62728', alpha=0.35)
    ax.plot(dates, dd * 100, color='#8b0000', linewidth=0.9)
    ax.set_title('回撤水下圖 / Drawdown Underwater Chart', fontsize=14, weight='bold')
    ax.set_xlabel('日期 / Date')
    ax.set_ylabel('回撤 / Drawdown (%)')
    ax.grid(True, alpha=0.3)
    ax.axhline(0, color='black', linewidth=0.8)
    plt.tight_layout()
    plt.savefig(out_path, dpi=dpi)
    plt.close()


def plot_param_heatmap(sweep_df: pd.DataFrame, x_param: str, y_param: str, metric: str,
                       out_path: Path, dpi: int = 130, agg: str = 'mean'):
    pivot = sweep_df.pivot_table(index=y_param, columns=x_param, values=metric, aggfunc=agg)
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(pivot, annot=True, fmt='.2f', cmap='RdYlGn', center=0, ax=ax,
                cbar_kws={'label': metric})
    ax.set_title(f'參數熱圖 / Parameter Heatmap: {y_param} × {x_param} → {metric}',
                 fontsize=12, weight='bold')
    plt.tight_layout()
    plt.savefig(out_path, dpi=dpi)
    plt.close()


def plot_wfo_stability(fold_df: pd.DataFrame, out_path: Path, dpi: int = 130):
    """每個 fold 選出的最佳參數視覺化。"""
    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    params = ['best_N', 'best_p', 'best_k', 'best_H']
    titles = ['Lookback N', 'ATR period p', 'ATR mult k', 'Hold days H']
    for ax, par, title in zip(axes.flat, params, titles):
        ax.bar(fold_df['fold'], fold_df[par], color='#1f77b4', alpha=0.75, edgecolor='black')
        ax.set_title(f'{title} 各 fold 最佳值', weight='bold')
        ax.set_xlabel('Fold')
        ax.set_ylabel(par)
        ax.grid(True, alpha=0.3)
    plt.suptitle('WFO 參數穩定性 / Parameter Stability Across Folds', fontsize=14, weight='bold')
    plt.tight_layout()
    plt.savefig(out_path, dpi=dpi)
    plt.close()


def plot_is_oos_comparison(fold_df: pd.DataFrame, out_path: Path, dpi: int = 130):
    fig, ax = plt.subplots(figsize=(11, 5.5))
    x = fold_df['fold']
    width = 0.35
    ax.bar(x - width/2, fold_df['is_sharpe'], width, label='IS Sharpe', color='#1f77b4', alpha=0.85)
    ax.bar(x + width/2, fold_df['oos_sharpe'], width, label='OOS Sharpe', color='#d62728', alpha=0.85)
    ax.axhline(0, color='black', linewidth=0.8)
    ax.set_title('IS vs OOS Sharpe — 衰減檢視', fontsize=13, weight='bold')
    ax.set_xlabel('Fold')
    ax.set_ylabel('Sharpe Ratio')
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=dpi)
    plt.close()


def write_summary_md(out_path: Path, sanity: dict, default_metrics_table: pd.DataFrame,
                     wfo_sharpe_df: pd.DataFrame, wfo_calmar_df: pd.DataFrame):
    lines = []
    lines.append("# ATR Breakout QQQ — 回測報告 / Backtest Report\n")
    lines.append("## 1. 資料健全性 / Data Sanity\n")
    for k, v in sanity.items():
        lines.append(f"- **{k}**: {v}")
    lines.append("\n## 2. 預設參數回測 / Default Params Backtest\n")
    lines.append(default_metrics_table.to_markdown(index=False, floatfmt=".4f"))
    lines.append("\n## 3. WFO — Sharpe-Optimized\n")
    lines.append(wfo_sharpe_df.to_markdown(index=False, floatfmt=".4f"))
    lines.append("\n## 4. WFO — Calmar-Optimized\n")
    lines.append(wfo_calmar_df.to_markdown(index=False, floatfmt=".4f"))
    out_path.write_text("\n".join(lines), encoding='utf-8')
