"""
核心回測引擎 / Backtest Engine
事件驅動: 訊號日 t 收盤確認 → t+1 開盤成交
"""
import pandas as pd
import numpy as np
from typing import List, Dict
from .indicators import add_signals


def run_backtest(
    data: pd.DataFrame,
    N: int = 20,
    p: int = 14,
    k: float = 1.0,
    H: int = 5,
    k_stop: float = 1.0,
    cost_per_side: float = 0.0006,
) -> Dict:
    """
    回傳:
      - equity_df: 每日權益序列 (含 position, daily_return)
      - trades: 交易紀錄 list of dict
      - stats: 摘要統計
    """
    df = add_signals(data, N, p, k).reset_index(drop=True)
    n = len(df)

    # 狀態變數
    in_position = False
    entry_idx = None
    entry_price = None
    atr_at_entry = None
    stop_price = None
    exit_due_idx = None  # t+1 + H = 出場開盤 index

    trades = []
    daily_position = np.array(['BIL'] * n, dtype=object)  # QQQ or BIL
    daily_return = np.zeros(n)

    for i in range(n):
        # ---------- 判斷今天是否要出場 (在開盤) ----------
        if in_position:
            # 出場觸發: 時間到 OR 昨日收盤觸發停損
            time_exit = (i == exit_due_idx)
            stop_triggered = False
            if i >= 1 and df.loc[i-1, 'qqq_close'] < stop_price:
                stop_triggered = True

            if time_exit or stop_triggered:
                exit_price = df.loc[i, 'qqq_open']
                # 持倉這一日從 Open 換到 BIL，所以這天報酬 = 開盤前還在 QQQ → 開盤賣出
                # 簡化處理: 出場日當日標記為 BIL，報酬從昨日收盤到今日開盤算 QQQ
                gross = exit_price / entry_price - 1
                net = gross - 2 * cost_per_side
                trades.append({
                    'trade_id': len(trades) + 1,
                    'entry_signal_date': df.loc[entry_idx - 1, 'date'],
                    'entry_fill_date': df.loc[entry_idx, 'date'],
                    'entry_price': entry_price,
                    'atr_at_entry': atr_at_entry,
                    'stop_price': stop_price,
                    'exit_signal_date': df.loc[i - 1, 'date'] if not time_exit else df.loc[i - 1, 'date'],
                    'exit_fill_date': df.loc[i, 'date'],
                    'exit_price': exit_price,
                    'exit_reason': 'stop_loss' if stop_triggered else 'time_exit',
                    'hold_days': i - entry_idx,
                    'gross_return': gross,
                    'net_return': net,
                })
                in_position = False
                entry_idx = entry_price = atr_at_entry = stop_price = exit_due_idx = None

        # ---------- 計算今日報酬 ----------
        if i == 0:
            daily_return[i] = 0
            daily_position[i] = 'BIL'
        else:
            if in_position:
                # 若今天是進場日 i = entry_idx: 開盤買入
                # 報酬 = (今日收盤 / 進場開盤 - 1) - 進場成本
                if i == entry_idx:
                    daily_return[i] = (df.loc[i, 'qqq_close'] / df.loc[i, 'qqq_open'] - 1) - cost_per_side
                else:
                    daily_return[i] = df.loc[i, 'qqq_close'] / df.loc[i-1, 'qqq_close'] - 1
                daily_position[i] = 'QQQ'
            else:
                # 持有 BIL，但若今天剛出場: 早盤賣 QQQ → 換 BIL
                if len(trades) > 0 and trades[-1]['exit_fill_date'] == df.loc[i, 'date']:
                    # 早盤賣 QQQ，從昨收到今開的 QQQ 報酬 + 出場成本
                    qqq_part = df.loc[i, 'qqq_open'] / df.loc[i-1, 'qqq_close'] - 1 - cost_per_side
                    # 開盤後切到 BIL，吃當日 BIL 報酬的部分簡化為 0 (一日內切換)
                    # 並且要扣 BIL 進場成本
                    bil_part = -cost_per_side
                    daily_return[i] = qqq_part + bil_part
                    daily_position[i] = 'BIL'
                else:
                    daily_return[i] = df.loc[i, 'bil_daily_return']
                    daily_position[i] = 'BIL'

        # ---------- 判斷訊號 (今日收盤後) ----------
        if not in_position and df.loc[i, 'entry_signal']:
            # 訊號確認，明天開盤進場
            if i + 1 < n:
                # 預先扣 BIL 賣出成本 (今日 BIL 持有結束)
                # 這個成本已隱含在「明天開盤切換」邏輯中，下面進場日會扣 cost_per_side
                # 為了清晰，把 BIL 賣出成本記在「今日」，QQQ 買入成本記在「明日」
                daily_return[i] -= cost_per_side  # 賣 BIL 成本
                in_position = True
                entry_idx = i + 1
                # 進場價在隔日 Open，但我們現在還不知道 → 在下一個迴圈處理
                # 用 placeholder
                _next_open = df.loc[i + 1, 'qqq_open']
                entry_price = _next_open
                atr_at_entry = df.loc[i, 'atr']
                stop_price = entry_price - k_stop * atr_at_entry
                exit_due_idx = i + 1 + H  # 持有 H 天後的開盤出場

    # 處理回測結束時仍持有的狀況
    if in_position:
        last_i = n - 1
        exit_price = df.loc[last_i, 'qqq_close']
        gross = exit_price / entry_price - 1
        net = gross - 2 * cost_per_side
        trades.append({
            'trade_id': len(trades) + 1,
            'entry_signal_date': df.loc[entry_idx - 1, 'date'],
            'entry_fill_date': df.loc[entry_idx, 'date'],
            'entry_price': entry_price,
            'atr_at_entry': atr_at_entry,
            'stop_price': stop_price,
            'exit_signal_date': df.loc[last_i, 'date'],
            'exit_fill_date': df.loc[last_i, 'date'],
            'exit_price': exit_price,
            'exit_reason': 'force_close_eob',
            'hold_days': last_i - entry_idx,
            'gross_return': gross,
            'net_return': net,
        })

    equity = (1 + pd.Series(daily_return)).cumprod()
    equity_df = pd.DataFrame({
        'date': df['date'],
        'position': daily_position,
        'daily_return': daily_return,
        'equity': equity.values,
    })

    # 基準: QQQ B&H (用 close), SPY B&H
    qqq_bh_ret = df['qqq_close'].pct_change().fillna(0)
    spy_bh_ret = df['spy_close'].pct_change().fillna(0)
    equity_df['qqq_bh_equity'] = (1 + qqq_bh_ret).cumprod().values
    equity_df['spy_bh_equity'] = (1 + spy_bh_ret).cumprod().values

    trades_df = pd.DataFrame(trades)
    return {
        'equity_df': equity_df,
        'trades_df': trades_df,
        'params': {'N': N, 'p': p, 'k': k, 'H': H, 'k_stop': k_stop},
    }
