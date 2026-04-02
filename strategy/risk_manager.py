"""
资金管理与风险控制模块
核心原则：让利润奔跑，让亏损止步
- 固定仓位 / 固定风险仓位计算
- 止损位计算（均线止损 / ATR止损）
- 回撤监控
- 盈亏比检验
"""

import pandas as pd
import numpy as np


# ─────────────────────────────────────────────
# ATR 计算
# ─────────────────────────────────────────────

def calc_atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """平均真实波动范围（ATR）"""
    high = df["high"]
    low = df["low"]
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [high - low, (high - prev_close).abs(), (low - prev_close).abs()], axis=1
    ).max(axis=1)
    return tr.rolling(period, min_periods=period).mean()


# ─────────────────────────────────────────────
# 仓位计算
# ─────────────────────────────────────────────

def calc_position_size(
    total_capital: float,
    entry_price: float,
    stop_loss_price: float,
    risk_ratio: float = 0.02,
    max_position_ratio: float = 0.30,
) -> dict:
    """
    固定风险仓位计算（每笔最多亏损 total_capital 的 risk_ratio）。

    参数
    ----
    total_capital      : 总资金
    entry_price        : 买入价格
    stop_loss_price    : 止损价格
    risk_ratio         : 单笔最大风险比例，默认 2%
    max_position_ratio : 单只股票最大仓位比例，默认 30%

    返回 dict
    ---------
    shares          : 建议买入股数
    position_value  : 仓位市值
    position_ratio  : 占总资金比例
    risk_amount     : 本笔风险金额
    stop_distance   : 止损距离（元/点）
    stop_pct        : 止损比例
    """
    if entry_price <= stop_loss_price:
        raise ValueError("止损价必须低于买入价")

    risk_amount = total_capital * risk_ratio
    stop_distance = entry_price - stop_loss_price
    stop_pct = stop_distance / entry_price

    # 根据风险金额算出最大可买股数
    shares_by_risk = risk_amount / stop_distance
    # 按最大仓位限制
    shares_by_cap = (total_capital * max_position_ratio) / entry_price

    shares = int(min(shares_by_risk, shares_by_cap))
    # A股最小交易单位 100 股
    shares = max(100, (shares // 100) * 100)

    position_value = shares * entry_price
    return {
        "shares": shares,
        "position_value": round(position_value, 2),
        "position_ratio": round(position_value / total_capital, 4),
        "risk_amount": round(risk_amount, 2),
        "stop_distance": round(stop_distance, 3),
        "stop_pct": round(stop_pct, 4),
    }


# ─────────────────────────────────────────────
# 止损位计算
# ─────────────────────────────────────────────

def calc_stop_loss(
    df: pd.DataFrame,
    entry_idx,
    method: str = "atr",
    ma_col: str = "ma20",
    atr_multiplier: float = 2.0,
    hard_stop_pct: float = 0.07,
) -> dict:
    """
    计算止损价格。

    method:
        'atr'   : 买入价 - ATR * atr_multiplier
        'ma'    : 跌破 ma_col 止损
        'fixed' : 固定比例 hard_stop_pct
    """
    entry_price = df.loc[entry_idx, "close"]
    atr = calc_atr(df)

    if method == "atr":
        atr_val = atr.loc[entry_idx]
        if pd.isna(atr_val):
            stop = entry_price * (1 - hard_stop_pct)
        else:
            stop = entry_price - atr_multiplier * atr_val
    elif method == "ma":
        if ma_col in df.columns:
            stop = df.loc[entry_idx, ma_col] * 0.995  # 均线下方 0.5%
        else:
            stop = entry_price * (1 - hard_stop_pct)
    else:
        stop = entry_price * (1 - hard_stop_pct)

    # 止损不能超过固定最大止损
    hard_stop = entry_price * (1 - hard_stop_pct)
    stop = max(stop, hard_stop)

    return {
        "entry_price": round(entry_price, 3),
        "stop_loss": round(stop, 3),
        "stop_pct": round((entry_price - stop) / entry_price, 4),
        "method": method,
    }


# ─────────────────────────────────────────────
# 移动止盈（追踪止损）
# ─────────────────────────────────────────────

def trailing_stop(
    current_price: float,
    highest_price: float,
    trail_pct: float = 0.08,
) -> float:
    """
    追踪止损价 = 历史最高价 * (1 - trail_pct)
    当 current_price < 追踪止损价时触发卖出。
    """
    return round(highest_price * (1 - trail_pct), 3)


# ─────────────────────────────────────────────
# 回撤监控
# ─────────────────────────────────────────────

class DrawdownMonitor:
    """
    账户级别的回撤监控。
    超过 max_drawdown_pct 时发出清仓警告。
    """

    def __init__(self, max_drawdown_pct: float = 0.20):
        self.max_drawdown_pct = max_drawdown_pct
        self._peak_value = None

    def update(self, current_value: float) -> dict:
        """
        更新当前净值，返回回撤状态。

        返回 dict
        ---------
        peak            : 历史峰值
        current         : 当前净值
        drawdown        : 当前回撤比例
        alert           : True = 超过最大回撤阈值，建议清仓
        """
        if self._peak_value is None or current_value > self._peak_value:
            self._peak_value = current_value

        drawdown = (self._peak_value - current_value) / self._peak_value
        alert = drawdown >= self.max_drawdown_pct

        return {
            "peak": round(self._peak_value, 2),
            "current": round(current_value, 2),
            "drawdown": round(drawdown, 4),
            "alert": alert,
        }

    def reset(self):
        self._peak_value = None


# ─────────────────────────────────────────────
# 盈亏比检验
# ─────────────────────────────────────────────

def check_risk_reward(
    entry: float,
    target: float,
    stop: float,
    min_ratio: float = 2.0,
) -> dict:
    """
    检验盈亏比是否达标。
    盈亏比 = (target - entry) / (entry - stop)，要求 >= min_ratio。
    """
    risk = entry - stop
    reward = target - entry
    if risk <= 0:
        return {"valid": False, "ratio": 0, "message": "止损价格设置错误"}

    ratio = reward / risk
    valid = ratio >= min_ratio
    return {
        "valid": valid,
        "ratio": round(ratio, 2),
        "risk": round(risk, 3),
        "reward": round(reward, 3),
        "message": f"盈亏比 {ratio:.1f}:1 {'✓ 达标' if valid else '✗ 不达标，放弃交易'}",
    }
