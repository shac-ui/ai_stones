"""
买卖信号生成器
- 多均线趋势过滤（MA5 / MA20 / MA60 多头排列 / 空头排列）
- 量价配合验证
- 综合评分输出最终买卖决策
"""

import pandas as pd
import numpy as np
from .ma_indicators import calc_ma, guppy_signals, MA_PERIODS


# ─────────────────────────────────────────────
# 辅助：多均线趋势判断
# ─────────────────────────────────────────────

def trend_alignment(df: pd.DataFrame) -> pd.Series:
    """
    判断每日均线排列状态：
     2 = 完全多头排列 (MA5 > MA20 > MA60)
     1 = 部分多头（MA5 > MA20）
     0 = 混乱
    -1 = 部分空头（MA5 < MA20）
    -2 = 完全空头排列 (MA5 < MA20 < MA60)
    """
    result = pd.Series(0, index=df.index)
    if not all(c in df.columns for c in ["ma5", "ma20", "ma60"]):
        return result

    bull_full = (df["ma5"] > df["ma20"]) & (df["ma20"] > df["ma60"])
    bull_part = (df["ma5"] > df["ma20"]) & (df["ma20"] <= df["ma60"])
    bear_full = (df["ma5"] < df["ma20"]) & (df["ma20"] < df["ma60"])
    bear_part = (df["ma5"] < df["ma20"]) & (df["ma20"] >= df["ma60"])

    result[bull_full] = 2
    result[bull_part] = 1
    result[bear_full] = -2
    result[bear_part] = -1
    return result


# ─────────────────────────────────────────────
# 辅助：量价验证
# ─────────────────────────────────────────────

def volume_confirm(df: pd.DataFrame, vol_ratio_thresh: float = 1.2) -> pd.Series:
    """
    成交量是否放量确认（相对 20 日均量）。
    返回 True / False 序列。
    """
    avg_vol = df["volume"].rolling(20, min_periods=5).mean()
    return df["volume"] > avg_vol * vol_ratio_thresh


# ─────────────────────────────────────────────
# 核心：信号生成
# ─────────────────────────────────────────────

def generate_signals(
    df: pd.DataFrame,
    ma_primary: str = "ma20",
    vol_ratio_thresh: float = 1.2,
    deviation_threshold: float = 0.08,
) -> pd.DataFrame:
    """
    输入原始 OHLCV DataFrame（列名：open/high/low/close/volume），
    输出包含以下列的完整 DataFrame：

    ma5, ma10, ma20, ma50, ma60, ma120, ma250
    guppy_signal    : 葛兰碧原始信号 (+1/-1/0)
    guppy_rule      : 触发规则
    guppy_reason    : 中文说明
    trend           : 均线排列状态 (-2~2)
    vol_confirm     : 量能是否确认
    signal          : 最终信号  BUY / SELL / HOLD
    signal_score    : 综合评分 (0~100)
    signal_detail   : 信号说明
    """
    df = calc_ma(df, MA_PERIODS)
    df = guppy_signals(
        df,
        ma_col=ma_primary,
        deviation_threshold=deviation_threshold,
    )
    df["trend"] = trend_alignment(df)
    df["vol_confirm"] = volume_confirm(df, vol_ratio_thresh)

    signals_out = []
    scores = []
    details = []

    for i in range(len(df)):
        row = df.iloc[i]
        guppy = row["guppy_signal"]
        trend = row["trend"]
        vol = row["vol_confirm"]
        rule = row["guppy_rule"]
        reason = row["guppy_reason"]

        score = 0
        sig = "HOLD"
        detail_parts = []

        if guppy == 1:
            base = 40
            # 趋势加分
            trend_bonus = {2: 30, 1: 15, 0: 0, -1: -10, -2: -20}.get(trend, 0)
            # 量能加分
            vol_bonus = 20 if vol else 0
            # 规则强度加分（BUY1/BUY2 更强）
            rule_bonus = {"BUY1": 10, "BUY2": 8, "BUY3": 5, "BUY4": 3}.get(rule, 0)

            score = max(0, min(100, base + trend_bonus + vol_bonus + rule_bonus))
            detail_parts.append(f"[{rule}] {reason}")
            detail_parts.append(f"趋势排列={trend}  量能确认={vol}")
            if score >= 60:
                sig = "BUY"

        elif guppy == -1:
            base = 40
            trend_bonus = {-2: 30, -1: 15, 0: 0, 1: -10, 2: -20}.get(trend, 0)
            vol_bonus = 20 if vol else 0
            rule_bonus = {"SELL1": 10, "SELL2": 8, "SELL3": 5, "SELL4": 3}.get(rule, 0)

            score = max(0, min(100, base + trend_bonus + vol_bonus + rule_bonus))
            detail_parts.append(f"[{rule}] {reason}")
            detail_parts.append(f"趋势排列={trend}  量能确认={vol}")
            if score >= 60:
                sig = "SELL"
        else:
            score = 0

        signals_out.append(sig)
        scores.append(score)
        details.append(" | ".join(detail_parts))

    df["signal"] = signals_out
    df["signal_score"] = scores
    df["signal_detail"] = details
    return df
