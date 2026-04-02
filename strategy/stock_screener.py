"""
选股筛选器
基于「两耳不闻窗外事，一心只跟均线走」原则
筛选条件：
1. 价格站稳 MA20 上方
2. MA5 > MA20 > MA60（多头排列）
3. MA20 近期斜率向上（趋势）
4. 量能有效（近期成交活跃）
5. 非超买状态（价格未过度偏离均线）
"""

import pandas as pd
import numpy as np
from .ma_indicators import calc_ma
from .signal_generator import trend_alignment, volume_confirm


def screen_stock(
    df: pd.DataFrame,
    min_score: int = 60,
    lookback: int = 3,
    max_deviation: float = 0.15,
    min_ma_slope_days: int = 3,
) -> dict:
    """
    对单只股票的历史数据打分，返回是否符合买入候选条件。

    参数
    ----
    df              : OHLCV DataFrame（已含 ma 列，或自动计算）
    min_score       : 最低筛选得分（满分 100）
    lookback        : 信号确认回望天数（防止单日假信号）
    max_deviation   : 价格偏离 MA20 最大允许值（避免追高）
    min_ma_slope_days: MA20 连续上行最少天数

    返回 dict
    ---------
    qualified   : bool
    score       : int
    reasons     : list[str]
    warnings    : list[str]
    """
    from .ma_indicators import MA_PERIODS

    if "ma20" not in df.columns:
        df = calc_ma(df, MA_PERIODS)

    reasons = []
    warnings = []
    score = 0

    last = df.iloc[-1]
    close = last["close"]
    ma5 = last.get("ma5", np.nan)
    ma20 = last.get("ma20", np.nan)
    ma60 = last.get("ma60", np.nan)

    if pd.isna(ma20):
        return {"qualified": False, "score": 0, "reasons": [], "warnings": ["数据不足，无法计算MA20"]}

    # ── 条件 1：价格站上 MA20 ────────────────────────────
    if close > ma20:
        score += 20
        reasons.append(f"价格({close:.2f}) > MA20({ma20:.2f})，站稳均线上方")
    else:
        warnings.append(f"价格({close:.2f}) 低于 MA20({ma20:.2f})，暂不符合")

    # ── 条件 2：多头排列 MA5>MA20>MA60 ──────────────────
    if not pd.isna(ma5) and not pd.isna(ma60):
        if ma5 > ma20 > ma60:
            score += 25
            reasons.append(f"完全多头排列 MA5({ma5:.2f}) > MA20({ma20:.2f}) > MA60({ma60:.2f})")
        elif ma5 > ma20:
            score += 10
            reasons.append(f"部分多头 MA5 > MA20")
            warnings.append("MA60 尚未确认，需继续观察")
        else:
            warnings.append("均线排列偏弱，不满足多头要求")

    # ── 条件 3：MA20 连续上行 ─────────────────────────────
    if len(df) >= min_ma_slope_days + 1:
        ma20_recent = df["ma20"].iloc[-(min_ma_slope_days + 1):]
        if all(ma20_recent.diff().dropna() > 0):
            score += 20
            reasons.append(f"MA20 连续 {min_ma_slope_days} 日上行")
        elif ma20_recent.iloc[-1] > ma20_recent.iloc[0]:
            score += 10
            reasons.append("MA20 整体向上但未完全连续")
        else:
            warnings.append("MA20 斜率不稳定")

    # ── 条件 4：量能活跃（近 lookback 日均量 > 20日均量 80%）─
    vol_20 = df["volume"].iloc[-20:].mean() if len(df) >= 20 else df["volume"].mean()
    vol_recent = df["volume"].iloc[-lookback:].mean()
    if vol_recent > vol_20 * 0.8:
        score += 15
        reasons.append(f"量能活跃（近{lookback}日均量/20日均量={vol_recent/vol_20:.1%}）")
    else:
        warnings.append("成交量萎缩，等待放量信号")

    # ── 条件 5：未超买（价格偏离 MA20 在合理范围）───────────
    deviation = (close - ma20) / ma20
    if deviation <= max_deviation:
        score += 20
        reasons.append(f"价格偏离MA20仅 {deviation:.1%}，无追高风险")
    else:
        score -= 10
        warnings.append(f"价格偏离MA20达 {deviation:.1%}，注意追高风险，建议等待回踩")

    qualified = score >= min_score
    return {
        "qualified": qualified,
        "score": score,
        "reasons": reasons,
        "warnings": warnings,
    }


def screen_portfolio(
    stock_data: dict[str, pd.DataFrame],
    min_score: int = 60,
    top_n: int = 10,
    **kwargs,
) -> pd.DataFrame:
    """
    对多只股票批量筛选，返回按评分排序的候选股票列表。

    参数
    ----
    stock_data : { ticker: df } 字典
    min_score  : 最低入选分数
    top_n      : 最多返回 N 只候选股

    返回 DataFrame，列：ticker / score / reasons / warnings / qualified
    """
    results = []
    for ticker, df in stock_data.items():
        try:
            res = screen_stock(df, min_score=min_score, **kwargs)
            results.append(
                {
                    "ticker": ticker,
                    "score": res["score"],
                    "qualified": res["qualified"],
                    "reasons": "; ".join(res["reasons"]),
                    "warnings": "; ".join(res["warnings"]),
                }
            )
        except Exception as e:
            results.append(
                {
                    "ticker": ticker,
                    "score": 0,
                    "qualified": False,
                    "reasons": "",
                    "warnings": f"计算异常: {e}",
                }
            )

    result_df = pd.DataFrame(results)
    result_df = result_df[result_df["qualified"]].sort_values("score", ascending=False)
    return result_df.head(top_n).reset_index(drop=True)
