"""
MA 均线指标模块
- 计算多周期均线 (MA5, MA10, MA20, MA50, MA60, MA120, MA250)
- 实现葛兰碧八大法则信号检测
"""

import pandas as pd
import numpy as np


# ─────────────────────────────────────────────
# MA 计算
# ─────────────────────────────────────────────

MA_PERIODS = [5, 10, 20, 50, 60, 120, 250]


def calc_ma(df: pd.DataFrame, periods: list[int] = None) -> pd.DataFrame:
    """
    在 DataFrame 上计算多条均线，返回带 ma_{n} 列的副本。
    df 需包含 'close' 列。
    """
    if periods is None:
        periods = MA_PERIODS
    df = df.copy()
    for p in periods:
        df[f"ma{p}"] = df["close"].rolling(window=p, min_periods=p).mean()
    return df


# ─────────────────────────────────────────────
# 葛兰碧八大法则信号
# ─────────────────────────────────────────────
#
# 以 MA20（月线均线）为核心，兼容任意均线参数。
#
# 四大买入法则
# BUY1  均线走平或上升，价格从下方突破均线 → 突破买入
# BUY2  价格在均线上方运行后短期回调触及均线但未跌破，再度上扬 → 回踩买入
# BUY3  价格在均线上方运行，短暂下穿均线后迅速收回均线上方 → 假跌买入
# BUY4  价格远低于均线（超跌）且均线仍向上，出现反弹迹象 → 超跌买入
#
# 四大卖出法则
# SELL1 均线走平或下降，价格从上方跌破均线 → 跌破卖出
# SELL2 价格在均线下方运行后短期反弹触及均线但未突破，再度下跌 → 反弹卖出
# SELL3 价格在均线下方运行，短暂上穿均线后迅速跌回均线下方 → 假突破卖出
# SELL4 价格远高于均线（超买）且均线仍向下，出现见顶迹象 → 超涨卖出


def _slope(series: pd.Series, window: int = 5) -> pd.Series:
    """用滚动线性回归斜率替代简单差分，减少噪声。"""
    x = np.arange(window)

    def _lr(y):
        if len(y) < window or np.isnan(y).any():
            return np.nan
        return np.polyfit(x, y, 1)[0]

    return series.rolling(window).apply(_lr, raw=True)


def guppy_signals(
    df: pd.DataFrame,
    ma_col: str = "ma20",
    price_col: str = "close",
    slope_window: int = 5,
    deviation_threshold: float = 0.08,
) -> pd.DataFrame:
    """
    对 df 检测葛兰碧八大法则信号，返回带以下新列的副本：

    guppy_signal  : int
        +1 = 买入信号, -1 = 卖出信号, 0 = 无信号
    guppy_rule    : str
        触发的具体规则名称 (BUY1..BUY4 / SELL1..SELL4 / "")
    guppy_reason  : str
        中文说明

    参数
    ----
    deviation_threshold : 价格偏离均线比例阈值（超买/超卖判断），默认 8%
    """
    df = df.copy()
    ma = df[ma_col]
    price = df[price_col]

    # 均线斜率（正 = 上升, 负 = 下降）
    ma_slope = _slope(ma, slope_window)

    # 价格与均线的相对位置
    above = price > ma  # True = 价格在均线上方
    prev_above = above.shift(1)

    # 偏离度
    deviation = (price - ma) / ma

    signals = pd.Series(0, index=df.index)
    rules = pd.Series("", index=df.index)
    reasons = pd.Series("", index=df.index)

    for i in range(1, len(df)):
        idx = df.index[i]
        prev_idx = df.index[i - 1]

        ma_up = ma_slope.iloc[i] > 0
        ma_flat = abs(ma_slope.iloc[i]) < (ma.iloc[i] * 0.0005)  # 极小斜率视为走平
        ma_down = ma_slope.iloc[i] < 0

        price_above = above.iloc[i]
        price_prev_above = above.iloc[i - 1]

        dev = deviation.iloc[i]

        # ── 买入法则 ──────────────────────────────────────
        # BUY1: 均线走平或上升 + 价格从下穿越到上（金叉）
        if (ma_up or ma_flat) and (not price_prev_above) and price_above:
            signals.iloc[i] = 1
            rules.iloc[i] = "BUY1"
            reasons.iloc[i] = "均线走平/上升，价格向上突破均线（突破买入）"

        # BUY2: 价格在均线上方，均线上升，价格从上方回踩均线附近（偏离<2%）再上扬
        elif (
            ma_up
            and price_above
            and price_prev_above
            and 0 < dev < 0.02
        ):
            signals.iloc[i] = 1
            rules.iloc[i] = "BUY2"
            reasons.iloc[i] = "价格回踩上升均线，轻触即弹（回踩买入）"

        # BUY3: 价格在均线上方，短暂跌破后本K线收回均线上方
        elif (
            ma_up
            and price_above
            and (not price_prev_above)
            and dev > -0.01
        ):
            signals.iloc[i] = 1
            rules.iloc[i] = "BUY3"
            reasons.iloc[i] = "价格短暂跌破均线后迅速收回（假跌买入）"

        # BUY4: 均线上升，价格大幅低于均线（超跌），当日价格开始反弹（收盘>开盘）
        elif (
            ma_up
            and dev < -deviation_threshold
            and df["close"].iloc[i] > df["open"].iloc[i]
        ):
            signals.iloc[i] = 1
            rules.iloc[i] = "BUY4"
            reasons.iloc[i] = f"超跌 {dev:.1%}，均线仍上行，出现反弹（超跌买入）"

        # ── 卖出法则 ──────────────────────────────────────
        # SELL1: 均线走平或下降 + 价格从上穿越到下（死叉）
        elif (ma_down or ma_flat) and price_prev_above and (not price_above):
            signals.iloc[i] = -1
            rules.iloc[i] = "SELL1"
            reasons.iloc[i] = "均线走平/下降，价格向下跌破均线（跌破卖出）"

        # SELL2: 价格在均线下方，均线下降，价格从下方反弹触及均线附近（偏离<2%）后回落
        elif (
            ma_down
            and (not price_above)
            and (not price_prev_above)
            and -0.02 < dev < 0
        ):
            signals.iloc[i] = -1
            rules.iloc[i] = "SELL2"
            reasons.iloc[i] = "价格反弹触及下降均线即受阻回落（反弹卖出）"

        # SELL3: 价格在均线下方，短暂突破后本K线跌回均线下方
        elif (
            ma_down
            and (not price_above)
            and price_prev_above
            and dev > -0.01
        ):
            signals.iloc[i] = -1
            rules.iloc[i] = "SELL3"
            reasons.iloc[i] = "价格短暂突破均线后迅速跌回（假突破卖出）"

        # SELL4: 均线下降，价格大幅高于均线（超买），当日出现阴线
        elif (
            ma_down
            and dev > deviation_threshold
            and df["close"].iloc[i] < df["open"].iloc[i]
        ):
            signals.iloc[i] = -1
            rules.iloc[i] = "SELL4"
            reasons.iloc[i] = f"超涨 {dev:.1%}，均线仍下行，出现见顶（超涨卖出）"

    df["guppy_signal"] = signals
    df["guppy_rule"] = rules
    df["guppy_reason"] = reasons
    return df
