"""
回测引擎
- 模拟「等待→出击→斩获→再等待」的交易循环
- 记录每笔交易的买卖点、盈亏、持仓时间
- 计算关键绩效指标（总收益率、年化、最大回撤、胜率、盈亏比）
"""

import pandas as pd
import numpy as np
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class Trade:
    ticker: str
    entry_date: pd.Timestamp
    entry_price: float
    entry_signal: str
    shares: int
    stop_loss: float
    exit_date: Optional[pd.Timestamp] = None
    exit_price: Optional[float] = None
    exit_reason: str = ""
    pnl: float = 0.0
    pnl_pct: float = 0.0
    highest_price: float = 0.0


@dataclass
class BacktestResult:
    trades: list[Trade] = field(default_factory=list)
    equity_curve: pd.Series = field(default_factory=pd.Series)

    # 绩效指标
    total_return: float = 0.0
    annual_return: float = 0.0
    max_drawdown: float = 0.0
    win_rate: float = 0.0
    profit_factor: float = 0.0
    avg_win: float = 0.0
    avg_loss: float = 0.0
    reward_risk_ratio: float = 0.0
    total_trades: int = 0
    sharpe_ratio: float = 0.0


def run_backtest(
    df: pd.DataFrame,
    ticker: str = "STOCK",
    initial_capital: float = 100_000.0,
    risk_ratio: float = 0.02,
    max_position_ratio: float = 0.30,
    trailing_stop_pct: float = 0.08,
    hard_stop_pct: float = 0.07,
    commission_rate: float = 0.001,
    min_signal_score: int = 60,
) -> BacktestResult:
    """
    对含 'signal'/'signal_score'/'ma20' 列的 DataFrame 运行回测。

    主要逻辑
    --------
    1. 遇到 BUY 信号且 signal_score >= min_signal_score 时开仓
    2. 止损条件：价格跌破止损线 OR 追踪止损触发
    3. 止盈条件：遇到 SELL 信号 OR 价格大幅偏离均线（获利了结）
    4. 严格执行：错不过夜（当日信号当日处理）
    """
    from .risk_manager import calc_atr, trailing_stop, DrawdownMonitor

    result = BacktestResult()
    capital = initial_capital
    position: Optional[Trade] = None
    equity_list = []
    drawdown_monitor = DrawdownMonitor(max_drawdown_pct=0.20)

    atr = calc_atr(df)

    for i, (idx, row) in enumerate(df.iterrows()):
        close = row["close"]

        # ── 持仓中：更新最高价 & 检查止损/止盈 ─────────
        if position is not None:
            position.highest_price = max(position.highest_price, close)
            trail_price = trailing_stop(close, position.highest_price, trailing_stop_pct)

            exit_reason = ""
            exit_price = close

            # 追踪止损
            if close <= trail_price and position.highest_price > position.entry_price * 1.05:
                exit_reason = f"追踪止损触发（最高{position.highest_price:.2f}，追踪止损线{trail_price:.2f}）"
            # 硬止损
            elif close <= position.stop_loss:
                exit_reason = f"硬止损触发（止损线{position.stop_loss:.2f}）"
            # 信号止盈
            elif row.get("signal") == "SELL" and row.get("signal_score", 0) >= min_signal_score:
                exit_reason = f"卖出信号止盈 [{row.get('guppy_rule','')}]"

            if exit_reason:
                pnl = (exit_price - position.entry_price) * position.shares
                commission = exit_price * position.shares * commission_rate
                pnl -= commission
                pnl_pct = (exit_price - position.entry_price) / position.entry_price

                position.exit_date = idx
                position.exit_price = exit_price
                position.exit_reason = exit_reason
                position.pnl = round(pnl, 2)
                position.pnl_pct = round(pnl_pct, 4)

                capital += position.shares * exit_price - commission
                result.trades.append(position)
                position = None

        # ── 空仓：检查买入信号 ────────────────────────
        if position is None:
            sig = row.get("signal", "HOLD")
            score = row.get("signal_score", 0)

            if sig == "BUY" and score >= min_signal_score:
                # 计算止损价
                atr_val = atr.iloc[i] if not pd.isna(atr.iloc[i]) else close * 0.02
                stop_loss = max(close - 2.0 * atr_val, close * (1 - hard_stop_pct))

                # 仓位计算
                risk_amount = capital * risk_ratio
                stop_dist = close - stop_loss
                if stop_dist <= 0:
                    equity_list.append(capital)
                    continue

                shares_by_risk = risk_amount / stop_dist
                shares_by_cap = (capital * max_position_ratio) / close
                shares = int(min(shares_by_risk, shares_by_cap))
                shares = max(100, (shares // 100) * 100)

                cost = shares * close * (1 + commission_rate)
                if cost > capital:
                    equity_list.append(capital)
                    continue

                capital -= cost
                position = Trade(
                    ticker=ticker,
                    entry_date=idx,
                    entry_price=close,
                    entry_signal=row.get("guppy_rule", ""),
                    shares=shares,
                    stop_loss=stop_loss,
                    highest_price=close,
                )

        # 当日账户净值
        if position is not None:
            equity = capital + position.shares * close
        else:
            equity = capital
        equity_list.append(equity)

        dd_status = drawdown_monitor.update(equity)
        # 超过账户最大回撤 → 强制清仓
        if dd_status["alert"] and position is not None:
            pnl = (close - position.entry_price) * position.shares
            commission = close * position.shares * commission_rate
            pnl -= commission
            position.exit_date = idx
            position.exit_price = close
            position.exit_reason = f"账户回撤{dd_status['drawdown']:.1%}超限，强制清仓"
            position.pnl = round(pnl, 2)
            position.pnl_pct = round((close - position.entry_price) / position.entry_price, 4)
            capital += position.shares * close - commission
            result.trades.append(position)
            position = None

    # 结束时强制平仓
    if position is not None:
        close = df.iloc[-1]["close"]
        pnl = (close - position.entry_price) * position.shares
        position.exit_date = df.index[-1]
        position.exit_price = close
        position.exit_reason = "回测结束平仓"
        position.pnl = round(pnl, 2)
        position.pnl_pct = round((close - position.entry_price) / position.entry_price, 4)
        capital += position.shares * close
        result.trades.append(position)

    # ── 绩效统计 ─────────────────────────────────────
    result.equity_curve = pd.Series(equity_list, index=df.index)
    result.total_return = round((result.equity_curve.iloc[-1] - initial_capital) / initial_capital, 4)
    result.total_trades = len(result.trades)

    if len(result.trades) > 0:
        wins = [t for t in result.trades if t.pnl > 0]
        losses = [t for t in result.trades if t.pnl <= 0]
        result.win_rate = round(len(wins) / len(result.trades), 4)
        result.avg_win = round(np.mean([t.pnl_pct for t in wins]), 4) if wins else 0.0
        result.avg_loss = round(np.mean([t.pnl_pct for t in losses]), 4) if losses else 0.0
        total_profit = sum(t.pnl for t in wins)
        total_loss = abs(sum(t.pnl for t in losses))
        result.profit_factor = round(total_profit / total_loss, 2) if total_loss > 0 else float("inf")
        result.reward_risk_ratio = round(
            abs(result.avg_win / result.avg_loss), 2
        ) if result.avg_loss != 0 else float("inf")

    # 年化收益
    days = (df.index[-1] - df.index[0]).days
    if days > 0:
        result.annual_return = round((1 + result.total_return) ** (365 / days) - 1, 4)

    # 最大回撤
    eq = result.equity_curve
    rolling_max = eq.cummax()
    dd = (eq - rolling_max) / rolling_max
    result.max_drawdown = round(dd.min(), 4)

    # Sharpe（假设无风险利率 3%，日频）
    daily_ret = eq.pct_change().dropna()
    if daily_ret.std() > 0:
        result.sharpe_ratio = round(
            (daily_ret.mean() - 0.03 / 252) / daily_ret.std() * np.sqrt(252), 2
        )

    return result


def print_backtest_report(result: BacktestResult):
    """打印回测报告"""
    print("=" * 60)
    print("          均线策略（葛兰碧八大法则）回测报告")
    print("=" * 60)
    print(f"  总收益率      : {result.total_return:+.2%}")
    print(f"  年化收益率    : {result.annual_return:+.2%}")
    print(f"  最大回撤      : {result.max_drawdown:.2%}")
    print(f"  夏普比率      : {result.sharpe_ratio:.2f}")
    print(f"  总交易次数    : {result.total_trades}")
    print(f"  胜率          : {result.win_rate:.2%}")
    print(f"  盈亏比        : {result.reward_risk_ratio:.2f}")
    print(f"  盈利因子      : {result.profit_factor:.2f}")
    print(f"  平均盈利幅度  : {result.avg_win:+.2%}")
    print(f"  平均亏损幅度  : {result.avg_loss:+.2%}")
    print("-" * 60)
    if result.trades:
        print(f"{'日期':^12} {'规则':^8} {'买价':^8} {'卖价':^8} {'盈亏%':^8} {'原因'}")
        print("-" * 60)
        for t in result.trades:
            entry_dt = t.entry_date.strftime("%Y-%m-%d") if hasattr(t.entry_date, "strftime") else str(t.entry_date)
            exit_dt = t.exit_date.strftime("%Y-%m-%d") if hasattr(t.exit_date, "strftime") else str(t.exit_date)
            print(
                f"  {entry_dt} → {exit_dt}  "
                f"[{t.entry_signal:^6}]  "
                f"买:{t.entry_price:.2f}  卖:{t.exit_price:.2f}  "
                f"{'↑' if t.pnl > 0 else '↓'}{t.pnl_pct:+.2%}  "
                f"{t.exit_reason}"
            )
    print("=" * 60)
