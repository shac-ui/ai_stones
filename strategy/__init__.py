"""
均线选股策略系统
基于 MA 指标 + 葛兰碧八大法则
"""

from .ma_indicators import calc_ma, guppy_signals
from .signal_generator import generate_signals
from .risk_manager import (
    calc_atr,
    calc_position_size,
    calc_stop_loss,
    trailing_stop,
    DrawdownMonitor,
    check_risk_reward,
)
from .stock_screener import screen_stock, screen_portfolio
from .backtester import run_backtest, print_backtest_report

__all__ = [
    "calc_ma",
    "guppy_signals",
    "generate_signals",
    "calc_atr",
    "calc_position_size",
    "calc_stop_loss",
    "trailing_stop",
    "DrawdownMonitor",
    "check_risk_reward",
    "screen_stock",
    "screen_portfolio",
    "run_backtest",
    "print_backtest_report",
]
