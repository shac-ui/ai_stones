"""
主程序入口
均线选股系统 —— 基于葛兰碧八大法则

使用方式
--------
1. 单只股票分析（含回测）：
   python main.py --ticker AAPL --period 2y

2. 多股票批量筛选：
   python main.py --screen --tickers AAPL MSFT TSLA NVDA --period 1y

3. 仅查看当前信号（不回测）：
   python main.py --ticker 600519.SS --signal-only

4. 资金管理计算：
   python main.py --position --entry 50.0 --stop 46.5 --capital 100000
"""

import argparse
import sys
import time
import random
import pandas as pd
import yfinance as yf
import warnings

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
# 创建全局 curl_cffi session（模拟 Chrome 浏览器，绕过 Yahoo 限速）
# ─────────────────────────────────────────────
try:
    from curl_cffi import requests as curl_requests
    _SESSION = curl_requests.Session(impersonate="chrome")
except Exception:
    _SESSION = None


def _normalize_df(df: pd.DataFrame) -> pd.DataFrame:
    """统一列名为小写，处理 yfinance 多级列名"""
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [c[0].lower() for c in df.columns]
    else:
        df.columns = [c.lower() for c in df.columns]
    return df.dropna(subset=["close", "volume"])


def fetch_data(ticker: str, period: str = "2y", interval: str = "1d",
               max_retries: int = 4) -> pd.DataFrame:
    """
    下载股票数据，含指数退避重试（应对 YFRateLimitError）。
    使用 Ticker.history() + curl_cffi session 模拟浏览器，规避限速。
    """
    print(f"  正在下载 {ticker} 数据 ({period}, {interval})...")
    last_exc = None
    for attempt in range(max_retries):
        try:
            t = yf.Ticker(ticker, session=_SESSION)
            df = t.history(period=period, interval=interval, auto_adjust=True)
            if not df.empty:
                # 统一列名为小写，去掉 Dividends / Stock Splits 列
                df.columns = [c.lower() for c in df.columns]
                df = df[["open", "high", "low", "close", "volume"]].dropna(subset=["close", "volume"])
                # 时区信息去掉，保留日期
                if hasattr(df.index, "tz") and df.index.tz is not None:
                    df.index = df.index.tz_localize(None)
                return df
            raise ValueError("返回数据为空")
        except Exception as exc:
            last_exc = exc
            wait = (2 ** attempt) + random.uniform(0.5, 1.5)
            print(f"  ⚠ 第{attempt + 1}次尝试失败：{exc}  {wait:.1f}s 后重试...")
            time.sleep(wait)

    raise ValueError(
        f"无法获取 {ticker} 的数据（重试 {max_retries} 次后仍失败）：{last_exc}\n"
        "  建议：稍等片刻后再运行，或检查网络/股票代码是否正确"
    )


def run_single(ticker: str, period: str, capital: float, signal_only: bool):
    """单只股票：生成信号 + 可选回测"""
    from strategy import generate_signals, run_backtest, print_backtest_report, screen_stock

    df = fetch_data(ticker, period=period)
    df = generate_signals(df)

    # ── 选股评分 ────────────────────────────────────
    screen = screen_stock(df)
    print(f"\n{'='*60}")
    print(f"  【{ticker}】选股评分报告")
    print(f"{'='*60}")
    print(f"  综合评分  : {screen['score']}/100  {'✓ 候选股' if screen['qualified'] else '✗ 不入选'}")
    if screen["reasons"]:
        print("  ✅ 满足条件：")
        for r in screen["reasons"]:
            print(f"     · {r}")
    if screen["warnings"]:
        print("  ⚠️  注意事项：")
        for w in screen["warnings"]:
            print(f"     · {w}")

    # ── 最新信号 ────────────────────────────────────
    last = df.iloc[-1]
    print(f"\n  最新收盘价 : {last['close']:.2f}")
    print(f"  MA20      : {last.get('ma20', 'N/A'):.2f}" if not pd.isna(last.get("ma20", float("nan"))) else "  MA20      : N/A")
    print(f"  MA60      : {last.get('ma60', 'N/A'):.2f}" if not pd.isna(last.get("ma60", float("nan"))) else "  MA60      : N/A")
    print(f"  当前信号   : {last.get('signal', 'HOLD')} (评分 {last.get('signal_score', 0)})")
    if last.get("guppy_reason"):
        print(f"  信号说明   : {last.get('guppy_reason')}")

    # ── 最近 5 条信号历史 ───────────────────────────
    sig_hist = df[df["signal"] != "HOLD"].tail(5)
    if not sig_hist.empty:
        print(f"\n  近期信号历史（最近5条）")
        print(f"  {'日期':^12} {'信号':^6} {'评分':^6} {'规则':^8} 说明")
        print(f"  {'-'*55}")
        for idx, row in sig_hist.iterrows():
            date_str = idx.strftime("%Y-%m-%d") if hasattr(idx, "strftime") else str(idx)
            print(
                f"  {date_str:^12} "
                f"{'买入' if row['signal']=='BUY' else '卖出':^6} "
                f"{row.get('signal_score',0):^6} "
                f"{row.get('guppy_rule',''):^8} "
                f"{row.get('guppy_reason','')[:30]}"
            )

    if signal_only:
        return

    # ── 回测 ───────────────────────────────────────
    print(f"\n  开始回测（初始资金 {capital:,.0f} 元）...")
    result = run_backtest(df, ticker=ticker, initial_capital=capital)
    print_backtest_report(result)

    # ── 绘图 ───────────────────────────────────────
    try:
        _plot(df, result, ticker)
    except Exception as e:
        print(f"  绘图跳过：{e}")


def run_screen(tickers: list[str], period: str, top_n: int):
    """多股票批量筛选"""
    from strategy import generate_signals, screen_portfolio

    stock_data = {}
    for i, ticker in enumerate(tickers):
        try:
            df = fetch_data(ticker, period=period)
            df = generate_signals(df)
            stock_data[ticker] = df
        except Exception as e:
            print(f"  ⚠ {ticker} 数据获取失败：{e}")
        # 批量请求之间加随机延时，避免触发限速
        if i < len(tickers) - 1:
            time.sleep(random.uniform(1.0, 2.5))

    if not stock_data:
        print("无有效数据，退出")
        return

    result_df = screen_portfolio(stock_data, top_n=top_n)
    print(f"\n{'='*60}")
    print(f"  批量选股结果（Top {top_n}）")
    print(f"{'='*60}")
    if result_df.empty:
        print("  暂无股票达到入选标准，建议空仓等待")
    else:
        print(result_df[["ticker", "score", "reasons"]].to_string(index=False))
    print(f"{'='*60}")
    print(f"\n  策略核心：永远与强者为伍，强者恒强。")
    print(f"  盈利是空仓等来的，不是满仓追来的。\n")


def run_position(entry: float, stop: float, capital: float):
    """资金管理计算"""
    from strategy import calc_position_size, check_risk_reward

    print(f"\n{'='*60}")
    print(f"  资金管理计算")
    print(f"{'='*60}")
    try:
        pos = calc_position_size(
            total_capital=capital,
            entry_price=entry,
            stop_loss_price=stop,
        )
        print(f"  总资金        : {capital:,.0f} 元")
        print(f"  买入价格      : {entry:.3f}")
        print(f"  止损价格      : {stop:.3f}")
        print(f"  止损比例      : {pos['stop_pct']:.2%}")
        print(f"  建议买入股数  : {pos['shares']:,} 股")
        print(f"  仓位市值      : {pos['position_value']:,.0f} 元 ({pos['position_ratio']:.1%})")
        print(f"  本笔最大风险  : {pos['risk_amount']:,.0f} 元 (占总资金 2%)")

        # 假设 2:1 盈亏比目标价
        target = entry + 2 * (entry - stop)
        rr = check_risk_reward(entry, target, stop)
        print(f"\n  目标价格(2R) : {target:.3f}")
        print(f"  {rr['message']}")
    except ValueError as e:
        print(f"  错误：{e}")
    print(f"{'='*60}\n")


def _plot(df: pd.DataFrame, result, ticker: str):
    """绘制均线 + 买卖信号图"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.dates as mdates

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 9), gridspec_kw={"height_ratios": [3, 1]})
    fig.suptitle(f"{ticker} 均线策略（葛兰碧八大法则）", fontsize=14)

    dates = df.index

    # 价格 & 均线
    ax1.plot(dates, df["close"], color="#333333", linewidth=0.8, label="收盘价")
    colors = {"ma5": "#e74c3c", "ma20": "#3498db", "ma60": "#27ae60", "ma120": "#8e44ad"}
    for col, color in colors.items():
        if col in df.columns:
            ax1.plot(dates, df[col], color=color, linewidth=1.2, label=col.upper(), alpha=0.8)

    # 买卖信号标注
    buys = df[df["signal"] == "BUY"]
    sells = df[df["signal"] == "SELL"]
    ax1.scatter(buys.index, buys["close"] * 0.97, marker="^", color="#e74c3c", s=80, zorder=5, label="买入信号")
    ax1.scatter(sells.index, sells["close"] * 1.03, marker="v", color="#27ae60", s=80, zorder=5, label="卖出信号")

    ax1.legend(loc="upper left", fontsize=8)
    ax1.set_ylabel("价格", fontsize=10)
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    ax1.grid(True, alpha=0.3)

    # 净值曲线
    ax2.plot(result.equity_curve.index, result.equity_curve.values, color="#2980b9", linewidth=1.2)
    ax2.fill_between(result.equity_curve.index, result.equity_curve.values,
                     result.equity_curve.values[0], alpha=0.15, color="#2980b9")
    ax2.set_ylabel("账户净值", fontsize=10)
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    fname = f"{ticker.replace('.', '_')}_strategy.png"
    plt.savefig(fname, dpi=150, bbox_inches="tight")
    print(f"\n  图表已保存：{fname}")
    plt.close()


def main():
    parser = argparse.ArgumentParser(
        description="均线选股系统 —— 基于葛兰碧八大法则",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--ticker", type=str, help="单只股票代码（如 AAPL 或 600519.SS）")
    parser.add_argument("--tickers", nargs="+", help="批量股票代码列表（用于 --screen 模式）")
    parser.add_argument("--period", type=str, default="2y", help="历史数据时长（默认 2y）")
    parser.add_argument("--capital", type=float, default=100_000.0, help="初始资金（默认 10万）")
    parser.add_argument("--screen", action="store_true", help="批量筛选模式")
    parser.add_argument("--signal-only", action="store_true", help="只显示信号，不运行回测")
    parser.add_argument("--top-n", type=int, default=10, help="筛选最多返回 N 只（默认 10）")
    parser.add_argument("--position", action="store_true", help="资金管理计算模式")
    parser.add_argument("--entry", type=float, help="买入价格（与 --position 配合使用）")
    parser.add_argument("--stop", type=float, help="止损价格（与 --position 配合使用）")

    args = parser.parse_args()

    print("\n  ╔══════════════════════════════════════════╗")
    print("  ║   均线选股系统 —— 葛兰碧八大法则        ║")
    print("  ║   两耳不闻窗外事，一心只跟均线走        ║")
    print("  ╚══════════════════════════════════════════╝\n")

    if args.position:
        if not all([args.entry, args.stop]):
            print("  错误：--position 模式需要 --entry 和 --stop 参数")
            sys.exit(1)
        run_position(args.entry, args.stop, args.capital)

    elif args.screen:
        tickers = args.tickers or ["AAPL", "MSFT", "TSLA", "NVDA", "GOOG", "META", "AMZN", "BABA"]
        run_screen(tickers, period=args.period, top_n=args.top_n)

    elif args.ticker:
        run_single(args.ticker, period=args.period, capital=args.capital, signal_only=args.signal_only)

    else:
        print("  请指定运行模式，示例：")
        print("    python main.py --ticker AAPL")
        print("    python main.py --screen --tickers AAPL MSFT TSLA")
        print("    python main.py --position --entry 50 --stop 46.5 --capital 100000")
        parser.print_help()


if __name__ == "__main__":
    main()
