# ai_stones —— 均线选股系统

> 两耳不闻窗外事，一心只跟均线走
> 盈利是空仓等来的，不是满仓追来的

基于 **MA 均线指标** + **葛兰碧八大法则** 的量化选股与买卖系统。

## 快速开始

```bash
# 安装依赖
pip install pandas numpy yfinance matplotlib mplfinance

# 单只股票分析 + 回测
python3 main.py --ticker AAPL --period 2y --capital 100000

# 批量选股筛选
python3 main.py --screen --tickers AAPL MSFT TSLA NVDA GOOG

# 只看当前信号
python3 main.py --ticker AAPL --signal-only

# 计算仓位大小（买入价50，止损46.5，总资金10万）
python3 main.py --position --entry 50 --stop 46.5 --capital 100000
```

## 详细说明

请阅读 [STRATEGY_GUIDE.md](./STRATEGY_GUIDE.md)

## 模块结构

```
strategy/
├── ma_indicators.py    # MA均线 + 葛兰碧八大法则信号
├── signal_generator.py # 综合信号（趋势过滤 + 量价验证）
├── risk_manager.py     # 资金管理 / 止损 / 回撤控制
├── stock_screener.py   # 选股评分与批量筛选
└── backtester.py       # 回测引擎 + 绩效报告
```
