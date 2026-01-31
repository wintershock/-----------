import pandas as pd
import numpy as np
from indicators.donchian import DonchianBox
from backtest.engine import BacktestEngine
from backtest.strategy import BoxBreakoutStrategy
from analysis.metrics import PerformanceMetrics
from analysis.visualizer import BacktestVisualizer


def generate_sample_data(days=252):
    np.random.seed(42)
    dates = pd.date_range('2023-01-01', periods=days, freq='D')
    
    trend = np.linspace(100, 120, days)
    noise = np.random.randn(days) * 3
    close = trend + noise
    
    high = close + np.random.rand(days) * 2
    low = close - np.random.rand(days) * 2
    open_price = close + np.random.randn(days) * 0.5
    volume = np.random.randint(10000, 100000, days)
    
    df = pd.DataFrame({
        'date': dates,
        'open': open_price,
        'high': high,
        'low': low,
        'close': close,
        'volume': volume
    })
    df = df.set_index('date')
    
    return df


def main():
    print("=" * 60)
    print("Donchian 箱体突破策略回测示例")
    print("=" * 60)
    
    data = generate_sample_data(days=252)
    print(f"\n数据加载完成: {len(data)} 条记录")
    print(f"日期范围: {data.index[0]} 至 {data.index[-1]}")
    
    indicator = DonchianBox(window=20)
    print(f"\n使用 Donchian 箱体指标，窗口长度: {indicator.params['window']}")
    
    strategy = BoxBreakoutStrategy(
        indicator=indicator,
        position_size_pct=0.95,
        risk_reward_ratio=5.0
    )
    print(f"策略参数: 仓位比例 95%, 风险收益比 1:5")
    
    engine = BacktestEngine(
        initial_capital=100000,
        commission_rate=0.0003,
        slippage=0.0001
    )
    print(f"\n回测引擎: 初始资金 {engine.initial_capital:,.0f}, 手续费率 {engine.commission_rate:.2%}")
    
    print("\n开始回测...")
    result = engine.run(data, strategy, stock_code='SAMPLE')
    
    print("\n" + "=" * 60)
    print("回测结果")
    print("=" * 60)
    
    metrics = PerformanceMetrics.calculate_all_metrics(
        equity_curve=result['equity_curve'],
        trades=result['trades'],
        initial_capital=engine.initial_capital
    )
    
    print(f"\n初始资金: {metrics['initial_capital']:,.2f}")
    print(f"最终权益: {metrics['final_equity']:,.2f}")
    print(f"总收益率: {metrics['total_return_pct']:.2f}%")
    print(f"年化收益率: {metrics['annualized_return_pct']:.2f}%")
    
    print(f"\n夏普比率: {metrics['sharpe_ratio']:.2f}")
    print(f"索提诺比率: {metrics['sortino_ratio']:.2f}")
    print(f"卡玛比率: {metrics['calmar_ratio']:.2f}")
    
    print(f"\n最大回撤: {metrics['max_drawdown_pct']:.2f}%")
    
    print(f"\n总交易次数: {metrics['total_trades']}")
    print(f"胜率: {metrics['win_rate_pct']:.2f}%")
    print(f"盈亏比: {metrics['avg_win_loss_ratio']:.2f}")
    print(f"利润因子: {metrics['profit_factor']:.2f}")
    
    if len(result['trades']) > 0:
        print(f"\n平均每笔盈亏: {metrics['avg_trade_pnl']:.2f}")
        print(f"平均每笔收益率: {metrics['avg_trade_pnl_pct']:.2f}%")
        
        print("\n前 5 笔交易:")
        print(result['trades'].head().to_string())
    
    print("\n生成可视化图表...")
    visualizer = BacktestVisualizer()
    
    signals_df = strategy.generate_signals(data)
    signals_df['date'] = signals_df.index
    
    visualizer.plot_equity_curve(result['equity_curve'])
    visualizer.plot_drawdown(result['equity_curve'])
    
    if len(result['trades']) > 0:
        visualizer.plot_trades(result['trades'])
    
    visualizer.plot_price_with_signals(
        data.reset_index(),
        signals_df,
        box_columns=('don_upper', 'don_middle', 'don_lower'),
        title='Donchian 箱体与交易信号'
    )
    
    print("\n回测完成!")


if __name__ == '__main__':
    main()
