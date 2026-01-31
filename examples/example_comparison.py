import pandas as pd
import numpy as np
from indicators.donchian import DonchianBox
from indicators.quantile import QuantileBox
from indicators.bollinger import BollingerBox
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


def run_strategy(data, indicator, strategy_name):
    strategy = BoxBreakoutStrategy(
        indicator=indicator,
        position_size_pct=0.95,
        risk_reward_ratio=5.0
    )
    
    engine = BacktestEngine(
        initial_capital=100000,
        commission_rate=0.0003,
        slippage=0.0001
    )
    
    result = engine.run(data, strategy, stock_code='SAMPLE')
    
    metrics = PerformanceMetrics.calculate_all_metrics(
        equity_curve=result['equity_curve'],
        trades=result['trades'],
        initial_capital=engine.initial_capital
    )
    
    return {
        'equity_curve': result['equity_curve'],
        'trades': result['trades'],
        'metrics': metrics
    }


def main():
    print("=" * 60)
    print("三种箱体策略对比分析")
    print("=" * 60)
    
    data = generate_sample_data(days=252)
    print(f"\n数据加载完成: {len(data)} 条记录")
    
    print("\n运行 Donchian 箱体策略...")
    donchian_indicator = DonchianBox(window=20)
    donchian_result = run_strategy(data, donchian_indicator, 'Donchian')
    
    print("运行分位数箱体策略...")
    quantile_indicator = QuantileBox(window=20, lower_quantile=0.05, upper_quantile=0.95)
    quantile_result = run_strategy(data, quantile_indicator, 'Quantile')
    
    print("运行布林带箱体策略...")
    bollinger_indicator = BollingerBox(window=20, num_std=2.0, bandwidth_threshold=0.1)
    bollinger_result = run_strategy(data, bollinger_indicator, 'Bollinger')
    
    print("\n" + "=" * 60)
    print("策略对比结果")
    print("=" * 60)
    
    results_dict = {
        'Donchian': donchian_result,
        'Quantile': quantile_result,
        'Bollinger': bollinger_result
    }
    
    comparison_df = pd.DataFrame({
        name: {
            '总收益率(%)': result['metrics']['total_return_pct'],
            '年化收益率(%)': result['metrics']['annualized_return_pct'],
            '夏普比率': result['metrics']['sharpe_ratio'],
            '最大回撤(%)': result['metrics']['max_drawdown_pct'],
            '交易次数': result['metrics']['total_trades'],
            '胜率(%)': result['metrics']['win_rate_pct'],
            '盈亏比': result['metrics']['avg_win_loss_ratio'],
            '利润因子': result['metrics']['profit_factor']
        }
        for name, result in results_dict.items()
    }).T
    
    print("\n")
    print(comparison_df.to_string())
    
    print("\n最佳策略:")
    best_strategy = comparison_df['总收益率(%)'].idxmax()
    print(f"  按总收益率: {best_strategy} ({comparison_df.loc[best_strategy, '总收益率(%)']:.2f}%)")
    
    best_sharpe = comparison_df['夏普比率'].idxmax()
    print(f"  按夏普比率: {best_sharpe} ({comparison_df.loc[best_sharpe, '夏普比率']:.2f})")
    
    best_winrate = comparison_df['胜率(%)'].idxmax()
    print(f"  按胜率: {best_winrate} ({comparison_df.loc[best_winrate, '胜率(%)']:.2f}%)")
    
    print("\n生成对比图表...")
    visualizer = BacktestVisualizer()
    visualizer.plot_comparison(results_dict, title='三种箱体策略对比')
    
    print("\n对比分析完成!")


if __name__ == '__main__':
    main()
