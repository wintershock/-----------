from data.loader import DataLoader
from data.preprocessor import DataPreprocessor
from indicators.donchian import DonchianBox
from backtest.engine import BacktestEngine
from backtest.strategy import BoxBreakoutStrategy
from analysis.metrics import PerformanceMetrics
from analysis.visualizer import BacktestVisualizer


# === 配置常量 (Config Constants) === #
# 数据源配置
TABLE_NAME = 'stock_daily'
USE_SAMPLE_TABLE = False  # 若你的表名固定（例如 399001daily），改成 True 并设置 SAMPLE_TABLE_NAME
SAMPLE_TABLE_NAME = '399001daily'

# 行情过滤条件
STOCK_CODE = '000001.SZ'          # 如果表里没有股票代码列，可保留占位符
START_DATE = '2023-01-01'
END_DATE = '2023-12-31'

# 列名相关
DATE_COLUMN = 'trade_date'        # 若原表是 `date`，可在 COLUMN_MAPPING 里映射
STOCK_CODE_FIELD = 'stock_code'   # 若表没有代码列，改为 None
COLUMN_LIST = [DATE_COLUMN, 'open', 'high', 'low', 'close', 'volume']
COLUMN_MAPPING = {
    # 例: 'date': 'trade_date'
}
ENSURE_COLUMNS = {
    # 为没有 volume 的表填充 0
    'volume': 0
}


def main():
    print("=" * 60)
    print("基于 SQL 数据的箱体策略回测")
    print("=" * 60)
    
    print("\n步骤 1: 连接数据库并加载数据")
    try:
        loader = DataLoader(config_path='config/config.yaml')

        table_name = SAMPLE_TABLE_NAME if USE_SAMPLE_TABLE else TABLE_NAME
        print(f"使用数据表: {table_name}")
        print(f"股票代码: {STOCK_CODE}")
        print(f"日期范围: {START_DATE} 至 {END_DATE}")

        data = loader.load_data(
            stock_code=STOCK_CODE,
            start_date=START_DATE,
            end_date=END_DATE,
            table_name=table_name,
            columns=COLUMN_LIST,
            date_column=DATE_COLUMN,
            stock_code_field=STOCK_CODE_FIELD,
            column_mapping=COLUMN_MAPPING if COLUMN_MAPPING else None,
            ensure_columns=ENSURE_COLUMNS if ENSURE_COLUMNS else None
        )
        
        print(f"数据加载成功: {len(data)} 条记录")
        
    except FileNotFoundError:
        print("\n配置文件未找到，请先配置 config/config.yaml")
        print("可以参考 config/config.example.yaml 进行配置")
        return
    except Exception as e:
        print(f"\n数据加载失败: {e}")
        print("请检查数据库连接配置和数据表结构")
        return
    
    print("\n步骤 2: 数据预处理")
    preprocessor = DataPreprocessor()
    data = preprocessor.preprocess(data, date_column=DATE_COLUMN)
    print(f"数据预处理完成，有效数据: {len(data)} 条")
    
    data = data.set_index(DATE_COLUMN)
    
    print("\n步骤 3: 创建 Donchian 箱体指标")
    indicator = DonchianBox(window=20)
    
    print("\n步骤 4: 配置策略参数")
    strategy = BoxBreakoutStrategy(
        indicator=indicator,
        position_size_pct=0.95,
        risk_reward_ratio=5.0
    )
    
    print("\n步骤 5: 初始化回测引擎")
    engine = BacktestEngine(
        initial_capital=100000,
        commission_rate=0.0003,
        slippage=0.0001
    )
    
    print("\n步骤 6: 运行回测")
    result = engine.run(data, strategy, stock_code=STOCK_CODE)
    
    print("\n步骤 7: 计算绩效指标")
    metrics = PerformanceMetrics.calculate_all_metrics(
        equity_curve=result['equity_curve'],
        trades=result['trades'],
        initial_capital=engine.initial_capital
    )
    
    print("\n" + "=" * 60)
    print("回测结果")
    print("=" * 60)
    
    print(f"\n资金情况:")
    print(f"  初始资金: {metrics['initial_capital']:,.2f}")
    print(f"  最终权益: {metrics['final_equity']:,.2f}")
    print(f"  总收益率: {metrics['total_return_pct']:.2f}%")
    print(f"  年化收益率: {metrics['annualized_return_pct']:.2f}%")
    
    print(f"\n风险指标:")
    print(f"  夏普比率: {metrics['sharpe_ratio']:.2f}")
    print(f"  索提诺比率: {metrics['sortino_ratio']:.2f}")
    print(f"  卡玛比率: {metrics['calmar_ratio']:.2f}")
    print(f"  最大回撤: {metrics['max_drawdown_pct']:.2f}%")
    
    print(f"\n交易统计:")
    print(f"  总交易次数: {metrics['total_trades']}")
    print(f"  胜率: {metrics['win_rate_pct']:.2f}%")
    print(f"  盈亏比: {metrics['avg_win_loss_ratio']:.2f}")
    print(f"  利润因子: {metrics['profit_factor']:.2f}")
    
    if len(result['trades']) > 0:
        print(f"\n盈亏明细:")
        print(f"  总盈利: {metrics['total_profit']:,.2f}")
        print(f"  总亏损: {metrics['total_loss']:,.2f}")
        print(f"  平均每笔盈亏: {metrics['avg_trade_pnl']:,.2f}")
        print(f"  平均每笔收益率: {metrics['avg_trade_pnl_pct']:.2f}%")
    
    print("\n步骤 8: 生成可视化图表")
    visualizer = BacktestVisualizer()
    
    signals_df = strategy.generate_signals(data)
    signals_df['date'] = signals_df.index
    
    visualizer.plot_equity_curve(result['equity_curve'], title=f'{STOCK_CODE} 资金曲线')
    visualizer.plot_drawdown(result['equity_curve'], title=f'{STOCK_CODE} 回撤曲线')
    
    if len(result['trades']) > 0:
        visualizer.plot_trades(result['trades'], title=f'{STOCK_CODE} 交易分析')
    
    data_with_date = data.reset_index()
    visualizer.plot_price_with_signals(
        data_with_date,
        signals_df,
        box_columns=('don_upper', 'don_middle', 'don_lower'),
        title=f'{STOCK_CODE} Donchian 箱体与交易信号'
    )
    
    print("\n回测完成!")


if __name__ == '__main__':
    main()
