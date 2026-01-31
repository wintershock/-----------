import pandas as pd
import numpy as np
from typing import Dict, Any
import json
from pathlib import Path


def save_results(
    results: Dict[str, Any],
    output_dir: str = 'output',
    prefix: str = 'backtest'
):
    output_path = Path(output_dir)
    output_path.mkdir(exist_ok=True)
    
    timestamp = pd.Timestamp.now().strftime('%Y%m%d_%H%M%S')
    
    if 'equity_curve' in results and isinstance(results['equity_curve'], pd.DataFrame):
        equity_file = output_path / f'{prefix}_equity_{timestamp}.csv'
        results['equity_curve'].to_csv(equity_file, index=False)
        print(f"资金曲线已保存: {equity_file}")
    
    if 'trades' in results and isinstance(results['trades'], pd.DataFrame):
        trades_file = output_path / f'{prefix}_trades_{timestamp}.csv'
        results['trades'].to_csv(trades_file, index=False)
        print(f"交易记录已保存: {trades_file}")
    
    if 'metrics' in results:
        metrics_file = output_path / f'{prefix}_metrics_{timestamp}.json'
        
        metrics_serializable = {}
        for key, value in results['metrics'].items():
            if isinstance(value, (np.integer, np.floating)):
                metrics_serializable[key] = float(value)
            elif isinstance(value, pd.Timestamp):
                metrics_serializable[key] = str(value)
            elif pd.isna(value):
                metrics_serializable[key] = None
            else:
                metrics_serializable[key] = value
        
        with open(metrics_file, 'w', encoding='utf-8') as f:
            json.dump(metrics_serializable, f, indent=2, ensure_ascii=False)
        print(f"绩效指标已保存: {metrics_file}")


def load_results(file_path: str) -> Dict[str, Any]:
    file_path = Path(file_path)
    
    if file_path.suffix == '.csv':
        return pd.read_csv(file_path)
    elif file_path.suffix == '.json':
        with open(file_path, 'r', encoding='utf-8') as f:
            return json.load(f)
    else:
        raise ValueError(f"不支持的文件格式: {file_path.suffix}")


def format_metrics_table(metrics: Dict[str, Any]) -> str:
    lines = []
    lines.append("=" * 60)
    lines.append("绩效指标汇总")
    lines.append("=" * 60)
    
    lines.append("\n资金情况:")
    lines.append(f"  初始资金: {metrics.get('initial_capital', 0):,.2f}")
    lines.append(f"  最终权益: {metrics.get('final_equity', 0):,.2f}")
    lines.append(f"  总收益率: {metrics.get('total_return_pct', 0):.2f}%")
    lines.append(f"  年化收益率: {metrics.get('annualized_return_pct', 0):.2f}%")
    
    lines.append("\n风险指标:")
    lines.append(f"  夏普比率: {metrics.get('sharpe_ratio', 0):.2f}")
    lines.append(f"  索提诺比率: {metrics.get('sortino_ratio', 0):.2f}")
    lines.append(f"  卡玛比率: {metrics.get('calmar_ratio', 0):.2f}")
    lines.append(f"  最大回撤: {metrics.get('max_drawdown_pct', 0):.2f}%")
    
    lines.append("\n交易统计:")
    lines.append(f"  总交易次数: {metrics.get('total_trades', 0)}")
    lines.append(f"  胜率: {metrics.get('win_rate_pct', 0):.2f}%")
    lines.append(f"  盈亏比: {metrics.get('avg_win_loss_ratio', 0):.2f}")
    lines.append(f"  利润因子: {metrics.get('profit_factor', 0):.2f}")
    
    return '\n'.join(lines)
