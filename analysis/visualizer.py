import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
from typing import Optional, Dict, Any
from pathlib import Path


class BacktestVisualizer:
    
    def __init__(self, style: str = 'seaborn-v0_8-darkgrid'):
        plt.style.use('default')
        sns.set_palette("husl")
        self.fig_size = (14, 8)
    
    def plot_equity_curve(
        self,
        equity_curve: pd.DataFrame,
        title: str = '资金曲线',
        save_path: Optional[str] = None
    ):
        fig, ax = plt.subplots(figsize=self.fig_size)
        
        if 'date' in equity_curve.columns:
            x = equity_curve['date']
        else:
            x = equity_curve.index
        
        ax.plot(x, equity_curve['equity'], label='权益', linewidth=2)
        ax.fill_between(x, equity_curve['equity'], alpha=0.3)
        
        ax.set_title(title, fontsize=16, fontweight='bold')
        ax.set_xlabel('日期', fontsize=12)
        ax.set_ylabel('权益', fontsize=12)
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()
    
    def plot_drawdown(
        self,
        equity_curve: pd.DataFrame,
        title: str = '回撤曲线',
        save_path: Optional[str] = None
    ):
        fig, ax = plt.subplots(figsize=self.fig_size)
        
        equity = equity_curve['equity']
        cummax = equity.cummax()
        drawdown = (equity - cummax) / cummax * 100
        
        if 'date' in equity_curve.columns:
            x = equity_curve['date']
        else:
            x = equity_curve.index
        
        ax.fill_between(x, drawdown, 0, alpha=0.3, color='red', label='回撤')
        ax.plot(x, drawdown, color='red', linewidth=1.5)
        
        ax.set_title(title, fontsize=16, fontweight='bold')
        ax.set_xlabel('日期', fontsize=12)
        ax.set_ylabel('回撤 (%)', fontsize=12)
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()
    
    def plot_returns_distribution(
        self,
        equity_curve: pd.DataFrame,
        title: str = '收益率分布',
        save_path: Optional[str] = None
    ):
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=self.fig_size)
        
        returns = equity_curve['equity'].pct_change().dropna() * 100
        
        ax1.hist(returns, bins=50, alpha=0.7, edgecolor='black')
        ax1.axvline(returns.mean(), color='red', linestyle='--', 
                    label=f'均值: {returns.mean():.2f}%')
        ax1.set_title('收益率直方图', fontsize=14)
        ax1.set_xlabel('收益率 (%)', fontsize=12)
        ax1.set_ylabel('频数', fontsize=12)
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        ax2.boxplot(returns, vert=True)
        ax2.set_title('收益率箱线图', fontsize=14)
        ax2.set_ylabel('收益率 (%)', fontsize=12)
        ax2.grid(True, alpha=0.3)
        
        fig.suptitle(title, fontsize=16, fontweight='bold')
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()
    
    def plot_trades(
        self,
        trades: pd.DataFrame,
        title: str = '交易分析',
        save_path: Optional[str] = None
    ):
        if len(trades) == 0:
            print("没有交易记录可绘制")
            return
        
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=self.fig_size)
        
        trades['trade_num'] = range(1, len(trades) + 1)
        colors = ['green' if pnl > 0 else 'red' for pnl in trades['pnl']]
        ax1.bar(trades['trade_num'], trades['pnl'], color=colors, alpha=0.7)
        ax1.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
        ax1.set_title('每笔交易盈亏', fontsize=12)
        ax1.set_xlabel('交易编号', fontsize=10)
        ax1.set_ylabel('盈亏', fontsize=10)
        ax1.grid(True, alpha=0.3)
        
        cumulative_pnl = trades['pnl'].cumsum()
        ax2.plot(trades['trade_num'], cumulative_pnl, linewidth=2, marker='o', markersize=4)
        ax2.fill_between(trades['trade_num'], cumulative_pnl, alpha=0.3)
        ax2.set_title('累计盈亏', fontsize=12)
        ax2.set_xlabel('交易编号', fontsize=10)
        ax2.set_ylabel('累计盈亏', fontsize=10)
        ax2.grid(True, alpha=0.3)
        
        win_trades = trades[trades['pnl'] > 0]
        loss_trades = trades[trades['pnl'] < 0]
        
        data_to_plot = []
        labels = []
        if len(win_trades) > 0:
            data_to_plot.append(win_trades['pnl_pct'] * 100)
            labels.append(f'盈利 (n={len(win_trades)})')
        if len(loss_trades) > 0:
            data_to_plot.append(loss_trades['pnl_pct'] * 100)
            labels.append(f'亏损 (n={len(loss_trades)})')
        
        if data_to_plot:
            ax3.boxplot(data_to_plot, labels=labels)
            ax3.set_title('盈亏分布', fontsize=12)
            ax3.set_ylabel('收益率 (%)', fontsize=10)
            ax3.grid(True, alpha=0.3)
        
        if 'exit_reason' in trades.columns:
            exit_reasons = trades['exit_reason'].value_counts()
            ax4.pie(exit_reasons.values, labels=exit_reasons.index, autopct='%1.1f%%')
            ax4.set_title('平仓原因分布', fontsize=12)
        
        fig.suptitle(title, fontsize=16, fontweight='bold')
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()
    
    def plot_price_with_signals(
        self,
        df: pd.DataFrame,
        signals_df: pd.DataFrame,
        box_columns: tuple = ('don_upper', 'don_middle', 'don_lower'),
        title: str = '价格与箱体信号',
        save_path: Optional[str] = None
    ):
        fig, ax = plt.subplots(figsize=self.fig_size)
        
        if 'date' in df.columns:
            x = df['date']
        else:
            x = df.index
        
        ax.plot(x, df['close'], label='收盘价', linewidth=1.5, color='black')
        
        upper_col, middle_col, lower_col = box_columns
        if upper_col in signals_df.columns:
            ax.plot(x, signals_df[upper_col], label='上轨', 
                   linewidth=1, linestyle='--', alpha=0.7)
        if middle_col in signals_df.columns:
            ax.plot(x, signals_df[middle_col], label='中轨', 
                   linewidth=1, linestyle='--', alpha=0.7)
        if lower_col in signals_df.columns:
            ax.plot(x, signals_df[lower_col], label='下轨', 
                   linewidth=1, linestyle='--', alpha=0.7)
        
        if 'signal' in signals_df.columns:
            buy_signals = signals_df[signals_df['signal'] == 1]
            sell_signals = signals_df[signals_df['signal'] == -1]
            
            if len(buy_signals) > 0:
                buy_x = buy_signals['date'] if 'date' in buy_signals.columns else buy_signals.index
                ax.scatter(buy_x, df.loc[buy_signals.index, 'close'], 
                          marker='^', color='green', s=100, label='买入信号', zorder=5)
            
            if len(sell_signals) > 0:
                sell_x = sell_signals['date'] if 'date' in sell_signals.columns else sell_signals.index
                ax.scatter(sell_x, df.loc[sell_signals.index, 'close'], 
                          marker='v', color='red', s=100, label='卖出信号', zorder=5)
        
        ax.set_title(title, fontsize=16, fontweight='bold')
        ax.set_xlabel('日期', fontsize=12)
        ax.set_ylabel('价格', fontsize=12)
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()
    
    def plot_comparison(
        self,
        results_dict: Dict[str, Dict[str, Any]],
        title: str = '策略对比',
        save_path: Optional[str] = None
    ):
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=self.fig_size)
        
        for name, result in results_dict.items():
            equity_curve = result['equity_curve']
            if 'date' in equity_curve.columns:
                x = equity_curve['date']
            else:
                x = equity_curve.index
            ax1.plot(x, equity_curve['equity'], label=name, linewidth=2)
        
        ax1.set_title('资金曲线对比', fontsize=12)
        ax1.set_xlabel('日期', fontsize=10)
        ax1.set_ylabel('权益', fontsize=10)
        ax1.legend(fontsize=9)
        ax1.grid(True, alpha=0.3)
        
        metrics_names = ['total_return_pct', 'sharpe_ratio', 'max_drawdown_pct', 'win_rate_pct']
        metrics_labels = ['总收益率(%)', '夏普比率', '最大回撤(%)', '胜率(%)']
        
        for i, (metric, label) in enumerate(zip(metrics_names, metrics_labels)):
            ax = [ax2, ax3, ax4][i] if i < 3 else ax2
            
            values = []
            labels_list = []
            for name, result in results_dict.items():
                if 'metrics' in result and metric in result['metrics']:
                    values.append(result['metrics'][metric])
                    labels_list.append(name)
            
            if values and i < 3:
                ax.bar(labels_list, values, alpha=0.7)
                ax.set_title(label, fontsize=12)
                ax.set_ylabel(label, fontsize=10)
                ax.grid(True, alpha=0.3, axis='y')
                plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha='right')
        
        fig.suptitle(title, fontsize=16, fontweight='bold')
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()
