import pandas as pd
import numpy as np
from typing import Dict, Any


class PerformanceMetrics:
    
    @staticmethod
    def calculate_returns(equity_curve: pd.DataFrame) -> pd.Series:
        return equity_curve['equity'].pct_change().fillna(0)
    
    @staticmethod
    def total_return(equity_curve: pd.DataFrame, initial_capital: float) -> float:
        final_equity = equity_curve['equity'].iloc[-1]
        return (final_equity - initial_capital) / initial_capital
    
    @staticmethod
    def annualized_return(equity_curve: pd.DataFrame, initial_capital: float) -> float:
        total_ret = PerformanceMetrics.total_return(equity_curve, initial_capital)
        
        if 'date' in equity_curve.columns:
            days = (equity_curve['date'].iloc[-1] - equity_curve['date'].iloc[0]).days
        else:
            days = len(equity_curve)
        
        years = days / 365.25
        
        if years > 0:
            return (1 + total_ret) ** (1 / years) - 1
        return 0.0
    
    @staticmethod
    def sharpe_ratio(equity_curve: pd.DataFrame, risk_free_rate: float = 0.03) -> float:
        returns = PerformanceMetrics.calculate_returns(equity_curve)
        
        if len(returns) < 2:
            return 0.0
        
        excess_returns = returns - risk_free_rate / 252
        
        if excess_returns.std() == 0:
            return 0.0
        
        return np.sqrt(252) * excess_returns.mean() / excess_returns.std()
    
    @staticmethod
    def max_drawdown(equity_curve: pd.DataFrame) -> Dict[str, Any]:
        equity = equity_curve['equity']
        cummax = equity.cummax()
        drawdown = (equity - cummax) / cummax
        
        max_dd = drawdown.min()
        max_dd_idx = drawdown.idxmin()
        
        peak_idx = equity[:max_dd_idx].idxmax()
        
        return {
            'max_drawdown': max_dd,
            'max_drawdown_pct': max_dd * 100,
            'peak_date': equity_curve.loc[peak_idx, 'date'] if 'date' in equity_curve.columns else peak_idx,
            'trough_date': equity_curve.loc[max_dd_idx, 'date'] if 'date' in equity_curve.columns else max_dd_idx,
            'drawdown_series': drawdown
        }
    
    @staticmethod
    def win_rate(trades: pd.DataFrame) -> float:
        if len(trades) == 0:
            return 0.0
        
        winning_trades = (trades['pnl'] > 0).sum()
        return winning_trades / len(trades)
    
    @staticmethod
    def profit_factor(trades: pd.DataFrame) -> float:
        if len(trades) == 0:
            return 0.0
        
        gross_profit = trades[trades['pnl'] > 0]['pnl'].sum()
        gross_loss = abs(trades[trades['pnl'] < 0]['pnl'].sum())
        
        if gross_loss == 0:
            return np.inf if gross_profit > 0 else 0.0
        
        return gross_profit / gross_loss
    
    @staticmethod
    def average_win_loss_ratio(trades: pd.DataFrame) -> float:
        if len(trades) == 0:
            return 0.0
        
        winning_trades = trades[trades['pnl'] > 0]['pnl']
        losing_trades = trades[trades['pnl'] < 0]['pnl']
        
        if len(winning_trades) == 0 or len(losing_trades) == 0:
            return 0.0
        
        avg_win = winning_trades.mean()
        avg_loss = abs(losing_trades.mean())
        
        if avg_loss == 0:
            return np.inf
        
        return avg_win / avg_loss
    
    @staticmethod
    def calmar_ratio(equity_curve: pd.DataFrame, initial_capital: float) -> float:
        ann_return = PerformanceMetrics.annualized_return(equity_curve, initial_capital)
        max_dd = abs(PerformanceMetrics.max_drawdown(equity_curve)['max_drawdown'])
        
        if max_dd == 0:
            return np.inf if ann_return > 0 else 0.0
        
        return ann_return / max_dd
    
    @staticmethod
    def sortino_ratio(equity_curve: pd.DataFrame, risk_free_rate: float = 0.03) -> float:
        returns = PerformanceMetrics.calculate_returns(equity_curve)
        
        if len(returns) < 2:
            return 0.0
        
        excess_returns = returns - risk_free_rate / 252
        downside_returns = excess_returns[excess_returns < 0]
        
        if len(downside_returns) == 0 or downside_returns.std() == 0:
            return 0.0
        
        return np.sqrt(252) * excess_returns.mean() / downside_returns.std()
    
    @classmethod
    def calculate_all_metrics(
        cls,
        equity_curve: pd.DataFrame,
        trades: pd.DataFrame,
        initial_capital: float,
        risk_free_rate: float = 0.03
    ) -> Dict[str, Any]:
        metrics = {}
        
        metrics['initial_capital'] = initial_capital
        metrics['final_equity'] = equity_curve['equity'].iloc[-1]
        metrics['total_return'] = cls.total_return(equity_curve, initial_capital)
        metrics['total_return_pct'] = metrics['total_return'] * 100
        metrics['annualized_return'] = cls.annualized_return(equity_curve, initial_capital)
        metrics['annualized_return_pct'] = metrics['annualized_return'] * 100
        
        metrics['sharpe_ratio'] = cls.sharpe_ratio(equity_curve, risk_free_rate)
        metrics['sortino_ratio'] = cls.sortino_ratio(equity_curve, risk_free_rate)
        metrics['calmar_ratio'] = cls.calmar_ratio(equity_curve, initial_capital)
        
        dd_info = cls.max_drawdown(equity_curve)
        metrics['max_drawdown'] = dd_info['max_drawdown']
        metrics['max_drawdown_pct'] = dd_info['max_drawdown_pct']
        
        if len(trades) > 0:
            metrics['total_trades'] = len(trades)
            metrics['win_rate'] = cls.win_rate(trades)
            metrics['win_rate_pct'] = metrics['win_rate'] * 100
            metrics['profit_factor'] = cls.profit_factor(trades)
            metrics['avg_win_loss_ratio'] = cls.average_win_loss_ratio(trades)
            
            metrics['total_profit'] = trades[trades['pnl'] > 0]['pnl'].sum()
            metrics['total_loss'] = trades[trades['pnl'] < 0]['pnl'].sum()
            metrics['avg_trade_pnl'] = trades['pnl'].mean()
            metrics['avg_trade_pnl_pct'] = trades['pnl_pct'].mean() * 100
        else:
            metrics['total_trades'] = 0
            metrics['win_rate'] = 0.0
            metrics['win_rate_pct'] = 0.0
            metrics['profit_factor'] = 0.0
            metrics['avg_win_loss_ratio'] = 0.0
            metrics['total_profit'] = 0.0
            metrics['total_loss'] = 0.0
            metrics['avg_trade_pnl'] = 0.0
            metrics['avg_trade_pnl_pct'] = 0.0
        
        return metrics
