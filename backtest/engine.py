import pandas as pd
import numpy as np
from typing import Dict, Any, Optional
from .position import PositionManager
from .strategy import BaseStrategy


class BacktestEngine:
    
    def __init__(
        self,
        initial_capital: float = 100000,
        commission_rate: float = 0.0003,
        slippage: float = 0.0001
    ):
        self.initial_capital = initial_capital
        self.commission_rate = commission_rate
        self.slippage = slippage
        
        self.position_manager = PositionManager()
        self.equity_curve = []
        self.trades = []
    
    def calculate_commission(self, price: float, quantity: int) -> float:
        return price * quantity * self.commission_rate
    
    def apply_slippage(self, price: float, direction: int) -> float:
        if direction > 0:
            return price * (1 + self.slippage)
        else:
            return price * (1 - self.slippage)
    
    def run(
        self,
        df: pd.DataFrame,
        strategy: BaseStrategy,
        stock_code: str = 'STOCK'
    ) -> Dict[str, Any]:
        df_signals = strategy.generate_signals(df)
        
        capital = self.initial_capital
        self.equity_curve = []
        self.trades = []
        
        for idx, row in df_signals.iterrows():
            current_price = row['close']
            signal = row.get('signal', 0)
            
            if self.position_manager.has_open_position():
                position = self.position_manager.current_position
                
                if self.position_manager.check_stop_loss(current_price):
                    exit_price = self.apply_slippage(
                        position.stop_loss,
                        -position.direction
                    )
                    commission = self.calculate_commission(exit_price, position.quantity)
                    
                    self.position_manager.close_position(exit_price, row.name)
                    
                    pnl = position.pnl()
                    capital += pnl - commission
                    
                    self.trades.append({
                        'entry_time': position.entry_time,
                        'exit_time': position.exit_time,
                        'direction': position.direction,
                        'entry_price': position.entry_price,
                        'exit_price': position.exit_price,
                        'quantity': position.quantity,
                        'pnl': pnl,
                        'pnl_pct': position.pnl_pct(),
                        'exit_reason': 'stop_loss'
                    })
                
                elif self.position_manager.check_take_profit(current_price):
                    exit_price = self.apply_slippage(
                        position.take_profit,
                        -position.direction
                    )
                    commission = self.calculate_commission(exit_price, position.quantity)
                    
                    self.position_manager.close_position(exit_price, row.name)
                    
                    pnl = position.pnl()
                    capital += pnl - commission
                    
                    self.trades.append({
                        'entry_time': position.entry_time,
                        'exit_time': position.exit_time,
                        'direction': position.direction,
                        'entry_price': position.entry_price,
                        'exit_price': position.exit_price,
                        'quantity': position.quantity,
                        'pnl': pnl,
                        'pnl_pct': position.pnl_pct(),
                        'exit_reason': 'take_profit'
                    })
            
            if signal != 0 and not self.position_manager.has_open_position():
                entry_price = self.apply_slippage(current_price, signal)
                quantity = strategy.calculate_position_size(signal, entry_price, capital)
                
                if quantity > 0:
                    commission = self.calculate_commission(entry_price, quantity)
                    capital -= commission
                    
                    stop_loss = strategy.calculate_stop_loss(signal, entry_price, row)
                    take_profit = strategy.calculate_take_profit(signal, entry_price, row)
                    
                    self.position_manager.open_position(
                        stock_code=stock_code,
                        direction=signal,
                        entry_price=entry_price,
                        entry_time=row.name,
                        quantity=quantity,
                        stop_loss=stop_loss,
                        take_profit=take_profit
                    )
            
            if self.position_manager.has_open_position():
                position = self.position_manager.current_position
                unrealized_pnl = position.pnl(current_price)
                equity = capital + unrealized_pnl
            else:
                equity = capital
            
            self.equity_curve.append({
                'date': row.name,
                'equity': equity,
                'capital': capital,
                'position': 1 if self.position_manager.has_open_position() else 0
            })
        
        if self.position_manager.has_open_position():
            position = self.position_manager.current_position
            last_price = df_signals.iloc[-1]['close']
            exit_price = self.apply_slippage(last_price, -position.direction)
            commission = self.calculate_commission(exit_price, position.quantity)
            
            self.position_manager.close_position(exit_price, df_signals.index[-1])
            
            pnl = position.pnl()
            capital += pnl - commission
            
            self.trades.append({
                'entry_time': position.entry_time,
                'exit_time': position.exit_time,
                'direction': position.direction,
                'entry_price': position.entry_price,
                'exit_price': position.exit_price,
                'quantity': position.quantity,
                'pnl': pnl,
                'pnl_pct': position.pnl_pct(),
                'exit_reason': 'end_of_data'
            })
        
        return {
            'equity_curve': pd.DataFrame(self.equity_curve),
            'trades': pd.DataFrame(self.trades) if self.trades else pd.DataFrame(),
            'final_capital': capital,
            'total_return': (capital - self.initial_capital) / self.initial_capital
        }
    
    def get_positions(self):
        return self.position_manager.get_all_positions()
