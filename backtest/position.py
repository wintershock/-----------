from dataclasses import dataclass
from typing import Optional
from datetime import datetime


@dataclass
class Position:
    stock_code: str
    direction: int
    entry_price: float
    entry_time: datetime
    quantity: int
    stop_loss: Optional[float] = None
    take_profit: Optional[float] = None
    exit_price: Optional[float] = None
    exit_time: Optional[datetime] = None
    
    @property
    def is_open(self) -> bool:
        return self.exit_price is None
    
    @property
    def is_long(self) -> bool:
        return self.direction > 0
    
    @property
    def is_short(self) -> bool:
        return self.direction < 0
    
    def pnl(self, current_price: Optional[float] = None) -> float:
        if current_price is None:
            if self.exit_price is None:
                return 0.0
            current_price = self.exit_price
        
        if self.is_long:
            return (current_price - self.entry_price) * self.quantity
        else:
            return (self.entry_price - current_price) * self.quantity
    
    def pnl_pct(self, current_price: Optional[float] = None) -> float:
        if current_price is None:
            if self.exit_price is None:
                return 0.0
            current_price = self.exit_price
        
        if self.is_long:
            return (current_price - self.entry_price) / self.entry_price
        else:
            return (self.entry_price - current_price) / self.entry_price
    
    def close(self, exit_price: float, exit_time: datetime):
        self.exit_price = exit_price
        self.exit_time = exit_time


class PositionManager:
    
    def __init__(self):
        self.positions = []
        self.current_position: Optional[Position] = None
    
    def open_position(
        self,
        stock_code: str,
        direction: int,
        entry_price: float,
        entry_time: datetime,
        quantity: int,
        stop_loss: Optional[float] = None,
        take_profit: Optional[float] = None
    ) -> Position:
        if self.current_position is not None and self.current_position.is_open:
            raise ValueError("已有持仓未平仓")
        
        position = Position(
            stock_code=stock_code,
            direction=direction,
            entry_price=entry_price,
            entry_time=entry_time,
            quantity=quantity,
            stop_loss=stop_loss,
            take_profit=take_profit
        )
        
        self.current_position = position
        self.positions.append(position)
        
        return position
    
    def close_position(self, exit_price: float, exit_time: datetime):
        if self.current_position is None or not self.current_position.is_open:
            raise ValueError("没有持仓可平仓")
        
        self.current_position.close(exit_price, exit_time)
        self.current_position = None
    
    def check_stop_loss(self, current_price: float) -> bool:
        if self.current_position is None or not self.current_position.is_open:
            return False
        
        if self.current_position.stop_loss is None:
            return False
        
        if self.current_position.is_long:
            return current_price <= self.current_position.stop_loss
        else:
            return current_price >= self.current_position.stop_loss
    
    def check_take_profit(self, current_price: float) -> bool:
        if self.current_position is None or not self.current_position.is_open:
            return False
        
        if self.current_position.take_profit is None:
            return False
        
        if self.current_position.is_long:
            return current_price >= self.current_position.take_profit
        else:
            return current_price <= self.current_position.take_profit
    
    def get_all_positions(self):
        return self.positions.copy()
    
    def get_closed_positions(self):
        return [p for p in self.positions if not p.is_open]
    
    def has_open_position(self) -> bool:
        return self.current_position is not None and self.current_position.is_open
