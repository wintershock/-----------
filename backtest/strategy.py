from abc import ABC, abstractmethod
import pandas as pd
from typing import Dict, Any, Optional, Tuple


class BaseStrategy(ABC):
    
    def __init__(self, **params):
        self.params = params
    
    @abstractmethod
    def generate_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        pass
    
    @abstractmethod
    def calculate_position_size(
        self,
        signal: int,
        current_price: float,
        capital: float
    ) -> int:
        pass
    
    @abstractmethod
    def calculate_stop_loss(
        self,
        signal: int,
        entry_price: float,
        df_row: pd.Series
    ) -> Optional[float]:
        pass
    
    @abstractmethod
    def calculate_take_profit(
        self,
        signal: int,
        entry_price: float,
        df_row: pd.Series
    ) -> Optional[float]:
        pass
    
    def get_params(self) -> Dict[str, Any]:
        return self.params.copy()


class BoxBreakoutStrategy(BaseStrategy):
    
    def __init__(
        self,
        indicator,
        position_size_pct: float = 0.95,
        risk_reward_ratio: float = 5.0,
        use_middle_as_stop: bool = True
    ):
        super().__init__(
            indicator=indicator,
            position_size_pct=position_size_pct,
            risk_reward_ratio=risk_reward_ratio,
            use_middle_as_stop=use_middle_as_stop
        )
        self.indicator = indicator
    
    def generate_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        return self.indicator.calculate(df)
    
    def calculate_position_size(
        self,
        signal: int,
        current_price: float,
        capital: float
    ) -> int:
        position_size_pct = self.params['position_size_pct']
        position_value = capital * position_size_pct
        quantity = int(position_value / current_price)
        return max(quantity, 0)
    
    def calculate_stop_loss(
        self,
        signal: int,
        entry_price: float,
        df_row: pd.Series
    ) -> Optional[float]:
        if not self.params['use_middle_as_stop']:
            return None
        
        if 'don_middle' in df_row:
            return df_row['don_middle']
        elif 'quant_middle' in df_row:
            return df_row['quant_middle']
        elif 'bb_middle' in df_row:
            return df_row['bb_middle']
        
        return None
    
    def calculate_take_profit(
        self,
        signal: int,
        entry_price: float,
        df_row: pd.Series
    ) -> Optional[float]:
        stop_loss = self.calculate_stop_loss(signal, entry_price, df_row)
        
        if stop_loss is None:
            return None
        
        risk = abs(entry_price - stop_loss)
        rr_ratio = self.params['risk_reward_ratio']
        
        if signal > 0:
            return entry_price + risk * rr_ratio
        else:
            return entry_price - risk * rr_ratio
