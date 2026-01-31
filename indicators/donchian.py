import pandas as pd
import numpy as np
from .base import BaseBoxIndicator


class DonchianBox(BaseBoxIndicator):
    
    def __init__(self, window: int = 20):
        super().__init__(window=window)
    
    def _validate_params(self):
        if self.params['window'] < 2:
            raise ValueError("窗口长度必须大于等于 2")
    
    def calculate(self, df: pd.DataFrame) -> pd.DataFrame:
        result = df.copy()
        window = self.params['window']
        
        result['don_upper'] = result['high'].rolling(window=window).max()
        result['don_lower'] = result['low'].rolling(window=window).min()
        result['don_middle'] = (result['don_upper'] + result['don_lower']) / 2
        
        result['don_width'] = result['don_upper'] - result['don_lower']
        result['don_width_pct'] = result['don_width'] / result['don_middle']
        
        result['in_box'] = (
            (result['close'] >= result['don_lower']) & 
            (result['close'] <= result['don_upper'])
        )
        
        result['breakout_upper'] = (
            (result['close'] > result['don_upper'].shift(1)) &
            (result['close'].shift(1) <= result['don_upper'].shift(1))
        )
        result['breakout_lower'] = (
            (result['close'] < result['don_lower'].shift(1)) &
            (result['close'].shift(1) >= result['don_lower'].shift(1))
        )
        
        result['new_high'] = result['don_upper'] > result['don_upper'].shift(1)
        result['new_low'] = result['don_lower'] < result['don_lower'].shift(1)
        
        result['signal'] = 0
        result.loc[result['breakout_upper'] & result['new_high'], 'signal'] = 1
        result.loc[result['breakout_lower'] & result['new_low'], 'signal'] = -1
        
        return result
    
    def get_box_boundaries(self, df: pd.DataFrame) -> pd.DataFrame:
        result = self.calculate(df)
        return result[['don_upper', 'don_middle', 'don_lower']]
