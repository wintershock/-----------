import pandas as pd
import numpy as np
from .base import BaseBoxIndicator


class BollingerBox(BaseBoxIndicator):
    
    def __init__(
        self,
        window: int = 20,
        num_std: float = 2.0,
        bandwidth_threshold: float = 0.1
    ):
        super().__init__(
            window=window,
            num_std=num_std,
            bandwidth_threshold=bandwidth_threshold
        )
    
    def _validate_params(self):
        if self.params['window'] < 2:
            raise ValueError("窗口长度必须大于等于 2")
        if self.params['num_std'] <= 0:
            raise ValueError("标准差倍数必须大于 0")
        if self.params['bandwidth_threshold'] < 0:
            raise ValueError("带宽阈值必须大于等于 0")
    
    def calculate(self, df: pd.DataFrame) -> pd.DataFrame:
        result = df.copy()
        window = self.params['window']
        num_std = self.params['num_std']
        bandwidth_threshold = self.params['bandwidth_threshold']
        
        result['bb_middle'] = result['close'].rolling(window=window).mean()
        result['bb_std'] = result['close'].rolling(window=window).std()
        
        result['bb_upper'] = result['bb_middle'] + num_std * result['bb_std']
        result['bb_lower'] = result['bb_middle'] - num_std * result['bb_std']
        
        result['bb_width'] = result['bb_upper'] - result['bb_lower']
        result['bb_width_pct'] = result['bb_width'] / result['bb_middle']
        
        result['bb_bandwidth'] = (result['bb_upper'] - result['bb_lower']) / result['bb_middle']
        
        result['in_box'] = (
            (result['close'] >= result['bb_lower']) & 
            (result['close'] <= result['bb_upper']) &
            (result['bb_bandwidth'] <= bandwidth_threshold)
        )
        
        result['low_volatility'] = result['bb_bandwidth'] <= bandwidth_threshold
        
        result['breakout_upper'] = (
            (result['close'] > result['bb_upper'].shift(1)) &
            (result['close'].shift(1) <= result['bb_upper'].shift(1))
        )
        result['breakout_lower'] = (
            (result['close'] < result['bb_lower'].shift(1)) &
            (result['close'].shift(1) >= result['bb_lower'].shift(1))
        )
        
        result['squeeze'] = result['bb_bandwidth'] < result['bb_bandwidth'].rolling(window=window).quantile(0.2)
        
        result['market_state'] = 'trend'
        result.loc[result['low_volatility'], 'market_state'] = 'box'
        result.loc[result['squeeze'], 'market_state'] = 'squeeze'
        
        result['signal'] = 0
        result.loc[result['breakout_upper'] & result['low_volatility'].shift(1), 'signal'] = 1
        result.loc[result['breakout_lower'] & result['low_volatility'].shift(1), 'signal'] = -1
        
        result['%b'] = (result['close'] - result['bb_lower']) / (result['bb_upper'] - result['bb_lower'])
        
        return result
    
    def get_box_boundaries(self, df: pd.DataFrame) -> pd.DataFrame:
        result = self.calculate(df)
        return result[['bb_upper', 'bb_middle', 'bb_lower']]
