import pandas as pd
import numpy as np
from .base import BaseBoxIndicator


class QuantileBox(BaseBoxIndicator):
    
    def __init__(
        self,
        window: int = 20,
        lower_quantile: float = 0.05,
        upper_quantile: float = 0.95,
        min_width: float = 0.01
    ):
        super().__init__(
            window=window,
            lower_quantile=lower_quantile,
            upper_quantile=upper_quantile,
            min_width=min_width
        )
    
    def _validate_params(self):
        if self.params['window'] < 2:
            raise ValueError("窗口长度必须大于等于 2")
        if not (0 < self.params['lower_quantile'] < self.params['upper_quantile'] < 1):
            raise ValueError("分位数必须满足: 0 < lower_quantile < upper_quantile < 1")
        if self.params['min_width'] < 0:
            raise ValueError("最小宽度必须大于等于 0")
    
    def calculate(self, df: pd.DataFrame) -> pd.DataFrame:
        result = df.copy()
        window = self.params['window']
        lower_q = self.params['lower_quantile']
        upper_q = self.params['upper_quantile']
        min_width = self.params['min_width']
        
        result['quant_upper'] = result['high'].rolling(window=window).quantile(upper_q)
        result['quant_lower'] = result['low'].rolling(window=window).quantile(lower_q)
        result['quant_middle'] = (result['quant_upper'] + result['quant_lower']) / 2
        
        result['quant_width'] = result['quant_upper'] - result['quant_lower']
        result['quant_width_pct'] = result['quant_width'] / result['quant_middle']
        
        result['width_valid'] = result['quant_width_pct'] >= min_width
        
        result.loc[~result['width_valid'], 'quant_upper'] = np.nan
        result.loc[~result['width_valid'], 'quant_lower'] = np.nan
        result.loc[~result['width_valid'], 'quant_middle'] = np.nan
        
        result['in_box'] = (
            (result['close'] >= result['quant_lower']) & 
            (result['close'] <= result['quant_upper']) &
            result['width_valid']
        )
        
        result['breakout_upper'] = (
            (result['close'] > result['quant_upper'].shift(1)) &
            (result['close'].shift(1) <= result['quant_upper'].shift(1)) &
            result['width_valid']
        )
        result['breakout_lower'] = (
            (result['close'] < result['quant_lower'].shift(1)) &
            (result['close'].shift(1) >= result['quant_lower'].shift(1)) &
            result['width_valid']
        )
        
        result['box_update'] = (
            (result['quant_upper'] != result['quant_upper'].shift(1)) |
            (result['quant_lower'] != result['quant_lower'].shift(1))
        )
        
        result['signal'] = 0
        result.loc[result['breakout_upper'], 'signal'] = 1
        result.loc[result['breakout_lower'], 'signal'] = -1
        
        return result
    
    def get_box_boundaries(self, df: pd.DataFrame) -> pd.DataFrame:
        result = self.calculate(df)
        return result[['quant_upper', 'quant_middle', 'quant_lower']]
