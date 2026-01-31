import pytest
import pandas as pd
import numpy as np
from indicators.donchian import DonchianBox
from indicators.quantile import QuantileBox
from indicators.bollinger import BollingerBox


@pytest.fixture
def sample_data():
    np.random.seed(42)
    dates = pd.date_range('2023-01-01', periods=100, freq='D')
    
    close = 100 + np.cumsum(np.random.randn(100) * 2)
    high = close + np.random.rand(100) * 2
    low = close - np.random.rand(100) * 2
    open_price = close + np.random.randn(100)
    volume = np.random.randint(1000, 10000, 100)
    
    df = pd.DataFrame({
        'date': dates,
        'open': open_price,
        'high': high,
        'low': low,
        'close': close,
        'volume': volume
    })
    
    return df


class TestDonchianBox:
    
    def test_initialization(self):
        indicator = DonchianBox(window=20)
        assert indicator.params['window'] == 20
    
    def test_invalid_window(self):
        with pytest.raises(ValueError):
            DonchianBox(window=1)
    
    def test_calculate(self, sample_data):
        indicator = DonchianBox(window=20)
        result = indicator.calculate(sample_data)
        
        assert 'don_upper' in result.columns
        assert 'don_lower' in result.columns
        assert 'don_middle' in result.columns
        assert 'signal' in result.columns
        
        assert len(result) == len(sample_data)
    
    def test_box_boundaries(self, sample_data):
        indicator = DonchianBox(window=20)
        result = indicator.calculate(sample_data)
        
        assert (result['don_upper'] >= result['don_middle']).all()
        assert (result['don_middle'] >= result['don_lower']).all()
    
    def test_signals(self, sample_data):
        indicator = DonchianBox(window=20)
        result = indicator.calculate(sample_data)
        
        assert result['signal'].isin([0, 1, -1]).all()


class TestQuantileBox:
    
    def test_initialization(self):
        indicator = QuantileBox(window=20, lower_quantile=0.05, upper_quantile=0.95)
        assert indicator.params['window'] == 20
        assert indicator.params['lower_quantile'] == 0.05
        assert indicator.params['upper_quantile'] == 0.95
    
    def test_invalid_quantiles(self):
        with pytest.raises(ValueError):
            QuantileBox(window=20, lower_quantile=0.95, upper_quantile=0.05)
    
    def test_calculate(self, sample_data):
        indicator = QuantileBox(window=20)
        result = indicator.calculate(sample_data)
        
        assert 'quant_upper' in result.columns
        assert 'quant_lower' in result.columns
        assert 'quant_middle' in result.columns
        assert 'signal' in result.columns
        
        assert len(result) == len(sample_data)


class TestBollingerBox:
    
    def test_initialization(self):
        indicator = BollingerBox(window=20, num_std=2.0)
        assert indicator.params['window'] == 20
        assert indicator.params['num_std'] == 2.0
    
    def test_invalid_std(self):
        with pytest.raises(ValueError):
            BollingerBox(window=20, num_std=-1)
    
    def test_calculate(self, sample_data):
        indicator = BollingerBox(window=20)
        result = indicator.calculate(sample_data)
        
        assert 'bb_upper' in result.columns
        assert 'bb_lower' in result.columns
        assert 'bb_middle' in result.columns
        assert 'signal' in result.columns
        assert 'market_state' in result.columns
        
        assert len(result) == len(sample_data)
    
    def test_bandwidth(self, sample_data):
        indicator = BollingerBox(window=20)
        result = indicator.calculate(sample_data)
        
        assert (result['bb_bandwidth'] >= 0).all()
