import pytest
import pandas as pd
import numpy as np
from backtest.engine import BacktestEngine
from backtest.strategy import BoxBreakoutStrategy
from backtest.position import Position, PositionManager
from indicators.donchian import DonchianBox
from datetime import datetime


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
    df = df.set_index('date')
    
    return df


class TestPosition:
    
    def test_position_creation(self):
        pos = Position(
            stock_code='TEST',
            direction=1,
            entry_price=100.0,
            entry_time=datetime.now(),
            quantity=100
        )
        
        assert pos.is_open
        assert pos.is_long
        assert not pos.is_short
    
    def test_pnl_calculation(self):
        pos = Position(
            stock_code='TEST',
            direction=1,
            entry_price=100.0,
            entry_time=datetime.now(),
            quantity=100
        )
        
        assert pos.pnl(110.0) == 1000.0
        assert pos.pnl(90.0) == -1000.0
    
    def test_close_position(self):
        pos = Position(
            stock_code='TEST',
            direction=1,
            entry_price=100.0,
            entry_time=datetime.now(),
            quantity=100
        )
        
        pos.close(110.0, datetime.now())
        assert not pos.is_open
        assert pos.exit_price == 110.0


class TestPositionManager:
    
    def test_open_position(self):
        manager = PositionManager()
        
        pos = manager.open_position(
            stock_code='TEST',
            direction=1,
            entry_price=100.0,
            entry_time=datetime.now(),
            quantity=100
        )
        
        assert manager.has_open_position()
        assert manager.current_position == pos
    
    def test_close_position(self):
        manager = PositionManager()
        
        manager.open_position(
            stock_code='TEST',
            direction=1,
            entry_price=100.0,
            entry_time=datetime.now(),
            quantity=100
        )
        
        manager.close_position(110.0, datetime.now())
        assert not manager.has_open_position()
    
    def test_stop_loss_check(self):
        manager = PositionManager()
        
        manager.open_position(
            stock_code='TEST',
            direction=1,
            entry_price=100.0,
            entry_time=datetime.now(),
            quantity=100,
            stop_loss=95.0
        )
        
        assert not manager.check_stop_loss(96.0)
        assert manager.check_stop_loss(94.0)


class TestBacktestEngine:
    
    def test_engine_initialization(self):
        engine = BacktestEngine(initial_capital=100000)
        assert engine.initial_capital == 100000
    
    def test_commission_calculation(self):
        engine = BacktestEngine(commission_rate=0.001)
        commission = engine.calculate_commission(100.0, 100)
        assert commission == 10.0
    
    def test_backtest_run(self, sample_data):
        indicator = DonchianBox(window=20)
        strategy = BoxBreakoutStrategy(indicator=indicator)
        engine = BacktestEngine(initial_capital=100000)
        
        result = engine.run(sample_data, strategy)
        
        assert 'equity_curve' in result
        assert 'trades' in result
        assert 'final_capital' in result
        assert 'total_return' in result
        
        assert len(result['equity_curve']) == len(sample_data)
