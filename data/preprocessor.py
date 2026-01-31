import pandas as pd
import numpy as np
from typing import Optional


class DataPreprocessor:
    
    @staticmethod
    def clean_data(df: pd.DataFrame, date_column: str = 'trade_date') -> pd.DataFrame:
        df = df.copy()
        
        if date_column in df.columns:
            df[date_column] = pd.to_datetime(df[date_column])
            df = df.sort_values(date_column).reset_index(drop=True)
        
        df = df.drop_duplicates(subset=[date_column], keep='last')
        
        return df
    
    @staticmethod
    def handle_missing_values(
        df: pd.DataFrame,
        method: str = 'ffill',
        price_columns: Optional[list] = None
    ) -> pd.DataFrame:
        df = df.copy()
        
        if price_columns is None:
            price_columns = ['open', 'high', 'low', 'close', 'volume']
        
        existing_cols = [col for col in price_columns if col in df.columns]
        
        if method == 'ffill':
            df[existing_cols] = df[existing_cols].fillna(method='ffill')
        elif method == 'bfill':
            df[existing_cols] = df[existing_cols].fillna(method='bfill')
        elif method == 'interpolate':
            df[existing_cols] = df[existing_cols].interpolate(method='linear')
        elif method == 'drop':
            df = df.dropna(subset=existing_cols)
        else:
            raise ValueError(f"不支持的缺失值处理方法: {method}")
        
        return df
    
    @staticmethod
    def detect_outliers(
        df: pd.DataFrame,
        column: str = 'close',
        method: str = 'iqr',
        threshold: float = 3.0
    ) -> pd.Series:
        if method == 'iqr':
            Q1 = df[column].quantile(0.25)
            Q3 = df[column].quantile(0.75)
            IQR = Q3 - Q1
            lower_bound = Q1 - threshold * IQR
            upper_bound = Q3 + threshold * IQR
            outliers = (df[column] < lower_bound) | (df[column] > upper_bound)
        
        elif method == 'zscore':
            z_scores = np.abs((df[column] - df[column].mean()) / df[column].std())
            outliers = z_scores > threshold
        
        else:
            raise ValueError(f"不支持的异常检测方法: {method}")
        
        return outliers
    
    @staticmethod
    def fill_missing_dates(
        df: pd.DataFrame,
        date_column: str = 'trade_date',
        freq: str = 'D'
    ) -> pd.DataFrame:
        df = df.copy()
        df[date_column] = pd.to_datetime(df[date_column])
        
        date_range = pd.date_range(
            start=df[date_column].min(),
            end=df[date_column].max(),
            freq=freq
        )
        
        df = df.set_index(date_column).reindex(date_range).reset_index()
        df = df.rename(columns={'index': date_column})
        
        price_columns = ['open', 'high', 'low', 'close']
        existing_price_cols = [col for col in price_columns if col in df.columns]
        df[existing_price_cols] = df[existing_price_cols].fillna(method='ffill')
        
        if 'volume' in df.columns:
            df['volume'] = df['volume'].fillna(0)
        
        return df
    
    @staticmethod
    def validate_ohlc(df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        
        required_cols = ['open', 'high', 'low', 'close']
        if not all(col in df.columns for col in required_cols):
            raise ValueError(f"数据缺少必要的 OHLC 列: {required_cols}")
        
        invalid_rows = (
            (df['high'] < df['low']) |
            (df['high'] < df['open']) |
            (df['high'] < df['close']) |
            (df['low'] > df['open']) |
            (df['low'] > df['close'])
        )
        
        if invalid_rows.any():
            print(f"警告: 发现 {invalid_rows.sum()} 行 OHLC 数据不一致")
            df.loc[invalid_rows, 'high'] = df.loc[invalid_rows, [
                'open', 'high', 'low', 'close'
            ]].max(axis=1)
            df.loc[invalid_rows, 'low'] = df.loc[invalid_rows, [
                'open', 'high', 'low', 'close'
            ]].min(axis=1)
        
        return df
    
    @classmethod
    def preprocess(
        cls,
        df: pd.DataFrame,
        date_column: str = 'trade_date',
        handle_missing: str = 'ffill',
        validate: bool = True
    ) -> pd.DataFrame:
        df = cls.clean_data(df, date_column)
        df = cls.handle_missing_values(df, method=handle_missing)
        
        if validate:
            df = cls.validate_ohlc(df)
        
        return df
