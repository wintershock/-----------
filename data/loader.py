import pandas as pd
from sqlalchemy import create_engine, text
from typing import Optional, Dict, Any
import yaml
from pathlib import Path


class DataLoader:
    
    def __init__(self, config_path: str = 'config/config.yaml'):
        self.config = self._load_config(config_path)
        self.engine = self._create_engine()
    
    def _load_config(self, config_path: str) -> Dict[str, Any]:
        config_file = Path(config_path)
        if not config_file.exists():
            raise FileNotFoundError(f"配置文件不存在: {config_path}")
        
        with open(config_file, 'r', encoding='utf-8') as f:
            return yaml.safe_load(f)
    
    def _create_engine(self):
        db_config = self.config['database']
        db_type = db_config['type']
        
        if db_type == 'mysql':
            connection_string = (
                f"mysql+pymysql://{db_config['user']}:{db_config['password']}"
                f"@{db_config['host']}:{db_config['port']}/{db_config['name']}"
            )
        elif db_type == 'postgresql':
            connection_string = (
                f"postgresql://{db_config['user']}:{db_config['password']}"
                f"@{db_config['host']}:{db_config['port']}/{db_config['name']}"
            )
        else:
            raise ValueError(f"不支持的数据库类型: {db_type}")
        
        return create_engine(connection_string)
    
    def load_data(
        self,
        stock_code: str,
        start_date: str,
        end_date: str,
        table_name: str = 'stock_daily',
        columns: Optional[list] = None,
        date_column: str = 'trade_date',
        stock_code_field: Optional[str] = 'stock_code',
        column_mapping: Optional[Dict[str, str]] = None,
        ensure_columns: Optional[Dict[str, Any]] = None
    ) -> pd.DataFrame:
        if columns is None:
            columns = [date_column, 'open', 'high', 'low', 'close', 'volume']
        
        columns_str = ', '.join(columns)
        where_clauses = [
            f"{date_column} >= :start_date",
            f"{date_column} <= :end_date"
        ]
        params: Dict[str, Any] = {
            'start_date': start_date,
            'end_date': end_date
        }
        
        if stock_code_field:
            where_clauses.insert(0, f"{stock_code_field} = :stock_code")
            params['stock_code'] = stock_code
        
        where_sql = ' AND '.join(where_clauses)
        query = text(f"""
            SELECT {columns_str}
            FROM {table_name}
            WHERE {where_sql}
            ORDER BY {date_column} ASC
        """)
        
        with self.engine.connect() as conn:
            df = pd.read_sql(
                query,
                conn,
                params=params
            )
        
        if column_mapping:
            df = df.rename(columns=column_mapping)

        if ensure_columns:
            for col_name, default_value in ensure_columns.items():
                if col_name not in df.columns:
                    if callable(default_value):
                        df[col_name] = default_value(df)
                    else:
                        df[col_name] = default_value
        
        if df.empty:
            raise ValueError(f"未找到数据: {stock_code} ({start_date} - {end_date})")
        
        return df
    
    def load_multiple_stocks(
        self,
        stock_codes: list,
        start_date: str,
        end_date: str,
        table_name: str = 'stock_daily',
        columns: Optional[list] = None,
        date_column: str = 'trade_date',
        stock_code_field: Optional[str] = 'stock_code',
        column_mapping: Optional[Dict[str, str]] = None,
        ensure_columns: Optional[Dict[str, Any]] = None
    ) -> Dict[str, pd.DataFrame]:
        if stock_code_field is None:
            raise ValueError("当表中不存在股票代码列时，无法使用 load_multiple_stocks")
        result = {}
        for code in stock_codes:
            try:
                result[code] = self.load_data(
                    code,
                    start_date,
                    end_date,
                    table_name=table_name,
                    columns=columns,
                    date_column=date_column,
                    stock_code_field=stock_code_field,
                    column_mapping=column_mapping,
                    ensure_columns=ensure_columns
                )
            except ValueError as e:
                print(f"警告: {e}")
        
        return result
    
    def execute_custom_query(self, query: str, params: Optional[Dict] = None) -> pd.DataFrame:
        with self.engine.connect() as conn:
            return pd.read_sql(text(query), conn, params=params)
