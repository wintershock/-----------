from abc import ABC, abstractmethod
import pandas as pd
from typing import Dict, Any


class BaseBoxIndicator(ABC):
    
    def __init__(self, **params):
        self.params = params
        self._validate_params()
    
    @abstractmethod
    def _validate_params(self):
        pass
    
    @abstractmethod
    def calculate(self, df: pd.DataFrame) -> pd.DataFrame:
        pass
    
    def get_params(self) -> Dict[str, Any]:
        return self.params.copy()
    
    def set_params(self, **params):
        self.params.update(params)
        self._validate_params()
