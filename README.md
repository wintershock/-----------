# 箱体识别与回测系统

基于 SQL 数据的股价波动箱体识别与回测框架，支持三种箱体策略：
- Donchian 箱体
- 分位数箱体
- 布林带式箱体

## 项目结构

```
├── config/                 # 配置文件
├── data/                   # 数据模块
│   ├── loader.py          # 数据加载器
│   └── preprocessor.py    # 数据预处理
├── indicators/            # 箱体识别模块
│   ├── donchian.py       # Donchian 箱体
│   ├── quantile.py       # 分位数箱体
│   └── bollinger.py      # 布林带式箱体
├── backtest/             # 回测框架
│   ├── engine.py         # 回测引擎
│   ├── strategy.py       # 策略基类
│   └── position.py       # 仓位管理
├── analysis/             # 绩效分析
│   ├── metrics.py        # 指标计算
│   └── visualizer.py     # 可视化
├── tests/                # 测试用例
├── examples/             # 使用示例
└── requirements.txt      # 依赖包
```

## 安装

```bash
pip install -r requirements.txt
```

## 配置

复制 `config/config.example.yaml` 到 `config/config.yaml` 并修改数据库连接等配置。

## 使用示例

```python
from data.loader import DataLoader
from indicators.donchian import DonchianBox
from backtest.engine import BacktestEngine

# 加载数据
loader = DataLoader(config_path='config/config.yaml')
data = loader.load_data('stock_code', '2020-01-01', '2023-12-31')

# 创建箱体指标
indicator = DonchianBox(window=20)
signals = indicator.calculate(data)

# 运行回测
engine = BacktestEngine(initial_capital=100000)
results = engine.run(data, signals)
```

## 开发状态

详见 `任务列表.md`
