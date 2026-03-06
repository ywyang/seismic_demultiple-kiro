# 地震多次波压制软件 (Seismic Demultiple)

陆上地震叠前数据多次波压制处理软件，支持三类多次波的独立或联合压制。

## 功能概述

| 模块 | 目标多次波 | 算法 |
|---|---|---|
| 预测反褶积 | 短程多次波（浅层混响） | 反混响滤波器 / Wiener预测反褶积 |
| Radon变换 | 层间多次波 | 时间域双曲Radon变换（速度域分离） |
| SRME | 自由表面多次波 | 数据自卷积预测 + 自适应匹配相减 |

另含合成数据生成模块，可生成含已知多次波的测试数据用于算法验证。

## 环境要求

- Python 3.8+
- 依赖：numpy, scipy, segyio, matplotlib

## 快速开始

```bash
# 1. 创建虚拟环境
python3 -m venv .venv
source .venv/bin/activate

# 2. 安装依赖
pip install -r requirements.txt

# 3. 生成合成数据
python main.py synth

# 4. 运行全流程处理
python main.py pipeline
```

## 项目结构

```
seismic_demultiple/
├── main.py                     # 主入口
├── pipeline.py                 # 流程编排
├── requirements.txt            # Python依赖
├── synth/
│   └── generator.py            # 合成数据生成（褶积模型正演）
├── seisio/
│   └── segy_io.py              # SEG-Y格式读写
├── demultiple/
│   ├── predictive_deconv.py    # 预测反褶积
│   ├── radon_transform.py      # 双曲Radon变换
│   └── srme.py                 # SRME
├── viz/
│   └── compare_plot.py         # 可视化对比图
├── data/                       # 数据与结果输出目录
├── docs/
│   ├── requirements.md         # 需求交互记录
│   └── paper.md                # 技术论文
└── test_phase*.py              # 各阶段验证脚本
```

## 许可证

仅供学术研究使用。
