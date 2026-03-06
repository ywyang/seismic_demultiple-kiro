# 操作手册

## 1 命令行用法

主入口为 `main.py`，支持以下命令：

```bash
python main.py <command> [-i INPUT_FILE]
```

| 命令 | 说明 |
|---|---|
| `synth` | 生成合成测试数据 |
| `deconv` | 运行预测反褶积（短程多次波） |
| `radon` | 运行Radon变换（层间多次波） |
| `srme` | 运行SRME（自由表面多次波） |
| `pipeline` | 运行全流程串联处理 |

### 1.1 生成合成数据

```bash
python main.py synth
```

输出文件（`data/` 目录下）：

| 文件 | 说明 |
|---|---|
| `synthetic_with_multiples.segy` | 含三类多次波的炮集 |
| `synthetic_primaries_only.segy` | 纯一次波参考数据 |
| `synthetic_comparison.png` | 三列对比图 |

### 1.2 单模块处理

使用合成数据：

```bash
python main.py deconv
python main.py radon
python main.py srme
```

使用自有SEG-Y数据：

```bash
python main.py deconv -i data/your_file.segy
python main.py radon -i data/your_file.segy
python main.py srme -i data/your_file.segy
```

每个命令输出：
- `data/result_<method>.segy` — 处理后的SEG-Y文件
- `data/result_<method>.png` — 处理前后对比图

### 1.3 全流程Pipeline

```bash
python main.py pipeline
```

按顺序执行：预测反褶积 → Radon变换 → SRME

输出：
- `data/pipeline_result.segy` — 最终处理结果
- `data/pipeline_result.png` — 总体对比图
- `data/pipeline_预测反褶.png` — 第1步对比图
- `data/pipeline_Rado.png` — 第2步对比图
- `data/pipeline_SRME.png` — 第3步对比图

---

## 2 各模块参数说明

### 2.1 预测反褶积 (`demultiple/predictive_deconv.py`)

```python
from demultiple.predictive_deconv import process

cleaned, removed = process(
    data,                    # (n_traces, n_samples) 输入数据
    dt,                      # 采样间隔（秒）
    prediction_lag_ms=222.0, # 混响周期（毫秒），对应浅层双程走时
    mode="dereverberation",  # "dereverberation" 或 "wiener"
    rc_estimate=0.55,        # 混响衰减因子（仅dereverberation模式）
    operator_length_ms=160,  # Wiener算子长度（仅wiener模式）
    mu=0.01,                 # 白噪因子/稳定化参数
)
```

**参数选择指南：**

| 参数 | 如何确定 |
|---|---|
| `prediction_lag_ms` | = 2 × 浅层厚度 / 浅层速度 × 1000，或从自相关函数的峰值位置读取 |
| `rc_estimate` | 浅层底界面反射系数 × 地表反射系数，通常 0.2~0.6 |
| `mode` | 已知混响参数用 `dereverberation`（精确），未知用 `wiener`（自适应） |

### 2.2 Radon变换 (`demultiple/radon_transform.py`)

```python
from demultiple.radon_transform import process

cleaned, removed = process(
    data,                        # (n_traces, n_samples)
    dt,                          # 采样间隔（秒）
    offsets=None,                # 偏移距数组，None则从dx自动生成
    dx=25.0,                     # 道间距（米）
    v_min=1200.0,                # 速度扫描下限（m/s）
    v_max=5000.0,                # 速度扫描上限（m/s）
    n_v=61,                      # 速度采样数
    v_primary_range=(1700, 5000),# 一次波速度范围（m/s）
    freq_max=80.0,               # 最大处理频率（Hz）
)
```

**参数选择指南：**

| 参数 | 如何确定 |
|---|---|
| `v_primary_range` | 根据速度分析结果设定，下限应略低于最浅层一次波的RMS速度 |
| `v_min` | 应低于预期多次波的最低等效速度 |
| `n_v` | 越大分辨率越高，但计算量增大，建议 61~101 |
| `freq_max` | 根据数据有效频带设定，通常为主频的2~3倍 |

### 2.3 SRME (`demultiple/srme.py`)

```python
from demultiple.srme import process

cleaned, removed = process(
    data,               # (n_traces, n_samples) 单炮集
    dt,                 # 采样间隔（秒）
    offsets=None,       # 偏移距数组
    dx=25.0,            # 道间距（米）
    window_len=200,     # 自适应相减窗口长度（采样点），None为全局匹配
)
```

**参数选择指南：**

| 参数 | 如何确定 |
|---|---|
| `dx` | 必须与实际道间距一致，影响卷积预测的空间采样 |
| `window_len` | 建议设为多次波周期的1~2倍对应的采样点数，过小会不稳定 |

---

## 3 合成数据生成参数

```python
from synth.generator import generate_synthetic_data

data_full, data_primary, dt = generate_synthetic_data(
    n_shots=1,          # 炮数
    n_traces=48,        # 每炮道数
    dx=25.0,            # 道间距（米）
    dt=0.002,           # 采样间隔（秒）
    t_max=2.0,          # 记录长度（秒）
    f_peak=25.0,        # Ricker子波主频（Hz）
    noise_level=0.02,   # 随机噪声水平
)
```

返回值：
- `data_full`: `(n_shots, n_traces, n_samples)` 含多次波数据
- `data_primary`: `(n_shots, n_traces, n_samples)` 纯一次波参考
- `dt`: 采样间隔

地下模型为四层水平层状介质（详见论文表1），含浅层混响、自由表面多次波和层间多次波。

---

## 4 自定义Pipeline

```python
from pipeline import Pipeline
from demultiple import predictive_deconv, radon_transform, srme

# 创建流水线
pipe = Pipeline()

# 按需添加步骤（顺序可调）
pipe.add_step("反褶积", predictive_deconv, {
    "prediction_lag_ms": 222.0,
    "mode": "dereverberation",
    "rc_estimate": 0.55,
})
pipe.add_step("Radon", radon_transform, {
    "dx": 25.0,
    "v_primary_range": (1700.0, 5000.0),
})
pipe.add_step("SRME", srme, {
    "dx": 25.0,
    "window_len": 200,
})

# 执行
result, history = pipe.run(data, dt)

# history 包含每步的 input/output/removed，可用于质控
for step in history:
    print(step["name"], step["output"].shape)
```

也可以只用其中一两个步骤：

```python
# 只做反褶积 + SRME，跳过Radon
pipe = Pipeline()
pipe.add_step("反褶积", predictive_deconv, {...})
pipe.add_step("SRME", srme, {...})
result, history = pipe.run(data, dt)
```

---

## 5 SEG-Y数据读写

```python
from seisio.segy_io import read_segy, write_segy

# 读取
data, dt, headers = read_segy("input.segy")
# data: (n_traces, n_samples)
# dt: 采样间隔（秒）
# headers: 道头信息列表

# 写入
write_segy("output.segy", data, dt, dx=25.0)
```

---

## 6 可视化

```python
from viz.compare_plot import plot_comparison, plot_gather

# 三列对比图：原始 | 处理后 | 去除分量
plot_comparison(original, processed, removed, dt,
                title="处理对比",
                save_path="output.png")  # None则直接显示

# 单炮集显示
plot_gather(data, dt, title="炮集", save_path="gather.png")
```

---

## 7 常见问题

**Q: 中文标注显示为方块？**
A: 系统缺少中文字体。软件会自动尝试 Arial Unicode MS、PingFang SC、STHeiti、SimHei，如果都不可用则回退为英文。可安装中文字体后重试。

**Q: 如何处理多炮数据？**
A: 当前版本按单炮集处理。对多炮SEG-Y文件，需先按炮号分选，逐炮调用处理模块。

**Q: 预测反褶积的prediction_lag_ms如何估计？**
A: 两种方式：
1. 已知浅层模型：`lag = 2 × 浅层厚度 / 浅层速度 × 1000`
2. 数据驱动：将 `prediction_lag_ms` 设为 `None`，模块会自动从自相关函数估计

**Q: Radon变换处理很慢？**
A: 时间域双曲Radon变换计算量较大。可通过减小 `n_v`（如设为41）或降低 `freq_max` 来加速。后续版本将支持GPU加速。

**Q: 如何评估处理效果？**
A: 对合成数据，可用纯一次波参考数据计算SNR和相关系数（参见 `test_phase*.py`）。对实际数据，建议对比处理前后的叠加剖面和速度谱。
