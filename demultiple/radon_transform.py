"""
Radon变换模块 - 压制层间多次波
时间域双曲Radon变换（速度扫描），直接在t-x域操作
"""
import numpy as np
from scipy.ndimage import gaussian_filter1d


def velocity_scan(data, dt, offsets, velocities):
    """
    速度扫描（双曲Radon正变换）
    对每个(τ, v)，沿双曲线 t=sqrt(τ^2+x^2/v^2) 叠加

    Returns:
        panel: (n_v, n_samples) 速度谱面板
    """
    n_traces, n_samples = data.shape
    n_v = len(velocities)
    t0 = np.arange(n_samples) * dt
    panel = np.zeros((n_v, n_samples))

    for iv, v in enumerate(velocities):
        for it in range(n_samples):
            tau = t0[it]
            if tau < 1e-6:
                continue
            val = 0.0
            count = 0
            for tr in range(n_traces):
                x = offsets[tr]
                t_hyp = np.sqrt(tau**2 + (x / v)**2)
                isamp = t_hyp / dt
                i0 = int(isamp)
                if 0 <= i0 < n_samples - 1:
                    frac = isamp - i0
                    val += (1 - frac) * data[tr, i0] + frac * data[tr, i0 + 1]
                    count += 1
            if count > 0:
                panel[iv, it] = val / count

    return panel


def velocity_model(panel, dt, offsets, velocities, mask):
    """从速度域面板重建t-x域数据"""
    n_v, n_samples = panel.shape
    n_traces = len(offsets)
    t0 = np.arange(n_samples) * dt
    result = np.zeros((n_traces, n_samples))

    masked_panel = panel * mask[:, np.newaxis]

    for iv, v in enumerate(velocities):
        for it in range(n_samples):
            val = masked_panel[iv, it]
            if abs(val) < 1e-30:
                continue
            tau = t0[it]
            if tau < 1e-6:
                continue
            for tr in range(n_traces):
                x = offsets[tr]
                t_hyp = np.sqrt(tau**2 + (x / v)**2)
                isamp = t_hyp / dt
                i0 = int(isamp)
                if 0 <= i0 < n_samples - 1:
                    frac = isamp - i0
                    result[tr, i0] += (1 - frac) * val
                    result[tr, i0 + 1] += frac * val

    # 归一化：除以道数（速度扫描时做了平均）
    result /= n_traces

    return result


def process(data, dt, offsets=None, dx=25.0,
            v_min=1200.0, v_max=5000.0, n_v=61,
            v_primary_range=None, freq_max=80.0):
    """
    双曲Radon变换多次波压制

    策略：
    1. 速度扫描得到(τ,v)面板
    2. 根据速度范围分离一次波和多次波
    3. 重建多次波模型
    4. 自适应相减

    多次波的等效速度低于一次波（因为多次波在浅层低速层中传播更多）
    """
    n_traces, n_samples = data.shape

    if offsets is None:
        offsets = np.arange(1, n_traces + 1) * dx

    if v_primary_range is None:
        v_primary_range = (1700.0, 5000.0)

    velocities = np.linspace(v_min, v_max, n_v)

    print(f"  Radon参数: v=[{v_min}, {v_max}]m/s, n_v={n_v}")
    print(f"  一次波速度范围: {v_primary_range[0]}-{v_primary_range[1]} m/s")

    # Step 1: 速度扫描
    print("  速度扫描...")
    panel = velocity_scan(data, dt, offsets, velocities)

    # Step 2: 构建多次波mask（低速区域）
    mult_mask = np.zeros(n_v)
    for i, v in enumerate(velocities):
        if v < v_primary_range[0]:
            mult_mask[i] = 1.0
    mult_mask = gaussian_filter1d(mult_mask, sigma=1.5)

    n_mult = int(np.sum(mult_mask > 0.5))
    print(f"  多次波速度区域: v < {v_primary_range[0]} m/s, {n_mult}/{n_v} 道")

    # Step 3: 重建多次波模型
    print("  重建多次波模型...")
    mult_model = velocity_model(panel, dt, offsets, velocities, mult_mask)

    # Step 4: 全局自适应匹配相减
    scale = np.sum(data * mult_model) / (np.sum(mult_model**2) + 1e-30)
    print(f"  自适应匹配因子: {scale:.3f}")
    removed = scale * mult_model
    cleaned = data - removed

    return cleaned, removed
