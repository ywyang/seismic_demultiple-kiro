"""
Radon变换模块 - 压制层间多次波
时间域双曲Radon变换（速度扫描），直接在t-x域操作
"""
import numpy as np
from scipy.ndimage import gaussian_filter1d


def velocity_scan(data, dt, offsets, velocities):
    """
    速度扫描（双曲Radon正变换） — 向量化实现
    对每个(τ, v)，沿双曲线 t=sqrt(τ^2+x^2/v^2) 叠加
    """
    n_traces, n_samples = data.shape
    n_v = len(velocities)
    t0 = np.arange(n_samples) * dt
    panel = np.zeros((n_v, n_samples))

    # offsets: (n_traces,), t0: (n_samples,)
    off2 = offsets ** 2  # (n_traces,)

    for iv, v in enumerate(velocities):
        # t_hyp[tr, it] = sqrt(t0[it]^2 + off2[tr]/v^2)
        t_hyp = np.sqrt(t0[np.newaxis, :] ** 2 + off2[:, np.newaxis] / v ** 2)
        isamp = t_hyp / dt
        i0 = isamp.astype(np.intp)
        frac = isamp - i0

        valid = (i0 >= 0) & (i0 < n_samples - 1) & (t0[np.newaxis, :] > 1e-6)
        i0_safe = np.clip(i0, 0, n_samples - 2)

        vals = np.where(valid,
                        (1 - frac) * data[np.arange(n_traces)[:, None], i0_safe] +
                        frac * data[np.arange(n_traces)[:, None], i0_safe + 1],
                        0.0)
        count = valid.sum(axis=0).astype(float)
        total = vals.sum(axis=0)
        panel[iv] = np.divide(total, count, out=np.zeros_like(total), where=count > 0)

    return panel


def velocity_model(panel, dt, offsets, velocities, mask):
    """从速度域面板重建t-x域数据 — 向量化实现"""
    n_v, n_samples = panel.shape
    n_traces = len(offsets)
    t0 = np.arange(n_samples) * dt
    result = np.zeros((n_traces, n_samples))

    masked_panel = panel * mask[:, np.newaxis]
    off2 = offsets ** 2
    tr_idx = np.arange(n_traces)

    for iv, v in enumerate(velocities):
        mp = masked_panel[iv]  # (n_samples,)
        nonzero = np.where((np.abs(mp) > 1e-30) & (t0 > 1e-6))[0]
        if len(nonzero) == 0:
            continue

        tau_nz = t0[nonzero]          # (n_nz,)
        val_nz = mp[nonzero]          # (n_nz,)

        # t_hyp[tr, nz] = sqrt(tau^2 + off2/v^2)
        t_hyp = np.sqrt(tau_nz[np.newaxis, :] ** 2 + off2[:, np.newaxis] / v ** 2)
        isamp = t_hyp / dt
        i0 = isamp.astype(np.intp)
        frac = isamp - i0

        valid = (i0 >= 0) & (i0 < n_samples - 1)
        i0_safe = np.clip(i0, 0, n_samples - 2)

        contrib0 = np.where(valid, (1 - frac) * val_nz[np.newaxis, :], 0.0)
        contrib1 = np.where(valid, frac * val_nz[np.newaxis, :], 0.0)

        # scatter-add via np.add.at
        for tr in range(n_traces):
            v_mask = valid[tr]
            np.add.at(result[tr], i0_safe[tr, v_mask], contrib0[tr, v_mask])
            np.add.at(result[tr], i0_safe[tr, v_mask] + 1, contrib1[tr, v_mask])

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
