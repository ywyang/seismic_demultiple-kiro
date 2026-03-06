"""
合成地震数据生成模块
基于褶积模型生成含多次波的叠前炮集数据
"""
import numpy as np


def ricker_wavelet(f_peak, dt, duration=0.1):
    """生成Ricker子波"""
    t = np.arange(-duration / 2, duration / 2, dt)
    u = (np.pi * f_peak * t) ** 2
    w = (1 - 2 * u) * np.exp(-u)
    return t, w


def compute_traveltime(offset, depth, velocity):
    """双曲线走时计算 t = sqrt(t0^2 + x^2/v^2)"""
    t0 = 2 * depth / velocity
    return np.sqrt(t0**2 + (offset / velocity) ** 2)


def place_wavelet(trace, wavelet, arrival_sample, amplitude=1.0):
    """将子波放置到道的指定位置"""
    nw = len(wavelet)
    half = nw // 2
    start = arrival_sample - half
    end = start + nw
    ns = len(trace)
    w_start = max(0, -start)
    w_end = nw - max(0, end - ns)
    t_start = max(0, start)
    t_end = min(ns, end)
    if t_start < t_end:
        trace[t_start:t_end] += amplitude * wavelet[w_start:w_end]


def _add_reverb(trace, dt, period_ms, rc_product, n_orders=4):
    """
    给地震道添加浅层混响（短程多次波）

    原理：每个反射事件后面以固定周期重复出现衰减的回声，
    等价于将原始道与混响算子做褶积。

    Args:
        trace: 输入道（一次波）
        dt: 采样间隔(秒)
        period_ms: 混响周期(毫秒) = 浅层双程走时
        rc_product: 每次反弹的振幅衰减因子（地表rc * 浅层底rc）
        n_orders: 混响阶数
    """
    period_samples = int(period_ms / (dt * 1000))
    n = len(trace)
    reverb = np.zeros(n)
    for order in range(1, n_orders + 1):
        delay = order * period_samples
        amp = rc_product ** order
        if delay < n:
            reverb[delay:] += amp * trace[:n - delay]
    return reverb


def generate_synthetic_data(
    n_shots=1,
    n_traces=48,
    dx=25.0,
    dt=0.002,
    t_max=2.0,
    f_peak=25.0,
    noise_level=0.02,
):
    """
    生成含三类多次波的合成叠前炮集

    地下模型（水平层状）：
      层1: 0-200m,   v=1800m/s, rho=1.8  (表层)
      层2: 200-600m,  v=2500m/s, rho=2.2
      层3: 600-1200m, v=3200m/s, rho=2.5
      层4: 1200m+,    v=4000m/s, rho=2.7

    Returns:
        data_with_multiples: (n_shots, n_traces, n_samples) 含多次波数据
        data_primaries_only: (n_shots, n_traces, n_samples) 纯一次波参考
        dt: 采样间隔
    """
    n_samples = int(t_max / dt) + 1

    # 地下模型
    depths = [200.0, 600.0, 1200.0]
    velocities = [1800.0, 2500.0, 3200.0, 4000.0]
    densities = [1.8, 2.2, 2.5, 2.7]

    # 反射系数
    impedances = [v * d for v, d in zip(velocities, densities)]
    rc = []
    for i in range(len(impedances) - 1):
        r = (impedances[i + 1] - impedances[i]) / (impedances[i + 1] + impedances[i])
        rc.append(r)

    # RMS速度
    vrms = []
    layer_tops = [0.0] + depths
    for i in range(len(depths)):
        t_sum, tv2_sum = 0.0, 0.0
        for j in range(i + 1):
            thickness = depths[j] - layer_tops[j]
            t_layer = 2 * thickness / velocities[j]
            t_sum += t_layer
            tv2_sum += t_layer * velocities[j] ** 2
        vrms.append(np.sqrt(tv2_sum / t_sum))

    _, wavelet = ricker_wavelet(f_peak, dt)

    data_primary = np.zeros((n_shots, n_traces, n_samples))
    data_full = np.zeros((n_shots, n_traces, n_samples))

    surface_rc = -0.8  # 陆上地表反射系数
    reverb_period_ms = 2 * depths[0] / velocities[0] * 1000  # ~222ms

    for s in range(n_shots):
        for tr in range(n_traces):
            offset = (tr + 1) * dx
            trace_p = np.zeros(n_samples)
            trace_f = np.zeros(n_samples)

            # --- 一次反射波 ---
            for i, depth in enumerate(depths):
                t_arr = compute_traveltime(offset, depth, vrms[i])
                sample = int(t_arr / dt)
                if sample < n_samples:
                    place_wavelet(trace_p, wavelet, sample, rc[i])
                    place_wavelet(trace_f, wavelet, sample, rc[i])

            # --- 自由表面多次波 ---
            for order in [2, 3]:
                t0_primary = 2 * depths[0] / velocities[0]
                t_mult = order * t0_primary
                t_arr = np.sqrt(t_mult**2 + (offset / velocities[0]) ** 2)
                sample = int(t_arr / dt)
                amp = rc[0] * (surface_rc * rc[0]) ** (order - 1)
                if sample < n_samples:
                    place_wavelet(trace_f, wavelet, sample, amp)

            # --- 层间多次波 ---
            t_down1 = 2 * depths[0] / velocities[0]
            thickness2 = depths[1] - depths[0]
            t_layer2 = 2 * thickness2 / velocities[1]
            t_interbed = t_down1 + 2 * t_layer2
            t_arr = np.sqrt(t_interbed**2 + (offset / vrms[1]) ** 2)
            sample = int(t_arr / dt)
            amp = rc[0] * rc[1] * rc[0] * 0.5
            if sample < n_samples:
                place_wavelet(trace_f, wavelet, sample, amp)

            # --- 短程多次波（浅层混响）---
            # 浅层混响：地表和浅层强反射界面之间的多次反弹
            reverb = _add_reverb(trace_p, dt, reverb_period_ms,
                                 rc_product=0.55, n_orders=5)
            trace_f = trace_f + reverb

            data_primary[s, tr] = trace_p
            data_full[s, tr] = trace_f

    # 加噪声
    noise = noise_level * np.random.randn(*data_full.shape)
    data_full += noise
    data_primary += noise

    return data_full, data_primary, dt
