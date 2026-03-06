"""
SRME模块 - 压制自由表面多次波
Surface Related Multiple Elimination
数据驱动方法：将数据与自身卷积预测多次波模型，再自适应相减
"""
import numpy as np


def predict_surface_multiples(data, dt, offsets, dx):
    """
    SRME多次波预测

    原理：自由表面多次波 = 数据与自身的卷积
    M(s,r) = -Σ_k D(s,k) * D(k,r) * Δk  (频域乘法)

    改进：
    - 补充零偏移距道（近道外推）
    - 包含负偏移距（互易性）
    - 构建完整的偏移距采样
    """
    n_traces, n_samples = data.shape
    nfft = 2 ** int(np.ceil(np.log2(2 * n_samples)))

    # 构建包含零偏移距和负偏移距的完整数据
    # 零偏移距道：用最近道外推
    trace_zero = data[0]  # 近似

    # 完整偏移距数组：-max_off, ..., -dx, 0, dx, ..., max_off
    max_idx = round(offsets[-1] / dx)
    full_n = 2 * max_idx + 1
    full_data = np.zeros((full_n, n_samples))
    full_offsets = np.zeros(full_n)

    for i in range(full_n):
        off_idx = i - max_idx  # -max_idx to +max_idx
        full_offsets[i] = off_idx * dx
        abs_idx = abs(off_idx)
        if abs_idx == 0:
            full_data[i] = trace_zero
        else:
            # 找最近的道
            tr_idx = abs_idx - 1  # offsets从dx开始
            if 0 <= tr_idx < n_traces:
                full_data[i] = data[tr_idx]

    # 频域
    D_full = np.fft.rfft(full_data, nfft, axis=1)
    n_freq = D_full.shape[1]

    M = np.zeros((n_traces, n_freq), dtype=complex)

    for ir in range(n_traces):
        xr_idx = round(offsets[ir] / dx)  # 正偏移距索引
        for ik in range(full_n):
            xk_idx = ik - max_idx
            # 需要 D(xr - xk) 这一道
            diff_idx = xr_idx - xk_idx
            full_idx = diff_idx + max_idx
            if 0 <= full_idx < full_n:
                M[ir] += D_full[ik] * D_full[full_idx]

    M *= -dx / 1000.0  # 负号（自由表面反射系数≈-1）+ 积分步长归一化

    multiples = np.fft.irfft(M, nfft, axis=1)[:, :n_samples]
    return multiples


def adaptive_subtract(data, model, window_len=None, filter_len=21):
    """
    滑动窗口自适应匹配滤波相减

    在每个时窗内求最小二乘标量匹配因子，
    平滑过渡避免不连续。
    """
    n_traces, n_samples = data.shape

    if window_len is None:
        window_len = n_samples  # 全局匹配

    result = np.zeros_like(data)

    for tr in range(n_traces):
        d = data[tr]
        m = model[tr]

        if window_len >= n_samples:
            # 全局匹配
            scale = np.dot(d, m) / (np.dot(m, m) + 1e-30)
            result[tr] = d - scale * m
        else:
            # 滑动窗口
            half = window_len // 2
            scales = np.zeros(n_samples)
            for i in range(0, n_samples, half):
                ws = max(0, i - half)
                we = min(n_samples, i + half)
                dw = d[ws:we]
                mw = m[ws:we]
                s = np.dot(dw, mw) / (np.dot(mw, mw) + 1e-30)
                scales[ws:we] = s

            result[tr] = d - scales * m

    return result


def process(data, dt, offsets=None, dx=25.0, window_len=None):
    """
    SRME多次波压制

    Args:
        data: (n_traces, n_samples) 单炮集
        dt: 采样间隔(秒)
        offsets: 偏移距数组
        dx: 道间距(米)
        window_len: 自适应相减窗口长度(采样点)，None则全局匹配

    Returns:
        cleaned, removed
    """
    n_traces, n_samples = data.shape

    if offsets is None:
        offsets = np.arange(1, n_traces + 1) * dx

    print(f"  SRME参数: {n_traces}道, dx={dx}m, 最大偏移距={offsets[-1]:.0f}m")

    # Step 1: 预测多次波
    print("  预测自由表面多次波模型...")
    mult_model = predict_surface_multiples(data, dt, offsets, dx)

    # Step 2: 自适应相减
    print("  自适应匹配相减...")
    cleaned = adaptive_subtract(data, mult_model, window_len)
    removed = data - cleaned

    return cleaned, removed
