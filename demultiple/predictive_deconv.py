"""
预测反褶积模块 - 压制短程多次波（浅层混响）

两种模式：
1. 已知混响参数：直接构建反混响滤波器（精确）
2. 数据驱动：Wiener预测反褶积（自适应）
"""
import numpy as np
from scipy.linalg import solve_toeplitz


def autocorrelation(x, maxlag):
    """计算自相关函数 — 基于FFT加速"""
    n = len(x)
    nfft = 2 ** int(np.ceil(np.log2(2 * n)))
    X = np.fft.rfft(x, nfft)
    r_full = np.fft.irfft(X * np.conj(X), nfft)
    return r_full[:maxlag + 1] / n


def dereverberation_filter(trace, period_samples, rc_estimate, n_orders=5):
    """
    反混响滤波器：已知混响周期和衰减因子时的精确解

    混响模型: y(t) = x(t) + r*x(t-T) + r^2*x(t-2T) + ...
    反滤波器: x(t) = y(t) - r*y(t-T)  (一阶近似，精确到一阶)
    精确逆: 在频域 X(f) = Y(f) / (1 + r*exp(-j2πfT) + r^2*exp(-j4πfT) + ...)
    """
    n = len(trace)
    # 频域精确反混响
    nfft = 2 ** int(np.ceil(np.log2(n)))
    Y = np.fft.rfft(trace, nfft)
    freqs = np.fft.rfftfreq(nfft)

    # 混响传递函数 H(f) = sum_{k=0}^{N} r^k * exp(-j*2*pi*f*k*T)
    H = np.ones(len(freqs), dtype=complex)
    for k in range(1, n_orders + 1):
        H += (rc_estimate ** k) * np.exp(-1j * 2 * np.pi * freqs * k * period_samples)

    # 稳定化反滤波
    H_inv = np.conj(H) / (np.abs(H) ** 2 + 0.01)
    X = Y * H_inv
    result = np.fft.irfft(X, nfft)[:n]
    return result


def wiener_predictive_deconv(trace, prediction_lag, operator_length, mu=0.01):
    """
    Wiener预测反褶积（数据驱动模式）
    """
    n = len(trace)
    maxlag = prediction_lag + operator_length - 1
    r = autocorrelation(trace, maxlag)
    r[0] *= (1 + mu)

    r_row = r[:operator_length]
    r_rhs = r[prediction_lag:prediction_lag + operator_length]

    try:
        a = solve_toeplitz(r_row, r_rhs)
    except np.linalg.LinAlgError:
        return trace.copy()

    # 预测并相减 — 向量化卷积
    output = trace.copy()
    padded = np.zeros(n + operator_length)
    padded[operator_length:] = trace
    # 构建滑动窗口矩阵用于向量化点积
    start = operator_length - prediction_lag
    end = start + (n - prediction_lag - operator_length + 1)
    if end > start and start >= 0:
        idx = np.arange(operator_length)[np.newaxis, :] + np.arange(start, end)[:, np.newaxis]
        predicted = padded[idx] @ a
        output[prediction_lag + operator_length - 1:prediction_lag + operator_length - 1 + len(predicted)] = \
            trace[prediction_lag + operator_length - 1:prediction_lag + operator_length - 1 + len(predicted)] - predicted

    return output


def process(data, dt, prediction_lag_ms=None, operator_length_ms=160.0, mu=0.01,
            mode="dereverberation", rc_estimate=None):
    """
    预测反褶积处理

    Args:
        data: (n_traces, n_samples)
        dt: 采样间隔(秒)
        prediction_lag_ms: 混响周期(毫秒)
        operator_length_ms: Wiener算子长度(毫秒)，仅wiener模式
        mu: 白噪因子
        mode: "dereverberation"(反混响滤波器) 或 "wiener"(预测反褶积)
        rc_estimate: 混响衰减因子估计值，仅dereverberation模式

    Returns:
        cleaned, removed
    """
    n_traces, n_samples = data.shape
    dt_ms = dt * 1000

    if prediction_lag_ms is None:
        prediction_lag_ms = _estimate_prediction_lag(data[0], dt)

    prediction_lag = max(1, int(prediction_lag_ms / dt_ms))

    if mode == "dereverberation":
        if rc_estimate is None:
            rc_estimate = _estimate_rc(data[0], prediction_lag)
        print(f"  反混响滤波: 周期={prediction_lag}样点({prediction_lag_ms:.0f}ms), "
              f"rc={rc_estimate:.3f}")
        cleaned = np.zeros_like(data)
        for i in range(n_traces):
            cleaned[i] = dereverberation_filter(data[i], prediction_lag, rc_estimate)
    else:
        operator_length = max(1, int(operator_length_ms / dt_ms))
        print(f"  Wiener预测反褶积: lag={prediction_lag}样点({prediction_lag_ms:.0f}ms), "
              f"算子长度={operator_length}样点, mu={mu}")
        cleaned = np.zeros_like(data)
        for i in range(n_traces):
            cleaned[i] = wiener_predictive_deconv(data[i], prediction_lag, operator_length, mu)

    removed = data - cleaned
    return cleaned, removed


def _estimate_rc(trace, period_samples):
    """从自相关估计混响衰减因子"""
    r = autocorrelation(trace, period_samples + 1)
    rc = r[period_samples] / r[0] if r[0] > 0 else 0
    print(f"  自动估计混响衰减因子: {rc:.3f}")
    return rc


def _estimate_prediction_lag(trace, dt):
    """从自相关函数估计多次波周期"""
    r = autocorrelation(trace, len(trace) // 2)
    min_lag = int(0.05 / dt)
    r_search = np.abs(r[min_lag:])  # 取绝对值，处理负相关
    for i in range(1, len(r_search) - 1):
        if r_search[i] > r_search[i - 1] and r_search[i] > r_search[i + 1] and r_search[i] > 0.1 * r_search[0]:
            lag_ms = (i + min_lag) * dt * 1000
            print(f"  自动估计混响周期: {lag_ms:.0f} ms")
            return lag_ms
    print("  自动估计失败，使用默认200ms")
    return 200.0
