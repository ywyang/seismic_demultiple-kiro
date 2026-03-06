"""
SEG-Y 读写模块
"""
import numpy as np
import segyio


def write_segy(filepath, data_2d, dt, dx=25.0):
    """
    将2D数组写入SEG-Y文件

    Args:
        filepath: 输出文件路径
        data_2d: (n_traces, n_samples) 数组
        dt: 采样间隔(秒)
        dx: 道间距(米)
    """
    n_traces, n_samples = data_2d.shape
    spec = segyio.spec()
    spec.sorting = 1
    spec.format = 1  # IBM float
    spec.samples = (np.arange(n_samples) * dt * 1000).astype(np.float32)  # ms
    spec.tracecount = n_traces

    with segyio.create(filepath, spec) as f:
        for i in range(n_traces):
            f.trace[i] = data_2d[i].astype(np.float32)
            f.header[i].update({
                segyio.TraceField.TRACE_SEQUENCE_LINE: i + 1,
                segyio.TraceField.offset: int((i + 1) * dx),
                segyio.TraceField.TRACE_SAMPLE_INTERVAL: int(dt * 1e6),
            })


def read_segy(filepath):
    """
    读取SEG-Y文件

    Returns:
        data: (n_traces, n_samples) 数组
        dt: 采样间隔(秒)
        headers: 道头信息列表
    """
    with segyio.open(filepath, ignore_geometry=True) as f:
        data = np.array([f.trace[i] for i in range(f.tracecount)])
        dt = f.samples[1] - f.samples[0] if len(f.samples) > 1 else 2.0
        dt /= 1000.0  # ms → s
        headers = []
        for i in range(f.tracecount):
            headers.append({
                "trace_no": f.header[i][segyio.TraceField.TRACE_SEQUENCE_LINE],
                "offset": f.header[i][segyio.TraceField.offset],
            })
    return data, dt, headers
