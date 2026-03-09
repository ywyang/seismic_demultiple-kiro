"""
处理流程编排模块
支持自由组合各多次波压制模块，支持多炮并行处理
"""
from multiprocessing import Pool, cpu_count


class Pipeline:
    """多次波压制处理流水线"""

    def __init__(self):
        self.steps = []

    def add_step(self, name, module, params=None):
        """
        添加处理步骤

        Args:
            name: 步骤名称
            module: 处理模块（需有process函数）
            params: 传给module.process的参数字典
        """
        self.steps.append({
            "name": name,
            "module": module,
            "params": params or {},
        })
        return self

    def run(self, data, dt, verbose=True):
        """
        执行流水线

        Args:
            data: (n_traces, n_samples) 输入数据
            dt: 采样间隔

        Returns:
            result: 处理后数据
            history: 各步骤的中间结果列表
        """
        history = []
        current = data.copy()

        for i, step in enumerate(self.steps):
            if verbose:
                print(f"\n--- Step {i+1}/{len(self.steps)}: {step['name']} ---")

            cleaned, removed = step["module"].process(current, dt, **step["params"])

            history.append({
                "name": step["name"],
                "input": current,
                "output": cleaned,
                "removed": removed,
            })
            current = cleaned

        return current, history

    def __repr__(self):
        steps_str = " → ".join(s["name"] for s in self.steps)
        return f"Pipeline({steps_str})"

    def run_parallel(self, shots, dt, n_workers=None, verbose=True):
        """
        多炮并行处理

        Args:
            shots: list of (n_traces, n_samples) 数组，每个元素是一个炮集
            dt: 采样间隔
            n_workers: 并行进程数，默认为CPU核数

        Returns:
            results: 处理后的炮集列表
        """
        if n_workers is None:
            n_workers = min(cpu_count(), len(shots))

        # 用模块路径字符串替代模块对象，避免pickle问题
        steps_config = []
        for s in self.steps:
            mod = s["module"]
            steps_config.append((f"{mod.__package__}.{mod.__name__.split('.')[-1]}", s["params"]))

        if verbose:
            print(f"并行处理 {len(shots)} 炮, {n_workers} 进程")

        args = [(shot, dt, steps_config) for shot in shots]
        with Pool(n_workers) as pool:
            results = pool.starmap(_process_single_shot, args)
        return results


def _process_single_shot(shot, dt, steps_config):
    """单炮处理（供多进程调用）"""
    from importlib import import_module
    current = shot.copy()
    for mod_path, params in steps_config:
        module = import_module(mod_path)
        current, _ = module.process(current, dt, **params)
    return current
