"""
处理流程编排模块
支持自由组合各多次波压制模块
"""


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
