"""
地震多次波压制软件 - 主入口
支持：合成数据生成 / 单模块处理 / 全流程Pipeline
"""
import sys
import os
import argparse
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from synth.generator import generate_synthetic_data
from seisio.segy_io import read_segy, write_segy
from demultiple import predictive_deconv, radon_transform, srme
from viz.compare_plot import plot_comparison
from pipeline import Pipeline

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
os.makedirs(DATA_DIR, exist_ok=True)


def run_synthetic():
    """生成合成数据"""
    print("=== 生成合成数据 ===")
    data_full, data_primary, dt = generate_synthetic_data()
    shot = data_full[0]
    ref = data_primary[0]

    write_segy(os.path.join(DATA_DIR, "synthetic_with_multiples.segy"), shot, dt)
    write_segy(os.path.join(DATA_DIR, "synthetic_primaries_only.segy"), ref, dt)

    plot_comparison(shot, ref, shot - ref, dt,
                    title="合成数据: 含多次波 vs 纯一次波",
                    save_path=os.path.join(DATA_DIR, "synthetic_comparison.png"))
    print("完成")


def run_single(method, input_file=None):
    """单模块处理"""
    if input_file:
        data, dt, _ = read_segy(input_file)
    else:
        data_full, data_primary, dt = generate_synthetic_data()
        data = data_full[0]
        data_primary = data_primary[0]

    modules = {
        "deconv": (predictive_deconv, {"prediction_lag_ms": 222.0, "mode": "dereverberation", "rc_estimate": 0.55}),
        "radon": (radon_transform, {"dx": 25.0, "v_primary_range": (1700.0, 5000.0)}),
        "srme": (srme, {"dx": 25.0, "window_len": 200}),
    }

    if method not in modules:
        print(f"未知方法: {method}, 可选: {list(modules.keys())}")
        return

    mod, params = modules[method]
    print(f"=== {method} 处理 ===")
    cleaned, removed = mod.process(data, dt, **params)

    out_name = f"result_{method}"
    write_segy(os.path.join(DATA_DIR, f"{out_name}.segy"), cleaned, dt)
    plot_comparison(data, cleaned, removed, dt,
                    title=f"{method} 多次波压制",
                    save_path=os.path.join(DATA_DIR, f"{out_name}.png"))
    print("完成")


def run_pipeline():
    """全流程Pipeline"""
    print("=== 全流程多次波压制 ===\n")

    data_full, data_primary, dt = generate_synthetic_data()
    shot = data_full[0]
    ref = data_primary[0]
    true_mult = shot - ref

    pipe = Pipeline()
    pipe.add_step("预测反褶积(短程多次波)", predictive_deconv,
                  {"prediction_lag_ms": 222.0, "mode": "dereverberation", "rc_estimate": 0.55})
    pipe.add_step("Radon变换(层间多次波)", radon_transform,
                  {"dx": 25.0, "v_primary_range": (1700.0, 5000.0)})
    pipe.add_step("SRME(自由表面多次波)", srme,
                  {"dx": 25.0, "window_len": 200})

    print(f"流水线: {pipe}\n")
    result, history = pipe.run(shot, dt)

    # 总体评估
    print(f"\n=== 总体评估 ===")
    snr_before = 10 * np.log10(np.sum(ref**2) / max(np.sum(true_mult**2), 1e-30))
    residual = result - ref
    snr_after = 10 * np.log10(np.sum(ref**2) / max(np.sum(residual**2), 1e-30))
    print(f"处理前 SNR: {snr_before:.2f} dB")
    print(f"处理后 SNR: {snr_after:.2f} dB")
    print(f"SNR改善: {snr_after - snr_before:.2f} dB")

    corr = np.corrcoef((shot - result).flatten(), true_mult.flatten())[0, 1]
    print(f"总去除分量与真实多次波相关系数: {corr:.3f}")

    # 可视化
    write_segy(os.path.join(DATA_DIR, "pipeline_result.segy"), result, dt)
    plot_comparison(shot, result, shot - result, dt,
                    title="全流程多次波压制结果",
                    save_path=os.path.join(DATA_DIR, "pipeline_result.png"))

    # 各步骤对比
    for h in history:
        plot_comparison(h["input"], h["output"], h["removed"], dt,
                        title=h["name"],
                        save_path=os.path.join(DATA_DIR, f"pipeline_{h['name'][:4]}.png"))

    print("\n=== 全流程完成 ===")


def main():
    parser = argparse.ArgumentParser(description="地震多次波压制软件")
    parser.add_argument("command", choices=["synth", "deconv", "radon", "srme", "pipeline"],
                        help="synth=生成合成数据, deconv/radon/srme=单模块处理, pipeline=全流程")
    parser.add_argument("-i", "--input", help="输入SEG-Y文件路径")

    args = parser.parse_args()

    if args.command == "synth":
        run_synthetic()
    elif args.command == "pipeline":
        run_pipeline()
    else:
        run_single(args.command, args.input)


if __name__ == "__main__":
    main()
