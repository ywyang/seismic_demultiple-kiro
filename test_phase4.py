"""
Phase 4 验证脚本 - SRME压制自由表面多次波
"""
import sys
import os
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from synth.generator import generate_synthetic_data
from demultiple.srme import process
from viz.compare_plot import plot_comparison

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")


def main():
    print("=== Phase 4: SRME - 自由表面多次波压制 ===\n")

    print("1. 生成合成数据...")
    data_full, data_primary, dt = generate_synthetic_data(
        n_traces=48, dx=25.0, dt=0.002, t_max=2.0
    )
    shot = data_full[0]
    shot_ref = data_primary[0]
    true_multiples = shot - shot_ref

    print(f"   数据维度: {shot.shape}")
    print(f"   多次波/总能量比: {np.sum(true_multiples**2)/np.sum(shot**2):.3f}")

    print("\n2. SRME处理...")
    cleaned, removed = process(shot, dt, dx=25.0, window_len=200)

    # 评估
    print(f"\n3. 效果评估:")
    mult_energy_before = np.sum(true_multiples ** 2)
    residual = cleaned - shot_ref
    mult_energy_after = np.sum(residual ** 2)
    reduction = (1 - mult_energy_after / mult_energy_before) * 100
    print(f"   多次波能量衰减: {reduction:.1f}%")

    corr = np.corrcoef(removed.flatten(), true_multiples.flatten())[0, 1]
    print(f"   去除分量与真实多次波相关系数: {corr:.3f}")

    snr_before = 10 * np.log10(np.sum(shot_ref**2) / max(np.sum(true_multiples**2), 1e-30))
    snr_after = 10 * np.log10(np.sum(shot_ref**2) / max(np.sum(residual**2), 1e-30))
    print(f"   处理前 SNR: {snr_before:.2f} dB")
    print(f"   处理后 SNR: {snr_after:.2f} dB")
    print(f"   SNR改善: {snr_after - snr_before:.2f} dB")

    # 可视化
    print("\n4. 生成对比图...")
    plot_comparison(
        shot, cleaned, removed, dt,
        title="SRME - 自由表面多次波压制",
        save_path=os.path.join(DATA_DIR, "phase4_srme.png"),
    )
    plot_comparison(
        true_multiples, removed, true_multiples - removed, dt,
        title="真实多次波 vs SRME去除分量 vs 残差",
        save_path=os.path.join(DATA_DIR, "phase4_srme_comparison.png"),
    )

    print("\n=== Phase 4 完成 ===")


if __name__ == "__main__":
    main()
