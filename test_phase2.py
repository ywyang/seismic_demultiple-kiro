"""
Phase 2 验证脚本 - 预测反褶积压制短程多次波
"""
import sys
import os
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from synth.generator import generate_synthetic_data
from demultiple.predictive_deconv import process
from viz.compare_plot import plot_comparison

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")


def main():
    print("=== Phase 2: 预测反褶积 - 短程多次波压制 ===\n")

    print("1. 生成合成数据...")
    data_full, data_primary, dt = generate_synthetic_data()
    shot = data_full[0]
    shot_ref = data_primary[0]
    true_multiples = shot - shot_ref

    # 反混响滤波器模式（已知混响周期222ms）
    print("\n2. 反混响滤波处理...")
    cleaned, removed = process(
        shot, dt,
        prediction_lag_ms=222.0,
        mode="dereverberation",
        rc_estimate=0.55,  # 与合成数据中的混响参数一致
    )

    # 评估
    print(f"\n3. 效果评估:")
    mult_energy_before = np.sum(true_multiples ** 2)
    residual = cleaned - shot_ref
    mult_energy_after = np.sum(residual ** 2)
    reduction = (1 - mult_energy_after / mult_energy_before) * 100
    print(f"   多次波能量衰减: {reduction:.1f}%")

    corr = np.corrcoef(removed.flatten(), true_multiples.flatten())[0, 1]
    print(f"   去除分量与真实多次波相关系数: {corr:.3f}")

    snr_before = 10 * np.log10(np.sum(shot_ref**2) / max(np.sum((shot - shot_ref)**2), 1e-30))
    snr_after = 10 * np.log10(np.sum(shot_ref**2) / max(np.sum(residual**2), 1e-30))
    print(f"   处理前 SNR: {snr_before:.2f} dB")
    print(f"   处理后 SNR: {snr_after:.2f} dB")
    print(f"   SNR改善: {snr_after - snr_before:.2f} dB")

    # 可视化
    print("\n4. 生成对比图...")
    plot_comparison(
        shot, cleaned, removed, dt,
        title="反混响滤波 - 短程多次波压制",
        save_path=os.path.join(DATA_DIR, "phase2_predictive_deconv.png"),
    )
    plot_comparison(
        true_multiples, removed, true_multiples - removed, dt,
        title="真实多次波 vs 去除分量 vs 残差",
        save_path=os.path.join(DATA_DIR, "phase2_multiples_comparison.png"),
    )

    print("\n=== Phase 2 完成 ===")


if __name__ == "__main__":
    main()
