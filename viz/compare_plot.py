"""
可视化对比模块
"""
import numpy as np
import matplotlib
import matplotlib.pyplot as plt

# 中文字体支持
for font in ["Arial Unicode MS", "PingFang SC", "STHeiti", "SimHei"]:
    try:
        matplotlib.font_manager.findfont(font, fallback_to_default=False)
        plt.rcParams["font.sans-serif"] = [font]
        plt.rcParams["axes.unicode_minus"] = False
        break
    except Exception:
        continue


def plot_comparison(original, processed, removed, dt, title="多次波压制对比", save_path=None):
    """
    三列对比图：原始数据 | 处理后 | 去除的多次波

    Args:
        original: (n_traces, n_samples)
        processed: (n_traces, n_samples)
        removed: (n_traces, n_samples)
        dt: 采样间隔(秒)
        title: 图标题
        save_path: 保存路径，None则显示
    """
    n_traces, n_samples = original.shape
    t = np.arange(n_samples) * dt

    # 统一色标
    vmax = np.percentile(np.abs(original), 95)

    fig, axes = plt.subplots(1, 3, figsize=(16, 8), sharey=True)
    panels = [
        (original, "原始数据(含多次波)"),
        (processed, "处理后(一次波)"),
        (removed, "去除的多次波"),
    ]

    for ax, (data, subtitle) in zip(axes, panels):
        ax.imshow(
            data.T,
            aspect="auto",
            cmap="seismic",
            extent=[1, n_traces, t[-1], t[0]],
            vmin=-vmax,
            vmax=vmax,
        )
        ax.set_title(subtitle)
        ax.set_xlabel("道号")

    axes[0].set_ylabel("时间 (s)")
    fig.suptitle(title, fontsize=14)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"图片已保存: {save_path}")
    else:
        plt.show()
    plt.close()


def plot_gather(data, dt, title="炮集", save_path=None):
    """单个炮集显示"""
    n_traces, n_samples = data.shape
    t = np.arange(n_samples) * dt
    vmax = np.percentile(np.abs(data), 95)

    fig, ax = plt.subplots(figsize=(8, 8))
    ax.imshow(
        data.T,
        aspect="auto",
        cmap="seismic",
        extent=[1, n_traces, t[-1], t[0]],
        vmin=-vmax,
        vmax=vmax,
    )
    ax.set_title(title)
    ax.set_xlabel("道号")
    ax.set_ylabel("时间 (s)")
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"图片已保存: {save_path}")
    else:
        plt.show()
    plt.close()
