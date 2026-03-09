"""
地震多次波压制软件 - GUI桌面应用
基于tkinter，支持文件选择、流程勾选、参数调节和结果展示
"""
import sys
import os
import threading
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import numpy as np
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from synth.generator import generate_synthetic_data
from seisio.segy_io import read_segy, write_segy
from demultiple import predictive_deconv, radon_transform, srme
from pipeline import Pipeline

# 中文字体
import matplotlib
for font in ["Arial Unicode MS", "PingFang SC", "STHeiti", "SimHei", "Microsoft YaHei"]:
    try:
        matplotlib.font_manager.findfont(font, fallback_to_default=False)
        matplotlib.rcParams["font.sans-serif"] = [font]
        matplotlib.rcParams["axes.unicode_minus"] = False
        break
    except Exception:
        continue


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("地震多次波压制软件 v1.0")
        self.geometry("1200x800")
        self.minsize(1000, 700)

        self.data = None       # 当前输入数据 (n_traces, n_samples)
        self.data_ref = None   # 参考一次波（合成数据时有）
        self.dt = 0.002
        self.result = None
        self.removed = None

        self._build_ui()

    def _build_ui(self):
        # 左侧控制面板
        ctrl = ttk.Frame(self, width=320)
        ctrl.pack(side=tk.LEFT, fill=tk.Y, padx=5, pady=5)
        ctrl.pack_propagate(False)

        # --- 数据源 ---
        lf_data = ttk.LabelFrame(ctrl, text="数据源")
        lf_data.pack(fill=tk.X, pady=4)

        # 合成数据参数
        synth_grid = ttk.Frame(lf_data)
        synth_grid.pack(fill=tk.X, padx=4, pady=2)
        self._add_param(synth_grid, "syn_ntraces", "道数", "48")
        self._add_param(synth_grid, "syn_dx", "道间距(m)", "25.0")
        self._add_param(synth_grid, "syn_dt", "采样间隔(s)", "0.002")
        self._add_param(synth_grid, "syn_tmax", "记录长度(s)", "2.0")
        self._add_param(synth_grid, "syn_fpeak", "主频(Hz)", "25.0")
        self._add_param(synth_grid, "syn_noise", "噪声水平", "0.02")
        self._add_param(synth_grid, "shot_size", "每炮道数", "48")

        btn_row1 = ttk.Frame(lf_data)
        btn_row1.pack(fill=tk.X, padx=4, pady=2)
        ttk.Button(btn_row1, text="生成合成数据", command=self._gen_synthetic).pack(side=tk.LEFT, expand=True, fill=tk.X, padx=2)
        ttk.Button(btn_row1, text="打开SEG-Y", command=self._open_segy).pack(side=tk.LEFT, expand=True, fill=tk.X, padx=2)

        self.lbl_data = ttk.Label(lf_data, text="未加载数据", foreground="gray")
        self.lbl_data.pack(padx=4, pady=2)

        # --- 处理流程 ---
        lf_flow = ttk.LabelFrame(ctrl, text="处理流程（勾选启用）")
        lf_flow.pack(fill=tk.X, pady=4)

        self.chk_deconv = tk.BooleanVar(value=True)
        self.chk_radon = tk.BooleanVar(value=True)
        self.chk_srme = tk.BooleanVar(value=True)

        ttk.Checkbutton(lf_flow, text="① 预测反褶积（短程多次波）", variable=self.chk_deconv,
                         command=self._toggle_deconv).pack(anchor=tk.W, padx=4)
        ttk.Checkbutton(lf_flow, text="② Radon变换（层间多次波）", variable=self.chk_radon,
                         command=self._toggle_radon).pack(anchor=tk.W, padx=4)
        ttk.Checkbutton(lf_flow, text="③ SRME（自由表面多次波）", variable=self.chk_srme,
                         command=self._toggle_srme).pack(anchor=tk.W, padx=4)

        # --- 参数面板（Notebook） ---
        self.nb_params = ttk.Notebook(ctrl)
        self.nb_params.pack(fill=tk.BOTH, expand=True, pady=4)

        self.frm_deconv = self._build_deconv_params()
        self.frm_radon = self._build_radon_params()
        self.frm_srme = self._build_srme_params()

        self.nb_params.add(self.frm_deconv, text="反褶积")
        self.nb_params.add(self.frm_radon, text="Radon")
        self.nb_params.add(self.frm_srme, text="SRME")

        # --- 执行 ---
        lf_run = ttk.Frame(ctrl)
        lf_run.pack(fill=tk.X, pady=4)

        self.btn_run = ttk.Button(lf_run, text="▶ 开始处理", command=self._run)
        self.btn_run.pack(fill=tk.X, padx=4, pady=2)

        self.btn_save = ttk.Button(lf_run, text="💾 保存结果SEG-Y", command=self._save_result, state=tk.DISABLED)
        self.btn_save.pack(fill=tk.X, padx=4, pady=2)

        self.btn_export_img = ttk.Button(lf_run, text="🖼 导出对比图片", command=self._export_image, state=tk.DISABLED)
        self.btn_export_img.pack(fill=tk.X, padx=4, pady=2)

        self.progress = ttk.Progressbar(lf_run, mode="indeterminate")
        self.progress.pack(fill=tk.X, padx=4, pady=2)

        # --- 状态/日志 ---
        self.log_text = tk.Text(ctrl, height=6, font=("Courier", 10), state=tk.DISABLED, wrap=tk.WORD)
        self.log_text.pack(fill=tk.X, padx=4, pady=4)

        # 右侧显示区 — Tab切换
        self.nb_display = ttk.Notebook(self)
        self.nb_display.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)

        # 4个Tab: 原始数据 / 处理后 / 去除分量 / 三图对比
        self.figs = {}
        self.canvases = {}
        for name in ["原始数据", "处理后", "去除的多次波", "三图对比"]:
            frame = ttk.Frame(self.nb_display)
            self.nb_display.add(frame, text=name)
            fig = Figure(figsize=(8, 7), dpi=100)
            canvas = FigureCanvasTkAgg(fig, master=frame)
            canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
            self.figs[name] = fig
            self.canvases[name] = canvas

    # --- 参数面板构建 ---
    def _build_deconv_params(self):
        f = ttk.Frame(self.nb_params)
        self._add_param(f, "mode", "模式", "dereverberation", ["dereverberation", "wiener"])
        self._add_param(f, "deconv_lag", "混响周期 (ms)", "222.0")
        self._add_param(f, "deconv_rc", "衰减因子", "0.55")
        self._add_param(f, "deconv_mu", "白噪因子", "0.01")
        self._add_param(f, "deconv_oplen", "算子长度 (ms)", "160.0")
        return f

    def _build_radon_params(self):
        f = ttk.Frame(self.nb_params)
        self._add_param(f, "radon_dx", "道间距 (m)", "25.0")
        self._add_param(f, "radon_vmin", "速度下限 (m/s)", "1200.0")
        self._add_param(f, "radon_vmax", "速度上限 (m/s)", "5000.0")
        self._add_param(f, "radon_nv", "速度采样数", "61")
        self._add_param(f, "radon_vpmin", "一次波速度下限", "1700.0")
        self._add_param(f, "radon_vpmax", "一次波速度上限", "5000.0")
        return f

    def _build_srme_params(self):
        f = ttk.Frame(self.nb_params)
        self._add_param(f, "srme_dx", "道间距 (m)", "25.0")
        self._add_param(f, "srme_winlen", "匹配窗口 (样点)", "200")
        return f

    def _add_param(self, parent, key, label, default, options=None):
        row = ttk.Frame(parent)
        row.pack(fill=tk.X, padx=6, pady=2)
        ttk.Label(row, text=label, width=18).pack(side=tk.LEFT)
        var = tk.StringVar(value=default)
        if options:
            w = ttk.Combobox(row, textvariable=var, values=options, width=16, state="readonly")
        else:
            w = ttk.Entry(row, textvariable=var, width=18)
        w.pack(side=tk.RIGHT, expand=True, fill=tk.X)
        if not hasattr(self, "_params"):
            self._params = {}
        self._params[key] = var

    def _get_p(self, key, typ=float):
        try:
            return typ(self._params[key].get())
        except (ValueError, KeyError):
            return None

    # --- 流程勾选联动 ---
    def _toggle_deconv(self):
        self.nb_params.tab(0, state="normal" if self.chk_deconv.get() else "disabled")

    def _toggle_radon(self):
        self.nb_params.tab(1, state="normal" if self.chk_radon.get() else "disabled")

    def _toggle_srme(self):
        self.nb_params.tab(2, state="normal" if self.chk_srme.get() else "disabled")

    # --- 数据加载 ---
    def _gen_synthetic(self):
        self.log("生成合成数据...")
        data_full, data_primary, dt = generate_synthetic_data(
            n_traces=self._get_p("syn_ntraces", int) or 48,
            dx=self._get_p("syn_dx") or 25.0,
            dt=self._get_p("syn_dt") or 0.002,
            t_max=self._get_p("syn_tmax") or 2.0,
            f_peak=self._get_p("syn_fpeak") or 25.0,
            noise_level=self._get_p("syn_noise") or 0.02,
        )
        self.data = data_full[0]
        self.data_ref = data_primary[0]
        self.dt = dt
        self.lbl_data.config(text=f"合成数据: {self.data.shape[0]}道×{self.data.shape[1]}样点, dt={dt*1000:.1f}ms", foreground="black")
        self.log(f"合成数据已生成: {self.data.shape}")
        self._plot_single(self.data, "原始合成数据（含多次波）")

    def _open_segy(self):
        path = filedialog.askopenfilename(filetypes=[("SEG-Y", "*.segy *.sgy"), ("所有文件", "*.*")])
        if not path:
            return
        try:
            self.data, self.dt, _ = read_segy(path)
            self.data_ref = None
            self.lbl_data.config(text=f"{os.path.basename(path)}: {self.data.shape[0]}道×{self.data.shape[1]}样点", foreground="black")
            self.log(f"已加载: {path}")
            self._plot_single(self.data, f"输入数据: {os.path.basename(path)}")
        except Exception as e:
            messagebox.showerror("读取失败", str(e))

    # --- 处理执行 ---
    def _run(self):
        if self.data is None:
            messagebox.showwarning("提示", "请先加载数据")
            return
        if not any([self.chk_deconv.get(), self.chk_radon.get(), self.chk_srme.get()]):
            messagebox.showwarning("提示", "请至少勾选一个处理步骤")
            return

        self.btn_run.config(state=tk.DISABLED)
        self.progress.start()
        threading.Thread(target=self._run_worker, daemon=True).start()

    def _run_worker(self):
        try:
            pipe = Pipeline()

            if self.chk_deconv.get():
                params = {
                    "prediction_lag_ms": self._get_p("deconv_lag"),
                    "mode": self._params["mode"].get(),
                    "rc_estimate": self._get_p("deconv_rc"),
                    "mu": self._get_p("deconv_mu"),
                    "operator_length_ms": self._get_p("deconv_oplen"),
                }
                self.log("添加: 预测反褶积")
                pipe.add_step("预测反褶积", predictive_deconv, params)

            if self.chk_radon.get():
                params = {
                    "dx": self._get_p("radon_dx"),
                    "v_min": self._get_p("radon_vmin"),
                    "v_max": self._get_p("radon_vmax"),
                    "n_v": self._get_p("radon_nv", int),
                    "v_primary_range": (self._get_p("radon_vpmin"), self._get_p("radon_vpmax")),
                }
                self.log("添加: Radon变换")
                pipe.add_step("Radon变换", radon_transform, params)

            if self.chk_srme.get():
                wl = self._get_p("srme_winlen", int)
                params = {"dx": self._get_p("srme_dx"), "window_len": wl}
                self.log("添加: SRME")
                pipe.add_step("SRME", srme, params)

            self.log(f"开始处理: {pipe}")

            # 分炮处理
            import time
            shot_size = self._get_p("shot_size", int) or 48
            n_traces = self.data.shape[0]

            if n_traces <= shot_size:
                # 小数据直接处理
                result, history = pipe.run(self.data, self.dt, verbose=False)
            else:
                # 大数据：分炮 + 并行
                shots = [self.data[i:i+shot_size] for i in range(0, n_traces, shot_size)]
                n_shots = len(shots)
                self.log(f"分炮处理: {n_shots}炮, 每炮{shot_size}道, 并行模式")

                t0 = time.time()
                results = pipe.run_parallel(shots, self.dt, verbose=False)
                elapsed = time.time() - t0

                result = np.vstack(results)
                self.log(f"处理完成: {elapsed:.1f}s ({n_shots/max(elapsed,0.01):.1f}炮/s)")
                history = []

            self.result = result
            self.removed = self.data - result

            # 评估
            if self.data_ref is not None:
                true_mult = self.data - self.data_ref
                residual = result - self.data_ref
                snr_before = 10 * np.log10(np.sum(self.data_ref**2) / max(np.sum(true_mult**2), 1e-30))
                snr_after = 10 * np.log10(np.sum(self.data_ref**2) / max(np.sum(residual**2), 1e-30))
                corr = np.corrcoef((self.data - result).flatten(), true_mult.flatten())[0, 1]
                self.log(f"SNR: {snr_before:.2f} → {snr_after:.2f} dB (改善 {snr_after-snr_before:.2f})")
                self.log(f"相关系数: {corr:.3f}")
            else:
                self.log("处理完成（无参考数据，跳过定量评估）")

            self.after(0, lambda: self._plot_comparison(self.data, result, self.data - result, "处理结果"))
            self.after(0, lambda: self.btn_save.config(state=tk.NORMAL))
            self.after(0, lambda: self.btn_export_img.config(state=tk.NORMAL))

        except Exception as e:
            self.after(0, lambda: messagebox.showerror("处理失败", str(e)))
            self.log(f"错误: {e}")
        finally:
            self.after(0, lambda: self.btn_run.config(state=tk.NORMAL))
            self.after(0, self.progress.stop)

    def _save_result(self):
        if self.result is None:
            return
        path = filedialog.asksaveasfilename(defaultextension=".segy", filetypes=[("SEG-Y", "*.segy")])
        if path:
            write_segy(path, self.result, self.dt)
            self.log(f"已保存: {path}")

    def _export_image(self):
        if self.result is None:
            return
        # 导出当前选中Tab的图片
        tab_name = self.nb_display.tab(self.nb_display.select(), "text")
        path = filedialog.asksaveasfilename(defaultextension=".png",
                                            initialfile=f"{tab_name}.png",
                                            filetypes=[("PNG", "*.png"), ("JPEG", "*.jpg"), ("PDF", "*.pdf")])
        if path:
            self.figs[tab_name].savefig(path, dpi=150, bbox_inches="tight")
            self.log(f"图片已导出: {path}")

    # --- 绘图 ---
    def _plot_one(self, tab_name, data, title):
        """在指定Tab绘制单张图"""
        fig = self.figs[tab_name]
        fig.clear()
        ax = fig.add_subplot(111)
        n_tr, n_s = data.shape
        t = np.arange(n_s) * self.dt
        vmax = np.percentile(np.abs(data), 95)
        ax.imshow(data.T, aspect="auto", cmap="seismic",
                  extent=[1, n_tr, t[-1], t[0]], vmin=-vmax, vmax=vmax)
        ax.set_title(title)
        ax.set_xlabel("道号")
        ax.set_ylabel("时间 (s)")
        fig.tight_layout()
        self.canvases[tab_name].draw()

    def _plot_single(self, data, title):
        """加载数据时在"原始数据"Tab显示"""
        self._plot_one("原始数据", data, title)
        self.nb_display.select(0)

    def _plot_comparison(self, original, processed, removed, title):
        """处理完成后更新全部4个Tab"""
        vmax = np.percentile(np.abs(original), 95)

        # 各独立Tab
        self._plot_one("原始数据", original, "原始数据（含多次波）")
        self._plot_one("处理后", processed, "处理后（一次波）")
        self._plot_one("去除的多次波", removed, "去除的多次波")

        # 三图对比Tab
        fig = self.figs["三图对比"]
        fig.clear()
        n_tr, n_s = original.shape
        t = np.arange(n_s) * self.dt
        panels = [
            (original, "原始数据"),
            (processed, "处理后"),
            (removed, "去除的多次波"),
        ]
        for i, (d, sub) in enumerate(panels):
            ax = fig.add_subplot(1, 3, i + 1)
            ax.imshow(d.T, aspect="auto", cmap="seismic",
                      extent=[1, n_tr, t[-1], t[0]], vmin=-vmax, vmax=vmax)
            ax.set_title(sub)
            ax.set_xlabel("道号")
            if i == 0:
                ax.set_ylabel("时间 (s)")
        fig.suptitle(title, fontsize=13)
        fig.tight_layout()
        self.canvases["三图对比"].draw()

        # 切换到处理后Tab
        self.nb_display.select(1)

    # --- 日志 ---
    def log(self, msg):
        def _append():
            self.log_text.config(state=tk.NORMAL)
            self.log_text.insert(tk.END, msg + "\n")
            self.log_text.see(tk.END)
            self.log_text.config(state=tk.DISABLED)
        self.after(0, _append)


if __name__ == "__main__":
    app = App()
    app.mainloop()
