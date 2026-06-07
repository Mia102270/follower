#!/usr/bin/env python3
"""
从 sf_log.txt 解析训练指标并生成训练曲线 PDF（IEEE/学术论文单栏排版）
- EMA 或滑动窗口平滑，仅绘制平滑曲线
- 分别输出 2 张单图（throughput / reward），每张图都含图例与横纵坐标
- 图例名称映射，色盲友好配色
"""
import re
import argparse
import numpy as np
from pathlib import Path

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:
    print("请安装 matplotlib: pip install matplotlib")
    exit(1)


# 论文图例名称映射：文件夹名 -> 正式名称
LEGEND_NAME_MAP = {
    "exp_baseline_tp0.0_rw0.0": "Baseline",
    "exp_ablation_p_tp0.2_rw0.0": "Ablation-P",
    "exp_ablation_r_tp0.0_rw-0.02": "Ablation-R",
    "exp_tp_tp0.2_rw-0.02": "Main (Proposed)",
}

# 色盲友好、高对比度配色（蓝、橙、绿、红，参考 colorblind 调色板）
PAPER_COLORS = [
    "#0173B2",  # blue
    "#DE8F05",  # orange
    "#029E73",  # green
    "#E64B35",  # red
]


def parse_sf_log(log_path: Path):
    """解析 sf_log.txt，返回 (steps, avg_throughput, reward) 列表"""
    steps_list = []
    throughput_list = []
    reward_list = []
    last_samples = 0

    with open(log_path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            m = re.search(r"Samples:\s*(\d+)", line)
            if not m:
                m = re.search(r"Total num frames:\s*(\d+)", line)
            if m:
                last_samples = int(m.group(1))

            m = re.search(r"0-avg_throughput:\s*([\d.]+)", line)
            if m:
                throughput_list.append(float(m.group(1)))
                steps_list.append(last_samples)
                reward_list.append(None)

            m = re.search(r"0-true_objective:\s*([\d.]+)", line)
            if m and reward_list and reward_list[-1] is None:
                reward_list[-1] = float(m.group(1))

    reward_list = [r if r is not None else 0.0 for r in reward_list]
    return steps_list, throughput_list, reward_list


def smooth_ema(values, weight=0.9):
    """
    指数移动平均（TensorBoard 风格）。
    smoothed[0] = values[0]; smoothed[i] = weight * smoothed[i-1] + (1-weight) * values[i]
    """
    values = np.asarray(values, dtype=float)
    if len(values) == 0:
        return values
    out = np.empty_like(values)
    out[0] = values[0]
    for i in range(1, len(values)):
        out[i] = weight * out[i - 1] + (1.0 - weight) * values[i]
    return out


def smooth_rolling(values, window_size=10):
    """滑动窗口均值（窗口内取平均），边界用较小窗口或重复填充。"""
    values = np.asarray(values, dtype=float)
    if len(values) == 0 or window_size <= 1:
        return values
    window_size = min(window_size, len(values))
    out = np.convolve(values, np.ones(window_size) / window_size, mode="same")
    # 边界修正：两端用累积平均
    half = window_size // 2
    for i in range(half):
        if i < len(values):
            out[i] = np.mean(values[: i + half + 1])
    for i in range(max(0, len(values) - half), len(values)):
        out[i] = np.mean(values[i - half :])
    return out


def smooth_curve(steps, values, weight=0.9, window_size=None):
    """
    对 values 做平滑，返回 (steps, values_raw, values_smooth)。
    若 window_size 为整数则用滑动窗口，否则用 EMA（weight）。
    """
    steps = np.asarray(steps, dtype=float)
    values = np.asarray(values, dtype=float)
    if len(steps) < 2:
        return steps, values, values.copy()
    order = np.argsort(steps)
    steps = steps[order]
    values = values[order]
    if window_size is not None and isinstance(window_size, int) and window_size > 1:
        smoothed = smooth_rolling(values, window_size)
    else:
        smoothed = smooth_ema(values, weight=weight)
    return steps, values, smoothed


def get_legend_name(folder_name: str) -> str:
    """将实验文件夹名映射为论文中的图例名称。"""
    return LEGEND_NAME_MAP.get(folder_name, folder_name)


def setup_paper_style(single_column=True):
    """单栏论文样式：serif、较大字号便于阅读。"""
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif", "Times"],
        "font.size": 10,
        "axes.labelsize": 11,
        "axes.titlesize": 11,
        "legend.fontsize": 10,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "axes.linewidth": 0.8,
        "lines.linewidth": 1.2,
        "grid.linewidth": 0.4,
        "grid.alpha": 0.35,
    })


def format_axis_sci(ax, axis="x"):
    """X 轴使用美观的科学记数法（如 1e7）。"""
    ax.ticklabel_format(axis=axis, style="sci", scilimits=(-2, 6))


def _derive_out_paths(out_arg: str):
    """
    根据 --out 生成两个输出路径：
    - 若 out 是目录：在该目录下写 throughput.pdf / reward.pdf
    - 若 out 是文件路径：使用其父目录，并以 stem 作为前缀：{stem}_throughput.pdf / {stem}_reward.pdf
    """
    p = Path(out_arg)
    if p.exists() and p.is_dir():
        out_dir = p
        prefix = None
    else:
        out_dir = p.parent if str(p.parent) else Path(".")
        prefix = p.stem if p.name else "training_curves"

    if prefix:
        out_throughput = out_dir / f"{prefix}_throughput.pdf"
        out_reward = out_dir / f"{prefix}_reward.pdf"
    else:
        out_throughput = out_dir / "throughput.pdf"
        out_reward = out_dir / "reward.pdf"
    return out_throughput, out_reward


def _save_figure(fig, out_path: Path):
    save_kw = {"bbox_inches": "tight"}
    if out_path.suffix.lower() != ".pdf":
        save_kw["dpi"] = 300
    fig.savefig(out_path, **save_kw)


def main():
    parser = argparse.ArgumentParser(
        description="从 sf_log.txt 绘制论文用训练曲线（EMA 平滑 + 单栏 PDF）"
    )
    parser.add_argument("--logdir", default="experiments/train_dir_tp", help="实验根目录")
    parser.add_argument(
        "--out",
        default=str(Path.home() / "Desktop" / "training_curves.pdf"),
        help="输出路径（默认桌面）。可为文件名（作为前缀）或目录；将生成 *_throughput.pdf 和 *_reward.pdf",
    )
    parser.add_argument("--csv", default=None, help="可选：输出 CSV 路径")
    parser.add_argument(
        "--smooth-method",
        choices=["ema", "rolling"],
        default="ema",
        help="平滑方式: ema（指数移动平均）或 rolling（滑动窗口）",
    )
    parser.add_argument(
        "--weight",
        type=float,
        default=0.9,
        help="EMA 平滑系数，越大越平滑（默认 0.9）",
    )
    parser.add_argument(
        "--window-size",
        type=int,
        default=10,
        help="滑动窗口平滑时的窗口大小（默认 10）",
    )
    args = parser.parse_args()

    logdir = Path(args.logdir)
    if not logdir.exists():
        print(f"目录不存在: {logdir}")
        return

    experiments = []
    for d in sorted(logdir.iterdir()):
        if d.is_dir():
            sf_log = d / "sf_log.txt"
            if sf_log.exists():
                experiments.append((d.name, sf_log))

    if not experiments:
        print(f"在 {logdir} 下未找到 sf_log.txt")
        return

    print(f"找到 {len(experiments)} 个实验: {[e[0] for e in experiments]}")
    setup_paper_style()

    window_size = args.window_size if args.smooth_method == "rolling" else None
    weight = args.weight
    colors = PAPER_COLORS[: len(experiments)]
    if len(experiments) > len(colors):
        import matplotlib.cm as mpl_cm
        cmap = mpl_cm.get_cmap("tab10")
        colors = [cmap(i % 10) for i in range(len(experiments))]

    # 先解析并平滑，避免重复读日志
    curves = []
    for idx, (exp_name, log_path) in enumerate(experiments):
        label = get_legend_name(exp_name)
        c = colors[idx % len(colors)]

        steps, through, _ = parse_sf_log(log_path)
        steps, _, rewards = parse_sf_log(log_path)
        if not steps:
            continue

        t_steps, _, t_smooth = smooth_curve(steps, through, weight=weight, window_size=window_size)
        r_steps, _, r_smooth = smooth_curve(steps, rewards, weight=weight, window_size=window_size)
        curves.append({
            "label": label,
            "color": c,
            "throughput": (t_steps, t_smooth),
            "reward": (r_steps, r_smooth),
        })

    out_throughput, out_reward = _derive_out_paths(args.out)

    # 图 1：Avg Throughput
    fig1, ax1 = plt.subplots(1, 1, figsize=(3.5, 2.4))
    for item in curves:
        x, y = item["throughput"]
        ax1.plot(x, y, color=item["color"], alpha=1.0, linewidth=1.2, label=item["label"])
    ax1.set_xlim(left=0)
    ax1.set_xlabel("Env steps")
    ax1.set_ylabel("Avg throughput")
    ax1.grid(True, linestyle="--", alpha=0.4)
    format_axis_sci(ax1, "x")
    ax1.legend(loc="lower right", frameon=False)
    fig1.tight_layout()
    _save_figure(fig1, out_throughput)
    plt.close(fig1)

    # 图 2：Episode Reward
    fig2, ax2 = plt.subplots(1, 1, figsize=(3.5, 2.4))
    for item in curves:
        x, y = item["reward"]
        ax2.plot(x, y, color=item["color"], alpha=1.0, linewidth=1.2, label=item["label"])
    ax2.set_xlim(left=0)
    ax2.set_xlabel("Env steps")
    ax2.set_ylabel("Reward")
    ax2.grid(True, linestyle="--", alpha=0.4)
    format_axis_sci(ax2, "x")
    ax2.legend(loc="lower right", frameon=False)
    fig2.tight_layout()
    _save_figure(fig2, out_reward)
    plt.close(fig2)

    print(f"已保存: {out_throughput.resolve()}")
    print(f"已保存: {out_reward.resolve()}")

    if args.csv:
        import csv
        with open(args.csv, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["experiment", "steps", "avg_throughput", "reward"])
            for exp_name, log_path in experiments:
                steps, through, rewards = parse_sf_log(log_path)
                for s, t, r in zip(steps, through, rewards):
                    w.writerow([exp_name, s, t, r])
        print(f"已保存 CSV: {args.csv}")


if __name__ == "__main__":
    main()
