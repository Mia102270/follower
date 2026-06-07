#!/usr/bin/env python3
"""
自定义对比评估：只跑你指定的模型、地图、agent 数量，结果直接打印到终端。

用法示例：
  # 只对比 Baseline 和 Main，32/128 agent，两张图（在下面配置里改，或用命令行）
  python run_eval_compare.py

  # 命令行指定（覆盖脚本内 CONFIG）
  python run_eval_compare.py --models Baseline Main --agents 32 128 --maps wfi_warehouse kiva
  python run_eval_compare.py --models Main --agents 64 --maps newmap --seed 0

  # 结果同时保存到 CSV
  python run_eval_compare.py --models Baseline Main --out my_compare.csv
"""
import sys
import csv
import subprocess
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

TRAIN_DIR = PROJECT_ROOT / "experiments" / "train_dir_tp"
BASE_TIME_PER_STEP = 0.5
TURN_TIME_PER_STEP = 4.83

# ============ 在这里设定你要对比的配置（可被命令行覆盖）============
# 可选模型名：Baseline, Main, Ablation-P, Ablation-R
MODELS_TO_RUN = ["Baseline", "Main"]
# 可选地图：wfi_warehouse, newmap, kiva
MAPS_TO_RUN = ["wfi_warehouse", "kiva"]
# agent 数量
AGENT_COUNTS_TO_RUN = [128]
# 其他
SEED = 42
LAMBDA = 3
MAX_STEPS = 1024
# ================================================================

# 完整模型定义（标签, 实验目录名, 算法, 推理转弯惩罚）
ALL_MODELS = [
    ("Baseline", "exp_baseline_tp0.0_rw0.0", "FollowerLite", None),
    ("Main", "exp_tp_tp0.2_rw-0.02", "FollowerLiteTP", 1.0),
    ("Ablation-P", "exp_ablation_p_tp0.2_rw0.0", "FollowerLiteTP", 1.0),
    ("Ablation-R", "exp_ablation_r_tp0.0_rw-0.02", "FollowerLite", None),
]
ALL_MAPS = ["wfi_warehouse", "newmap", "kiva"]
ALL_AGENTS = [32, 64, 128]


def ensure_onnx(exp_dir: Path) -> bool:
    exp_name = exp_dir.name
    onnx_path = exp_dir / f"{exp_name}.onnx"
    if onnx_path.exists():
        return True
    best = list(exp_dir.glob("checkpoint_p0/best_*.pth"))
    if not best:
        return False
    cmd = [sys.executable, str(PROJECT_ROOT / "export_to_onnx.py"), str(exp_dir), "--best"]
    env = {"PYTHONPATH": str(PROJECT_ROOT / "pogema_source")}
    subprocess.run(cmd, cwd=str(PROJECT_ROOT), env={**__import__("os").environ, **env}, check=True)
    return onnx_path.exists()


def run_one(map_name: str, num_agents: int, path_to_weights: str, algorithm: str, inference_turn_penalty, seed: int, lambda_: float, max_steps: int) -> dict:
    cmd = [
        sys.executable, str(PROJECT_ROOT / "example.py"),
        "--map_name", map_name,
        "--num_agents", str(num_agents),
        "--gen_poisson_seq", "--poisson_lambda", str(lambda_),
        "--max_episode_steps", str(max_steps),
        "--seed", str(seed),
        "--algorithm", algorithm,
        "--path_to_weights", path_to_weights,
        "--base_time_per_step", str(BASE_TIME_PER_STEP),
        "--turn_time_per_step", str(TURN_TIME_PER_STEP),
    ]
    if algorithm == "FollowerLiteTP" and inference_turn_penalty is not None:
        cmd.extend(["--inference_turn_penalty", str(inference_turn_penalty)])
    env = {"PYTHONPATH": str(PROJECT_ROOT / "pogema_source")}
    result = subprocess.run(
        cmd, cwd=str(PROJECT_ROOT), env={**__import__("os").environ, **env},
        capture_output=True, text=True, timeout=300
    )
    if result.returncode != 0:
        return {"error": (result.stderr or result.stdout or "unknown")[:200]}
    out = result.stdout.strip()
    try:
        import ast
        d = ast.literal_eval(out)
        return d if isinstance(d, dict) else {"error": "非 dict"}
    except Exception:
        return {"error": f"解析失败: {out[:150]}"}


def format_val(v, fmt_float="{:.4f}", fmt_int="{}"):
    if v == "" or v is None:
        return "-"
    try:
        x = float(v)
        if abs(x - round(x)) < 1e-9:
            return fmt_int.format(int(round(x)))
        return fmt_float.format(x)
    except (TypeError, ValueError):
        return str(v)


def print_table(rows, show_header=True):
    """在终端打印表格（等宽列）"""
    if not rows:
        return
    keys = ["model", "map", "num_agents", "avg_throughput", "total_turns", "total_path_length", "total_execution_time", "turn_penalty_time", "efficiency"]
    col_names = ["model", "map", "N", "throughput", "turns", "path_len", "time_s", "turn_penalty_s", "efficiency"]
    widths = [max(len(col_names[i]), 6) for i in range(len(col_names))]
    for r in rows:
        for i, k in enumerate(keys):
            if k == "num_agents":
                v = r.get("num_agents", "")
            else:
                v = r.get(k, "")
            s = format_val(v)
            widths[i] = max(widths[i], len(s), len(col_names[i]))
    w = widths
    sep = " | "
    header = sep.join(col_names[i].ljust(w[i]) for i in range(len(col_names)))
    hline = "-" * len(header)
    if show_header:
        print(header)
        print(hline)
    for r in rows:
        parts = [
            str(r.get("model", "")).ljust(w[0]),
            str(r.get("map", "")).ljust(w[1]),
            format_val(r.get("num_agents", "")).rjust(w[2]),
            format_val(r.get("avg_throughput", "")).rjust(w[3]),
            format_val(r.get("total_turns", "")).rjust(w[4]),
            format_val(r.get("total_path_length", "")).rjust(w[5]),
            format_val(r.get("total_execution_time", "")).rjust(w[6]),
            format_val(r.get("turn_penalty_time", "")).rjust(w[7]),
            format_val(r.get("efficiency", "")).rjust(w[8]),
        ]
        print(sep.join(parts))
    print()


def main():
    import argparse
    ap = argparse.ArgumentParser(description="自定义对比评估：指定模型、地图、agent 数，结果输出到终端")
    ap.add_argument("--models", nargs="+", default=None, help="模型名，如 Baseline Main")
    ap.add_argument("--maps", nargs="+", default=None, help="地图名，如 wfi_warehouse kiva")
    ap.add_argument("--agents", nargs="+", type=int, default=None, help="agent 数量，如 32 128")
    ap.add_argument("--seed", type=int, default=None, help="随机种子")
    ap.add_argument("--max_steps", type=int, default=None, help="max_episode_steps")
    ap.add_argument("--lambda", dest="poisson_lambda", type=float, default=None, help="泊松到达率")
    ap.add_argument("--out", type=str, default=None, help="可选：同时保存到 CSV 文件")
    ap.add_argument("--quiet", action="store_true", help="少打印进度，只打表格")
    args = ap.parse_args()

    models_to_run = args.models if args.models is not None else MODELS_TO_RUN
    maps_to_run = args.maps if args.maps is not None else MAPS_TO_RUN
    agents_to_run = args.agents if args.agents is not None else AGENT_COUNTS_TO_RUN
    seed = args.seed if args.seed is not None else SEED
    max_steps = args.max_steps if args.max_steps is not None else MAX_STEPS
    lambda_ = args.poisson_lambda if args.poisson_lambda is not None else LAMBDA

    # 筛选模型
    selected = [m for m in ALL_MODELS if m[0] in models_to_run]
    if not selected:
        print("未匹配到任何模型，请检查 --models 或脚本内 MODELS_TO_RUN。可选:", [m[0] for m in ALL_MODELS])
        return
    for name in models_to_run:
        if name not in [m[0] for m in ALL_MODELS]:
            print(f"警告: 未知模型名 '{name}'，已忽略")

    if not args.quiet:
        print("配置: 模型 =", [m[0] for m in selected], "| 地图 =", maps_to_run, "| agents =", agents_to_run)
        print("       seed =", seed, "| max_steps =", max_steps, "| lambda =", lambda_)
        print()

    rows = []
    for model_label, exp_name, algorithm, inference_turn_penalty in selected:
        exp_dir = TRAIN_DIR / exp_name
        if not exp_dir.is_dir():
            if not args.quiet:
                print(f"跳过 {model_label}: {exp_dir} 不存在")
            continue
        if not ensure_onnx(exp_dir):
            if not args.quiet:
                print(f"跳过 {model_label}: 无 ONNX")
            continue
        path_to_weights = str(exp_dir)
        for map_name in maps_to_run:
            for num_agents in agents_to_run:
                if not args.quiet:
                    print(f"  {model_label} | {map_name} N={num_agents} ...", flush=True)
                m = run_one(map_name, num_agents, path_to_weights, algorithm, inference_turn_penalty, seed, lambda_, max_steps)
                if "error" in m:
                    row = {
                        "model": model_label, "map": map_name, "num_agents": num_agents,
                        "avg_throughput": "", "total_turns": "", "total_path_length": "",
                        "total_execution_time": "", "turn_penalty_time": "", "efficiency": "",
                        "error": m["error"][:150]
                    }
                    if not args.quiet:
                        print(f"    失败: {m['error'][:80]}")
                else:
                    row = {
                        "model": model_label, "map": map_name, "num_agents": num_agents,
                        "avg_throughput": m.get("avg_throughput", ""),
                        "total_turns": m.get("total_turns", ""),
                        "total_path_length": m.get("total_path_length", ""),
                        "total_execution_time": m.get("total_execution_time", ""),
                        "turn_penalty_time": m.get("turn_penalty_time", ""),
                        "efficiency": m.get("efficiency", ""),
                        "error": ""
                    }
                rows.append(row)

    print()
    print("============ 对比结果（终端表格）============")
    print_table(rows)

    if args.out:
        out_path = Path(args.out)
        fieldnames = ["model", "map", "num_agents", "avg_throughput", "total_turns", "total_path_length",
                      "total_execution_time", "turn_penalty_time", "efficiency", "error"]
        with open(out_path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames)
            w.writeheader()
            w.writerows(rows)
        print(f"已保存: {out_path}")


if __name__ == "__main__":
    main()
