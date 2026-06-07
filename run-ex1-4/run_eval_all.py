#!/usr/bin/env python3
"""
评估脚本：4 模型 × 3 地图 × 3 agent 数 = 36 次/模型，共 144 次
指标：avg_throughput, total_turns, total_path_length
"""
import sys
import csv
import subprocess
from pathlib import Path

# 确保能导入项目模块
PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

# 实验配置：(模型标签, 实验目录名, 评估算法, 推理时转弯惩罚，仅 FollowerLiteTP 使用，None 表示不传)
# Main/Ablation-P 使用 FollowerLiteTP + 1.0，若用 tp1.0/tp2.0 重训后可改为 1.0 或 2.0 以与训练一致
TRAIN_DIR = PROJECT_ROOT / "experiments" / "train_dir_tp"
MODELS = [
    ("Baseline", "exp_baseline_tp0.0_rw0.0", "FollowerLite", None),
    ("Main", "exp_tp_tp0.2_rw-0.02", "FollowerLiteTP", 1.0),
    ("Ablation-P", "exp_ablation_p_tp0.2_rw0.0", "FollowerLiteTP", 1.0),
    ("Ablation-R", "exp_ablation_r_tp0.0_rw-0.02", "FollowerLite", None),
]
MAPS = ["wfi_warehouse", "newmap", "kiva"]
AGENT_COUNTS = [32, 64, 128]
SEED = 0
LAMBDA = 3
MAX_STEPS = 1024
# 物理模型时间参数：直行 1 cell=1m @ 2m/s → 0.5s/步；90° 转弯额外 4.83s（减速+旋转+加速）
BASE_TIME_PER_STEP = 0.5
TURN_TIME_PER_STEP = 4.83


def ensure_onnx(exp_dir: Path) -> bool:
    """若 ONNX 不存在则导出"""
    exp_name = exp_dir.name
    onnx_path = exp_dir / f"{exp_name}.onnx"
    if onnx_path.exists():
        return True
    best = list(exp_dir.glob("checkpoint_p0/best_*.pth"))
    if not best:
        print(f"  警告: {exp_dir} 无 checkpoint，跳过")
        return False
    cmd = [sys.executable, str(PROJECT_ROOT / "export_to_onnx.py"), str(exp_dir), "--best"]
    env = {"PYTHONPATH": str(PROJECT_ROOT / "pogema_source")}
    subprocess.run(cmd, cwd=str(PROJECT_ROOT), env={**__import__("os").environ, **env}, check=True)
    return onnx_path.exists()


def run_one(map_name: str, num_agents: int, path_to_weights: str, algorithm: str = "FollowerLite", inference_turn_penalty=None) -> dict:
    """运行单次评估，返回 metrics（使用物理模型时间参数）。Main/Ablation-P 用 FollowerLiteTP + inference_turn_penalty。"""
    cmd = [
        sys.executable, str(PROJECT_ROOT / "example.py"),
        "--map_name", map_name,
        "--num_agents", str(num_agents),
        "--gen_poisson_seq", "--poisson_lambda", str(LAMBDA),
        "--max_episode_steps", str(MAX_STEPS),
        "--seed", str(SEED),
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
        return {"error": result.stderr or result.stdout or "unknown error"}

    # 解析输出，例如 "{'avg_throughput': 1.2, 'total_turns': 100, ...}"
    out = result.stdout.strip()
    try:
        import ast
        d = ast.literal_eval(out)
        return d if isinstance(d, dict) else {"error": "非 dict"}
    except Exception:
        return {"error": f"解析失败: {out[:200]}"}


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="仅跑 1 模型×1 地图×1 agent 做测试")
    args = ap.parse_args()

    out_csv = PROJECT_ROOT / "eval_results.csv"
    rows = []

    models = MODELS if not args.quick else [MODELS[0]]
    maps = MAPS if not args.quick else [MAPS[0]]
    agents = AGENT_COUNTS if not args.quick else [AGENT_COUNTS[0]]
    print("开始评估...")
    if args.quick:
        print("快速测试模式: 1×1×1")

    for model_label, exp_name, algorithm, inference_turn_penalty in models:
        exp_dir = TRAIN_DIR / exp_name
        if not exp_dir.is_dir():
            print(f"跳过 {model_label}: {exp_dir} 不存在")
            continue

        print(f"\n===== {model_label} ({exp_name}) algo={algorithm} tp={inference_turn_penalty} =====")
        if not ensure_onnx(exp_dir):
            continue
        path_to_weights = str(exp_dir)

        for map_name in maps:
            for num_agents in agents:
                print(f"  {map_name} N={num_agents} ...", end=" ", flush=True)
                m = run_one(map_name, num_agents, path_to_weights, algorithm=algorithm, inference_turn_penalty=inference_turn_penalty)
                if "error" in m:
                    print(f"失败: {m['error'][:80]}")
                    row = {
                        "model": model_label, "map": map_name, "num_agents": num_agents,
                        "avg_throughput": "", "total_turns": "", "total_path_length": "",
                        "total_execution_time": "", "turn_penalty_time": "", "efficiency": "",
                        "error": m["error"][:200]
                    }
                else:
                    at = m.get("avg_throughput", "")
                    tt = m.get("total_turns", "")
                    tpl = m.get("total_path_length", "")
                    tet = m.get("total_execution_time", "")
                    tpt = m.get("turn_penalty_time", "")
                    eff = m.get("efficiency", "")
                    print(f"throughput={at}, turns={tt}, path_len={tpl}, time={tet}s, turn_penalty={tpt}s, eff={eff}")
                    row = {
                        "model": model_label, "map": map_name, "num_agents": num_agents,
                        "avg_throughput": at, "total_turns": tt, "total_path_length": tpl,
                        "total_execution_time": tet, "turn_penalty_time": tpt, "efficiency": eff,
                        "error": ""
                    }
                rows.append(row)

    fieldnames = ["model", "map", "num_agents", "avg_throughput", "total_turns", "total_path_length",
                  "total_execution_time", "turn_penalty_time", "efficiency", "error"]
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)

    print(f"\n结果已保存: {out_csv}")
    # 打印汇总表
    print("\n=== 汇总 (avg_throughput) ===")
    for model_label, *_ in models:
        vals = [r["avg_throughput"] for r in rows if r["model"] == model_label and r.get("avg_throughput")]
        if vals:
            print(f"  {model_label}: {len(vals)} 次, 均值={sum(float(v) for v in vals)/len(vals):.4f}")


if __name__ == "__main__":
    main()
