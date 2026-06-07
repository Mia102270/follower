#!/usr/bin/env bash
# 运行评估并输出到 eval_output.txt
cd "$(dirname "$0")"
conda activate follower 2>/dev/null || true
PYTHONPATH=pogema_source python3 run_eval_all.py 2>&1 | tee eval_output.txt
echo "退出码: $?"
