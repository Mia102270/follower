#!/usr/bin/env bash
# 方案 B：依次训练 4 个模型（Baseline + Main + Ablation-P + Ablation-R）
# 建议每次只跑一个，避免 CPU 过载；可注释掉已完成的

set -e

echo "========== 1/4 Baseline (TP=0, RW=0) =========="
bash run_train_baseline.sh

echo "========== 2/4 Main (TP=0.2, RW=-0.02) =========="
bash run_train_lite_tp02_rw002.sh

echo "========== 3/4 Ablation-P (TP=0.2, RW=0) =========="
bash run_train_ablation_p.sh

echo "========== 4/4 Ablation-R (TP=0, RW=-0.02) =========="
bash run_train_ablation_r.sh

echo "========== 全部训练完成 =========="
