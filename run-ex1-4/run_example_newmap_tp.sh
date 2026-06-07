#!/usr/bin/env bash
# 使用 FollowerLite (tp=0.2, rw=-0.02) 在 newmap 上跑泊松序列
PYTHONPATH=pogema_source python example.py \
  --map_name kiva \
  --num_agents 32 \
  --gen_poisson_seq --poisson_lambda 3 \
  --max_episode_steps 1024 \
  --print_targets \
  --seed 0 \
  --algorithm FollowerLite \
  --path_to_weights experiments/train_dir_tp/exp_tp_tp0.2_rw-0.02
#CUDA_VISIBLE_DEVICES="" ./run_example_newmap_tp.sh