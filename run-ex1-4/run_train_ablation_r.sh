#!/usr/bin/env bash
# Ablation-R: TP=0, RW=-0.02（仅动态层惩罚）
# 实验目录: experiments/train_dir_tp/exp_ablation_r_tp0_rw-0.02

python3 main.py \
  --train_dir=experiments/train_dir_tp \
  --experiment=exp_ablation_r \
  --device=cpu \
  --use_wandb=False \
  --preprocessing.turn_penalty=0 \
  --preprocessing.turn_penalty_reward=-0.02 \
  --actor_critic_share_weights=True \
  --batch_size=16384 \
  --env=PogemaMazes-v0 \
  --exploration_loss_coeff=0.0156 \
  --encoder.extra_fc_layers=0 \
  --gamma=0.9716 \
  --encoder.hidden_size=16 \
  --preprocessing.intrinsic_target_reward=0.01 \
  --learning_rate=0.00013 \
  --lr_schedule=kl_adaptive_minibatch \
  --preprocessing.network_input_radius=3 \
  --encoder.num_filters=8 \
  --encoder.num_res_blocks=1 \
  --num_workers=4 \
  --optimizer=adam \
  --ppo_clip_ratio=0.2 \
  --train_for_env_steps=20000000 \
  --use_rnn=False
