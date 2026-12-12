#!/bin/bash
# 17호기: 긴 학습(6000회) 모델 평가. 사용: evallong.sh <모터 수> <GPU> <런 폴더>
N=$1; G=$2; RUN=$3
mkdir -p ~/monu/eval; cd ~/monu/IsaacLab
C=logs/rsl_rl/monu$N/$RUN/model_5999.pt
for R in 0.146 0.12 0.09; do
  MONU_RISE=$R MONU_OUT=~/monu/eval/long_m${N}_${R}.json PYTHONPATH=~/monu/robot CUDA_VISIBLE_DEVICES=$G ~/.local/bin/uv run python ~/monu/robot/eval.py \
    --task Monu-Stairs-$N --checkpoint $C --num_envs 200 --external_callback monu_tasks.register physics=newton_mjwarp > ~/monu/eval/long_m${N}_${R}.log 2>&1
done
