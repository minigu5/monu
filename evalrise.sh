#!/bin/bash
# 17호기: 계단 높이별 평가. 사용: evalrise.sh <모터 수> <GPU> <런 폴더>
N=$1; G=$2; RUN=$3
mkdir -p ~/monu/eval; cd ~/monu/IsaacLab
C=logs/rsl_rl/monu$N/$RUN/model_1999.pt
for R in 0.06 0.09 0.12; do
  MONU_RISE=$R MONU_OUT=~/monu/eval/rise_m${N}_${R}.json PYTHONPATH=~/monu/robot CUDA_VISIBLE_DEVICES=$G ~/.local/bin/uv run python ~/monu/robot/eval.py \
    --task Monu-Stairs-$N --checkpoint $C --num_envs 200 --external_callback monu_tasks.register physics=newton_mjwarp > ~/monu/eval/rise_m${N}_${R}.log 2>&1
done
