#!/bin/bash
# 17호기: 임의 작업 평가. 사용: evalgen.sh <작업 이름> <GPU> <logs/rsl_rl/ 아래 런 경로> <결과 태그> [체크포인트 번호]
TASK=$1; G=$2; RUN=$3; TAG=$4; IT=${5:-5999}
mkdir -p ~/monu/eval; cd ~/monu/IsaacLab
for R in 0.146 0.12 0.09; do
  MONU_RISE=$R MONU_OUT=~/monu/eval/${TAG}_${R}.json PYTHONPATH=~/monu/robot CUDA_VISIBLE_DEVICES=$G ~/.local/bin/uv run python ~/monu/robot/eval.py \
    --task $TASK --checkpoint logs/rsl_rl/$RUN/model_$IT.pt --num_envs 200 --external_callback monu_tasks.register physics=newton_mjwarp > ~/monu/eval/${TAG}_${R}.log 2>&1
done
