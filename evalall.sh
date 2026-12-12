#!/bin/bash
# 17호기: 구조별·모터 한계별 평가. 사용: evalall.sh <모터 수> <GPU> <런 폴더>
N=$1; G=$2; RUN=$3
mkdir -p ~/monu/eval; cd ~/monu/IsaacLab
C=logs/rsl_rl/monu$N/$RUN/model_1999.pt
for LS in 1.0 0.75 0.5; do
  for WS in 1.0; do
    MONU_LEG_SCALE=$LS MONU_WHEEL_SCALE=$WS MONU_OUT=~/monu/eval/m${N}_leg${LS}_wheel${WS}.json \
    PYTHONPATH=~/monu/robot CUDA_VISIBLE_DEVICES=$G ~/.local/bin/uv run python ~/monu/robot/eval.py \
      --task Monu-Stairs-$N --checkpoint $C --num_envs 200 --external_callback monu_tasks.register physics=newton_mjwarp > ~/monu/eval/m${N}_leg${LS}.log 2>&1
  done
done
echo DONE $N
