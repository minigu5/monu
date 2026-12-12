#!/bin/bash
# 17호기: 속도별·내려가기 평가. 사용: evalspeed.sh <작업> <GPU> <런 경로> <태그>
TASK=$1; G=$2; RUN=$3; TAG=$4
mkdir -p ~/monu/eval; cd ~/monu/IsaacLab
run() { NAME=$1; shift
  env "$@" MONU_OUT=~/monu/eval/${TAG}_$NAME.json PYTHONPATH=~/monu/robot CUDA_VISIBLE_DEVICES=$G ~/.local/bin/uv run python ~/monu/robot/eval.py \
    --task $TASK --checkpoint logs/rsl_rl/$RUN/model_5999.pt --num_envs 200 --external_callback monu_tasks.register physics=newton_mjwarp > ~/monu/eval/${TAG}_$NAME.log 2>&1; }
for S in 0.2 0.3 0.5 0.8; do run speed$S MONU_RISE=0.146 MONU_SPEED=$S; done
run down MONU_RISE=0.146 MONU_DOWN=1
run tread0.24 MONU_RISE=0.146 MONU_TREAD=0.24
run tread0.32 MONU_RISE=0.146 MONU_TREAD=0.32
