#!/bin/bash
# 17호기: 조건 바꿔 평가(속도·계단 폭·내려가기). 사용: evalrobust.sh <작업> <GPU> <런 경로> <태그>
TASK=$1; G=$2; RUN=$3; TAG=$4
mkdir -p ~/monu/eval; cd ~/monu/IsaacLab
run() { # 이름 환경변수...
  NAME=$1; shift
  env "$@" MONU_OUT=~/monu/eval/${TAG}_$NAME.json PYTHONPATH=~/monu/robot CUDA_VISIBLE_DEVICES=$G ~/.local/bin/uv run python ~/monu/robot/eval.py \
    --task $TASK --checkpoint logs/rsl_rl/$RUN/model_5999.pt --num_envs 200 --external_callback monu_tasks.register physics=newton_mjwarp > ~/monu/eval/${TAG}_$NAME.log 2>&1
}
run base MONU_RISE=0.146
run speed0.3 MONU_RISE=0.146 MONU_SPEED=0.3
run speed0.8 MONU_RISE=0.146 MONU_SPEED=0.8
run tread0.24 MONU_RISE=0.146 MONU_TREAD=0.24
run tread0.32 MONU_RISE=0.146 MONU_TREAD=0.32
run down0.146 MONU_RISE=0.146 MONU_DOWN=1
