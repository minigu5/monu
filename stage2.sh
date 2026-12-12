#!/bin/bash
# 17호기: C(1단계)에서 이어 학습(E)하고 올라가기·내려가기 평가. 사용: stage2.sh <GPU>
G=$1
mkdir -p ~/monu/eval/stab ~/monu/IsaacLab/logs/rsl_rl/stabE
for S in 0 1 2; do
  cd ~/monu/IsaacLab
  SRC=$(ls -d logs/rsl_rl/stabC/*/ | sed -n "$((S+1))p")
  mkdir -p logs/rsl_rl/stabE/from_c_s$S && cp $SRC/model_1999.pt logs/rsl_rl/stabE/from_c_s$S/
  TERRAIN=StabE ~/monu/robot/run.sh 6 $G --num_envs 4096 --seed $S --checkpoint $HOME/monu/IsaacLab/logs/rsl_rl/stabE/from_c_s$S/model_1999.pt > ~/monu/stabE_s$S.log 2>&1
  cd ~/monu/IsaacLab
  C=$(ls -d logs/rsl_rl/stabE/2*/model_*.pt | sort -V | tail -1)
  grep -q EXIT=0 ~/monu/stabE_s$S.log || continue
  ~/monu/robot/evalstab.sh E $S $G $C
done
