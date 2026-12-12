#!/bin/bash
# 17호기: 안정화 후보를 시드 0·1·2로 학습하고 평가. 사용: stab.sh <A|B> <GPU>
V=$1; G=$2
mkdir -p ~/monu/eval/stab
for S in ${SEEDS:-0 1 2}; do
  TERRAIN=Stab$V ~/monu/robot/run.sh 6 $G --num_envs 4096 --seed $S > ~/monu/stab${V}_s$S.log 2>&1
  cd ~/monu/IsaacLab
  C=$(ls -d logs/rsl_rl/stab$V/*/model_1999.pt | tail -1)
  grep -q EXIT=0 ~/monu/stab${V}_s$S.log || continue
  ~/monu/robot/evalstab.sh $V $S $G $C
done
