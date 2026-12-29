#!/bin/sh
# Full training of models/avoid.zip: four stages, each continuing from the previous one.
# Needs a GPU for the network and about 8 CPU cores for the simulators.
#   ./scripts/train.sh            -> runs/stage1 ... runs/stage4
set -e
cd "$(dirname "$0")/.."

# 1. Lane keeping, avoidance and return from scratch.
python3 -m training.train --name stage1 --config configs/stage1_base.json --steps 8000000 --lr 1e-4 --seed 0 \
    --assist-coef 1.0 --assist-until 0.857 --assist-floor 0.3 --smooth-ramp 300000 800000

# 2. Cars that steer less than commanded: holds the lane in curves.
python3 -m training.train --name stage2 --config configs/stage2_curve.json --steps 2000000 --lr 3e-5 --seed 2 \
    --init runs/stage1/checkpoints/model_7500000_steps.zip --assist-coef 0.3 --assist-floor 0.3

# 3.-4. Return a little later behind the obstacle, with a weaker and weaker teacher.
python3 -m training.train --name stage3 --config configs/stage3_return.json --steps 1000000 --lr 3e-5 --seed 6 \
    --init runs/stage2/checkpoints/model_1500000_steps.zip --assist-coef 0.15 --assist-floor 0.15
python3 -m training.train --name stage4 --config configs/avoid.json --steps 1000000 --lr 3e-5 --seed 9 \
    --init runs/stage3/model.zip --assist-coef 0.05 --assist-floor 0.05
