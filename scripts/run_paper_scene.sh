#!/bin/bash
# Train every shadowgs method of the paper's main table on one scene (seed 0), one run after another.
#   scripts/run_paper_scene.sh <scene> [n_train=20] [methods...]
# <scene> is a directory name under data/ (e.g. ithor_kitchen1); the predicted-shadow twin data/<scene>_pred must
# exist (python -m shadownet.predictor.infer scene data/<scene>). Real scenes (dl3dv_*, scannet_*, 3rscan_*) use
# --init ply, simulated ones --init depth. Outputs: outputs/<scene>/<method>/ (read by scripts/summarize.py).
# Methods: none ours opl1 opl1_ours fnm fnm_ours dn dn_ours (dn* need data/<scene>/dn_priors_n<N>.npz from
# scripts/dn_priors.py). FSGS runs use third_party/fsgs/train_shadowgs.py (see README).
set -e
SCENE=$1; N=${2:-20}; shift; shift || true
METHODS=${@:-none ours opl1 opl1_ours fnm fnm_ours dn dn_ours}
case $SCENE in dl3dv_*|scannet_*|3rscan_*) INIT=ply ;; *) INIT=depth ;; esac
COMMON="--n-train $N --init $INIT --iters 30000 --eval-every 10000 --seed 0"
OURS="--shadow one --bias-std-mult 2 --shadow-every 4"
for M in $METHODS; do
  case $M in
    none)      DATA=$SCENE;      FLAGS="" ;;
    ours)      DATA=${SCENE}_pred; FLAGS="$OURS" ;;
    opl1)      DATA=$SCENE;      FLAGS="--opacity-reg 0.001" ;;
    opl1_ours) DATA=${SCENE}_pred; FLAGS="--opacity-reg 0.001 $OURS" ;;
    fnm)       DATA=$SCENE;      FLAGS="--grad-scale --grad-scale-ref 1.0" ;;
    fnm_ours)  DATA=${SCENE}_pred; FLAGS="--grad-scale --grad-scale-ref 1.0 $OURS" ;;
    dn)        DATA=$SCENE;      FLAGS="--dn-splatter" ;;
    dn_ours)   DATA=${SCENE}_pred; FLAGS="--dn-splatter $OURS" ;;
    *) echo "unknown method $M"; exit 1 ;;
  esac
  OUT=outputs/$SCENE/$M
  [ -f $OUT/metrics_30000.json ] && { echo "skip $OUT (done)"; continue; }
  echo ">> $OUT"
  python -m shadowgs.train --data data/$DATA --out $OUT $COMMON $FLAGS
done
