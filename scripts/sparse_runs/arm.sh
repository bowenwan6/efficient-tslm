#!/usr/bin/env bash
# One arm of G5 (1,500 steps on stages 3-4 with the whole 10-cycle history), then its G6 evaluations.
#   bash scripts/sparse_runs/arm.sh <gpu index> dense|channel
# dense: one evaluation (SDPA, batched). channel: one with the mask (one question at a time) and one
# with --dense-inference (same weights, mask off). Both arms have the same seed and data order. The
# loss is logged at every step (compare_runs.py curves needs that), without the encoder probe, which
# would add an encoder forward pass at every logged step. There is no resume: a stopped arm starts over.
GPU=$1; ARM=$2; source "$(dirname "$0")/env.sh"; set -uo pipefail; export CUDA_VISIBLE_DEVICES=$GPU
case $ARM in dense) CFG=$DENSE_CFG ;; channel) CFG=$CHANNEL_CFG ;; *) echo "arm: dense or channel"; exit 2 ;; esac
NAME=g5_$ARM
log "$NAME train start (gpu $GPU)"
"$PY" scripts/train.py --config "$CFG" --out "$WORK/runs" --set name=$NAME model.llm_id="$LLM" \
  train.log_every=1 train.probe_samples=0 train.save_every=250 train.num_workers=4 train.max_minutes=200 $TRAIN_EXTRA \
  > "$WORK/logs/$NAME.log" 2>&1
rc=$?; RUN=$(latest $NAME)
log "$NAME train rc=$rc (step,loss,seconds,GiB) $(tail -1 "$RUN/train_log.csv" 2>/dev/null | cut -d, -f1,3,6,9)"
[ $rc -eq 0 ] || exit $rc
CK=$RUN/checkpoint.pt
if [ "$ARM" = dense ]; then
  ev "$CFG" "$CK" "$RUN/eval_dense"
else
  ev "$CFG" "$CK" "$RUN/eval_channel"
  ev "$CFG" "$CK" "$RUN/eval_channel_dense_inference" --dense-inference
fi
log "${NAME}_DONE"
