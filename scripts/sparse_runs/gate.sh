#!/usr/bin/env bash
# G0-G3 on one GPU, then the gate (scripts/sparse_gate.py, rules fixed before the data). If the gate
# passes, the channel arm of G5 and its two G6 evaluations follow on the same GPU; if not, nothing
# more runs here.
#   bash scripts/sparse_runs/gate.sh <gpu index>
GPU=$1; source "$(dirname "$0")/env.sh"; set -uo pipefail; export CUDA_VISIBLE_DEVICES=$GPU
B=$REPO/scripts/sparse_runs
log "G0+G1 tests (gpu $GPU)"
"$PY" -m pytest -rA -p no:cacheprovider > "$WORK/logs/g0_pytest.log" 2>&1
log "G0 rc=$? $(tail -1 "$WORK/logs/g0_pytest.log")"
log "G2 kernel"
"$PY" scripts/sparse_bench.py kernel $BENCH_ARGS --tokenizer "$LLM" --out "$WORK/results/kernel" \
  > "$WORK/logs/g2_kernel.log" 2>&1
log "G2 rc=$? $(grep -c ' ok ' "$WORK/logs/g2_kernel.log") of 12 rows ok"
log "G3 steps"
TORCH_LOGS=recompiles "$PY" scripts/sparse_bench.py steps $BENCH_ARGS --config "$CHANNEL_CFG" --set model.llm_id="$LLM" \
  --out "$WORK/results/steps" > "$WORK/logs/g3_steps.log" 2>&1
log "G3 rc=$? longest input: $(grep 'emt_history_S' "$WORK/logs/g3_steps.log" | tail -1 | grep -o 'speedup x[0-9.]*')"
"$PY" scripts/sparse_gate.py --pytest-log "$WORK/logs/g0_pytest.log" --kernel-dir "$WORK/results/kernel" \
  --steps-dir "$WORK/results/steps" $GATE_ARGS --out "$WORK/results/gate.json" > "$WORK/logs/gate.log" 2>&1
rc=$?
"$PY" - "$WORK/results/gate.json" <<'PY' 2>/dev/null | tee -a "$WORK/logs/queue.log"
import json, sys
v = json.load(open(sys.argv[1]))
num = lambda x: "-" if x is None else f"{x:.2f}"
ok = lambda k: "pass" if v[k]["pass"] else "FAIL"
print(f"G1 {ok('G1')} | G2 x{num(v['G2']['fwd_bwd_speedup'])} {ok('G2')}"
      f" | G3 x{num(v['G3']['step_speedup'])} memory {num(v['G3']['memory_vs_dense'])} {ok('G3')}"
      f" | not ok: {v['not_ok_at_longest'] or 'none'}")
PY
if [ $rc -eq 0 ]; then
  log "GATE_PASS: channel arm next on gpu $GPU"
  exec bash "$B/arm.sh" "$GPU" channel
fi
log "GATE_FAIL rc=$rc: no channel arm (see $WORK/results/gate.json)"
