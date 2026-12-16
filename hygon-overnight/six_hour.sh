#!/usr/bin/env bash
set -euo pipefail
suite=$HOME/efficient-tslm-reverse-ablation/hygon-overnight
repo=$HOME/efficient-tslm-reverse-ablation
base=$HOME/tslm-r0-r5-dcu
inputs=$HOME/hpml-fix1-inputs
image=hpml-fix1-hygon:dtk2604-clean
session=hpml-hygon-six-hour
arms=(baseline sdpa answer_only grad_checkpoint bf16_lora encoder_checkpoint tiling)
switches=('' model.attn=sdpa model.loss=answer_only model.gradient_checkpointing=true model.bf16_compute=true model.encoder_checkpointing=true model.tiled_mlp_chunk=128)
if [[ ${1:-} == worker ]]; then
    gpu=$2 out=$3 deadline=$4 raw=$5 questions=$6 official=$7
    arm=${arms[gpu-1]}
    flags=()
    if [[ -n ${switches[gpu-1]} ]]; then flags+=("${switches[gpu-1]}"); fi
    mkdir -p "$out/$arm"
    exec 9>"$suite/.hcu-$gpu.lock"
    flock -n 9
    trap 'status=$?; echo "Worker exit $status"; echo "$status" > "$out/$arm/exit.txt"' EXIT
    checkpoint=$base/training/r2/checkpoint-export/checkpoint.pt
    run() {
        local stage=$1; shift
        local left=$((deadline - $(date +%s) - 15))
        ((left > 30)) || return 124
        local container="hpml6-${out##*/}-$gpu-$stage" status=0
        timeout -k 10 "${left}s" docker run --rm --name "$container" --pull=never --network none \
            --device=/dev/kfd --device=/dev/mkfd --device=/dev/dri --shm-size=2g \
            -e "HIP_VISIBLE_DEVICES=$gpu" -e HF_HUB_OFFLINE=1 -e TOKENIZERS_PARALLELISM=false \
            -e OMP_NUM_THREADS=2 -e PYTHONDONTWRITEBYTECODE=1 \
            -e PYTHONPATH=/work/src:/work/third_party/opentslm:/work/third_party/open_flamingo \
            -v /opt/hyhal:/opt/hyhal:ro -v "$repo:/work:ro" -v "$base/model:/inputs/model:ro" \
            -v "$raw:/inputs/data:ro" -v "$questions:/inputs/questions.json:ro" \
            -v "$suite/clean_v1.json:/inputs/split.json:ro" -v "$checkpoint:/inputs/checkpoint.pt:ro" \
            -v "$out:/output" -w /work --entrypoint python3 "$image" -u "$@" || status=$?
        if ((status)); then docker stop -t 5 "$container" >/dev/null 2>&1 || true; fi
        return "$status"
    }
    cfg=(--config configs/train/cookbook/r0_fixed_tslm.yaml)
    data=(model.llm_id=/inputs/model data.root=/inputs/data data.questions=/inputs/questions.json data.split=/inputs/split.json)
    train() {
        local stage=$1 seed=$2; shift 2
        echo "$(date -Is) | HCU $gpu | $arm | $stage | seed $seed"
        run "$stage" scripts/train.py "${cfg[@]}" --out "/output/$arm/$stage" --set \
            "${data[@]}" "${flags[@]}" "train.seed=$seed" train.batch_size=8 train.num_workers=2 \
            train.epochs=1 train.save_initial=false train.log_every=20 "$@"
    }
    assess() {
        local stage=$1
        local ckpts=("$out/$arm/$stage"/*/checkpoint.pt)
        [[ -s ${ckpts[0]} ]] || return 1
        local entry=${ckpts[0]#"$out"/}
        run "$stage-eval" scripts/evaluate_computed.py "${cfg[@]}" --checkpoint "/output/$entry" \
            --conditions own far swap --batch-size 8 --out "/output/$arm/$stage/eval" --set "${data[@]}"
    }
    train smoke 0 train.max_steps=20
    train bench 0 train.max_steps=300
    train seed-0 0 train.save_every=300
    assess seed-0 || echo 'seed-0 evaluation failed, see log'

    # A fixed R0 checkpoint lets each card test a different inference optimization.
    jobs=(sdpa tiling merge ts quality batch sparse)
    job=${jobs[gpu-1]}
    ref=("$out/baseline/seed-0"/*/summary.json)
    if [[ -s ${ref[0]} ]] && { ((official)) || [[ $job != batch && $job != sparse ]]; }; then
        checkpoint=${ref[0]%/*}/checkpoint.pt
        run inference /work/hygon-overnight/overnight.py --job "$job" \
            --config /work/hygon-overnight/fix1-seed0-config.json --output "/output/$arm/inference" \
            --timed 128 --repeats 5 || echo 'Inference experiment failed, see log'
    fi
    for seed in $(seq 1 20); do
        left=$((deadline - $(date +%s)))
        expected=$(python3 -c 'import glob,json,sys; f=glob.glob(sys.argv[1]+"/seed-0/*/summary.json")[0]; print(int(1.15*json.load(open(f))["minutes"]*60+180))' "$out/$arm")
        ((left >= expected)) || break
        train "seed-$seed" "$seed" train.save_every=300 || break
        assess "seed-$seed" || echo "seed-$seed evaluation failed, see log"
    done
    echo "$(date -Is) | $arm finished"
    exit
fi

[[ $(hostname -s) == m01r2n08 ]]
if tmux has-session -t "=$session" 2>/dev/null; then exit 1; fi
for attempt in $(seq 1 150); do
    if grep -q 'BUILD_EXIT=0' "$HOME/hpml-hygon-flash-build.log"; then break; fi
    if grep -qE '^BUILD_EXIT=[1-9]' "$HOME/hpml-hygon-flash-build.log"; then exit 1; fi
    sleep 10
done
grep -q 'BUILD_EXIT=0' "$HOME/hpml-hygon-flash-build.log"
official=0
raw=$base/data
questions=$base/inputs/validation.json
if [[ -f $inputs/ready ]]; then raw=$inputs/enginemt; questions=$inputs/computed_v3.json; official=1; fi
test -s "$questions"
test -s "$raw/time_series_data.h5"
test -s "$base/model/model.safetensors"
mapfile -t idle < <(timeout 15 /opt/hyhal/bin/hy-smi | awk '$1 ~ /^[1-7]$/ && $6 == "0%" && $7 == "0.0%" {print $1}')
(( ${#idle[@]} ))
docker run --rm --pull=never --network none --device=/dev/kfd --device=/dev/mkfd --device=/dev/dri \
    -e "HIP_VISIBLE_DEVICES=${idle[0]}" -v /opt/hyhal:/opt/hyhal:ro --entrypoint bash "$image" \
    -c 'set -e; python3 -m pip check; python3 -c '\''import torch, flash_attn; q=torch.randn(1,4,32,64,device="cuda",dtype=torch.bfloat16); y=torch.nn.functional.scaled_dot_product_attention(q,q,q,is_causal=True); assert torch.isfinite(y).all(); print("Hygon BF16 SDPA passed")'\'''
docker tag "$image" hpml-fix1-hygon:dtk2604
out=$HOME/hpml-hygon-six-hour/$(date +%Y%m%d-%H%M%S)
mkdir -p "$out"
printf '%s\n' "$out" > "$HOME/hpml-hygon-six-hour/latest"
printf 'questions=%s\ncanonical=%s\n' "$questions" "$official" > "$out/provenance.txt"
deadline=$(($(date +%s) + 21600))
date -d "@$deadline" -Is > "$out/deadline.txt"
for gpu in "${idle[@]}"; do
    arm=${arms[gpu-1]}
    printf -v job '%q ' bash "$suite/six_hour.sh" worker "$gpu" "$out" "$deadline" "$raw" "$questions" "$official"
    printf -v log '%q' "$out/$arm.log"
    job="set -o pipefail; $job 2>&1 | tee $log"
    if [[ $gpu == "${idle[0]}" ]]; then
        tmux new-session -d -s "$session" -n "$arm" "$job"
    else
        tmux new-window -d -t "$session:" -n "$arm" "$job"
    fi
done
printf 'Started %s cards, deadline %s, outputs %s\n' "${#idle[@]}" "$(cat "$out/deadline.txt")" "$out"
