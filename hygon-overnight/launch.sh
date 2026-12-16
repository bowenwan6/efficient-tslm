#!/usr/bin/env bash
set -euo pipefail
umask 077

here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
target=m01r2n08
read -r -a jobs <<<"${HPML_JOBS:-sdpa tiling merge batch sparse quality ts combined}"
session=${HPML_SESSION:-hpml-hygon-overnight}

if [[ ${1:-} == --worker ]]; then
    shift
    gpu=$1 job=$2 out=$3 deadline=$4
    source "$out/inputs.sh"
    trap 'status=$?; printf "%s\n" "$status" > "$out/exit.txt"; exit "$status"' EXIT
    trap 'exit 143' TERM
    started=$(date -Is)
    printf '%s | HCU %s | %s\n' "$started" "$gpu" "$job" | tee "$out/worker.log"
    # Stop only this worker's disposable container when its own timeout fires.
    run() {
        local stage=$1; shift
        local budget=$((deadline - $(date +%s)))
        local container="hpml-${run_id}-${gpu}-${stage}"
        if ((budget <= 0)); then return 124; fi
        if [[ $stage == smoke ]] && ((budget > 600)); then budget=600; fi
        local status=0
        timeout -k 15s "${budget}s" docker run --rm --name "$container" --pull=never --network none \
            --device=/dev/kfd --device=/dev/mkfd --device=/dev/dri \
            -e "HIP_VISIBLE_DEVICES=$gpu" -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 \
            -e TOKENIZERS_PARALLELISM=false -e OMP_NUM_THREADS=2 -e PYTHONDONTWRITEBYTECODE=1 \
            -e PYTHONPATH=/work/src:/work/third_party/opentslm:/work/third_party/open_flamingo \
            -v /opt/hyhal:/opt/hyhal:ro -v "$repo:/work:ro" -v "$here:/suite:ro" \
            -v "$checkpoint:/inputs/checkpoint.pt:ro" -v "$model:/inputs/model:ro" \
            -v "$data:/inputs/data:ro" -v "$questions:/inputs/questions.json:ro" \
            -v "$split:/inputs/split.json:ro" -v "$out:/output" -w /work \
            --entrypoint python3 "$image" -u /suite/overnight.py \
            --job "$job" --config "$config" --output "/output/$stage" "$@" ||
            status=$?
        if ((status != 0)); then docker stop -t 5 "$container" >/dev/null 2>&1 || true; fi
        return "$status"
    }
    command -v flock >/dev/null
    exec 9>"$here/.hcu-$gpu.lock"
    flock -n 9 || { printf 'Another HPML worker has HCU %s.\n' "$gpu" >&2; exit 1; }
    run smoke --smoke 2>&1 | tee -a "$out/worker.log"
    run full --timed "$timed" --repeats "$repeats" 2>&1 | tee -a "$out/worker.log"
    touch "$out/complete"
    exit 0
fi

if [[ ${1:-} == --status ]]; then
    out=${2:-$(cat "$here/latest-output")}
    for status_file in "$out"/gpu-*/worker.log; do
        [[ -f $status_file ]] || continue
        path=${status_file%/*}
        printf '%s: ' "${path##*/}"
        if [[ -f $path/complete ]]; then printf 'complete\n'
        elif [[ -s $path/exit.txt ]]; then printf 'stopped (exit %s)\n' "$(cat "$path/exit.txt")"
        else printf 'running\n'; fi
        tail -2 "$status_file"
    done
    exit 0
fi

[[ $(hostname -s) == "$target" ]] || { printf 'Run on %s.\n' "$target" >&2; exit 1; }
if [[ $# != 5 ]]; then
    printf 'Usage: %s REPO CHECKPOINT MODEL_DIR ENGINEMT_DIR COMPUTED_V3_JSON\n' "$0" >&2
    exit 2
fi
repo=$(realpath -e -- "$1")
checkpoint=$(realpath -e -- "$2")
model=$(realpath -e -- "$3")
data=$(realpath -e -- "$4")
questions=$(realpath -e -- "$5")
config=${HPML_CONFIG:-/suite/fix1-seed0-config.json}
split=$(realpath -e -- "${HPML_SPLIT:-$here/clean_v1.json}")
image=${HPML_IMAGE:-hpml-fix1-hygon:dtk2604}
timed=${HPML_TIMED:-128}
repeats=${HPML_REPEATS:-5}
minutes=${HPML_MINUTES:-360}
[[ $minutes =~ ^[0-9]+$ && $timed =~ ^[0-9]+$ && $repeats =~ ^[0-9]+$ ]]
(( minutes > 10 && timed >= 8 && repeats >= 1 ))
tmux has-session -t "=$session" 2>/dev/null && { printf 'An overnight queue already exists.\n' >&2; exit 1; }
test -s "$repo/src/efficient_tslm/config.py"
test -s "$model/config.json"
test -s "$checkpoint"
test -s "$questions"
test -s "$data/time_series_data.h5"
for job in "${jobs[@]}"; do
    case $job in
        batch|sparse|combined) test -s "$data/train_qa.jsonl" && test -s "$data/test_qa.jsonl" || exit 1 ;;
        sdpa|tiling|merge|quality|ts) ;;
        *) printf 'Unknown job %s
' "$job" >&2; exit 2 ;;
    esac
done
test -s "$split"
test -c /dev/kfd && test -c /dev/mkfd
docker image inspect "$image" >/dev/null
gpu_list=$(timeout 10 /opt/hyhal/bin/hy-smi)
mapfile -t idle < <(awk -v reserved="${HPML_RESERVED_HCU:-}" '$1 ~ /^[0-7]$/ && index(" " reserved " ", " " $1 " ") == 0 && $6 == "0%" && ($7 == "0.0%" || $7 == "0%") { print $1 }' <<<"$gpu_list")
(( ${#idle[@]} > 0 )) || { printf 'No idle HCU devices reported.\n' >&2; exit 1; }

run_id=$(date +%Y%m%d-%H%M%S)
out=${HPML_OUT_ROOT:-$HOME/hpml-overnight-results}/"$run_id"
mkdir -p "$(dirname "$out")"
mkdir "$out"
printf '%s\n' "$out" > "$here/latest-output"
printf '%s\n' "$gpu_list" > "$out/hy-smi-before.txt"
sha256sum "$checkpoint" "$questions" "$split" > "$out/inputs.sha256"
deadline=$(( $(date +%s) + minutes * 60 ))
printf '%s\n' "$deadline" > "$out/deadline-unix.txt"
workers=()
for index in "${!jobs[@]}"; do
    slot=$((index % ${#idle[@]}))
    gpu=${idle[slot]}
    job=${jobs[index]}
    path="$out/gpu-$gpu-$job"
    mkdir "$path"
    for name in repo checkpoint model data questions config split image timed repeats run_id; do
        printf '%s=%q\n' "$name" "${!name}"
    done > "$path/inputs.sh"
    touch "$path/worker.log"
    printf -v worker '%q ' bash "$here/launch.sh" --worker "$gpu" "$job" "$path" "$deadline"
    if [[ ${workers[slot]+set} ]]; then
        workers[slot]+="; $worker"
    else
        workers[slot]=$worker
    fi
done
for slot in "${!workers[@]}"; do
    if ((slot == 0)); then
        tmux new-session -d -s "$session" -n "hcu-${idle[slot]}" "${workers[slot]}"
    else
        tmux new-window -d -t "$session:" -n "hcu-${idle[slot]}" "${workers[slot]}"
    fi
done
printf -v monitor '%q ' tail -n 4 -F "$out"/gpu-*/worker.log
tmux new-window -d -t "$session:" -n progress "$monitor"
printf 'Scheduled %s jobs on %s cards. Results: %s\n' "${#jobs[@]}" "${#workers[@]}" "$out"
