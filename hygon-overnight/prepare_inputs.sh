#!/usr/bin/env bash
set -euo pipefail
repo=$HOME/efficient-tslm-reverse-ablation
inputs=$HOME/hpml-fix1-inputs
raw=$inputs/enginemt
mkdir -p "$raw"
if [[ ! -s $raw/time_series_data.h5 ]]; then
    ln "$HOME/tslm-r0-r5-dcu/data/time_series_data.h5" "$raw/time_series_data.h5"
fi
run() {
    local endpoint=$1; shift
    docker run --rm --pull=never -v /opt/hyhal:/opt/hyhal:ro -e "HF_ENDPOINT=$endpoint" -e HF_HUB_ETAG_TIMEOUT=20 -e HF_HUB_DOWNLOAD_TIMEOUT=90 \
        -e HF_HUB_DISABLE_XET=1 -e PYTHONPATH=/work/src -v "$repo:/work:ro" -v "$inputs:/out" -w /work \
        --entrypoint python3 hpml-fix1-hygon:dtk2604-clean -u "$@"
}
if [[ ! -s $raw/train_qa.jsonl || ! -s $raw/test_qa.jsonl ]]; then
    timeout 120 bash -c 'curl -fsSL --retry 1 --connect-timeout 8 --max-time 50 --range 0-0 -o /dev/null https://huggingface.co/datasets/pandalin98/EngineMT-QA/resolve/main/train_qa.jsonl' && endpoint=https://huggingface.co || endpoint=https://hf-mirror.com
    echo "Downloading the pinned EngineMT question files via $endpoint"
    run "$endpoint" scripts/download_enginemt.py --out /out/enginemt --qa-only
fi
echo 'Generating the repository computed v3 evaluation bank'
run https://huggingface.co scripts/make_computed_questions.py --root /out/enginemt --split hygon-overnight/clean_v1.json --out /out/computed_v3.json --train-per-window 3 3 3 --shift-share 0.5 --split-by engine_blocks
python3 -c 'import json,sys; d=json.load(open(sys.argv[1])); r=d["report"]; print(r["windows"]); assert r["windows"]=={"train":4203,"test":1425}; assert [sum(x["questions"] for x in r[s].values()) for s in ("train","test")]==[27796,3362]' "$inputs/computed_v3.json"
touch "$inputs/ready"
