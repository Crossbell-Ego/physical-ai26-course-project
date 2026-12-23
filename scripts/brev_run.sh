#!/usr/bin/env bash
# Record, train and evaluate cup stacking on a rented Brev VM (SSH shell, not the noVNC container).
#
#   bash scripts/brev_run.sh check                 GPU, driver, disk (changes nothing)
#   bash scripts/brev_run.sh driver                replace the driver by 580 (asks first), then reboot
#   bash scripts/brev_run.sh install               libraries + simulator environment (about 20 GB)
#   bash scripts/brev_run.sh record <name> <n>     record headless; n = attempts in total, so use a larger n to add episodes
#   bash scripts/brev_run.sh upload <name>         upload the dataset (private) to Hugging Face
#   bash scripts/brev_run.sh install-train         training environment
#   bash scripts/brev_run.sh speed <name>          train 120 steps and estimate the full time and cost
#   bash scripts/brev_run.sh train <name> <job> [steps]   train ACT in the background, then upload the model (private)
#   bash scripts/brev_run.sh log <job>             show the training progress
#   bash scripts/brev_run.sh upload-model <job>    upload the newest checkpoint again
#   bash scripts/brev_run.sh eval <job> [rounds]   success rate in the simulator (default 50 rounds)
#
# The whole experiment, unattended (stops at the first problem; progress: log all):
#   bash scripts/brev_run.sh all
# or step by step (each needs the previous one to be finished; test first with record/speed):
#   bash scripts/brev_run.sh round1   record cp_shipped and cp_wide, upload, verify, train act_shipped and act_wide
#   bash scripts/brev_run.sh round2   evaluate both, record more where act_wide failed (cp_focus), train act_focus
#   bash scripts/brev_run.sh round3   evaluate act_focus, compare everything, make the figures
#
# Recording options (environment variables): CP_PROFILE=shipped|wide, CP_FOCUS_LOG=<rollout log>, NUM_ENVS=<n>
#
# This VM type cannot be paused: upload first, then DELETE the instance on brev.nvidia.com.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export PATH="$HOME/.local/bin:$PATH:/usr/sbin:/sbin"
export PYTHONUNBUFFERED=1   # the simulator exits hard, which loses buffered output
TASK="${TASK:-HCIS-CupStacking-SingleArm-v0}"
HF_USER="${HF_USER:-EGOcross}"

die() { echo "STOP: $*" >&2; exit 1; }
need_name() { [[ "${1:-}" =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ ]] || die "give a dataset name, e.g. cup_test"; }

check() {
    [ ! -f /.dockerenv ] || die "this is the container; use the VM's SSH shell"
    command -v nvidia-smi >/dev/null || die "no NVIDIA driver found; run: bash scripts/brev_run.sh driver"
    local info gpu drv free
    info="$(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader)" || die "nvidia-smi fails; reboot once, or delete this VM"
    info="$(head -n1 <<<"$info")"; gpu="${info%,*}"; drv="${info##*, }"
    free="$(df -BG --output=avail . | tail -1 | tr -dc 0-9)"
    echo "GPU: $gpu | driver: $drv | free disk: ${free} GB"
    [[ ! "$gpu" =~ (A100|H100|H200|V100) ]] || die "$gpu has no RT cores and cannot render the cameras"
    [ "$free" -ge 80 ] || die "need at least 80 GB of free disk"
    [[ "$drv" == 580.* ]] || die "driver is $drv, not 580.x; run: bash scripts/brev_run.sh driver"
    [ "$(printf '%s\n' 580.65.06 "$drv" | sort -V | head -n1)" = 580.65.06 ] || die "driver $drv is older than 580.65.06"
    echo "CHECK OK"
}

driver() {
    echo "This removes the current NVIDIA driver, installs 580 and needs a reboot."
    read -rp "Type yes to continue: " a; [ "$a" = yes ] || die "nothing changed"
    sudo apt-get -o DPkg::Lock::Timeout=900 update
    # Make sure the replacement exists before removing anything.
    apt-cache policy nvidia-driver-580-server | grep -q "Candidate: 580" || die "no 580 package here; nothing changed"
    sudo env DEBIAN_FRONTEND=noninteractive apt-get -o DPkg::Lock::Timeout=900 purge -y '^nvidia-(driver|dkms|kernel|utils|compute|firmware|headers).*' '^libnvidia-(gl|compute|cfg1|common|decode|encode|extra|fbc1).*'
    sudo env DEBIAN_FRONTEND=noninteractive apt-get -o DPkg::Lock::Timeout=900 install -y "linux-headers-$(uname -r)" nvidia-driver-580-server
    echo "DONE. Now: sudo reboot   (reconnect after a few minutes and run 'check' again)"
}

install() {
    check
    bash scripts/setup_brev_host.sh
    make install-sim
    echo "INSTALL OK"
}

sim_env() {
    [ -f .venv-sim/bin/activate ] || die "run install first"
    set +u; source scripts/sim_env.sh; set -u
}

record() {
    need_name "${1:-}"; [[ "${2:-}" =~ ^[1-9][0-9]*$ ]] || die "give the number of attempts, e.g. 5"
    check; sim_env
    local dir="datasets/$HF_USER/$1" resume=()
    [ ! -e "$dir" ] || resume=(--resume)
    python scripts/datagen/generate.py --task "$TASK" --num_demos "$2" --num_envs "${NUM_ENVS:-1}" \
        --device cuda --enable_cameras --headless --record --use_lerobot_recorder \
        --lerobot_dataset_repo_id "$HF_USER/$1" "${resume[@]}"
    # The simulator can exit without an error code, so look at what was really saved.
    [ -f "$dir/meta/info.json" ] || die "no dataset was written"
    python - "$dir" <<'PY'
import json, sys
i = json.load(open(sys.argv[1] + "/meta/info.json"))
print(f"RECORDED {i['total_episodes']} successful episodes, {i['total_frames']} frames, {i['fps']} fps")
sys.exit(0 if i["total_episodes"] else 1)
PY
}

upload() {
    need_name "${1:-}"; sim_env
    [ -f "datasets/$HF_USER/$1/meta/info.json" ] || die "no dataset datasets/$HF_USER/$1"
    ! hf auth whoami 2>&1 | grep -q "Not logged in" || die "log in first: source scripts/sim_env.sh && hf auth login"
    hf upload "$HF_USER/$1" "datasets/$HF_USER/$1" --repo-type dataset --private || die "dataset upload failed; do NOT delete the VM yet"
    echo "UPLOAD OK: https://huggingface.co/datasets/$HF_USER/$1"
}

# ---- Training (general environment .venv, no simulator) ----
install_train() { make install-gen; echo "TRAIN INSTALL OK"; }

train_env() {
    BIN=.venv/bin; [ -d "$BIN" ] || BIN=.venv/Scripts   # Scripts: Windows
    [ -d "$BIN" ] || die "run install-train first"
    export PYTHONUTF8=1
}

need_dataset() { [ -f "datasets/$HF_USER/$1/meta/info.json" ] || die "no dataset datasets/$HF_USER/$1"; }
# whoami exits with 0 even when nobody is logged in, so read its text.
logged_in() { ! "$BIN/hf" auth whoami 2>&1 | grep -q "Not logged in"; }

act() {  # act <dataset> <output_dir> <job> <steps> <extra flags...>
    local ds="$1" out="$2" job="$3" steps="$4"; shift 4
    "$BIN/lerobot-train" --dataset.repo_id="$HF_USER/$ds" --dataset.root="datasets/$HF_USER/$ds" \
        --policy.type=act --policy.device=cuda --policy.push_to_hub=false \
        --policy.chunk_size=100 --policy.n_action_steps=100 --batch_size=8 \
        --output_dir="$out" --job_name="$job" --steps="$steps" "$@"
}

speed() {
    need_name "${1:-}"; train_env; need_dataset "$1"
    local out="outputs/speed/$(date +%Y%m%d-%H%M%S)"; mkdir -p outputs/speed
    act "$1" "$out" speed 120 --log_freq=20 --save_checkpoint=false --wandb.enable=false >"$out.log" 2>&1 \
        || { tail -n 20 "$out.log"; die "speed test failed; full log: $out.log"; }
    # Average of the logged steps after the first 20 (start-up is slow).
    tr '\r' '\n' <"$out.log" | grep -oE 'updt_s:[0-9.]+ data_s:[0-9.]+' | tail -n +2 | tr ':' ' ' \
        | awk -v price="${PRICE:-1.18}" '{t+=$2+$4; n++} END {if (!n) exit 1; t/=n; h=t*100000/3600;
            printf "SPEED %.2f steps/s; 100000 steps: about %.1f hours, about $%.2f\n", 1/t, h, h*price}'
}

train() {
    need_name "${1:-}"; need_name "${2:-}"; local steps="${3:-100000}"
    [[ "$steps" =~ ^[1-9][0-9]*$ ]] || die "steps must be a number"
    train_env; need_dataset "$1"
    [ ! -e "outputs/train/$2" ] || die "outputs/train/$2 exists; choose another job name"
    logged_in || die "log in first, or the model cannot be uploaded: $BIN/hf auth login"
    local wandb=false
    if [ -n "${WANDB_API_KEY:-}" ] || grep -qs "api.wandb.ai" ~/.netrc ~/_netrc; then wandb=true
    else echo "NOTE: not logged in to Weights & Biases, so no online curves ($BIN/wandb login); the loss is still in the log."; fi
    mkdir -p outputs/logs
    # nohup: training continues when the SSH connection drops.
    nohup bash scripts/brev_run.sh _train_job "$1" "$2" "$steps" "$wandb" >"outputs/logs/$2.log" 2>&1 </dev/null &
    echo $! >"outputs/logs/$2.pid"
    echo "TRAINING STARTED (pid $!). Progress: bash scripts/brev_run.sh log $2"
}

_train_job() {
    train_env
    act "$1" "outputs/train/$2" "$2" "$3" --save_freq=20000 --wandb.enable="$4" || { echo "TRAINING FAILED"; exit 1; }
    echo "TRAINING FINISHED"
    ( upload_model "$2" ) || { echo "MODEL UPLOAD FAILED: run upload-model before deleting the VM"; exit 1; }
}

log() {
    need_name "${1:-}"; [ -f "outputs/logs/$1.log" ] || die "no log for $1"
    tr '\r' '\n' <"outputs/logs/$1.log" | grep -v '^$' | tail -n 8
}

upload_model() {
    need_name "${1:-}"; train_env
    local dir="outputs/train/$1/checkpoints/last/pretrained_model"
    [ -f "$dir/model.safetensors" ] || die "no checkpoint for $1"
    "$BIN/hf" upload "$HF_USER/$1" "$dir" --repo-type model --private || die "model upload failed; do NOT delete the VM yet"
    echo "MODEL UPLOAD OK: https://huggingface.co/$HF_USER/$1"
}

evaluate() {
    need_name "${1:-}"; local rounds="${2:-50}"
    [[ "$rounds" =~ ^[1-9][0-9]*$ ]] || die "rounds must be a number"
    local dir="outputs/train/$1/checkpoints/last/pretrained_model"
    [ -f "$dir/model.safetensors" ] || die "no checkpoint for $1"
    check; sim_env; mkdir -p outputs/logs
    local out="outputs/logs/eval_$1_$(date +%Y%m%d-%H%M%S).log"
    python scripts/rollout.py --task="${EVAL_FILE:-eval/cup_stacking_eval.py}" --policy_type=lerobot-act \
        --policy_checkpoint_path="$dir" --device=cuda --enable_cameras --headless \
        --eval_rounds="$rounds" --seed="${SEED:-42}" 2>&1 | tee "$out"
    # The simulator can exit without an error code, so require the final line.
    grep -E "Final success rate|per-episode log written" "$out" || die "evaluation did not finish; log: $out"
    # Keep the per-episode log under a readable name.
    local jsonl; jsonl="$(ls -t outputs/rollout/*.jsonl | head -n1)"
    mkdir -p outputs/report; cp "$jsonl" "outputs/report/$1_seed${SEED:-42}.jsonl"
    echo "EVAL OK. Copy outputs/rollout/ and $out off this VM before deleting it."
}

# ---- The experiment: shipped ranges -> wide, evenly dealt -> extra episodes where the policy failed ----
N="${N:-96}"; ROUNDS="${ROUNDS:-100}"; STEPS="${STEPS:-100000}"
run() { echo "=== $*"; bash "${SELF:-scripts/brev_run.sh}" "$@"; }   # own process: the two environments must not mix

verify_data() {  # coverage under my_specs; "not met" is a result, not an error
    mkdir -p outputs/report
    train_env
    "$BIN/python" scripts/store.py ingest --dataset "datasets/$HF_USER/$1"
    "$BIN/python" scripts/store.py verify --store "stores/$1" --spec my_specs/object_pose.ttl my_specs/image_augmentation.ttl \
        | tee "outputs/report/$1_verify.txt" || true
    "$BIN/python" scripts/analyze_experiment.py smooth "datasets/$HF_USER/$1" | tee "outputs/report/$1_smooth.txt"
}

compare_data() {  # <dataset> <job>
    train_env
    "$BIN/python" scripts/store.py compare --store "stores/$1" --spec my_specs/object_pose.ttl my_specs/image_augmentation.ttl \
        --rollout-log "outputs/report/$2_seed42.jsonl" | tee "outputs/report/$2_compare.txt" || true
}

finished() { grep -q "TRAINING FINISHED" "outputs/logs/$1.log" 2>/dev/null || die "$1 has not finished training: bash scripts/brev_run.sh log $1"; }

enough() {  # stop before paying for a training on a bad dataset
    train_env
    local n; n="$("$BIN/python" -c 'import json,sys; print(json.load(open(sys.argv[1]))["total_episodes"])' "datasets/$HF_USER/$1/meta/info.json" | tr -d '\r')"
    echo "$1: $n of $2 attempts saved"
    [ "$((n * 100))" -ge "$(($2 * 70))" ] || die "$1 has too few successful episodes; look at the recording before training"
}

wait_job() {  # until the training has finished, its upload included
    local pid; pid="$(cat "outputs/logs/$1.pid")"
    echo "waiting for $1 since $(date '+%F %T')"
    while kill -0 "$pid" 2>/dev/null; do sleep "${POLL:-60}"; done
    finished "$1"
    grep -q "MODEL UPLOAD OK" "outputs/logs/$1.log" || echo "WARNING: the model $1 is NOT uploaded; run upload-model $1 before deleting the VM"
}

all() {
    train_env; logged_in || die "log in first: $BIN/hf auth login"
    [ -f .venv-sim/bin/activate ] || die "run install first"
    [ ! -e "datasets/$HF_USER/cp_shipped" ] && [ ! -e "datasets/$HF_USER/cp_wide" ] || die "cp_shipped or cp_wide exists already; use round1..round3"
    mkdir -p outputs/logs
    nohup bash scripts/brev_run.sh _all >outputs/logs/all.log 2>&1 </dev/null &
    echo "STARTED. You can disconnect. Progress: bash scripts/brev_run.sh log all"
    echo "This VM costs money until you DELETE it, also after everything has finished."
}

_all() {
    trap 'c=$?; [ $c = 0 ] || echo "ALL STOPPED at $(date "+%F %T") because of the problem above. The VM still costs money."' EXIT
    run round1; wait_job act_shipped; wait_job act_wide
    run round2; wait_job act_focus
    run round3
    echo "ALL DONE at $(date '+%F %T'). Download report_files.tgz, check the uploads, then DELETE this VM."
}

round1() {
    train_env; logged_in || die "log in first: $BIN/hf auth login"
    mkdir -p outputs/report
    CP_PROFILE=shipped run record cp_shipped "$N"
    CP_PROFILE=wide run record cp_wide "$N"
    enough cp_shipped "$N"; enough cp_wide "$N"
    local d; for d in cp_shipped cp_wide; do run upload "$d"; run verify_data "$d"; done
    run train cp_shipped act_shipped "$STEPS"
    run train cp_wide act_wide "$STEPS"
    echo "ROUND 1: both trainings run in the background. When both are finished: round2"
}

round2() {
    finished act_shipped; finished act_wide
    [ ! -e "datasets/$HF_USER/cp_focus" ] || die "cp_focus exists already"
    SEED=42 run eval act_shipped "$ROUNDS"
    SEED=42 run eval act_wide "$ROUNDS"
    # Another seed decides where to add data, so the seed-42 runs stay an unseen test.
    SEED=7 run eval act_wide "$ROUNDS"
    run compare_data cp_shipped act_shipped; run compare_data cp_wide act_wide
    cp -r "datasets/$HF_USER/cp_wide" "datasets/$HF_USER/cp_focus"
    CP_PROFILE=wide CP_FOCUS_LOG="$PWD/outputs/report/act_wide_seed7.jsonl" run record cp_focus "$((2 * N))"
    enough cp_focus "$((2 * N))"
    run upload cp_focus; run verify_data cp_focus
    run train cp_focus act_focus "$STEPS"
    echo "ROUND 2: training runs in the background. When it is finished: round3"
}

round3() {
    finished act_focus; train_env
    SEED=42 run eval act_focus "$ROUNDS"
    run compare_data cp_focus act_focus
    local r=outputs/report
    { "$BIN/python" scripts/analyze_experiment.py rollout $r/act_shipped_seed42.jsonl $r/act_wide_seed42.jsonl
      "$BIN/python" scripts/analyze_experiment.py rollout $r/act_wide_seed42.jsonl $r/act_focus_seed42.jsonl; } | tee $r/results.txt
    "$BIN/python" scripts/analyze_experiment.py sampling
    "$BIN/python" scripts/analyze_experiment.py loss outputs/logs/act_{shipped,wide,focus}.log
    cp -r stores $r/
    tar czf report_files.tgz -C outputs report
    "$BIN/hf" upload "$HF_USER/cp_report" report_files.tgz --repo-type dataset --private || echo "WARNING: report_files.tgz is NOT uploaded; download it"
    echo "ROUND 3 OK. Download report_files.tgz, then delete this VM."
}

case "${1:-}" in
    all|_all|round1|round2|round3|verify_data|compare_data) cmd="$1"; shift; "$cmd" "$@" ;;
    check|driver|install|record|upload|speed|train|_train_job|log) cmd="$1"; shift; "$cmd" "$@" ;;
    install-train) install_train ;;
    upload-model) shift; upload_model "$@" ;;
    eval) shift; evaluate "$@" ;;
    *) sed -n '2,25p' "${BASH_SOURCE[0]}"; exit 1 ;;
esac
