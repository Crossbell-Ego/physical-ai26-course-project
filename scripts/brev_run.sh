#!/usr/bin/env bash
# Run the cup-stacking data collection on a rented Brev VM (SSH shell, not the noVNC container).
#
#   bash scripts/brev_run.sh check                 GPU, driver, disk (changes nothing)
#   bash scripts/brev_run.sh driver                replace the driver by 580 (asks first), then reboot
#   bash scripts/brev_run.sh install               libraries + simulator environment (about 20 GB)
#   bash scripts/brev_run.sh record <name> <n>     record headless; n = attempts in total, so use a larger n to add episodes
#   bash scripts/brev_run.sh upload <name>         upload the dataset (private) to Hugging Face
#
# This VM type cannot be paused: upload first, then DELETE the instance on brev.nvidia.com.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export PATH="$HOME/.local/bin:$PATH"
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
    python scripts/datagen/generate.py --task "$TASK" --num_demos "$2" \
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
    hf auth whoami >/dev/null 2>&1 || die "log in first: source scripts/sim_env.sh && hf auth login"
    hf upload "$HF_USER/$1" "datasets/$HF_USER/$1" --repo-type dataset --private
    echo "UPLOAD OK: https://huggingface.co/datasets/$HF_USER/$1"
}

case "${1:-}" in
    check|driver|install|record|upload) cmd="$1"; shift; "$cmd" "$@" ;;
    *) sed -n '2,10p' "${BASH_SOURCE[0]}"; exit 1 ;;
esac
