#!/usr/bin/env bash
# =============================================================================
# brev_pi05_train.sh  -  fine-tune pi0.5 (LeRobot 0.4.4) on fanii1/toyblocks_r8
#                         on a fresh NVIDIA Brev instance, inside a hard USD budget.
#
# USAGE (run from the file, not piped):
#   RATE=2.63 STOP_AT=10000 bash brev_pi05_train.sh all        # setup -> bench -> train -> package (detached)
#   bash brev_pi05_train.sh status              # step, loss, s/step, ETA, USD spent/projected
#   Intended GPU: 1x RTX PRO 6000 (96 GB, Blackwell sm_120; this stack was verified on an RTX 5070 Ti, same arch), ~$2.63/h.
#   Avoid GH200 (ARM CPU: wheels untested). H100/A100-80GB also work (x86, CUDA 12.8 wheels).
#   bash brev_pi05_train.sh setup|bench|train|package|stop
#   bash brev_pi05_train.sh --help
#
# SUBCOMMANDS
#   setup    apt (ffmpeg/git/curl if missing), uv, python3.11 venv, torch 2.7.0+cu128,
#            torchcodec 0.5, lerobot 0.4.4, transformers fork; download dataset, pi05_base,
#            PaliGemma tokenizer; build the patched init folder. Idempotent.
#   bench    ~60 training steps with the chosen MODE/BS (OOM -> halve BS once), prints
#            s/step and projected hours/USD for 10k/20k/30k steps. Decides full vs expert mode.
#   train    launches (detached, setsid nohup) the runner: checkpoint sync to HF + pruner + timeout-capped
#            lerobot-train, stops at STOP_AT (after the upload). Resumes from local or HF checkpoints;
#            `package` runs automatically when TOTAL_STEPS is reached.
#   status   progress, loss, s/step, ETA, USD spent so far and projected total.
#   package  trims the unused gemma_expert.lm_head, zips the 7 files (<6e9 bytes), tests the
#            zip, prints sha256, uploads to HF (HF_UPLOAD_REPO) and prints the DONE banner.
#   stop     stops the detached runner (by PID file) and its process group.
#   all      setup + bench + train, itself detached from your terminal (safe to close the
#            browser / ssh); it tails the log until training has been launched.
#
# ENVIRONMENT (all optional except RATE)
#   RATE          USD per hour of THIS instance (required; prompted if unset, then remembered)
#   BUDGET=15     USD for THIS SESSION (this instance).  RESERVE=2  USD of it kept for upload/packaging/margin
#   TOTAL_BUDGET=45  USD for the whole multi-session plan (only used to decide full -> expert mode)
#   TOTAL_STEPS=30000  length of the LR schedule (--steps and scheduler_decay_steps); fixed for the whole plan
#   STOP_AT=10000      step at which THIS session stops (multiple of SAVE_FREQ, <= TOTAL_STEPS). Next session:
#                      STOP_AT=20000, then 30000. The run resumes from the checkpoints on HF_CKPT_REPO.
#   SAVE_FREQ=5000     checkpoint interval (must divide STOP_AT)
#   HF_CKPT_REPO=fanii1/pi05_toyblocks_r8_ckpt   private repo holding step_<N>/pretrained_model (trimmed) and
#                      step_<N>/training_state (resumable; only newest 2 kept). Empty = no sync (not recommended).
#   HF_UPLOAD_REPO=fanii1/pi05_toyblocks_r8      final trimmed model, uploaded by `package` (empty = skip)
#   PRE_MIN=0     minutes billed before you first ran this script (instance boot, copying)
#   HF_TOKEN      HF token (prompted silently if unset). Needs READ on fanii1/toyblocks_r8 and
#                 google/paligemma-3b-pt-224, and WRITE for the checkpoint/model repos.
#                 Never printed, never written to a file, never `hf auth login`.
#   MODE=full|expert  starting mode (default: full if VRAM >= 70 GB else expert); FORCE_MODE=full|expert disables
#                 the automatic full->expert switch (done when TOTAL_STEPS is not affordable in TOTAL_BUDGET)
#   BS=32         batch size (OOM -> halved once during bench)       WORK=$HOME/pi05_work
#   Test overrides: HF_HOME, UV_CACHE_DIR, DATASET_SRC (symlink a local dataset instead of downloading),
#   UPLOAD_TIMEOUT=5400 (s per checkpoint push), PRUNE_INTERVAL=30, HF_CKPT_FAKE_REMOTE=<dir> (local stand-in for the HF repo), BENCH_STEPS=60, SAFETY=1.05, AUTO_PACKAGE=1, FORCE_PACKAGE=0.
#
# MULTI-SESSION WORKFLOW (providers such as Lambda can only TERMINATE instances, so state lives on HF):
#   session 1:  RATE=2.63 STOP_AT=10000 bash brev_pi05_train.sh all     -> uploads step_5000, step_10000, stops, banner
#   (delete the instance)
#   session 2:  RATE=2.63 STOP_AT=20000 bash brev_pi05_train.sh all     -> pulls newest step from HF, resumes (same schedule)
#   session 3:  RATE=2.63 STOP_AT=30000 bash brev_pi05_train.sh all     -> finishes, packages the 7-file zip, uploads
#
# COPYING THE SCRIPT TO BREV
#   brev copy brev_pi05_train.sh <instance-name>:~/        (Brev CLI; or: scp via `brev shell`/ssh config)
#   or paste it into a file with `cat > brev_pi05_train.sh` in the noVNC / web terminal, or use the
#   Jupyter file upload, then:  chmod +x brev_pi05_train.sh
#
# BILLING WARNING: you are billed from the moment the instance started (before this script ran)
#   until you STOP/DELETE it (after it ends). The script only counts the time since its first run
#   (+ PRE_MIN). Always STOP/DELETE the instance when the DONE banner appears (or if anything fails).
# =============================================================================
set -euo pipefail

SELF="$(readlink -f "${BASH_SOURCE[0]:-$0}")"
WORK="${WORK:-$HOME/pi05_work}"
export HF_HOME="${HF_HOME:-$WORK/hf}"
export UV_CACHE_DIR="${UV_CACHE_DIR:-$WORK/uvcache}"
export UV_PYTHON_INSTALL_DIR="${UV_PYTHON_INSTALL_DIR:-$WORK/uvpython}"
export UV_LINK_MODE=copy
export TRITON_CACHE_DIR="$WORK/cache/triton" TORCHINDUCTOR_CACHE_DIR="$WORK/cache/inductor"
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

VENV="$WORK/venv"; PY="$VENV/bin/python"
STATE="$WORK/state"; LOGS="$WORK/logs"; OUT="$WORK/out/run"; INIT="$WORK/init_pi05_base"
DATASET="fanii1/toyblocks_r8"; DS_ROOT="$WORK/datasets/$DATASET"
BASE_REPO="lerobot/pi05_base"; TOKENIZER_REPO="google/paligemma-3b-pt-224"
HF_UPLOAD_REPO="${HF_UPLOAD_REPO-fanii1/pi05_toyblocks_r8}"
SAVE_FREQ="${SAVE_FREQ:-5000}"; UPLOAD_TIMEOUT="${UPLOAD_TIMEOUT:-5400}"; TOTAL_STEPS_SET="${TOTAL_STEPS:+1}"; TOTAL_STEPS="${TOTAL_STEPS:-30000}"; STOP_AT="${STOP_AT:-10000}"
HF_CKPT_REPO="${HF_CKPT_REPO-fanii1/pi05_toyblocks_r8_ckpt}"; PRUNE_INTERVAL="${PRUNE_INTERVAL:-30}"
BENCH_STEPS="${BENCH_STEPS:-60}"; SAFETY="${SAFETY:-1.05}"; AUTO_PACKAGE="${AUTO_PACKAGE:-1}"
FEATURES='{"observation.state":{"type":"STATE","shape":[9]},"observation.images.front":{"type":"VISUAL","shape":[3,480,640]},"observation.images.wrist":{"type":"VISUAL","shape":[3,480,640]}}'
TRANSFORMERS_SPEC="transformers @ git+https://github.com/huggingface/transformers.git@fix/lerobot_openpi"

say()  { printf '\n\033[1;36m=== %s ===\033[0m\n' "$*"; }
info() { printf '[%s] %s\n' "$(date +%H:%M:%S)" "$*"; }
warn() { printf '\033[1;33mWARN: %s\033[0m\n' "$*" >&2; }
die()  { printf '\033[1;31mERROR: %s\033[0m\n' "$*" >&2; exit 1; }
usage(){ awk 'NR>1 && /^#/ {sub(/^# ?/,""); print; next} NR>1 {exit}' "$SELF"; }

# ------------------------------------------------------------------ state / budget
mkdir -p "$STATE" "$LOGS" 2>/dev/null || true
sget() { [ -f "$STATE/$1" ] && cat "$STATE/$1" || true; }
sput() { mkdir -p "$STATE"; printf '%s\n' "$2" > "$STATE/$1"; }
now()  { date +%s; }

init_state() {  # persists RATE/BUDGET/RESERVE/PRE_MIN; records script start time once
  mkdir -p "$STATE" "$LOGS"
  [ -f "$STATE/start_epoch" ] || { sput start_epoch "$(now)"; sput start_human "$(date)"; }
  local v
  for v in BUDGET:15 RESERVE:2 PRE_MIN:0 TOTAL_BUDGET:45; do
    local k=${v%%:*} d=${v##*:}
    if [ -n "${!k:-}" ]; then sput "$k" "${!k}"; else printf -v "$k" '%s' "$(sget "$k")"; [ -n "${!k}" ] || printf -v "$k" '%s' "$d"; fi
  done
  if [ -n "${RATE:-}" ]; then sput RATE "$RATE"
  elif [ -f "$STATE/RATE" ]; then RATE="$(sget RATE)"
  elif [ -t 0 ]; then read -r -p "Instance price in USD per hour (RATE): " RATE; sput RATE "$RATE"
  else die "RATE is required: RATE=2.63 bash $0 $CMD"; fi
  [[ "$RATE" =~ ^[0-9]+([.][0-9]+)?$ ]] || die "RATE must be a number (USD/hour), got '$RATE'"
  export RATE BUDGET RESERVE PRE_MIN TOTAL_BUDGET
}
read_state_ro() {  # for status: no prompting
  RATE="${RATE:-$(sget RATE)}"; BUDGET="${BUDGET:-$(sget BUDGET)}"; RESERVE="${RESERVE:-$(sget RESERVE)}"; TOTAL_BUDGET="${TOTAL_BUDGET:-$(sget TOTAL_BUDGET)}"
  PRE_MIN="${PRE_MIN:-$(sget PRE_MIN)}"; BUDGET="${BUDGET:-15}"; RESERVE="${RESERVE:-2}"; TOTAL_BUDGET="${TOTAL_BUDGET:-45}"; PRE_MIN="${PRE_MIN:-0}"
}
elapsed_s() { local s; s="$(sget start_epoch)"; [ -n "$s" ] || s="$(now)"; awk -v n="$(now)" -v s="$s" -v p="${PRE_MIN:-0}" 'BEGIN{printf "%d", n-s+p*60}'; }
spent_usd() { awk -v e="$(elapsed_s)" -v r="${RATE:-0}" 'BEGIN{printf "%.2f", e/3600*r}'; }
remaining_train_s() { awk -v b="$BUDGET" -v rs="$RESERVE" -v r="$RATE" -v e="$(elapsed_s)" 'BEGIN{x=(b-rs)*3600/r-e; if(x<0)x=0; printf "%d", x}'; }
billing_note() {
  cat <<EOF
BILLING NOTE: the clock above counts only from the first run of this script (+PRE_MIN=${PRE_MIN:-0} min).
  Time BEFORE the script ran (instance boot, upload) and AFTER it ends (until you STOP/DELETE
  the instance in the Brev console) is billed too.
EOF
}

# ------------------------------------------------------------------ token handling (never printed / stored)
need_token() {  # $1 = required|optional
  if [ -z "${HF_TOKEN:-}" ]; then
    if [ -t 0 ]; then
      printf 'Paste your Hugging Face token (hidden, not stored; empty = none): ' >&2
      read -rs HF_TOKEN || true; echo >&2
    fi
  fi
  if [ -z "${HF_TOKEN:-}" ]; then
    [ "$1" = required ] && die "HF_TOKEN is required (export HF_TOKEN=... or run interactively)"
    warn "no HF_TOKEN: upload to HF will be skipped"
  fi
  export HF_TOKEN="${HF_TOKEN:-}"
  [ -n "$HF_TOKEN" ] || unset HF_TOKEN
}

# ------------------------------------------------------------------ helpers
gpu_mem_mib() { nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -dc 0-9; }
free_gb() { df -PBG "$1" 2>/dev/null | awk 'NR==2{gsub("G","",$4); print $4}'; }
is_runner() { local p="${1:-}"; [ -n "$p" ] && kill -0 "$p" 2>/dev/null && tr '\0' ' ' < "/proc/$p/cmdline" 2>/dev/null | grep -q '_runner'; }
ckpt_nums() { [ -d "$OUT/checkpoints" ] || return 0; find "$OUT/checkpoints" -mindepth 1 -maxdepth 1 -type d -regex '.*/[0-9]+' -printf '%f\n' | sort -n; }
latest_ckpt() {  # prints dir of the newest usable checkpoint (prefers the `last` symlink)
  local l="$OUT/checkpoints/last" d n
  if [ -e "$l/pretrained_model/model.safetensors" ]; then readlink -f "$l"; return; fi
  for n in $(ckpt_nums | sort -rn); do d="$OUT/checkpoints/$n"; [ -e "$d/pretrained_model/model.safetensors" ] && { echo "$d"; return; }; done
  return 0
}
ckpt_step() { local d="$1"; [ -n "$d" ] && { basename "$d" | sed 's/^0*\([0-9]\)/\1/'; } || echo 0; }
nworkers() { local n; n=$(nproc); n=$((n-2)); [ "$n" -gt 16 ] && n=16; [ "$n" -lt 2 ] && n=2; echo "$n"; }
bench_env_load() { [ -f "$STATE/bench.env" ] && . "$STATE/bench.env" || true; }

# ------------------------------------------------------------------ setup
apt_install() {  # apt_install pkg...
  local SUDO=""
  if [ "$(id -u)" -ne 0 ]; then
    if command -v sudo >/dev/null && sudo -n true 2>/dev/null; then SUDO="sudo -n"
    elif command -v sudo >/dev/null && [ -t 0 ]; then SUDO="sudo"; info "sudo may ask for your password"
    else die "need to install: $* . No usable sudo. Run as a user with sudo:  sudo apt-get update && sudo apt-get install -y $*"; fi
  fi
  export DEBIAN_FRONTEND=noninteractive
  $SUDO apt-get update -y || warn "apt-get update reported errors (continuing)"
  $SUDO apt-get install -y "$@" || die "apt-get install $* failed; install manually: sudo apt-get install -y $*"
}

cmd_setup() {
  say "SETUP 1/7: preflight"
  command -v nvidia-smi >/dev/null || die "nvidia-smi not found: no NVIDIA driver on this machine"
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
  info "cpus=$(nproc) ram=$(free -g | awk '/Mem:/{print $2}')GB  free disk in $WORK: $(free_gb "$(dirname "$WORK")" ) GB"
  mkdir -p "$WORK" "$STATE" "$LOGS" "$WORK/bin" "$WORK/cache"
  local fg; fg="$(free_gb "$WORK")"; [ "${fg:-0}" -ge 60 ] || warn "only ${fg:-?} GB free under $WORK; need ~60 GB (+3 checkpoints later). Delete other things or use a bigger disk."
  need_token required

  say "SETUP 2/7: system packages (ffmpeg, git, curl)"
  local miss=()
  command -v ffmpeg >/dev/null || miss+=(ffmpeg); command -v git >/dev/null || miss+=(git)
  command -v curl >/dev/null || miss+=(curl); [ ${#miss[@]} -eq 0 ] || apt_install "${miss[@]}" ca-certificates
  ffmpeg -version | head -1

  say "SETUP 3/7: uv + python 3.11 venv"
  export PATH="$WORK/bin:$PATH"
  if ! command -v uv >/dev/null; then
    curl -LsSf https://astral.sh/uv/install.sh | env UV_UNMANAGED_INSTALL="$WORK/bin" sh || die "uv install failed"
  fi
  uv --version
  if [ ! -x "$PY" ]; then uv venv --python 3.11 "$VENV"; fi

  say "SETUP 4/7: python packages"
  if [ ! -f "$STATE/pkgs_ok" ]; then
    uv pip install --python "$PY" --index-strategy unsafe-best-match \
      --extra-index-url https://download.pytorch.org/whl/cu128 \
      "torch==2.7.0" "torchvision==0.22.0" "torchcodec==0.5" "lerobot==0.4.4" \
      "$TRANSFORMERS_SPEC" "tokenizers>=0.21,<0.22"
    # The cu128 index gives the CUDA build of torchcodec, which needs NVIDIA NPP (libnppicc.so.12) that
    # plain Brev images lack. LeRobot decodes video on the CPU, so use the CPU build from PyPI.
    uv pip install --python "$PY" --reinstall --no-deps "torchcodec==0.5" --index-url https://pypi.org/simple
  fi
  "$PY" - <<'EOF'
import torch, torchcodec, lerobot, transformers, tokenizers
from torchcodec.decoders import VideoDecoder  # fails if system FFmpeg libs are missing
from lerobot.policies.pi05.modeling_pi05 import PI05Policy
assert torch.cuda.is_available(), "torch.cuda is NOT available (driver too old for CUDA 12.8 wheels?)"
x = torch.randn(64, 64, device="cuda", dtype=torch.bfloat16); (x @ x).sum().item()
print("torch", torch.__version__, "cuda", torch.version.cuda, torch.cuda.get_device_name(0), "cap", torch.cuda.get_device_capability(0))
print("torchcodec", torchcodec.__version__, "transformers", transformers.__version__, "tokenizers", tokenizers.__version__)
EOF
  sput pkgs_ok 1

  say "SETUP 5/7: dataset $DATASET"
  if [ -n "${DATASET_SRC:-}" ]; then
    mkdir -p "$(dirname "$DS_ROOT")"; [ -e "$DS_ROOT" ] || ln -s "$DATASET_SRC" "$DS_ROOT"
    info "using local dataset $DATASET_SRC (symlinked)"
  else
    mkdir -p "$DS_ROOT"
    set +x; "$VENV/bin/hf" download "$DATASET" --repo-type dataset --local-dir "$DS_ROOT"
  fi
  [ -f "$DS_ROOT/meta/info.json" ] || die "dataset incomplete: $DS_ROOT/meta/info.json missing"
  "$PY" -c "import json,sys; i=json.load(open(sys.argv[1])); print('episodes',i['total_episodes'],'frames',i['total_frames'],'fps',i['fps'])" "$DS_ROOT/meta/info.json"

  say "SETUP 6/7: base weights $BASE_REPO + tokenizer $TOKENIZER_REPO"
  "$VENV/bin/hf" download "$BASE_REPO" >/dev/null
  "$VENV/bin/hf" download "$TOKENIZER_REPO" --include "tokenizer*" "special_tokens_map.json" "added_tokens.json" >/dev/null
  info "downloaded into $HF_HOME"

  say "SETUP 7/7: patched init folder $INIT"
  "$PY" - "$INIT" "$BASE_REPO" <<'EOF'
import json, os, sys, shutil
from huggingface_hub import snapshot_download
init, repo = sys.argv[1], sys.argv[2]
snap = snapshot_download(repo, local_files_only=True)
os.makedirs(init, exist_ok=True)
BAD = {"relative_actions_processor", "absolute_actions_processor"}
dst = os.path.join(init, "model.safetensors")
if os.path.lexists(dst): os.remove(dst)
os.symlink(os.path.realpath(os.path.join(snap, "model.safetensors")), dst)
shutil.copy2(os.path.join(snap, "config.json"), os.path.join(init, "config.json"))
want = {"policy_preprocessor.json": ["rename_observations_processor", "to_batch_processor", "normalizer_processor",
          "pi05_prepare_state_tokenizer_processor_step", "tokenizer_processor", "device_processor"],
        "policy_postprocessor.json": ["unnormalizer_processor", "device_processor"]}
for fn, exp in want.items():
    d = json.load(open(os.path.join(snap, fn)))
    d["steps"] = [s for s in d["steps"] if s.get("registry_name") not in BAD]
    got = [s.get("registry_name") for s in d["steps"]]
    assert got == exp, f"{fn}: steps {got} != expected {exp}"
    json.dump(d, open(os.path.join(init, fn), "w"), indent=2)
    print(fn, got)
print("init ok:", sorted(os.listdir(init)))
EOF
  sput setup_ok 1
  info "setup finished. Elapsed since first run: $(elapsed_s)s, spent so far ~\$$(spent_usd)"
}

# ------------------------------------------------------------------ training arg builder
build_args() {  # build_args MODE BS STEPS  -> TARGS
  local mode="$1" bs="$2" steps="$3"
  TARGS=( "--dataset.repo_id=$DATASET" "--dataset.root=$DS_ROOT" --policy.type=pi05 "--policy.pretrained_path=$INIT"
    "--policy.input_features=$FEATURES"
    --policy.dtype=bfloat16 --policy.gradient_checkpointing=true --policy.device=cuda
    --policy.push_to_hub=false --wandb.enable=false
    --policy.optimizer_lr=2.5e-5 --policy.scheduler_warmup_steps=1000 "--policy.scheduler_decay_steps=$steps"
    --policy.scheduler_decay_lr=2.5e-6 --policy.optimizer_weight_decay=1e-10
    --seed=1000 "--num_workers=$(nworkers)" "--batch_size=$bs" "--steps=$steps" )
  if [ "$mode" = full ]; then TARGS+=( --policy.train_expert_only=false --policy.freeze_vision_encoder=false )
  else TARGS+=( --policy.train_expert_only=true ); fi
}
train_env() { [ "${OFFLINE_TRAIN:-1}" = 1 ] && export HF_HUB_OFFLINE=1 || true; }

# ------------------------------------------------------------------ bench
measure_sps() {  # measure_sps LOG -> prints steady-state s/step (steps >= 20) or empty
  awk '/ step:[0-9]+ .*updt_s:/ { match($0,/step:[0-9]+/); s=substr($0,RSTART+5,RLENGTH-5)+0;
         match($0,/updt_s:[0-9.]+/); u=substr($0,RSTART+7,RLENGTH-7)+0;
         match($0,/data_s:[0-9.]+/); d=substr($0,RSTART+7,RLENGTH-7)+0;
         if (s>=20) {t+=u+d; n++} } END { if(n>0) printf "%.3f", t/n }' "$1"
}
bench_once() {  # bench_once MODE BS -> rc 0 ok (SPS set), 3 OOM, 1 failure
  local mode="$1" bs="$2" log="$LOGS/bench_${1}_bs${2}.log" smp rc=0
  rm -rf "$WORK/bench_out"; build_args "$mode" "$bs" "$BENCH_STEPS"
  info "bench: MODE=$mode BS=$bs steps=$BENCH_STEPS (log: $log)"
  ( set +e; while :; do nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1; sleep 3; done > "$STATE/vram_samples" 2>/dev/null ) &
  smp=$!
  ( train_env; timeout -k 30 1500 "$VENV/bin/lerobot-train" "${TARGS[@]}" --save_checkpoint=false --log_freq=5 \
      --output_dir="$WORK/bench_out" --job_name=pi05_bench ) > "$log" 2>&1 || rc=$?
  kill "$smp" 2>/dev/null || true; wait "$smp" 2>/dev/null || true
  if grep -qiE "out of memory|OutOfMemoryError" "$log"; then return 3; fi
  [ "$rc" -eq 0 ] || { tail -n 25 "$log" >&2; return 1; }
  SPS="$(measure_sps "$log")"; [ -n "$SPS" ] || { tail -n 25 "$log" >&2; return 1; }
  PEAK_MIB="$(sort -n "$STATE/vram_samples" 2>/dev/null | tail -1)"
  return 0
}
bench_mode() {  # bench_mode MODE BS  (halve once on OOM)
  local mode="$1" bs="$2" rc=0
  bench_once "$mode" "$bs" || rc=$?
  if [ "$rc" -eq 3 ]; then
    warn "OOM at BS=$bs; retrying with BS=$((bs/2))"; bs=$((bs/2)); [ "$bs" -ge 1 ] || die "BS too small"
    rc=0; bench_once "$mode" "$bs" || rc=$?
  fi
  [ "$rc" -eq 0 ] || die "bench failed for MODE=$mode (rc=$rc, OOM=$([ "$rc" -eq 3 ] && echo yes || echo no)); see $LOGS"
  MODE="$mode"; BS="$bs"
}
affordable_steps() {  # steps (multiple of 1000) the TOTAL_BUDGET affords at SPS for the whole plan
  awk -v b="$TOTAL_BUDGET" -v r="$RATE" -v sps="$1" -v sf="$SAFETY" 'BEGIN{n=int(b*3600/r/(sps*sf)/1000)*1000; print n}'
}
project() {  # project MODE BS SPS [PEAK]
  local m="$1" b="$2" s="$3" pk="${4:-?}" n start="${RES_START:-0}"
  printf '\nProjection MODE=%s BS=%s at %.3f s/step (peak VRAM %s MiB), RATE=$%s/h, from step %s:\n' "$m" "$b" "$s" "$pk" "$RATE" "$start"
  printf '  %-26s %-9s %-9s\n' target hours USD
  for n in "$STOP_AT" "$TOTAL"; do
    awk -v n="$n" -v st="$start" -v s="$s" -v r="$RATE" -v lab="$([ "$n" = "$STOP_AT" ] && echo "STOP_AT (this session)" || echo "TOTAL_STEPS (whole plan)")" \
      'BEGIN{h=(n-st)*s/3600; printf "  %-6d %-19s %-9.2f %-9.2f\n", n, lab, h, h*r}'
  done
}
cmd_bench() {
  [ -f "$STATE/setup_ok" ] || die "run setup first"
  say "BENCH"
  resume_probe
  local mode bs mem; mem="$(gpu_mem_mib)"; mem="${mem:-0}"
  if [ "$RES" = 1 ]; then
    mode="$RES_MODE"; bs="${BS_ENV:-$RES_BS}"; TOTAL="$RES_TOTAL"; RES_START="$(ckpt_step "$RES_LAST")"
    info "resuming a run (step $RES_START of $TOTAL): MODE=$mode locked by its optimizer state"
  else
    TOTAL="$TOTAL_STEPS"; RES_START=0
    mode="${FORCE_MODE:-${MODE_ENV:-$([ "$mem" -ge $((70*1024)) ] && echo full || echo expert)}}"; bs="${BS_ENV:-32}"
  fi
  info "GPU memory ${mem} MiB -> MODE=$mode BS=$bs  (TOTAL_STEPS=$TOTAL STOP_AT=$STOP_AT)"
  bench_mode "$mode" "$bs"; project "$MODE" "$BS" "$SPS" "${PEAK_MIB:-?}"
  if [ "$RES" = 0 ] && [ "$MODE" = full ] && [ "${FORCE_MODE:-}" != full ]; then
    local aff; aff="$(affordable_steps "$SPS")"
    printf '\nfull mode: TOTAL_BUDGET $%s affords %s of the %s plan steps.\n' "$TOTAL_BUDGET" "$aff" "$TOTAL"
    if [ "$aff" -lt "$TOTAL" ]; then
      local fsps="$SPS" fbs="$BS"
      warn "full mode cannot afford TOTAL_STEPS=$TOTAL within TOTAL_BUDGET=\$$TOTAL_BUDGET: switching to expert mode, re-benching (FORCE_MODE=full prevents this)"
      bench_mode expert "${BS_ENV:-32}"; project "$MODE" "$BS" "$SPS" "${PEAK_MIB:-?}"
      printf '\nCOMPARISON (full BS=%s %.3f s/step) vs (expert BS=%s %.3f s/step): full needs $%.2f for %s steps, expert $%.2f (TOTAL_BUDGET $%s)\n' \
        "$fbs" "$fsps" "$BS" "$SPS" "$(awk -v n="$TOTAL" -v s="$fsps" -v r="$RATE" 'BEGIN{print n*s/3600*r}')" "$TOTAL" \
        "$(awk -v n="$TOTAL" -v s="$SPS" -v r="$RATE" 'BEGIN{print n*s/3600*r}')" "$TOTAL_BUDGET"
    fi
  fi
  if [ "$RES" = 0 ]; then
    local aff2; aff2="$(affordable_steps "$SPS")"
    [ "$aff2" -ge 5000 ] || die "TOTAL_BUDGET \$$TOTAL_BUDGET affords only $aff2 steps (<5000) in MODE=$MODE at $SPS s/step, RATE \$$RATE/h. Raise TOTAL_BUDGET or use a cheaper instance."
    [ "$aff2" -ge "$TOTAL" ] || warn "TOTAL_BUDGET affords only $aff2 of TOTAL_STEPS=$TOTAL: the LR schedule will not finish unless you add budget. (Set TOTAL_STEPS=$aff2 on the first session to fit.)"
  fi
  printf 'MODE=%s\nBS=%s\nSPS=%s\nPEAK_MIB=%s\n' "$MODE" "$BS" "$SPS" "${PEAK_MIB:-}" > "$STATE/bench.env"
  local sess; sess="$(awk -v b="$BUDGET" -v rs="$RESERVE" 'BEGIN{print b-rs}')"
  info "this session may spend up to \$$sess on training (BUDGET \$$BUDGET - RESERVE \$$RESERVE); spent so far \$$(spent_usd)"
  billing_note
}

# ------------------------------------------------------------------ HF checkpoint sync
write_helpers() {  # python helper used for push/pull of checkpoints
  mkdir -p "$WORK/bin"
  cat > "$WORK/bin/hf_ckpt.py" <<'PYEOF'
import os, re, shutil, sys
from huggingface_hub import HfApi, snapshot_download
from huggingface_hub.utils import RepositoryNotFoundError
DROP = "model.paligemma_with_expert.gemma_expert.lm_head.weight"

def trim(src, dst):
    from safetensors import safe_open
    from safetensors.torch import save_file
    os.makedirs(dst, exist_ok=True)
    for f in os.listdir(src):
        if f != "model.safetensors": shutil.copy2(os.path.join(src, f), os.path.join(dst, f))
    with safe_open(os.path.join(src, "model.safetensors"), "pt") as f:
        meta = f.metadata(); keys = list(f.keys())
        if DROP in keys:
            t = {k: f.get_tensor(k).contiguous() for k in keys if k != DROP}
            save_file(t, os.path.join(dst, "model.safetensors"), metadata=meta)
        else:
            shutil.copy2(os.path.join(src, "model.safetensors"), os.path.join(dst, "model.safetensors"))

def retry(fn, what, tries=5):   # dropped connections / network changes: retry with backoff (uploads are resumable)
    import time
    for i in range(tries):
        try: return fn()
        except RepositoryNotFoundError: raise
        except Exception as e:
            if i == tries - 1: raise
            w = min(15 * 2 ** i, 240); print(f"[retry] {what} failed ({type(e).__name__}: {str(e)[:120]}); retry {i+1}/{tries-1} in {w}s", flush=True); time.sleep(w)

def steps_in(files, sub):
    return sorted({int(m.group(1)) for f in files for m in [re.match(r"^step_(\d+)/" + sub, f)] if m})

cmd = sys.argv[1]; api = HfApi()
FAKE = os.environ.get("HF_CKPT_FAKE_REMOTE")   # test override: a local directory acts as the remote repo
if FAKE and cmd == "push":
    repo, step, ck, stage, keep = sys.argv[2], int(sys.argv[3]), sys.argv[4], sys.argv[5], int(sys.argv[6])
    d = os.path.join(FAKE, f"step_{step}"); shutil.rmtree(d, ignore_errors=True)
    trim(os.path.join(ck, "pretrained_model"), os.path.join(d, "pretrained_model"))
    shutil.copytree(os.path.join(ck, "training_state"), os.path.join(d, "training_state"))
    done = sorted(int(x[5:]) for x in os.listdir(FAKE) if x.startswith("step_") and os.path.isdir(os.path.join(FAKE, x, "training_state")))
    for sx in done[:-keep]:
        shutil.rmtree(os.path.join(FAKE, f"step_{sx}", "training_state")); print("deleted old training_state of step", sx)
    print("pushed step", step)
elif FAKE and cmd == "pull":
    repo, dest = sys.argv[2], sys.argv[3]
    ok = sorted(int(x[5:]) for x in os.listdir(FAKE) if x.startswith("step_") and
                os.path.exists(os.path.join(FAKE, x, "training_state", "training_step.json")) and
                os.path.exists(os.path.join(FAKE, x, "pretrained_model", "model.safetensors"))) if os.path.isdir(FAKE) else []
    if not ok: sys.exit(3)
    n = ok[-1]; d = os.path.join(dest, f"{n:06d}"); os.makedirs(d, exist_ok=True)
    for sub in ("pretrained_model", "training_state"):
        shutil.copytree(os.path.join(FAKE, f"step_{n}", sub), os.path.join(d, sub), dirs_exist_ok=True)
    print(n)
elif cmd == "push":                                  # push REPO STEP CKPT_DIR STAGE_DIR KEEP
    repo, step, ck, stage, keep = sys.argv[2], int(sys.argv[3]), sys.argv[4], sys.argv[5], int(sys.argv[6])
    api.create_repo(repo, private=True, exist_ok=True)
    mark = os.path.join(stage, ".trimmed")
    if not os.path.exists(mark):               # reuse a finished staging copy when retrying
        shutil.rmtree(stage, ignore_errors=True)
        trim(os.path.join(ck, "pretrained_model"), os.path.join(stage, "pretrained_model")); open(mark, "w").close()
    retry(lambda: api.upload_folder(repo_id=repo, folder_path=os.path.join(stage, "pretrained_model"),
          path_in_repo=f"step_{step}/pretrained_model", commit_message=f"step {step}: trimmed pretrained_model"), "upload pretrained_model")
    retry(lambda: api.upload_folder(repo_id=repo, folder_path=os.path.join(ck, "training_state"),
          path_in_repo=f"step_{step}/training_state", commit_message=f"step {step}: training_state"), "upload training_state")
    shutil.rmtree(stage, ignore_errors=True)
    files = retry(lambda: api.list_repo_files(repo), "list files")
    ts = steps_in(files, "training_state/")
    for s in ts[:-keep] if keep > 0 else ts:
        retry(lambda: api.delete_folder(path_in_repo=f"step_{s}/training_state", repo_id=repo, commit_message=f"drop old training_state step {s}"), "delete old state")
        print("deleted old training_state of step", s)
    print("pushed step", step)
elif cmd == "pull":                                # pull REPO DEST_CHECKPOINTS_DIR TMP
    repo, dest, tmp = sys.argv[2:5]
    try: files = retry(lambda: api.list_repo_files(repo), "list files", 3)
    except RepositoryNotFoundError: sys.exit(3)
    ok = sorted(set(steps_in(files, "training_state/training_step.json")) & set(steps_in(files, "pretrained_model/model.safetensors")))
    if not ok: sys.exit(3)
    n = ok[-1]; shutil.rmtree(tmp, ignore_errors=True)
    retry(lambda: snapshot_download(repo_id=repo, allow_patterns=[f"step_{n}/*"], local_dir=tmp), "download")
    d = os.path.join(dest, f"{n:06d}"); os.makedirs(d, exist_ok=True)
    for sub in ("pretrained_model", "training_state"):
        if os.path.exists(os.path.join(d, sub)): shutil.rmtree(os.path.join(d, sub))
        shutil.move(os.path.join(tmp, f"step_{n}", sub), os.path.join(d, sub))
    shutil.rmtree(tmp, ignore_errors=True)
    print(n)

PYEOF
}
sync_enabled() { [ -n "$HF_CKPT_REPO" ] && [ -n "${HF_TOKEN:-}" ]; }
pull_remote() {  # fetch the newest resumable checkpoint from HF_CKPT_REPO into $OUT/checkpoints
  write_helpers; mkdir -p "$OUT/checkpoints"
  local rc=0 n
  n="$(env -u HF_HUB_OFFLINE "$PY" "$WORK/bin/hf_ckpt.py" pull "$HF_CKPT_REPO" "$OUT/checkpoints" "$WORK/pull_tmp" 2>"$LOGS/pull.err")" || rc=$?
  if [ "$rc" -eq 3 ]; then info "no checkpoint on HF repo $HF_CKPT_REPO: fresh start"; rmdir "$OUT/checkpoints" 2>/dev/null || true; return 0; fi
  [ "$rc" -eq 0 ] || { tail -n 5 "$LOGS/pull.err" >&2; die "could not read $HF_CKPT_REPO (token/network?). Fix it, or set HF_CKPT_REPO= to start fresh."; }
  ln -sfn "$(printf '%06d' "$n")" "$OUT/checkpoints/last"; sput "uploaded_$n" 1
  info "pulled step $n from $HF_CKPT_REPO into $OUT/checkpoints/$(printf '%06d' "$n")"
}
resume_probe() {  # sets RES, RES_LAST, RES_TOTAL, RES_MODE, RES_BS (pulls from HF if nothing local)
  RES=0; local last; last="$(latest_ckpt)"
  if [ -z "$last" ] && sync_enabled; then pull_remote; last="$(latest_ckpt)"; fi
  [ -n "$last" ] || return 0
  RES=1; RES_LAST="$last"
  read -r RES_TOTAL RES_MODE RES_BS < <("$PY" -c "
import json,sys; c=json.load(open(sys.argv[1]))
print(c['steps'], 'expert' if c['policy'].get('train_expert_only') else 'full', c['batch_size'])" "$last/pretrained_model/train_config.json")
}
sync_once() {
  sync_enabled || return 0
  local l ln n N rc
  [ -L "$OUT/checkpoints/last" ] || return 0
  l="$(basename "$(readlink -f "$OUT/checkpoints/last")")"; ln=$((10#$l)); write_helpers
  for n in $(ckpt_nums); do
    N=$((10#$n)); [ "$N" -le "$ln" ] || continue; [ -f "$STATE/uploaded_$N" ] && continue
    echo "[sync] uploading step $N to $HF_CKPT_REPO"; rc=0
    local t0 up; t0="$(now)"
    env -u HF_HUB_OFFLINE timeout -k 30 "$UPLOAD_TIMEOUT" "$PY" "$WORK/bin/hf_ckpt.py" push "$HF_CKPT_REPO" "$N" "$OUT/checkpoints/$n" "$WORK/stage/step_$N" 2 >> "$LOGS/sync.log" 2>&1 &
    up=$!
    while kill -0 "$up" 2>/dev/null; do sleep 2; [ $(( ($(now)-t0) % 60 )) -lt 2 ] && echo "[sync] step $N still uploading... $(( $(now)-t0 ))s elapsed (timeout ${UPLOAD_TIMEOUT}s)"; done
    wait "$up" || rc=$?
    if [ "$rc" -eq 0 ]; then sput "uploaded_$N" 1; echo "[sync] step $N uploaded in $(( $(now)-t0 ))s"
    elif [ "$rc" -eq 124 ] || [ "$rc" -eq 137 ]; then echo "[sync] WARNING: upload of step $N TIMED OUT after ${UPLOAD_TIMEOUT}s; NOT on HF yet (retry: bash $SELF package/train, or copy by scp)"
    else echo "[sync] upload of step $N FAILED (rc=$rc), see $LOGS/sync.log; will retry"; fi
  done
}
prune_once() {  # keep newest 2 numbered checkpoint dirs + `last` target; never delete one that is not yet uploaded
  local d="$OUT/checkpoints" keep n lastb
  [ -d "$d" ] || return 0
  lastb=""; [ -L "$d/last" ] && lastb="$(basename "$(readlink -f "$d/last")")"
  keep="$(ckpt_nums | sort -rn | head -2)"
  for n in $(ckpt_nums); do
    [[ "$n" =~ ^[0-9]+$ ]] || continue
    if echo "$keep" | grep -qx "$n" || [ "$n" = "$lastb" ]; then continue; fi
    if sync_enabled && [ ! -f "$STATE/uploaded_$((10#$n))" ]; then continue; fi
    echo "[pruner] removing old checkpoint $d/$n"; rm -rf "${d:?}/$n"
  done
}
housekeeper() {  # background loop: sync new checkpoints to HF, prune old ones
  set +e
  while [ ! -f "$STATE/hk_stop" ]; do
    sync_once; prune_once
    for _ in $(seq 1 "$PRUNE_INTERVAL"); do [ -f "$STATE/hk_stop" ] && break; sleep 1; done
  done
}

# ------------------------------------------------------------------ train (launcher)
cmd_train() {
  [ -f "$STATE/setup_ok" ] || die "run setup first"
  local rp; rp="$(sget runner.pid)"
  if is_runner "$rp"; then die "a runner is already active (PID $rp). Use: bash $0 status"; fi
  resume_probe
  [ -f "$STATE/bench.env" ] || cmd_bench
  bench_env_load
  local mode="$MODE" bs="${BS_ENV:-$BS}" total start steps_arg
  if [ "$RES" = 1 ]; then
    total="$RES_TOTAL"; start="$(ckpt_step "$RES_LAST")"; mode="$RES_MODE"; [ -n "${BS_ENV:-}" ] || bs="$RES_BS"
    [ "$mode" = "$MODE" ] || warn "bench ran in MODE=$MODE but the checkpoint is $mode: using $mode (run bench again for accurate timing)"
    [ "$total" = "$TOTAL_STEPS" ] || [ -z "${TOTAL_STEPS_SET:-}" ] || warn "TOTAL_STEPS=$TOTAL_STEPS ignored: the run's LR schedule uses $total"
    if [ "$start" -ge "$total" ]; then info "training already finished (step $start >= $total)."; cmd_package; return; fi
    info "RESUME from $RES_LAST (step $start of $total; schedule read from its train_config.json)"
  else
    total="$TOTAL_STEPS"; start=0
  fi
  # validate session plan
  [ "$((STOP_AT % SAVE_FREQ))" -eq 0 ] || die "SAVE_FREQ ($SAVE_FREQ) must divide STOP_AT ($STOP_AT)"
  [ "$STOP_AT" -le "$total" ] || die "STOP_AT ($STOP_AT) exceeds TOTAL_STEPS ($total)"
  [ "$STOP_AT" -gt "$start" ] || die "already at step $start >= STOP_AT=$STOP_AT: set a larger STOP_AT (next multiple of $SAVE_FREQ)"
  local rem need cap; rem="$(remaining_train_s)"
  need="$(awk -v a="$STOP_AT" -v s="$start" -v p="$SPS" -v f="$SAFETY" 'BEGIN{printf "%d",(a-s)*p*f}')"
  printf 'Session plan: step %s -> %s (%s steps) needs ~%ss = %.2f h = $%.2f; training cap now %ss (BUDGET $%s - RESERVE $%s - spent $%s)\n' \
    "$start" "$STOP_AT" "$((STOP_AT-start))" "$need" "$(awk -v n="$need" 'BEGIN{print n/3600}')" "$(awk -v n="$need" -v r="$RATE" 'BEGIN{print n/3600*r}')" "$rem" "$BUDGET" "$RESERVE" "$(spent_usd)"
  if [ "$need" -gt "$rem" ]; then
    cap="$(awk -v r="$rem" -v s="$start" -v p="$SPS" -v f="$SAFETY" -v k="$SAVE_FREQ" 'BEGIN{n=int(r/(p*f)/k)*k+s; print n}')"
    [ "$cap" -gt "$start" ] || die "this session's budget cannot afford even $SAVE_FREQ steps. Raise BUDGET or lower RESERVE."
    die "reaching STOP_AT=$STOP_AT would exceed this session's BUDGET-RESERVE. Suggested: STOP_AT=$cap (rerun with STOP_AT=$cap), or raise BUDGET."
  fi
  # disk check: 3 checkpoints (2 kept + 1 being written) + a staging copy of the trimmed model
  local est fg need_gb
  if [ "$mode" = full ]; then est=40; else est=12; fi
  need_gb=$((est*3+8+5)); fg="$(free_gb "$WORK")"
  info "free disk ${fg} GB; need ~${need_gb} GB (3 checkpoints at ~${est} GB + staging), MODE=$mode"
  [ "${fg:-0}" -ge "$need_gb" ] || die "not enough disk: ${fg} GB free, need ${need_gb} GB. Free space, or use MODE=expert."
  sync_enabled || warn "NO checkpoint sync (HF_CKPT_REPO='$HF_CKPT_REPO', token $([ -n "${HF_TOKEN:-}" ] && echo set || echo MISSING)): checkpoints will exist ONLY on this instance. Copy them before you delete it!"
  if [ "$RES" = 0 ] && [ -d "$OUT" ]; then case "$OUT" in "$WORK"/out/*) rm -rf "$OUT";; esac; fi
  rm -rf "$WORK/stage"; rm -f "$STATE/train_exit" "$STATE/done" "$STATE/hk_stop" "$STATE/stopped_at_stop_at"
  sput steps "$total"; sput stop_at "$STOP_AT"; sput base_step "$start"; sput mode_used "$mode"; sput bs_used "$bs"
  { printf 'RESUME=%s\nRUN_MODE=%s\nRUN_BS=%s\nRUN_STEPS=%s\nRUN_STOP=%s\nRUN_LAST=%q\nRUN_BS_SET=%s\n' "$RES" "$mode" "$bs" "$total" "$STOP_AT" "${RES_LAST:-}" "${BS_ENV:+1}"; } > "$STATE/runner.env"
  info "launching detached runner: MODE=$mode BS=$bs TOTAL_STEPS=$total STOP_AT=$STOP_AT save_freq=$SAVE_FREQ, hard time cap ${rem}s (~$(awk -v s="$rem" 'BEGIN{printf "%.2f",s/3600}') h)"
  setsid nohup bash "$SELF" _runner >> "$LOGS/runner.log" 2>&1 < /dev/null &
  sleep 3
  info "runner PID: $(sget runner.pid)   logs: $LOGS/train.log , $LOGS/runner.log , $LOGS/sync.log"
  info "check progress with: bash $SELF status"
  billing_note
}

# ------------------------------------------------------------------ runner (detached; hidden subcommand)
stop_ready() {  # the STOP_AT checkpoint exists and (if syncing) is uploaded
  if sync_enabled; then [ -f "$STATE/uploaded_$RUN_STOP" ]
  else local l; l="$(latest_ckpt)"; [ -n "$l" ] && [ "$(ckpt_step "$l")" -ge "$RUN_STOP" ]; fi
}
cmd_runner() {
  read_state_ro
  . "$STATE/runner.env"
  echo $$ > "$STATE/runner.pid"
  train_env
  local args rc=0 rem hp tp
  rm -f "$STATE/hk_stop"
  housekeeper & hp=$!; echo "$hp" > "$STATE/pruner.pid"
  info "runner $$ started, housekeeper (sync+pruner) PID $hp"
  rem="$(remaining_train_s)"
  if [ "$RESUME" = 1 ]; then
    args=( "--config_path=$RUN_LAST/pretrained_model/train_config.json" --resume=true "--output_dir=$OUT"
           "--dataset.root=$DS_ROOT" "--save_freq=$SAVE_FREQ" --log_freq=50 "--num_workers=$(nworkers)" )
    [ -z "$RUN_BS_SET" ] || args+=( "--batch_size=$RUN_BS" )
  else
    build_args "$RUN_MODE" "$RUN_BS" "$RUN_STEPS"
    args=( "${TARGS[@]}" --save_freq="$SAVE_FREQ" --log_freq=50 "--output_dir=$OUT" --job_name=pi05_toyblocks )
  fi
  info "training (cap ${rem}s, stop at step $RUN_STOP)"
  timeout -k 60 "$rem" "$VENV/bin/lerobot-train" "${args[@]}" >> "$LOGS/train.log" 2>&1 &
  tp=$!; echo "$tp" > "$STATE/train.pid"
  local wn=0 lw
  while kill -0 "$tp" 2>/dev/null; do
    lw="$(latest_ckpt)"
    if [ "$RUN_STOP" -lt "$RUN_STEPS" ] && [ -n "$lw" ] && [ "$(ckpt_step "$lw")" -ge "$RUN_STOP" ] && ! stop_ready; then
      wn=$((wn+1)); [ $((wn % 12)) -ne 1 ] || info "STOP_AT checkpoint $RUN_STOP saved; waiting for its upload to HF to finish (see $LOGS/sync.log; timeout ${UPLOAD_TIMEOUT}s per step)"
    fi
    if [ "$RUN_STOP" -lt "$RUN_STEPS" ] && stop_ready; then
      info "STOP_AT=$RUN_STOP checkpoint saved$(sync_enabled && echo ' and uploaded'): stopping training PID $tp"
      touch "$STATE/stopped_at_stop_at"; kill -TERM "$tp" 2>/dev/null || true; break
    fi
    sleep 5
  done
  wait "$tp" || rc=$?
  rm -f "$STATE/train.pid"; echo "$rc" > "$STATE/train_exit"
  if [ -f "$STATE/stopped_at_stop_at" ]; then info "session stop at STOP_AT reached (training stopped cleanly)"
  else case "$rc" in 0) info "training finished OK";; 124|137) warn "HARD TIME CAP reached: training was stopped to protect the budget";; *) warn "lerobot-train exited with rc=$rc";; esac; fi
  touch "$STATE/hk_stop"; wait "$hp" 2>/dev/null || true; rm -f "$STATE/pruner.pid"
  info "final sync: waiting for the newest checkpoint upload to finish (progress in $LOGS/sync.log)"; sync_once || true; prune_once || true
  local l s; l="$(latest_ckpt)"; s="$([ -n "$l" ] && ckpt_step "$l" || echo 0)"
  if [ -z "$l" ]; then warn "no checkpoint was produced (see $LOGS/train.log)"; session_banner 0
  elif [ "$AUTO_PACKAGE" = 1 ] && { [ "$s" -ge "$RUN_STEPS" ] || [ "${FORCE_PACKAGE:-0}" = 1 ]; }; then cmd_package || { warn "package failed; run: bash $SELF package"; session_banner "$s"; }
  else session_banner "$s"; fi
  rm -f "$STATE/runner.pid"
}

cmd_stop() {
  local rp pp tp; rp="$(sget runner.pid)"; pp="$(sget pruner.pid)"; tp="$(sget train.pid)"
  if is_runner "$rp"; then
    info "stopping runner process group $rp"; kill -TERM -- "-$rp" 2>/dev/null || kill -TERM "$rp" || true
    for _ in $(seq 1 30); do kill -0 "$rp" 2>/dev/null || break; sleep 1; done
    kill -0 "$rp" 2>/dev/null && { warn "runner still alive; SIGKILL to its group"; kill -KILL -- "-$rp" 2>/dev/null || true; }
  else info "no active runner"; fi
  [ -n "$tp" ] && kill -0 "$tp" 2>/dev/null && { kill -TERM -- "-$tp" 2>/dev/null || kill -TERM "$tp" 2>/dev/null || true; }   # `timeout` has its own process group
  rm -f "$STATE/runner.pid" "$STATE/pruner.pid" "$STATE/train.pid"
  [ -n "$pp" ] && kill -0 "$pp" 2>/dev/null && kill "$pp" 2>/dev/null || true
}

# ------------------------------------------------------------------ status
cmd_status() {
  read_state_ro
  [ -n "$RATE" ] || die "no RATE recorded yet (run: RATE=... bash $0 status)"
  local rp steps log line n tot step loss sps eta stop base last sp up
  rp="$(sget runner.pid)"; steps="$(sget steps)"; stop="$(sget stop_at)"; base="$(sget base_step)"; base="${base:-0}"; log="$LOGS/train.log"
  say "STATUS"
  printf 'runner:   %s\n' "$(is_runner "$rp" && echo "RUNNING (PID $rp)" || echo "not running")"
  [ -f "$STATE/train_exit" ] && printf 'last train exit code: %s (0=ok, 124=hard time cap; stopped_at_STOP_AT=%s)\n' "$(sget train_exit)" "$([ -f "$STATE/stopped_at_stop_at" ] && echo yes || echo no)"
  printf 'mode/bs:  %s / %s   TOTAL_STEPS: %s   STOP_AT: %s   save_freq: %s\n' "$(sget mode_used)" "$(sget bs_used)" "${steps:-?}" "${stop:-?}" "$SAVE_FREQ"
  step=0; sps=""
  if [ -f "$log" ]; then
    line="$(tail -c 6000 "$log" | tr '\r' '\n' | grep -oE '[0-9]+/[0-9]+ \[' | tail -1 || true)"
    if [ -n "$line" ] && [ -n "$steps" ]; then n="${line%%/*}"; tot="${line#*/}"; tot="${tot% \[}"; step=$((steps - (tot - n))); fi
    local info_line; info_line="$(grep -E ' step:[0-9]+[A-Z]? .*loss:' "$log" | tail -1 || true)"
    if [ -n "$info_line" ]; then
      loss="$(echo "$info_line" | sed -n 's/.*loss:\([0-9.eE+-]*\).*/\1/p')"
      sps="$(echo "$info_line" | awk '{u=0;d=0; for(i=1;i<=NF;i++){if($i~/^updt_s:/){sub("updt_s:","",$i);u=$i} if($i~/^data_s:/){sub("data_s:","",$i);d=$i}} printf "%.3f", u+d}')"
    fi
    printf 'step:     %s (cumulative across sessions) = %s from earlier sessions + %s this session   loss: %s   s/step: %s\n' "$step" "$base" "$((step-base))" "${loss:-?}" "${sps:-?}"
  else echo "no training log yet"; fi
  last="$(latest_ckpt)"; printf 'latest checkpoint: %s\n' "${last:-none}"
  printf 'checkpoints on disk: %s\n' "$(ckpt_nums | tr '\n' ' ')"
  up="$(ls "$STATE" 2>/dev/null | sed -n 's/^uploaded_//p' | sort -n | tr '\n' ' ')"; printf 'uploaded to %s: steps %s\n' "${HF_CKPT_REPO:-<none>}" "${up:-none}"
  printf 'housekeeper (sync+pruner): %s\n' "$([ -n "$(sget pruner.pid)" ] && kill -0 "$(sget pruner.pid)" 2>/dev/null && echo "running (PID $(sget pruner.pid))" || echo "not running")"
  sp="$(spent_usd)"
  printf 'THIS SESSION spent so far (script clock): $%s of $%s BUDGET  (elapsed %s s, RATE $%s/h)\n' "$sp" "$BUDGET" "$(elapsed_s)" "$RATE"
  if [ -n "$sps" ] && [ -n "$stop" ] && [ "$step" -gt 0 ]; then
    eta="$(awk -v s="$stop" -v c="$step" -v p="$sps" 'BEGIN{r=(s-c)*p; if(r<0)r=0; printf "%d", r}')"
    printf 'ETA to STOP_AT=%s: %ss (~%.2f h)   projected session spend at STOP_AT: $%.2f (+ upload/package, reserve $%s)\n' "$stop" "$eta" \
      "$(awk -v e="$eta" 'BEGIN{print e/3600}')" "$(awk -v sp="$sp" -v e="$eta" -v r="$RATE" 'BEGIN{print sp+e/3600*r}')" "$RESERVE"
  fi
  printf 'hard cap: training is killed when session spend reaches $%s (BUDGET-RESERVE)\n' "$(awk -v b="$BUDGET" -v r="$RESERVE" 'BEGIN{print b-r}')"
  [ -f "$LOGS/package.log" ] && { echo "--- package.log (tail) ---"; tail -n 4 "$LOGS/package.log"; }
  [ -f "$STATE/done" ] && banner_msg
  billing_note
}

# ------------------------------------------------------------------ package
banner() {  # banner "line" ...
  printf '\n\033[1;41;97m'
  printf '################################################################\n'
  printf '##   DONE - STOP/DELETE THE INSTANCE NOW to stop billing      ##\n'
  printf '################################################################'
  printf '\033[0m\n'
}
banner_msg() {  # prints banner + what was reached / where it lives (reads state)
  local s; s="$(sget reached_step)"
  banner
  printf 'Reached step %s of TOTAL_STEPS=%s (this session STOP_AT=%s).\n' "${s:-?}" "$(sget steps)" "$(sget stop_at)"
  if [ -n "$(sget "uploaded_${s:-x}")" ]; then printf 'Checkpoint UPLOADED: https://huggingface.co/%s/tree/main/step_%s  (trimmed pretrained_model + resumable training_state)\n' "$HF_CKPT_REPO" "$s"
  else printf '\033[1;33mWARNING: step %s is NOT on HF. Copy it before deleting: scp -r <instance>:%s/checkpoints/ .\033[0m\n' "${s:-?}" "$OUT"; fi
  [ -f "$STATE/final_uploaded" ] && printf 'Final model UPLOADED to https://huggingface.co/%s ; zip: %s\n' "$HF_UPLOAD_REPO" "$WORK/PRETRAINED_MODEL.zip"
  [ -f "$WORK/PRETRAINED_MODEL.zip" ] && printf 'Final zip on this instance: %s (copy it out if the upload failed)\n' "$WORK/PRETRAINED_MODEL.zip"
  [ "$s" -ge "$(sget steps)" ] 2>/dev/null || printf 'Next session: new instance, then  RATE=<rate> STOP_AT=<next multiple of %s> bash %s all  (resumes from %s)\n' "$SAVE_FREQ" "$(basename "$SELF")" "$HF_CKPT_REPO"
  printf 'Providers like Lambda cannot "stop" instances, only terminate them: that is why the state lives on Hugging Face.\n'
  printf '\033[1m>>> STOP/DELETE THE INSTANCE NOW <<<\033[0m\n'
}
session_banner() {  # session_banner STEP
  sput reached_step "$1"; sput done 1; banner_msg; billing_note
}
cmd_package() {
  say "PACKAGE"
  local last pm final zip rc=0
  last="$(latest_ckpt)"; [ -n "$last" ] || { warn "no checkpoint under $OUT/checkpoints"; return 1; }
  pm="$last/pretrained_model"; final="$WORK/final/pretrained_model"; zip="$WORK/PRETRAINED_MODEL.zip"
  info "source checkpoint: $last (step $(ckpt_step "$last"))"
  rm -rf "$WORK/final"; mkdir -p "$final"
  set +e
  "$PY" - "$pm" "$final" "$zip" <<'EOF' 2>&1 | tee -a "$LOGS/package.log"
import glob, hashlib, os, shutil, sys, zipfile
from safetensors import safe_open
from safetensors.torch import save_file
src, dst, zp = sys.argv[1:4]
DROP = "model.paligemma_with_expert.gemma_expert.lm_head.weight"
for f in os.listdir(src):
    if f != "model.safetensors": shutil.copy2(os.path.join(src, f), os.path.join(dst, f))
tensors = {}
with safe_open(os.path.join(src, "model.safetensors"), "pt") as f:
    meta = f.metadata(); keys = list(f.keys())
    if DROP in keys:
        for k in keys:
            if k != DROP: tensors[k] = f.get_tensor(k).contiguous()
        save_file(tensors, os.path.join(dst, "model.safetensors"), metadata=meta)
        print(f"dropped {DROP}; kept {len(tensors)}/{len(keys)} tensors; metadata={meta}")
    else:
        shutil.copy2(os.path.join(src, "model.safetensors"), os.path.join(dst, "model.safetensors"))
        print("lm_head already absent; copied model.safetensors as is")
del tensors
norm = sorted(glob.glob(os.path.join(dst, "policy_preprocessor_step_*_normalizer_processor.safetensors")))
assert len(norm) == 1, f"expected exactly one normalizer file, got {norm}"
order = ["config.json", "model.safetensors", "policy_postprocessor.json",
         "policy_postprocessor_step_0_unnormalizer_processor.safetensors", "policy_preprocessor.json",
         os.path.basename(norm[0]), "train_config.json"]
have = sorted(os.listdir(dst))
assert have == sorted(order), f"folder content mismatch.\n have: {have}\n want: {sorted(order)}"
if os.path.exists(zp): os.remove(zp)
with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
    for n in order:
        z.write(os.path.join(dst, n), n); print("zipped", n, flush=True)
size = os.path.getsize(zp)
print(f"zip size {size} bytes ({size/1e9:.2f} GB)")
assert size < 6e9, f"zip too large: {size} >= 6e9"
with zipfile.ZipFile(zp) as z:
    assert z.testzip() is None, "zip integrity test failed"
    names = z.namelist(); assert names == order and all("/" not in n for n in names), names
    print("zip test OK; 7 files at top level:", names)
h = hashlib.sha256()
with open(os.path.join(dst, "model.safetensors"), "rb") as f:
    for b in iter(lambda: f.read(1 << 24), b""): h.update(b)
print("sha256(model.safetensors) =", h.hexdigest())
EOF
  local prc="${PIPESTATUS[0]}"; set -e
  [ "$prc" -eq 0 ] || { warn "packaging failed (see $LOGS/package.log)"; return 1; }
  command -v unzip >/dev/null && { unzip -tq "$zip" | tail -1; }
  sput packaged_from "$last"
  info "ZIP READY: $zip  ($(du -h "$zip" | cut -f1))   trimmed folder: $final"
  info "download it with e.g.:  scp <instance>:$zip .   (or: brev copy <instance>:$zip .)"
  if [ -n "$HF_UPLOAD_REPO" ]; then
    say "UPLOAD to $HF_UPLOAD_REPO (private)"
    if [ -z "${HF_TOKEN:-}" ]; then warn "no HF_TOKEN in this environment; skipping upload"; rc=1
    else
      ( unset HF_HUB_OFFLINE
        "$VENV/bin/hf" repo create "$HF_UPLOAD_REPO" --repo-type model --private --exist-ok >/dev/null &&
        "$VENV/bin/hf" upload "$HF_UPLOAD_REPO" "$final" . --repo-type model --commit-message "pi05 toyblocks_r8 step $(ckpt_step "$last")" ) \
        > "$LOGS/upload.log" 2>&1 || rc=$?
      if [ "$rc" -eq 0 ]; then info "uploaded to https://huggingface.co/$HF_UPLOAD_REPO"
      else warn "upload failed (read-only token or network?). See $LOGS/upload.log. Fetch the files yourself:"; tail -n 3 "$LOGS/upload.log" >&2 || true; fi
    fi
    [ "$rc" -eq 0 ] || warn "COPY IT MANUALLY BEFORE DELETING THE INSTANCE: scp <instance>:$zip .   (or: brev copy <instance>:$zip .)"
  fi
  [ "$rc" -eq 0 ] && [ -n "$HF_UPLOAD_REPO" ] && sput final_uploaded 1
  session_banner "$(ckpt_step "$last")"
}

# ------------------------------------------------------------------ dispatch
CMD="${1:-help}"
case "$CMD" in
  help|-h|--help) usage; exit 0;;
  status) cmd_status; exit 0;;
  stop) cmd_stop; exit 0;;
  _runner) cmd_runner; exit 0;;
esac
# remember explicit overrides before init_state/bench (bench may switch mode)
[ -z "${MODE:-}" ] || MODE_ENV="$MODE"
[ -z "${BS:-}" ] || BS_ENV="$BS"
case "${FORCE_MODE:-}" in ""|full|expert) ;; *) die "FORCE_MODE must be full or expert";; esac
init_state
case "$CMD" in
  setup)   cmd_setup;;
  bench)   cmd_bench;;
  train)   need_token optional; cmd_train;;
  package) need_token optional; cmd_package;;
  all)
    need_token required
    say "ALL: detaching setup -> bench -> train (safe to close this terminal); log: $LOGS/all.log"
    billing_note
    : > "$LOGS/all.log"
    setsid nohup bash "$SELF" _all >> "$LOGS/all.log" 2>&1 < /dev/null &
    apid=$!; sput all.pid "$apid"
    tail -n +1 --pid="$apid" -f "$LOGS/all.log" || true
    echo; echo "Pipeline launched. Follow with: bash $SELF status"
    ;;
  _all) cmd_setup; cmd_bench; cmd_train;;
  *) usage; die "unknown subcommand '$CMD'";;
esac
