#!/usr/bin/env bash
# GPU check for sglang-omni issue 5809 on one 80 GB H100: main, then the fix.
set -uo pipefail
exec 9>/root/check5809.lock
flock -n 9 || { echo "check5809 is already running"; exit 0; }

MAIN_SHA=e54f788
FIX_SHA=07e994d
MODEL=Qwen/Qwen3-Omni-30B-A3B-Instruct
CONFIG=examples/configs/qwen3_omni_colocated_h100_bf16.yaml
WORK=/root/check5809
# Stop on our own before 80 minutes, so the run fits a 90 minute budget.
DEADLINE=$(( $(date +%s) + 80 * 60 ))
HERE=$(cd "$(dirname "$0")" && pwd)
export HF_HOME=/root/hf
export PATH=$HOME/.local/bin:$PATH
mkdir -p "$WORK/results"
log() { echo "[$(date -u +%H:%M:%S)] $*" | tee -a "$WORK/results/steps.txt"; }

log "machine"
{ nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv; df -h /root; nproc; uname -a; } > "$WORK/results/machine.txt" 2>&1
cat "$WORK/results/machine.txt"

log "uv and source"
command -v uv > /dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
cd "$WORK"
[ -d sglang-omni ] || git clone -q https://github.com/weichaohuang1220/sglang-omni sglang-omni
cd sglang-omni
git fetch -q origin fix/qwen3-omni-reused-request-id
git fetch -q https://github.com/sgl-project/sglang-omni main
git cat-file -e "$MAIN_SHA^{commit}" && git cat-file -e "$FIX_SHA^{commit}" || { log "missing commit"; exit 1; }

log "weights download starts in the background"
nohup uvx --from "huggingface_hub[hf_xet]" hf download "$MODEL" > "$WORK/results/download.txt" 2>&1 < /dev/null &
DOWNLOAD_PID=$!

log "install"
[ -x .venv/bin/python ] || uv venv -q .venv -p 3.12
source .venv/bin/activate
if [ ! -f "$WORK/installed" ]; then
  git checkout -q "$FIX_SHA"
  uv pip install --prerelease=allow -e . > "$WORK/results/install.txt" 2>&1 || { log "install failed"; tail -20 "$WORK/results/install.txt"; exit 1; }
  touch "$WORK/installed"
fi

log "waiting for the weights"
wait "$DOWNLOAD_PID" || hf download "$MODEL" > "$WORK/results/download-retry.txt" 2>&1 || { log "download failed"; tail -20 "$WORK/results/download.txt"; exit 1; }

run_server() {
  local label=$1 sha=$2
  git checkout -q "$sha"
  log "$label: start server at $(git rev-parse --short HEAD)"
  setsid sgl-omni serve --model-path "$MODEL" --config "$CONFIG" --colocate --mps off --port 8000 \
    > "$WORK/results/server-$label.log" 2>&1 < /dev/null &
  local pid=$!
  local ready=0
  for _ in $(seq 1 120); do
    if ! kill -0 "$pid" 2> /dev/null; then log "$label: server exited"; break; fi
    if [ "$(date +%s)" -gt "$DEADLINE" ]; then log "$label: 80 minute limit reached"; break; fi
    if curl -sf http://127.0.0.1:8000/health > /dev/null; then ready=1; break; fi
    sleep 10
  done
  if [ "$ready" = 1 ]; then
    log "$label: server ready, sending requests"
    python "$HERE/check_reuse.py" 8000 2>&1 | tee "$WORK/results/result-$label.txt"
  else
    log "$label: server not ready"; tail -40 "$WORK/results/server-$label.log"
  fi
  kill -TERM -- "-$pid" 2> /dev/null
  for _ in $(seq 1 30); do kill -0 "$pid" 2> /dev/null || break; sleep 2; done
  kill -KILL -- "-$pid" 2> /dev/null
  sleep 5
  log "$label: server stopped"
}

run_server main "$MAIN_SHA"
if [ "$(date +%s)" -lt "$DEADLINE" ]; then run_server fix "$FIX_SHA"; else log "fix: skipped, 80 minute limit reached"; fi

log "unit tests on the fix, CPU only"
git checkout -q "$FIX_SHA"
CUDA_VISIBLE_DEVICES="" python -m pytest -q -p no:cacheprovider \
  tests/unit_test/scheduling/test_streaming_vocoder.py \
  tests/unit_test/qwen3_omni/test_code2wav.py \
  tests/unit_test/pipeline/test_stage_streaming.py > "$WORK/results/pytest-fix.txt" 2>&1
tail -3 "$WORK/results/pytest-fix.txt"

tar -czf /root/check5809-results.tgz -C "$WORK" results
log "done, results in /root/check5809-results.tgz"
echo "===== main ====="; cat "$WORK/results/result-main.txt" 2> /dev/null
echo "===== fix ====="; cat "$WORK/results/result-fix.txt" 2> /dev/null
