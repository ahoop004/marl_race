#!/usr/bin/env bash
# Invoke as: bash scripts/hpc/runtime.sh python <args>, ray <args>, or a tool.
set -Eeuo pipefail
repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$repo"
runtime="${MARL_RUNTIME:-auto}"
# Site setup is supplied by the submitting environment. Keep stdout clean
# for callers that capture machine-readable output.
if [[ -n "${MARL_MODULES:-}" ]]; then
  command -v module >/dev/null 2>&1 || { echo 'MARL_MODULES requires the module command' >&2; exit 2; }
  read -ra modules <<< "$MARL_MODULES"
  module load "${modules[@]}" >&2
fi
crun="${CRUN:-$(command -v crun.python3 || true)}"
if [[ "$runtime" == auto ]]; then
  if [[ -n "${MARL_SIF:-}" ]]; then runtime=apptainer
  elif [[ -n "$crun" ]]; then runtime=crun
  else runtime=native
  fi
fi
case "$runtime" in
  native|crun|apptainer) ;;
  *) echo "Unknown MARL_RUNTIME: $runtime (choose native, crun, or apptainer)" >&2; exit 2;;
esac
if [[ "${1:-}" == --resolve ]]; then
  printf '%s\n' "$runtime"
  exit 0
fi
export MARL_RUNTIME="$runtime"
export OMP_NUM_THREADS="${MARL_THREADS:-1}" MKL_NUM_THREADS="${MARL_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${MARL_THREADS:-1}" NUMBA_NUM_THREADS="${MARL_THREADS:-1}"
export NUMEXPR_NUM_THREADS="${MARL_THREADS:-1}" BLIS_NUM_THREADS="${MARL_THREADS:-1}"
export PYGLET_HEADLESS=true PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
export RAY_DISABLE_USAGE_STATS=1
scratch="${MARL_SCRATCH:-/tmp/mr-$(id -u)-${SLURM_JOB_ID:-local}${SLURM_RESTART_COUNT:+-$SLURM_RESTART_COUNT}}"
[[ "$scratch" == /* ]] || { echo 'MARL_SCRATCH must be absolute and node-local' >&2; exit 2; }
(umask 077; mkdir -p "$scratch"/{cache,config,numba,spill,tmp,home})
export MARL_SCRATCH="$scratch" XDG_CACHE_HOME="$scratch/cache" XDG_CONFIG_HOME="$scratch/config"
export NUMBA_CACHE_DIR="$scratch/numba" MPLCONFIGDIR="$scratch/config/matplotlib"
export TMPDIR="$scratch/tmp" RAY_TMPDIR="$scratch" WANDB_CACHE_DIR="$scratch/cache/wandb"
export TORCHINDUCTOR_CACHE_DIR="$scratch/cache/torch" TRITON_CACHE_DIR="$scratch/cache/triton"

cmd="$1"; shift
case "$runtime" in
  native)
    venv="${VENV:-${VIRTUAL_ENV:-}}"
    if [[ -z "$venv" && -x "$repo/.venv/bin/python" ]]; then venv="$repo/.venv"; fi
    if [[ "$cmd" == python && -z "$venv" ]]; then cmd=python3
    elif [[ -n "$venv" && "$cmd" == ray ]]; then
      exec "$venv/bin/python" -m ray.scripts.scripts "$@"
    elif [[ -n "$venv" && "$cmd" == python ]]; then cmd="$venv/bin/python"
    fi
    exec "$cmd" "$@"
    ;;
  crun)
    venv="${VENV:-${VIRTUAL_ENV:-$repo/.venv}}"
    if [[ -n "$crun" ]]; then crun="$(command -v "$crun" || true)"; fi
    [[ -x "$crun" && -d "$venv" ]] || { echo "Cannot use CRUN ${crun:-unavailable} with $venv" >&2; exit 2; }
    [[ "$cmd" != python ]] || cmd=python3
    exec "$crun" -p "$venv" "$cmd" "$@"
    ;;
  apptainer)
    : "${MARL_SIF:?Set MARL_SIF to the verified SIF path}"
    apptainer="${APPTAINER:-apptainer}"
    [[ -r "$MARL_SIF" ]] || { echo "Cannot read $MARL_SIF" >&2; exit 2; }
    args=(exec --pwd /opt/marl --no-mount cwd,home --bind "$scratch:$scratch")
    if [[ -n "${CUDA_VISIBLE_DEVICES:-}${SLURM_STEP_GPUS:-}" || "${MARL_APPTAINER_NV:-0}" == 1 ]]; then args+=(--nv); fi
    if [[ "${MARL_BIND_TESTS:-0}" == 1 ]]; then
      args+=(--bind "$repo/tests:/opt/marl/tests:ro")
    fi
    for dir in maps maps_generated pretrained_models; do
      case "$dir" in
        maps) host="${MARL_MAPS:-$repo/$dir}";;
        maps_generated) host="${MARL_GENERATED_MAPS:-$repo/$dir}";;
        pretrained_models) host="${MARL_PRETRAINED:-$repo/$dir}";;
      esac
      if [[ -d "$host" ]]; then
        args+=(--bind "$host:/opt/marl/$dir:ro")
        host="$(realpath "$host")"
        args+=(--bind "$host:$host:ro")
      fi
    done
    mkdir -p "$repo/outputs"
    args+=(--bind "$repo/outputs:$repo/outputs" --bind "$repo/outputs:/opt/marl/outputs")
    IFS=: read -ra roots <<< "${MARL_SHARED_ROOTS:-}"
    for dir in "${roots[@]}"; do
      [[ "$dir" == /* && -d "$dir" ]] || { echo "Invalid shared bind: $dir" >&2; exit 2; }
      args+=(--bind "$dir:$dir")
    done
    # Image defaults must yield to Slurm's step visibility and node-local paths.
    unset PYTHONPATH PYTHONHOME
    for key in MARL_RUNTIME MARL_SCRATCH MARL_CONTAINER_DIGEST XDG_CACHE_HOME XDG_CONFIG_HOME NUMBA_CACHE_DIR \
        MPLCONFIGDIR TMPDIR RAY_TMPDIR WANDB_CACHE_DIR WANDB_DIR TORCHINDUCTOR_CACHE_DIR TRITON_CACHE_DIR \
        OMP_NUM_THREADS MKL_NUM_THREADS OPENBLAS_NUM_THREADS NUMBA_NUM_THREADS NUMEXPR_NUM_THREADS \
        BLIS_NUM_THREADS CUDA_VISIBLE_DEVICES; do
      if [[ -v "$key" ]]; then export "APPTAINERENV_${key}=${!key}"; fi
    done
    export APPTAINERENV_HOME="$scratch/home"
    exec "$apptainer" "${args[@]}" "$MARL_SIF" "$cmd" "$@"
    ;;
esac
