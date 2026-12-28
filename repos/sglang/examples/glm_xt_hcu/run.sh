#!/usr/bin/env bash
set -euo pipefail
rid=${1:?case id}
verb=${2:?preview|start|inspect|connect|status|reset|source|install|check|uninstall|swap-hsaco|rollback-hsaco|hsaco-status|stop}
shift 2
[[ $rid =~ ^[a-zA-Z0-9_-]{1,55}$ ]] || exit 2

dir=${RSIPOD_GLMXT_DIR:?set RSIPOD_GLMXT_DIR to the shared glm_xt_hcu directory inside the container}
rsipod_dir=${RSIPOD_DIR:?set RSIPOD_DIR to the shared rsipod checkout inside the container}
sglang_dir=${SGLANG_SRC_DIR:?set SGLANG_SRC_DIR to the SGLang checkout inside the container}
mono_repo=${MONO_REPO_DIR:?set MONO_REPO_DIR to the sgl-amd-mono checkout inside the container}
mono_deps=${MONO_DEPS:?set MONO_DEPS to the MORI dependency directory inside the container}
mono_root=${MONO_ROOT:-$(dirname "$dir")}
container=${CONTAINER:?set CONTAINER to the running container name on both hosts}
host0=${NODE0_HOST:?set NODE0_HOST to node 0 hostname or SSH alias}
host1=${NODE1_HOST:?set NODE1_HOST to node 1 hostname or SSH alias}

remote() {
  local n=$1 cmd=$2 host
  shift 2
  if (( n == 0 )); then host=$host0; else host=$host1; fi
  local py_path="$dir:$rsipod_dir/core:$rsipod_dir/repos/sglang:$mono_root:$sglang_dir/python:$mono_repo:$mono_deps"
  local -a args=(
    docker exec -w "$dir"
    -e "RSIPOD_DIR=$rsipod_dir"
    -e "RSIPOD_EXPECTED_REV=${RSIPOD_EXPECTED_REV:-}"
    -e "SGLANG_SRC_DIR=$sglang_dir"
    -e "MONO_REPO_DIR=$mono_repo"
    -e "MONO_DEPS=$mono_deps"
    -e "MONO_ROOT=$mono_root"
    -e "GLMXT_SRC_DIR=${GLMXT_SRC_DIR:-$mono_repo/sgl_amd_mono/hcu/glm_xt}"
    -e "MODEL_PATH=${MODEL_PATH:-}"
    -e "MASTER_HOST=${MASTER_HOST:-}"
    -e "NODE0_IP=${NODE0_IP:-}"
    -e "NODE1_IP=${NODE1_IP:-}"
    -e "RSI_BASE_SO=${RSI_BASE_SO:-}"
    -e "RSI_BASE_SHA256=${RSI_BASE_SHA256:-}"
    -e "RSI_HSACO_ALLOW=${RSI_HSACO_ALLOW:-}"
    -e "PREFILL=${PREFILL:-fake}"
    -e "PORT=${PORT:-30539}"
    -e "DIST_PORT=${DIST_PORT:-29909}"
    -e "GLMXT_RSIPOD_HSACO=${HSACO_HOT:-0}"
    -e "AUDIT=${AUDIT:-1}"
    -e "PYTHONPATH=$py_path"
    -e HIP_VISIBLE_DEVICES=-1
    -e ROCR_VISIBLE_DEVICES=-1
    -e CUDA_VISIBLE_DEVICES=-1
    -e HCU_ADAPTER_HOST=none
    -e SGLANG_PLUGINS=none
    "$container" python3 -B node.py "$cmd" "$rid" "$n" "$@"
  )
  if [[ $(hostname -s) == "$host" ]]; then
    "${args[@]}"
  else
    ssh -o BatchMode=yes -o ConnectTimeout=8 "$host" "$(printf '%q ' "${args[@]}")"
  fi
}

both() {
  local a b rc=0
  remote 0 "$1" & a=$!
  remote 1 "$1" & b=$!
  wait "$a" || rc=1
  wait "$b" || rc=1
  return "$rc"
}

case "$verb" in
  preview|case-ready|inspect|stop) both "$verb" ;;
  start)
    both preflight
    remote 0 init
    both case-ready
    if ! both start; then both stop; exit 1; fi
    echo "Wait for 16 registrations and /ready, then run $0 $rid connect"
    ;;
  connect|status|source|install|check|uninstall|reset|swap-hsaco|rollback-hsaco|hsaco-status)
    remote 0 "$verb" "$@"
    ;;
  *) exit 2 ;;
esac
