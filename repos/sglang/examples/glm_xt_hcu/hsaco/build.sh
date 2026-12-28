#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export HIP_VISIBLE_DEVICES=-1 ROCR_VISIBLE_DEVICES=-1 CUDA_VISIBLE_DEVICES=-1
gx=${GLMXT_SRC_DIR:?set GLMXT_SRC_DIR to sgl_amd_mono/hcu/glm_xt}
mori_dir=${MORI_LIB_DIR:?set MORI_LIB_DIR to the directory containing libmori_shmem.so}
dtk_root=${DTK_ROOT:-/opt/dtk}
out=$(mktemp ./loader.XXXXXX)
trap 'rm -f "$out"' EXIT
"$dtk_root/llvm/bin/clang++" --offload-arch=gfx938 -std=c++17 -O2 -fPIC -shared -Wl,-z,defs \
 -I"$gx/csrc" -x hip loader.hip -x none "$dtk_root/hip/lib/libamdhip64.so" \
 "$mori_dir/libmori_shmem.so" -Wl,-rpath,"$dtk_root/hip/lib" \
 -Wl,-rpath,"$mori_dir" -o "$out"
chmod 755 "$out"
mv "$out" libglmxt_candidate_v1.so
sha256sum libglmxt_candidate_v1.so
