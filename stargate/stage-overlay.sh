#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Stage an immutable, SHA256-verified Stargate Merlin overlay tree under
# /opt/stargate/engines/merlin/3.0.2.3-9c24ea31fe/overlays/ without mutating
# the stock Merlin 3.0.2.3 release venv or source checkout.
set -euo pipefail

checkout=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
release_root=${1:-/opt/stargate/engines/merlin/3.0.2.3-9c24ea31fe}
venv="$release_root/venv"
base=cd35ee20c7fbe14e96b0e7afcd23832044b26c68

[[ -x "$venv/bin/python" ]] || { echo "Missing Merlin venv at $venv" >&2; exit 2; }
git -C "$checkout" diff --quiet HEAD -- vllm tools/merlin stargate || {
    echo "Refusing to stage dirty checkout ($checkout)" >&2
    exit 2
}

commit=$(git -C "$checkout" rev-parse HEAD)
short=$(git -C "$checkout" rev-parse --short=10 HEAD)
git -C "$checkout" merge-base --is-ancestor "$base" "$commit"

dest="$release_root/overlays/stargate-${short}"
tmp_dest="${dest}.staging.$$"
rm -rf -- "$tmp_dest"
mkdir -p -- "$tmp_dest"

cleanup() {
    rm -rf -- "$tmp_dest"
}
trap cleanup EXIT

# Copy clean package, launcher, and all model profile/template trees from HEAD
git -C "$checkout" archive "$commit" vllm tools/merlin models stargate release | tar -x -C "$tmp_dest"

# Copy prebuilt native extensions & build-time artifacts from the stock Merlin
# 3.0.2.3 source tree so PYTHONPATH="$dest" is 100% self-contained and never
# shadows compiled vLLM/FlashAttn/Inkling2 extensions.
base_vllm="$release_root/source/vllm"
[[ -d "$base_vllm" ]] || { echo "Missing base Merlin source tree at $base_vllm" >&2; exit 2; }
base_native_bins=(
    _C_stable_libtorch.abi3.so
    _moe_C_stable_libtorch.abi3.so
    cumem_allocator.abi3.so
    fs_io_C.abi3.so
    spinloop.abi3.so
    vllm-rs
    vllm_flash_attn/_vllm_fa2_C.abi3.so
    vllm_flash_attn/_vllm_fa3_C.abi3.so
)
base_extra_artifacts=(
    _version.py
    vllm_flash_attn/cute
    vllm_flash_attn/layers
    vllm_flash_attn/ops
    third_party/flashmla/flash_mla_interface.py
    third_party/fmha_sm100
    third_party/tml_fa4
    third_party/triton_kernels
)
for rel in "${base_native_bins[@]}" "${base_extra_artifacts[@]}"; do
    src="$base_vllm/$rel"
    dst="$tmp_dest/vllm/$rel"
    [[ -e "$src" ]] || { echo "Missing required base Merlin artifact: $src" >&2; exit 2; }
    mkdir -p -- "$(dirname -- "$dst")"
    cp -a -- "$src" "$dst"
done
find "$tmp_dest/vllm" -type d -name '__pycache__' -exec rm -rf {} +

# Build standalone sm_86 CUDA + Zen-3 AVX2 CPU ops directly inside the staged overlay tree
"$venv/bin/python" "$tmp_dest/vllm/stargate/build_ops.py"
[[ -f "$tmp_dest/vllm/stargate/_stargate_merlin_ops.so" ]]
[[ -f "$tmp_dest/vllm/stargate/_stargate_cpu_cold_moe.so" ]]

# Pre-promotion import smoke test (run from / so cwd never shadows PYTHONPATH="$tmp_dest")
(cd / && PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PYTHONPATH="$tmp_dest" "$venv/bin/python" - "$tmp_dest" <<'PY'
import os, sys
root = os.path.realpath(sys.argv[1])
import vllm
import vllm._C_stable_libtorch
import vllm._moe_C_stable_libtorch
import vllm.vllm_flash_attn
import vllm.stargate._stargate_merlin_ops as sg_ops
import vllm.stargate._stargate_cpu_cold_moe as cpu_ops
import vllm.stargate.abliteration
import vllm.stargate.cold_stream
import vllm.stargate.cpu_cold_moe
import vllm.stargate.lora_defaults
import vllm.stargate.pinned_arena
import vllm.models.inkling2
import vllm.model_executor.models.ricursive
import vllm.entrypoints.cli.main
vllm_file = os.path.realpath(vllm.__file__)
assert vllm_file.startswith(root + os.sep), f"vllm imported from {vllm_file}, expected under {root}"
fa_file = os.path.realpath(vllm.vllm_flash_attn.__file__)
assert fa_file.startswith(root + os.sep), f"vllm_flash_attn imported from {fa_file}, expected under {root}"
for fn in (
    "head4r_rescore_bf16",
    "nv4_ar_add_rmsnorm_qwen35",
    "nv4_ar_add_rmsnorm_std",
    "nv4_tp4_host_connect",
    "nv4_allreduce_fp32",
    "fused_add_gemma_rmsnorm_bf16",
    "fused_add_rmsnorm_bf16",
    "lora_shrink_expand_bf16",
    "gpu_suffix_override_i32",
    "cold_staging_create",
    "cold_staging_doorbell_info",
    "cold_pack_inputs",
    "cold_launch_host",
    "cold_join_and_scatter",
    "cold_launch_doorbell",
    "cold_wait_and_scatter_doorbell",
    "cold_count_all_experts",
    "zen3_to_marlin_u4",
    "rank1_abliterate_bf16",
    "alloc_pinned_exact",
    "uva_view_of_pinned",
):
    assert hasattr(sg_ops, fn), f"missing CUDA op: {fn}"
for fn in (
    "init_pool",
    "pack_layer",
    "destroy_layer",
    "unpack_experts",
    "exec_fn_ptr",
    "forward_cpu_direct",
    "pool_stats",
    "start_doorbell",
    "stop_doorbell",
    "gather_experts_to_pinned",
):
    assert hasattr(cpu_ops, fn), f"missing CPU op: {fn}"
print(f"overlay import smoke-test OK: {vllm_file}")
PY
)

printf '%s\n' "$commit" > "$tmp_dest/STARGATE-OVERLAY-COMMIT"

changed=$(git -C "$checkout" diff --name-only --diff-filter=AM "$base" "$commit" -- vllm tools/merlin stargate)
{
    printf '# Stargate Merlin 3.0.2.3 overlay %s on %s\n' "$commit" "$base"
    while IFS= read -r file; do
        [[ -f "$tmp_dest/$file" ]] || continue
        (cd -- "$tmp_dest" && sha256sum -- "$file")
    done <<< "$changed"
    (cd -- "$tmp_dest" && sha256sum -- "vllm/stargate/_stargate_merlin_ops.so")
    (cd -- "$tmp_dest" && sha256sum -- "vllm/stargate/_stargate_cpu_cold_moe.so")
    for rel in "${base_native_bins[@]}"; do
        (cd -- "$tmp_dest" && sha256sum -- "vllm/$rel")
    done
} > "$tmp_dest/SHA256SUMS"

(cd -- "$tmp_dest" && sha256sum -c --status SHA256SUMS)

# Replace destination atomically if re-staging the same commit
if [[ -e "$dest" ]]; then
    chmod -R u+w -- "$dest" 2>/dev/null || true
    rm -rf -- "$dest"
fi
mv -- "$tmp_dest" "$dest"
trap - EXIT
chmod -R a-w -- "$dest"

printf 'Staged immutable Stargate Merlin 3.0.2.3 overlay -> %s (commit %s, %d verified files + _stargate_merlin_ops.so)\n' \
    "$dest" "$commit" "$(wc -l <<< "$changed")"
