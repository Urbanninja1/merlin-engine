#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail

checkout=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
venv=${1:?usage: apply-overlay.sh VENV HASH-REPORT}
report=${2:?usage: apply-overlay.sh VENV HASH-REPORT}
base=7a4b3e37678c97be594fe6af937c262e2fae388b

site=$("$venv/bin/python" -P -c '
from importlib.metadata import distribution
import json
from pathlib import Path
import sys
import sysconfig

source = json.loads(distribution("vllm").read_text("direct_url.json"))
if source["url"] != Path(sys.argv[1]).as_uri() or not source["dir_info"].get("editable"):
    raise SystemExit("The Merlin wheel installer must bind this checkout to the venv.")
print(Path(sysconfig.get_path("purelib")).resolve())
' "$checkout")

# An incomplete site-packages/vllm tree would otherwise shadow setuptools'
# editable finder as a namespace. Expose the complete pinned package through
# Python's filesystem importer before retaining the overlay copies.
printf '%s\n' "$checkout" > "$site/stargate_merlin_overlay.pth"
origin=$("$venv/bin/python" -P -c 'import vllm; print(vllm.__file__)')
[[ "$origin" == "$checkout/vllm/__init__.py" ]]
commit=$(git -C "$checkout" rev-parse HEAD)
git -C "$checkout" merge-base --is-ancestor "$base" "$commit"
git -C "$checkout" diff --quiet "$commit" -- vllm tools/merlin

changed=$(git -C "$checkout" diff --name-only --diff-filter=AM "$base" "$commit" -- vllm tools/merlin)
[[ -n "$changed" ]]
tmp=$(mktemp -- "${report}.XXXXXX")
trap 'rm -f -- "$tmp"' EXIT
printf '# Merlin source overlay %s on %s\n' "$commit" "$base" > "$tmp"
while IFS= read -r file; do
    source="$checkout/$file"
    [[ -f "$source" && ! -L "$source" ]]
    if [[ "$file" == vllm/* ]]; then
        # The official install is editable. Preserve the installed overlay
        # bytes as a separate copy and verify them against the active source.
        install -D -m 0644 -- "$source" "$site/$file"
        cmp -- "$source" "$site/$file"
    fi
    (cd -- "$checkout" && sha256sum -- "$file") >> "$tmp"
done <<< "$changed"
if [[ -f "$checkout/vllm/stargate/build_ops.py" ]]; then
    "$venv/bin/python" "$checkout/vllm/stargate/build_ops.py"
    so_rel="vllm/stargate/_stargate_merlin_ops.so"
    install -D -m 0755 -- "$checkout/$so_rel" "$site/$so_rel"
    cmp -- "$checkout/$so_rel" "$site/$so_rel"
    (cd -- "$checkout" && sha256sum -- "$so_rel") >> "$tmp"
fi
(cd -- "$checkout" && sha256sum -c --status "$tmp")
mv -f -- "$tmp" "$report"
printf 'Overlay %s verified (%s files).\n' "$commit" "$(wc -l <<< "$changed")"
