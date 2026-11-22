#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail

checkout=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
venv=${1:?usage: apply-overlay.sh VENV HASH-REPORT}
report=${2:?usage: apply-overlay.sh VENV HASH-REPORT}
base=7a4b3e37678c97be594fe6af937c262e2fae388b

readarray -t paths < <("$venv/bin/python" -P -c '
from pathlib import Path
import sysconfig
import vllm
print(Path(sysconfig.get_path("purelib")).resolve())
print(Path(vllm.__file__).resolve().parent)
')
if [[ ${#paths[@]} != 2 || "${paths[1]}" != "$checkout/vllm" ]]; then
    printf 'The Merlin wheel installer must bind this checkout to the venv.\n' >&2
    exit 1
fi
site=${paths[0]}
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
(cd -- "$checkout" && sha256sum -c --status "$tmp")
mv -f -- "$tmp" "$report"
printf 'Overlay %s verified (%s files).\n' "$commit" "$(wc -l <<< "$changed")"
