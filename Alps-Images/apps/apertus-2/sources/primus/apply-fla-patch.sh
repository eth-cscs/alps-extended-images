#!/usr/bin/env bash
set -euo pipefail

root=$(dirname -- "${BASH_SOURCE[0]}")
# shellcheck source=Alps-Images/apps/apertus-2/sources/primus/versions.env
source "$root/versions.env"
patch_file="$root/patches/fla/0001-release-kda-backward-tensors-earlier.patch"
patch_file=$(realpath -- "$patch_file")
member=fla/ops/kda/chunk_bwd.py
site_packages=$(python3 - "$member" <<'PYTHON'
from importlib import metadata
import sys

wheel = metadata.distribution('fla-core')
if not any(str(path) == sys.argv[1] for path in wheel.files or ()):
    raise SystemExit(f"fla-core does not provide {sys.argv[1]}")
print(wheel.locate_file('').resolve())
PYTHON
)

cd "$site_packages"
printf '%s  %s\n' "$FLA_KDA_BWD_BASE_SHA256" "$member" | sha256sum --check --strict
git apply --whitespace=error -- "$patch_file"
printf '%s  %s\n' "$FLA_KDA_BWD_PATCHED_SHA256" "$member" | sha256sum --check --strict
