#!/usr/bin/env bash
set -euo pipefail
root=/opt/alps/apertus2-primus
# shellcheck source=Alps-Images/common/package-helpers.sh
source /opt/alps/package-helpers.sh
# shellcheck source=Alps-Images/apps/apertus-2/sources/primus/versions.env
source "$root/versions.env"
# shellcheck source=/dev/null
source /opt/alps/env/alps-rocm-build.env
export PIP_CONSTRAINT="$root/base-pins.txt"
export MAX_JOBS="${APERTUS_BUILD_JOBS:-4}" CMAKE_BUILD_PARALLEL_LEVEL="${APERTUS_BUILD_JOBS:-4}"
export ROCM_HOME="$ROCM_BUILD_PREFIX"
export PATH="$ROCM_SDK_BIN:$ROCM_BUILD_PREFIX/llvm/bin:$PATH"
python3 - <<'PYTHON'
import json
from pathlib import Path
# Reuse the base's verified inventory rather than maintaining a second package list.
packages = json.loads(Path('/opt/alps/primus-compute-before.json').read_text())['packages']
pins = [f'{name}=={version}' for name, version in sorted(packages.items())]
Path('/opt/alps/apertus2-primus/base-pins.txt').write_text('\n'.join(pins) + '\n')
PYTHON
pip_install python3 --no-cache-dir --no-deps --force-reinstall --require-hashes --only-binary=:all: \
    -r "$root/requirements.lock"

optimizer_sources=/tmp/apertus2-emerging-optimizers
mkdir -- "$optimizer_sources"
trap 'rm -rf -- "$optimizer_sources"' EXIT
git init -q "$optimizer_sources"
git -C "$optimizer_sources" remote add origin "$EMERGING_OPTIMIZERS_REPO"
git -C "$optimizer_sources" fetch --depth 1 origin "$EMERGING_OPTIMIZERS_REF"
git -C "$optimizer_sources" checkout -q --detach FETCH_HEAD
test "$(git -C "$optimizer_sources" rev-parse HEAD)" = "$EMERGING_OPTIMIZERS_REF"
pip_install python3 --no-cache-dir --no-deps --no-build-isolation --force-reinstall "$optimizer_sources"
printf '%s %s\n' "$EMERGING_OPTIMIZERS_REPO" "$EMERGING_OPTIMIZERS_REF" > "$root/optimizer-source.txt"
