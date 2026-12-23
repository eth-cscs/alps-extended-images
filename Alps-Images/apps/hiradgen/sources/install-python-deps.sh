#!/usr/bin/env bash
set -euo pipefail

# shellcheck source=Alps-Images/common/package-helpers.sh
source /opt/alps/package-helpers.sh

snapshot_pip_conflicts() {
    if python3 -m pip check > "$1"; then
        : > "$1"
    fi
}

build_patched_wheel() {
    local project="$1" version="$2" url="$3" checksum="$4"
    local archive="$work/${project}.tar.gz"
    local source_dir="$work/${project//-/_}-${version}"
    curl -fsSL "$url" -o "$archive"
    printf '%s  %s\n' "$checksum" "$archive" | sha256sum --check
    tar --no-same-owner -xzf "$archive" -C "$work"
    git -C "$source_dir" apply "/opt/alps/hiradgen-patches/${project}/"*.patch
    PYTHONPATH="$work/build-tools${PYTHONPATH:+:${PYTHONPATH}}" \
        python3 -m pip wheel --no-cache-dir --no-deps --no-build-isolation \
        --wheel-dir "$work/wheels" "$source_dir"
}

work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT

# Match additions to the vendor scientific/GPU stack instead of replacing it.
python3 -m pip list --format=freeze --disable-pip-version-check \
    | grep -Ei '^(torch|torchvision|torchaudio|triton|numpy|pandas|scipy|xarray|cupy-cuda(12|13)x|nvidia-[^=]+)==' \
    > /opt/alps/hiradgen-base-pins.txt
snapshot_pip_conflicts "$work/pip-check-before.txt"

# Build tools stay temporary; patched packages still use normal dependency resolution.
pip_install python3 --no-cache-dir --target "$work/build-tools" \
    poetry-core==2.2.1 setuptools==80.9.0 setuptools-scm==9.2.2 wheel==0.45.1
build_patched_wheel meteodata-lab 0.7.2 \
    https://files.pythonhosted.org/packages/cf/73/63874b277723af999b261b9f0fa4ddfb11028940cee5ae1f642004b2a7db/meteodata_lab-0.7.2.tar.gz \
    6a29fc7ef8a45774fd05066666699528ef8730c177d4379ec6567dfeef63a826
# setuptools-scm supplies the local version for this patched source archive.
SETUPTOOLS_SCM_PRETEND_VERSION_FOR_ANEMOI_TRANSFORM=0.5.2+alps.pandas3 \
    build_patched_wheel anemoi-transform 0.5.2 \
    https://files.pythonhosted.org/packages/20/a8/647b1dc84068b53f23c066f627ad67c182110a449c5a917dc7f48a9a0ef1/anemoi_transform-0.5.2.tar.gz \
    45a76dad20dcc8d84c52531e2b0b15fcde5199f7601922462c3ba884ccd90788
build_patched_wheel covjsonkit 0.2.28 \
    https://files.pythonhosted.org/packages/0f/77/97669f1803488918818cf4b1de01f4d4c9bc616e39b46c77f6e8f4ed0900/covjsonkit-0.2.28.tar.gz \
    34b3978295cac37b41a9a98bf48f7808cf52ba2b85f54c4e133ca0dfa0ce90f5
pip_install python3 --no-cache-dir \
    -c /opt/alps/hiradgen-base-pins.txt \
    -r /opt/alps/hiradgen-requirements.txt \
    "$work"/wheels/*.whl

# Vendor images can have existing optional-package conflicts; reject new ones.
snapshot_pip_conflicts "$work/pip-check-after.txt"
comm -13 <(sort "$work/pip-check-before.txt") <(sort "$work/pip-check-after.txt") \
    > "$work/new-conflicts.txt"
if [[ -s "$work/new-conflicts.txt" ]]; then
    cat "$work/new-conflicts.txt" >&2
    exit 1
fi

# The official wheel supplies C libraries, command-line tools, and MEMFS resources.
# Register both library directories: CLI binaries otherwise cannot locate Eckit.
ln -s "$(python3 -c 'from importlib.resources import files; print(files("eccodeslib"))')" /opt/eccodes
ln -s "$(python3 -c 'from importlib.resources import files; print(files("eckitlib"))')" /opt/eckit
printf '%s\n' /opt/eccodes/lib64 /opt/eckit/lib64 \
    > /etc/ld.so.conf.d/hiradgen-ecmwf.conf
ldconfig
