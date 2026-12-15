"""CPU preflight for the Primus base recipe and vendor SDK guards."""

import json
import os
from pathlib import Path
import re
import subprocess

import pytest
import yaml


ROCM = Path(__file__).resolve().parents[1]
ROOT = ROCM.parents[1]
RECIPE = ROCM / "Containerfile.primus-alps"


def run_bash(script, *, env=None, check=True):
    return subprocess.run(
        ["bash", "-ec", script], cwd=ROOT, env={**os.environ, **(env or {})},
        text=True, capture_output=True, check=check,
    )


def test_primus_copy_sources_exist_in_build_context():
    variants = yaml.safe_load((ROCM / "ci.yaml").read_text())["variants"]
    primus = [entry["variant"] for entry in variants if entry["name"] == "primus"]
    assert primus
    for variant in primus:
        for line in RECIPE.read_text().splitlines():
            if line.startswith("COPY "):
                _, source, _ = line.split()
                path = ROOT / source.replace("${ROCM_VARIANT_DIR}", f"primus-{variant}")
                assert path.is_file() or any(child.is_file() for child in path.rglob("*")), line


def test_primus_manual_and_ci_build_use_preserved_wheel_sdk(tmp_path):
    env = {
        "IMAGE_PREFIX": "localhost/alps-images", "GHCR_IMAGE_PREFIX": "localhost/ghcr",
        "ALPS_REV": "alps7-dev", "CI_COMMIT_SHA": "a" * 40, "CI_COMMIT_SHORT_SHA": "aaaaaaa",
        "CSCS_CI_ORIG_CLONE_URL": "https://example.invalid/repo.git",
    }
    build_env = tmp_path / "build.env"
    run_bash(
        'source ci-pipelines/helpers/skopeo.sh; source ci-pipelines/helpers/meta.sh; '
        'write_base_build_env "$TEST_BUILD_ENV" rocm primus 26.8',
        env={**env, "TEST_BUILD_ENV": str(build_env)},
    )
    variables = dict(line.split("=", 1) for line in build_env.read_text().splitlines())
    script = run_bash("manual-build/manual-build.sh base rocm primus 26.8", env=env).stdout
    template = yaml.safe_load((ROOT / "ci-pipelines/child-templates.yaml").read_text())
    ci_args = json.loads(template[".child-rocm-base-build-template"]["variables"]["DOCKER_BUILD_ARGS"])
    expected = {
        "ALPS_ROCM_VERSION": "10.1.0", "ROCM_SDK_LAYOUT": "wheel",
        "ROCM_PRESERVE_COMPUTE": "1", "ROCM_REBUILD_RCCL": "1",
    }
    assert set(expected) <= set(ci_args)
    for key, value in expected.items():
        assert variables[key] == value
        assert f'--build-arg {key}="{value}"' in script
    assert variables["DOCKERFILE"] == RECIPE.relative_to(ROOT).as_posix()
    assert variables["CANON_IMAGE_REF"] in script


@pytest.mark.parametrize("version", ["7.2.1", "7.14.0"])
def test_system_bootstrap_reuses_sdk_and_rejects_wrong_version(tmp_path, version):
    for relative in ("include/hip/hip_runtime_api.h", "include/hsa/hsa.h", ".info/version"):
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("7.2.1-12345" if relative == ".info/version" else "")
    result = run_bash(
        "set -uo pipefail; source Alps-Images/ROCm/install-alps-rocm-components.sh; "
        'die() { echo "$*" >&2; exit 1; }; '
        "register_rocm_sdk_ldconfig() { :; }; persist_rocm_sdk_env() { :; }; "
        "record_alps_version_var() { :; }; pip_install() { exit 99; }; "
        'bootstrap_rocm_system; printf "%s\\n" "$ROCM_BUILD_PREFIX"',
        env={"ROCM_VERSION": version, "ROCM_PATH": str(tmp_path)},
        check=False,
    )
    if version == "7.2.1":
        assert result.returncode == 0, result.stderr
        assert result.stdout.splitlines()[-1] == str(tmp_path)
    else:
        assert result.returncode != 0
        assert "differs from requested" in result.stderr


def test_preserved_wheel_bootstrap_cannot_install_missing_runtime():
    result = run_bash(
        "set -uo pipefail; source Alps-Images/ROCm/install-alps-rocm-components.sh; "
        'die() { echo "$*" >&2; exit 1; }; '
        "rocm_sdk_distribution_present() { return 1; }; "
        "ROCM_VERSION=10.1.0; ROCM_PYTHON=/does/not/exist; "
        "ROCM_PRESERVE_COMPUTE=1; RCCL_GPU_TARGETS=gfx942; "
        "ROCM_LIBRARIES_REPO=; ROCM_LIBRARIES_COMMIT=; install_rocm_sdk_wheels",
        check=False,
    )
    assert result.returncode != 0
    assert "refusing to install/replace" in result.stderr


def test_system_aql_default_is_primus_only():
    assert re.search(r"^ENV DEBUG_CLR_AQL_DEV_QUEUE=0$", RECIPE.read_text(), re.MULTILINE)
    assert "DEBUG_CLR_AQL_DEV_QUEUE" not in (ROCM / "Containerfile.rocm-alps").read_text()
    assert "DEBUG_CLR_AQL_DEV_QUEUE" not in (
        ROOT / "Alps-Images/common/alps-runtime.common.env"
    ).read_text()
