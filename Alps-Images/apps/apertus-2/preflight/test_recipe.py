"""Check Apertus-2 recipe wiring without building images."""

import os
from pathlib import Path
import subprocess

import yaml


APP = Path(__file__).resolve().parents[1]
ROOT = APP.parents[2]


def test_rocm_app_source_list_matches_copied_inputs():
    app_rel = APP.relative_to(ROOT).as_posix()
    recipe = (APP / "Containerfile.megatron.rocm").read_text()
    copied = [
        fields[1].removeprefix(f"{app_rel}/")
        for line in recipe.splitlines()
        if (fields := line.split()) and fields[0] == "COPY"
        and fields[1].startswith(f"{app_rel}/sources/")
    ]
    result = subprocess.run(
        ["bash", "-ec", 'source ci-pipelines/helpers/meta.sh; profile_value "$1" MEGATRON_ROCM_SOURCE_FILES',
         "preflight", f"{app_rel}/profile.env"],
        cwd=ROOT, text=True, capture_output=True, check=True,
    )
    assert copied
    assert sorted(result.stdout.split()) == sorted(copied)


def test_rocm_lifetime_gate_runs_across_two_nodes_with_four_ranks_each():
    tests = yaml.safe_load((APP / "ci.yaml").read_text())["tests"]["megatron-rocm"]
    lifetime = next(test for test in tests if test["name"] == "uccl-internode")
    assert lifetime["script"] == ["python3 /opt/tests/apertus-2/primus/uccl-lifetime-smoke.py"]
    assert lifetime["runner"] == "rocm"
    assert {key: lifetime["variables"].get(key) for key in (
        "SLURM_JOB_NUM_NODES", "SLURM_NTASKS", "SLURM_NTASKS_PER_NODE", "SLURM_GPU_BIND", "UCCL_EP_TRANSPORT",
    )} == {
        "SLURM_JOB_NUM_NODES": "2", "SLURM_NTASKS": "8", "SLURM_NTASKS_PER_NODE": "4",
        "SLURM_GPU_BIND": "none", "UCCL_EP_TRANSPORT": "cxi",
    }


def test_manual_build_resolves_the_rocm_apps_canonical_primus_base():
    result = subprocess.run(
        ["bash", "-ec",
         "source ci-pipelines/helpers/meta.sh; rocm_base_refs primus 26.8; "
         "manual-build/manual-build.sh app apertus-2 megatron-rocm"],
        cwd=ROOT, text=True, capture_output=True, check=True,
        env={**os.environ, "IMAGE_PREFIX": "localhost/alps-images", "ALPS_REV": "alps7-dev",
             "CI_COMMIT_SHA": "a" * 40, "CI_COMMIT_SHORT_SHA": "aaaaaaa",
             "CSCS_CI_ORIG_CLONE_URL": "https://example.invalid/repo.git"},
    )
    refs, script = result.stdout.split("\n", 1)
    assert f'--build-arg BASE_IMAGE="{refs.split()[2]}"' in script
