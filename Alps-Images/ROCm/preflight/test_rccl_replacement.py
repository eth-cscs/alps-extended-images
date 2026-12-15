"""Exercise RCCL replacement in temporary SDK and library trees."""

import os
from pathlib import Path
import shutil
import subprocess

import pytest


ROOT = Path(__file__).resolve().parents[3]


def run_rocm(command, *, env, check=True):
    return subprocess.run(
        ["bash", "-ec", "source Alps-Images/ROCm/install-alps-rocm-components.sh; "
         'die() { echo "$*" >&2; exit 1; }; ' + command],
        cwd=ROOT, env={**os.environ, **env}, text=True, capture_output=True, check=check,
    )


@pytest.mark.parametrize("python_fails", [False, True])
def test_bundled_rccl_discovers_roots_and_propagates_failure(tmp_path, python_fails):
    env = {name: str(tmp_path / name) for name in (
        "ROCM_SDK_ROOT", "ROCM_LIBRARIES_DIR", "ROCM_CORE_PREFIX",
        "ROCM_LIBRARIES_PREFIX", "ROCM_DEVEL_PREFIX", "ROCM_BUILD_PREFIX",
        "PURELIB", "PLATLIB",
    )}
    for path in env.values():
        Path(path).mkdir()
    expected_roots = set(env.values())
    env.update(RCCL_LIB_DIR=str(tmp_path / "built/lib"), ROCM_PYTHON="sdk_python")
    python_body = "return 17" if python_fails else 'printf "%s\\n" "$PURELIB" "$PLATLIB"'
    # Stop before any host files or ldconfig writes.
    result = run_rocm(
        f"sdk_python() {{ {python_body}; }}; "
        'replace_rccl_libraries() { printf "%s\\n" "$@"; return 19; }; replace_bundled_rccl',
        env=env, check=False,
    )
    assert result.returncode != 0
    if python_fails:
        assert not result.stdout
    else:
        source, *roots = result.stdout.splitlines()
        assert source == env["RCCL_LIB_DIR"]
        system_roots = ("/opt/rocm", "/usr/local/lib", "/usr/local/lib64", "/usr/lib",
                        "/usr/lib64", "/lib", "/lib64")
        assert expected_roots | {root for root in system_roots if Path(root).is_dir()} <= set(roots)


def test_system_rccl_replacement_forwards_cmake_after_libraries(tmp_path):
    result = run_rocm(
        'sdk_python() { :; }; replace_rccl_libraries() { echo libraries; }; '
        'forward_rccl_configs() { printf "%s\\n" "$@"; return 19; }; replace_bundled_rccl',
        env={
            "ROCM_PYTHON": "sdk_python", "ROCM_SDK_LAYOUT": "system",
            "ROCM_SDK_ROOT": str(tmp_path), "ROCM_LIBRARIES_DIR": str(tmp_path),
            "ROCM_BUILD_PREFIX": str(tmp_path / "vendor"), "RCCL_LIB_DIR": str(tmp_path / "alps/lib64"),
        }, check=False,
    )
    assert result.returncode != 0
    assert result.stdout.splitlines() == [
        "libraries", str(tmp_path / "alps/lib64/cmake/rccl"), str(tmp_path / "vendor/lib/cmake/rccl"),
    ]


def test_rccl_cmake_forwarding_resolves_the_built_target(tmp_path):
    if not shutil.which("cmake"):
        pytest.skip("CMake is needed")
    built = tmp_path / "alps/lib/cmake/rccl"
    vendor = tmp_path / "vendor/lib/cmake/rccl"
    built.mkdir(parents=True)
    vendor.mkdir(parents=True)
    config = 'include("${CMAKE_CURRENT_LIST_DIR}/rccl-targets.cmake")\nset(RCCL_VERSION 2.30.4)\n'
    (built / "rccl-config.cmake").write_text(config)
    (built / "rccl-targets.cmake").write_text(
        'get_filename_component(prefix "${CMAKE_CURRENT_LIST_DIR}/../../.." ABSOLUTE)\n'
        'add_library(roc::rccl SHARED IMPORTED)\n'
        'set_target_properties(roc::rccl PROPERTIES IMPORTED_LOCATION "${prefix}/lib/librccl.so.1.0")\n'
    )
    (built / "rccl-config-version.cmake").write_text(
        "set(PACKAGE_VERSION 2.30.4)\nset(PACKAGE_VERSION_COMPATIBLE TRUE)\n"
    )
    (vendor / "rccl-config.cmake").write_text('message(FATAL_ERROR "Deleted vendor library")\n')
    forward = 'forward_rccl_configs "$BUILT_CONFIG" "$VENDOR_CONFIG"'
    run_rocm(forward, env={"BUILT_CONFIG": str(built), "VENDOR_CONFIG": str(vendor)})
    (tmp_path / "CMakeLists.txt").write_text(
        "cmake_minimum_required(VERSION 3.16)\nproject(rccl_forwarding NONE)\n"
        f'find_package(RCCL 2.30.4 CONFIG REQUIRED PATHS "{tmp_path}/vendor" NO_DEFAULT_PATH)\n'
        "get_target_property(actual roc::rccl IMPORTED_LOCATION)\n"
        f'if(NOT actual STREQUAL "{tmp_path}/alps/lib/librccl.so.1.0" OR NOT RCCL_VERSION STREQUAL "2.30.4")\n'
        'message(FATAL_ERROR "wrong RCCL target or version")\nendif()\n'
    )
    subprocess.run(["cmake", "-S", str(tmp_path), "-B", str(tmp_path / "build")],
                   check=True, capture_output=True, text=True)
    alias = tmp_path / "alias"
    alias.symlink_to(built, target_is_directory=True)
    result = run_rocm(forward, env={"BUILT_CONFIG": str(built), "VENDOR_CONFIG": str(alias)}, check=False)
    assert result.returncode != 0
    assert "would overwrite" in result.stderr
    assert (built / "rccl-config.cmake").read_text() == config


@pytest.fixture
def built_rccl(tmp_path):
    directory = tmp_path / "alps/lib"
    directory.mkdir(parents=True)
    (directory / "librccl.so.1.0").write_text("Alps RCCL")
    (directory / "librccl.so.1").symlink_to("librccl.so.1.0")
    (directory / "librccl.so").symlink_to("librccl.so.1")
    return directory


def test_rccl_replacement_preserves_compute_and_the_canonical_build(tmp_path, built_rccl):
    root = tmp_path / "image with spaces"
    destinations = [root / relative for relative in (
        "sdk/lib64", "site-packages/_rocm_sdk_libraries/lib/rccl/lib", "site-packages/torch/lib",
        "usr/lib/x86_64-linux-gnu", "usr/local/lib",
    )]
    for directory in destinations:
        directory.mkdir(parents=True)
        (directory / "librccl.so.1").write_text("vendor RCCL")
        (directory / "librccl.so").symlink_to("librccl.so.1")
        (directory / "librccl.so.obsolete").symlink_to("missing-vendor-library")
        (directory / "libcompute.so").write_text("vendor compute")
    alias = tmp_path / "SDK alias"
    alias.symlink_to(root / "sdk", target_is_directory=True)
    (root / "sdk/loop").symlink_to(root, target_is_directory=True)
    env = {"BUILT_RCCL": str(built_rccl), "IMAGE_ROOT": str(root), "SDK_ALIAS": str(alias)}
    command = 'replace_rccl_libraries "$BUILT_RCCL" "$IMAGE_ROOT" "$SDK_ALIAS" "$BUILT_RCCL"'
    target = built_rccl / "librccl.so.1.0"
    for _ in range(2):
        run_rocm(command, env=env)
        assert not target.is_symlink()
        assert target.read_text() == "Alps RCCL"
        assert (built_rccl / "librccl.so.1").readlink() == Path(target.name)
        for directory in destinations:
            links = list(directory.glob("librccl.so*"))
            assert {p.name for p in links} == {"librccl.so", "librccl.so.1", "librccl.so.1.0"}
            assert all(p.is_symlink() and p.resolve() == target for p in links)
            assert (directory / "libcompute.so").read_text() == "vendor compute"


@pytest.mark.parametrize("broken", ["missing-library", "dangling-link", "external-target", "missing-root", "failed-find"])
def test_rccl_replacement_checks_inputs_before_removing_vendor_files(tmp_path, built_rccl, broken):
    vendor = tmp_path / "vendor"
    vendor.mkdir()
    original = vendor / "librccl.so.1"
    original.write_text("vendor RCCL")
    roots = vendor
    prefix = ""
    if broken == "missing-library":
        (built_rccl / "librccl.so.1.0").unlink()
    elif broken == "dangling-link":
        (built_rccl / "librccl.so.broken").symlink_to("missing")
    elif broken == "external-target":
        (built_rccl / "librccl.so").unlink()
        (built_rccl / "librccl.so").symlink_to(original)
    elif broken == "missing-root":
        roots = tmp_path / "missing"
    else:
        # Partial discovery must not trigger deletion.
        prefix = 'find() { command find "$@"; return 17; }; '
    result = run_rocm(prefix + 'replace_rccl_libraries "$BUILT_RCCL" "$SEARCH_ROOT"',
                      env={"BUILT_RCCL": str(built_rccl), "SEARCH_ROOT": str(roots)}, check=False)
    assert result.returncode != 0
    assert not original.is_symlink() and original.read_text() == "vendor RCCL"


def test_rccl_replacement_verifies_link_targets(tmp_path, built_rccl):
    vendor = tmp_path / "vendor"
    vendor.mkdir()
    (vendor / "librccl.so.1").write_text("vendor RCCL")
    wrong = tmp_path / "wrong-library"
    wrong.write_text("wrong RCCL")
    result = run_rocm(
        'ln() { command ln -s "$WRONG_LIBRARY" "$3"; }; replace_rccl_libraries "$BUILT_RCCL" "$SEARCH_ROOT"',
        env={"BUILT_RCCL": str(built_rccl), "SEARCH_ROOT": str(vendor), "WRONG_LIBRARY": str(wrong)},
        check=False,
    )
    assert result.returncode != 0
    assert "does not resolve to the Alps build" in result.stderr
