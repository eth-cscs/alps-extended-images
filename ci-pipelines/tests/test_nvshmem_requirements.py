"""Exercise NVSHMEM's patched requirements with an offline pip dependency graph."""

import json
import subprocess
import sys
import venv
import zipfile
from pathlib import Path

import pytest
from packaging.version import Version


ROOT = Path(__file__).resolve().parents[2]


def metadata_wheel(directory, name, version, *, requirements=(), extras=()):
    """Build metadata-only wheels; these tests exercise pip, not CUDA execution."""
    stem = f"{name.replace('-', '_')}-{version}"
    dist_info = f"{stem}.dist-info"
    metadata = ["Metadata-Version: 2.1", f"Name: {name}", f"Version: {version}"]
    metadata.extend(f"Provides-Extra: {extra}" for extra in extras)
    metadata.extend(f"Requires-Dist: {requirement}" for requirement in requirements)
    files = {
        f"{dist_info}/METADATA": "\n".join(metadata) + "\n",
        f"{dist_info}/WHEEL": "Wheel-Version: 1.0\nRoot-Is-Purelib: true\nTag: py3-none-any\n",
    }
    record = f"{dist_info}/RECORD"
    files[record] = "".join(f"{path},,\n" for path in (*files, record))
    with zipfile.ZipFile(directory / f"{stem}-py3-none-any.whl", "w") as wheel:
        for path, content in files.items():
            wheel.writestr(path, content)


@pytest.mark.parametrize(
    ("cuda_major", "installed", "floor", "python_requirement"),
    [
        (12, "12.9.0", "12.9.8", "cuda-python>=12.0,<=12.9"),
        (13, "13.2.0", "13.5.0", "cuda-python>=13.0,<14.0"),
    ],
)
def test_nvshmem_resolves_compatible_bindings_without_a_toolkit(
    tmp_path, cuda_major, installed, floor, python_requirement
):
    pytest.importorskip("pip", reason="pip is needed to exercise dependency resolution")
    source = tmp_path / "nvshmem4py"
    source.mkdir()
    requirement_name = f"nvshmem4py/requirements_cuda{cuda_major}.txt"
    requirements = tmp_path / requirement_name
    requirements.write_text(
        "# These are the run-time dependencies of nvshmem4py\n"
        "# They are non-negotiables\n"
        f"nvidia-nvshmem-cu{cuda_major}\n"
        f"{python_requirement}\n"
        "cuda.core>=0.5.0\n"
        "cuda.pathfinder>=1.2.3\n"
    )
    subprocess.run(
        ["git", "apply", f"--include={requirement_name}",
         str(ROOT / "Alps-Images/patches/nvshmem/requirements-v3.6.5-0.patch")],
        cwd=tmp_path, check=True, capture_output=True, text=True,
    )

    index = tmp_path / "wheels"
    index.mkdir()
    for version in {installed, floor}:
        metadata_wheel(index, "cuda-bindings", version)
    # CUDA Python 13.3+ bundles Core; older releases and CUDA 12 do not.
    python_versions = {installed, floor} if cuda_major == 13 else {installed}
    for version in python_versions:
        dependencies = [f"cuda-bindings~={version}"]
        if cuda_major == 13 and version == floor:
            dependencies.append("cuda-core~=1.2.0")
        metadata_wheel(index, "cuda-python", version, requirements=dependencies)
    metadata_wheel(index, "cuda-pathfinder", "1.4.2")
    metadata_wheel(index, "cuda-core", "1.2.0", requirements=["cuda-pathfinder>=1.4.2"])
    metadata_wheel(
        index, "cuda-core", "1.3.1",
        extras=["minimal-sysctk12", "minimal-sysctk13", "cu12", "cu13"],
        requirements=[
            'cuda-bindings>=12.9.8,<13; extra == "minimal-sysctk12"',
            'cuda-bindings>=13.5.0,<14; extra == "minimal-sysctk13"',
            'cuda-core[minimal-sysctk12]; extra == "cu12"',
            'cuda-core[minimal-sysctk13]; extra == "cu13"',
            'cuda-toolkit==12.*; extra == "cu12"',
            'cuda-toolkit==13.*; extra == "cu13"',
        ],
    )
    # No toolkit wheel is available: the system-toolkit requirement must resolve
    # without it, and without network access or inherited pip configuration.
    environment = tmp_path / "venv"
    venv.EnvBuilder(with_pip=False).create(environment)
    python = environment / "bin/python"
    pip = [sys.executable, "-m", "pip", "--isolated", "--python", str(python),
           "install", "--no-index", "--find-links", str(index), "--disable-pip-version-check"]
    subprocess.run(pip + [f"cuda-python=={installed}", "cuda-pathfinder==1.4.2"],
                   check=True, capture_output=True, text=True)
    subprocess.run(pip + ["-r", str(requirements)], check=True, capture_output=True, text=True)
    resolved = json.loads(subprocess.check_output(
        [str(python), "-I", "-c",
         "import importlib.metadata as m, json; "
         "print(json.dumps({d.metadata['Name']: d.version for d in m.distributions()}))"],
        text=True,
    ))
    assert Version(resolved["cuda-bindings"]) >= Version(floor)
    assert Version(resolved["cuda-bindings"]).major == cuda_major
    assert "cuda-toolkit" not in resolved
