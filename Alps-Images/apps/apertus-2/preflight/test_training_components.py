"""CPU regressions for the Apertus-2 ROCm training stack."""

import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import runpy
import shutil
import subprocess
import sys
from types import ModuleType, SimpleNamespace

import pytest

APP = Path(__file__).resolve().parents[1]


def seed_module():
    """Load the GPU-free seed entry point without importing vendor GPU libraries."""
    spec = importlib.util.spec_from_file_location('seed_aiter', APP / 'sources/primus/seed-aiter.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize('failure', [None, 'version', 'existing', 'compile'])
def test_aiter_seed_preserves_vendor_sources_and_fails_closed(tmp_path, monkeypatch, failure):
    module = seed_module()
    package = tmp_path / 'site-packages/aiter'
    (package / 'jit').mkdir(parents=True)
    source = package / 'jit/core.py'
    source.write_text('# vendor source, do not rewrite\n')
    seed = tmp_path / 'seed'
    monkeypatch.setenv('AITER_JIT_DIR', str(seed))
    monkeypatch.setenv('GPU_ARCHS', 'gfx942')
    monkeypatch.setenv('CU_NUM', '228')
    versions = {'amd-aiter': 'wrong' if failure == 'version' else '0.1.22.post1',
                'torch': '2.14.0+rocm10.1.0', 'triton': 'vendor-triton'}
    monkeypatch.setattr(module.metadata, 'version', versions.__getitem__)
    monkeypatch.setattr(module.util, 'find_spec', lambda name: SimpleNamespace(submodule_search_locations=[str(package)]))
    builds = []
    jit = ModuleType('jit')
    keys = ('srcs', 'flags_extra_cc', 'flags_extra_hip', 'blob_gen_cmd',
            'extra_include', 'extra_ldflags', 'torch_exclude', 'third_party')
    def build(**kwargs):
        builds.append(kwargs)
        if failure == 'compile':
            raise RuntimeError('compiler failure')
        (seed / 'build').mkdir()
        (seed / 'build/intermediate.o').write_bytes(b'compiler intermediates')
        (seed / 'module_aiter_core.so').write_bytes(b'fake extension for orchestration test only')
    jit.core = SimpleNamespace(get_args_of_build=lambda name: dict.fromkeys(keys, []), build_module=build)
    monkeypatch.setitem(sys.modules, 'jit', jit)
    old_path = list(sys.path)
    if failure == 'existing':
        seed.mkdir()
        (seed / 'user-cache').write_text('preserve me')
    try:
        if failure:
            exception = {'version': AssertionError, 'existing': FileExistsError, 'compile': RuntimeError}[failure]
            with pytest.raises(exception):
                module.main()
            assert not (seed / 'seed.json').exists()
            assert bool(builds) == (failure == 'compile')
            if failure == 'version':
                assert not seed.exists()
            if failure == 'existing':
                assert (seed / 'user-cache').read_text() == 'preserve me'
        else:
            module.main()
            manifest = json.loads((seed / 'seed.json').read_text())
            assert manifest['packages'] == versions
            assert manifest['gpu_archs'] == 'gfx942' and manifest['cu_num'] == 228
            assert list(manifest['modules']) == ['module_aiter_core.so']
            assert not list((seed / 'build').iterdir())
            assert seed.stat().st_mode & 0o222 == 0
            assert builds[0]['md_name'] == 'module_aiter_core'
        assert source.read_text() == '# vendor source, do not rewrite\n'
    finally:
        sys.path[:] = old_path
        # This test owns the read-only seed, not any external image or cache.
        if seed.exists():
            for path in [seed, *seed.rglob('*')]:
                path.chmod(0o700 if path.is_dir() else 0o600)


@pytest.mark.parametrize('existing', [False, True])
@pytest.mark.parametrize('failure', [False, True])
def test_uccl_component_installs_pkg_config_and_purges_only_added_packages(tmp_path, existing, failure):
    """Exercise the minimal base's missing pkg-config and preserve pre-existing tools."""
    alps = tmp_path / 'alps'
    (alps / 'env').mkdir(parents=True)
    (alps / 'apertus2-rocm').mkdir()
    ready = tmp_path / 'pkg-config-ready'
    purged = tmp_path / 'purged'
    compiled = tmp_path / 'compiled'
    if existing:
        ready.touch()
    (alps / 'env/alps-rocm-build.env').write_text('ROCM_BUILD_PREFIX=/sdk\nROCM_SDK_BIN=/sdk/bin\n')
    (alps / 'package-helpers.sh').write_text(f'''
apt_get() {{
    if [[ "$1" = install && " $* " = *" pkg-config "* ]]; then touch "{ready}"; fi
}}
pip_install() {{ echo 'Unexpected extra Python dependency install' >&2; return 97; }}
dpkg-query() {{
    if [[ "${{@: -1}}" = pkg-config && ! -e "{ready}" ]]; then return 1; fi
    printf 'ii'
}}
purge_apt_build_deps_exact() {{ printf '%s\\n' "$@" > "{purged}"; }}
''')
    (alps / 'apertus2-rocm/install-uccl.sh').write_text(
        f'test -e "{ready}" || exit 127\ntouch "{compiled}"\nexit {7 if failure else 0}\n')
    installer = (APP / 'sources/primus/install-components.sh').read_text()
    installer = installer.replace('/opt/alps', str(alps)).replace('rm -rf /var/lib/apt/lists/*', ':')
    isolated = tmp_path / 'install-components.sh'
    isolated.write_text(installer)
    result = subprocess.run(['bash', str(isolated), 'uccl'], text=True, capture_output=True)
    assert result.returncode == (7 if failure else 0), result.stdout + result.stderr
    assert compiled.exists()
    if failure:
        assert not purged.exists()
    else:
        removed = purged.read_text().split()
        assert ('pkg-config' in removed) == (not existing)
        assert not any(name.startswith('lib') for name in removed)


def test_rocm_pins_match_full_cuda():
    read_pins = runpy.run_path(str(APP / 'tests/primus/component_pins.py'))['read_pins']
    keys = ('UCCL_REPO', 'UCCL_REF', 'EMERGING_OPTIMIZERS_REPO', 'EMERGING_OPTIMIZERS_REF')
    assert read_pins(APP / 'sources/primus/versions.env', *keys) == read_pins(
        APP / 'sources/megatron/versions.env', *keys
    )


def test_rocm_wheel_lock_covers_fla_and_uccl(monkeypatch):
    source = APP/'sources/primus'
    lock = source/'requirements.lock'
    entries = [
        re.fullmatch(r'([a-z0-9-]+)==(\S+) --hash=sha256:[0-9a-f]{64}', line)
        for line in lock.read_text().splitlines()
        if line and not line.startswith('#')
    ]
    assert all(entries)
    versions = dict(entry.groups() for entry in entries)
    assert len(versions) == len(entries) == 5
    assert set(versions) == {'flash-linear-attention', 'fla-core', 'intervaltree', 'nanobind', 'sortedcontainers'}

    spec = importlib.util.spec_from_file_location('check_primus_stack', APP/'tests/primus/check-stack.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module.metadata, 'version', versions.__getitem__)
    assert module.check_locked_wheels(lock) == versions
    versions['nanobind'] = '0.0.0'
    with pytest.raises(AssertionError, match='nanobind'):
        module.check_locked_wheels(lock)


def test_primus_optimizer_gate_requires_expected_version_and_receipt(tmp_path, monkeypatch):
    test_dir = APP/'tests/primus'
    monkeypatch.syspath_prepend(str(test_dir))
    spec = importlib.util.spec_from_file_location('check_primus_stack', test_dir/'check-stack.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    shutil.copyfile(APP/'sources/primus/versions.env', tmp_path/'versions.env')
    versions = {'emerging-optimizers': '0.4.0'}
    repo = 'https://github.com/NVIDIA-NeMo/Emerging-Optimizers.git'
    revision = '925e1bfe32b37f5e3d52afdbeb24cfaf2df85c00'
    receipt = tmp_path / 'optimizer-source.txt'
    receipt.write_text(f'{repo} {revision}\n')
    module.check_optimizer_source(tmp_path, versions)
    with pytest.raises(AssertionError):
        module.check_optimizer_source(tmp_path, {**versions, 'emerging-optimizers': '0.2.0'})
    receipt.write_text(f'{repo} {"0" * 40}\n')
    with pytest.raises(AssertionError):
        module.check_optimizer_source(tmp_path, versions)
    receipt.write_text(f'https://example.invalid/optimizer.git {revision}\n')
    with pytest.raises(AssertionError):
        module.check_optimizer_source(tmp_path, versions)


@pytest.mark.parametrize('failure', [None, 'unlisted', 'input', 'output'])
def test_fla_patch_checks_wheel_member_and_both_hashes(tmp_path, failure):
    script = tmp_path/'apply-fla-patch.sh'
    shutil.copyfile(APP/'sources/primus'/script.name, script)
    site = tmp_path/'site-packages'
    member = 'fla/ops/kda/chunk_bwd.py'
    source = site/member
    source.parent.mkdir(parents=True)
    stock, patched = b'value = 1\n', b'value = 2\n'
    source.write_bytes(stock)
    dist = site/'fla_core-0.5.2.dist-info'
    dist.mkdir()
    (dist/'METADATA').write_text('Name: fla-core\nVersion: 0.5.2\n')
    (dist/'RECORD').write_text('fla/__init__.py,,\n' if failure == 'unlisted' else f'{member},,\n')
    patch = tmp_path/'patches/fla/0001-release-kda-backward-tensors-earlier.patch'
    patch.parent.mkdir(parents=True)
    patch.write_text(f'--- a/{member}\n+++ b/{member}\n@@ -1 +1 @@\n-value = 1\n+value = 2\n')
    bad_hash = '0'*64
    base_hash = bad_hash if failure == 'input' else hashlib.sha256(stock).hexdigest()
    patched_hash = bad_hash if failure == 'output' else hashlib.sha256(patched).hexdigest()
    (tmp_path/'versions.env').write_text(
        f'FLA_KDA_BWD_BASE_SHA256={base_hash}\nFLA_KDA_BWD_PATCHED_SHA256={patched_hash}\n'
    )
    bin_dir = tmp_path/'bin'
    bin_dir.mkdir()
    (bin_dir/'python3').symlink_to(sys.executable)
    env = dict(os.environ, PATH=f'{bin_dir}:{os.environ["PATH"]}', PYTHONPATH=str(site))
    result = subprocess.run(['bash', str(script)], env=env, text=True, capture_output=True)
    if failure:
        assert result.returncode != 0
        if failure == 'unlisted':
            assert 'fla-core does not provide' in result.stderr
        else:
            assert 'FAILED' in result.stdout
        if failure != 'output':
            assert source.read_bytes() == stock
    else:
        assert result.returncode == 0, result.stdout + result.stderr
        assert source.read_bytes() == patched


def component_module():
    """Load the CPU-side linkage gate without importing Torch or native GPU modules."""
    spec = importlib.util.spec_from_file_location('check_components', APP / 'tests/primus/check-components.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize('failure', [None, 'c10', 'torch', 'other', 'wrong-torch'])
def test_component_ldd_uses_installed_torch_without_changing_runtime_env(tmp_path, monkeypatch, failure):
    module = component_module()
    torch_lib = tmp_path / 'torch/lib'
    torch_lib.mkdir(parents=True)
    monkeypatch.setenv('LD_LIBRARY_PATH', '/canonical/network/lib')
    lines = [f'libc10.so => {torch_lib}/libc10.so (0x1)',
             f'libtorch.so => {torch_lib}/libtorch.so (0x2)',
             'libfabric.so.1 => /usr/lib/libfabric.so.1 (0x3)']
    if failure in {'c10', 'torch'}:
        index = 0 if failure == 'c10' else 1
        lines[index] = ('libc10.so' if index == 0 else 'libtorch.so') + ' => not found'
    elif failure == 'other':
        lines.append('libnuma.so.1 => not found')
    elif failure == 'wrong-torch':
        lines[1] = 'libtorch.so => /unrelated/libtorch.so (0x2)'

    def ldd(argv, **kwargs):
        assert argv == ['ldd', str(tmp_path / 'ep.so')]
        assert kwargs['env']['LD_LIBRARY_PATH'] == f'{torch_lib}:/canonical/network/lib'
        return '\n'.join(lines)

    monkeypatch.setattr(module.subprocess, 'check_output', ldd)
    if failure:
        with pytest.raises(AssertionError):
            module.linked_dependencies(tmp_path / 'ep.so', torch_lib)
    else:
        assert 'libfabric.so.1 => /usr/lib/' in module.linked_dependencies(tmp_path / 'ep.so', torch_lib)
    assert module.os.environ['LD_LIBRARY_PATH'] == '/canonical/network/lib'


def test_preloaded_library_import_and_fresh_ldd_have_distinct_search_scopes(tmp_path, monkeypatch):
    """Exercise real ELF loading with tiny CPU fixtures, not Torch/GPU acceptance."""
    compiler = shutil.which('cc')
    if compiler is None or shutil.which('ldd') is None:
        pytest.skip('CPU ELF compiler and ldd required')
    torch_lib = tmp_path / 'torch/lib'
    torch_lib.mkdir(parents=True)
    sources = dict(c10='int c10_value(void) { return 7; }',
                   torch='extern int c10_value(void); int torch_value(void) { return c10_value(); }',
                   ep='extern int c10_value(void); extern int torch_value(void); int result(void) { return c10_value()+torch_value(); }')
    for name, source in sources.items():
        (tmp_path / f'{name}.c').write_text(source)
    for name in ('c10', 'torch'):
        command = [compiler, '-shared', '-fPIC', f'-Wl,-soname,lib{name}.so',
                   str(tmp_path / f'{name}.c'), '-o', str(torch_lib / f'lib{name}.so')]
        if name == 'torch':
            command += ['-L', str(torch_lib), '-lc10']
        subprocess.run(command, check=True, capture_output=True)
    extension = tmp_path / 'ep.so'
    subprocess.run([compiler, '-shared', '-fPIC', str(tmp_path / 'ep.c'), '-L', str(torch_lib),
                    '-ltorch', '-lc10', '-o', str(extension)], check=True, capture_output=True)
    monkeypatch.delenv('LD_LIBRARY_PATH', raising=False)
    script = ('import ctypes; '
              f'ctypes.CDLL({str(torch_lib / "libc10.so")!r}, mode=ctypes.RTLD_GLOBAL); '
              f'ctypes.CDLL({str(torch_lib / "libtorch.so")!r}, mode=ctypes.RTLD_GLOBAL); '
              f'assert ctypes.CDLL({str(extension)!r}).result() == 14')
    subprocess.run([sys.executable, '-c', script], check=True, capture_output=True)
    raw = subprocess.check_output(['ldd', str(extension)], text=True)
    assert 'not found' in raw
    assert 'not found' not in component_module().linked_dependencies(extension, torch_lib)
    assert 'LD_LIBRARY_PATH' not in component_module().os.environ


@pytest.mark.parametrize('metrics,message', [
    ((0.009, 0.002, 0.003, 0.001), None),
    ((float('nan'), 0.002, 0.003, 0.001), 'Nonfinite'),
    ((-0.1, 0.002, 0.003, 0.001), 'negative'),
    ((0.009, 0.002, 0.02, 0.001), 'AITER gradient exceeds precision'),
    ((0.009, 0.002, 0.003, 0.02), 'math control exceeds precision'),
    ((0.1, 0.002, 0.003, 0.001), 'upstream BF16-control'),
])
def test_attention_gradient_error_gate(metrics, message):
    validate = runpy.run_path(str(APP / 'tests/primus/attention-accuracy.py'))['validate_gradient_error']
    if message is None:
        validate(*metrics)
    else:
        with pytest.raises(AssertionError, match=message):
            validate(*metrics)
