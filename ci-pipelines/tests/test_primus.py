"""Primus uses the ordinary ROCm graph, with pinned upstreams and SDK layout guards."""
import json
import os
import re
from pathlib import Path
import shutil
import subprocess
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]


def bash(command, cwd=ROOT, check=True):
    env = dict(os.environ, IMAGE_PREFIX='localhost/alps-images', GHCR_IMAGE_PREFIX='localhost/ghcr',
               ALPS_REV='alps7-dev', CI_COMMIT_SHA='a'*40, CI_COMMIT_SHORT_SHA='aaaaaaa',
               CSCS_CI_ORIG_CLONE_URL='https://example.invalid/repo.git')
    value = subprocess.run(['bash', '-c', command], cwd=cwd, env=env, text=True, capture_output=True)
    if check: assert value.returncode == 0, value.stdout + value.stderr
    return value


def test_primus_base_refs_manual_and_ci_args_agree(tmp_path):
    version, rocm, layout = '26.8', '10.1.0', 'wheel'
    value = bash(f'source ci-pipelines/helpers/meta.sh; rocm_base_refs primus {version}').stdout.split()
    assert value[0].startswith('docker.io/rocm/primus@sha256:')
    assert value[1] == 'Alps-Images/ROCm/Containerfile.primus-alps'
    assert value[2].startswith(f'localhost/alps-images/primus-rocm:{version}-alps7-dev-')
    script = bash(f'manual-build/manual-build.sh base rocm primus {version}').stdout
    assert f'--build-arg ROCM_VERSION="{rocm}"' in script
    assert f'--build-arg ALPS_ROCM_VERSION="{rocm}"' in script
    assert f'--build-arg ROCM_SDK_LAYOUT="{layout}"' in script
    assert '--build-arg ROCM_REBUILD_RCCL="1"' in script
    assert '--build-arg ROCM_PRESERVE_COMPUTE="1"' in script
    assert value[2] in script
    path = tmp_path/'build.env'
    bash(f'source ci-pipelines/helpers/skopeo.sh; source ci-pipelines/helpers/meta.sh; write_base_build_env {path} rocm primus {version}')
    variables = dict(line.split('=',1) for line in path.read_text().splitlines())
    assert variables['CANON_IMAGE_REF'] == value[2]
    assert variables['ROCM_VERSION'] == rocm
    assert variables['ALPS_ROCM_VERSION'] == rocm
    template = yaml.safe_load((ROOT/'ci-pipelines/child-templates.yaml').read_text())['.child-rocm-base-build-template']
    args = json.loads(template['variables']['DOCKER_BUILD_ARGS'])
    assert {'ALPS_ROCM_VERSION','ROCM_SDK_LAYOUT','ROCM_PRESERVE_COMPUTE'} <= set(args)


def test_system_bootstrap_uses_existing_sdk_without_pip(tmp_path):
    root = tmp_path/'rocm'
    for relative in ('include/hip/hip_runtime_api.h','include/hsa/hsa.h','.info/version'):
        path = root/relative;path.parent.mkdir(parents=True,exist_ok=True)
        path.write_text('7.2.1-12345' if relative.endswith('version') else '')
    value = bash(f'set -euo pipefail; source Alps-Images/ROCm/install-alps-rocm-components.sh; '
                 f'ROCM_VERSION=7.2.1; ROCM_PATH={root}; '
                 'register_rocm_sdk_ldconfig() { :; }; persist_rocm_sdk_env() { :; }; record_alps_version_var() { :; }; '
                 'bootstrap_rocm_system; printf "PREFIX=%s\n" "$ROCM_BUILD_PREFIX"')
    assert f'PREFIX={root}' in value.stdout
    wrong = bash(f'set -euo pipefail; source Alps-Images/ROCm/install-alps-rocm-components.sh; '
                 f'ROCM_VERSION=7.14.0; ROCM_PATH={root}; die() {{ echo "$*" >&2; exit 1; }}; bootstrap_rocm_system',check=False)
    assert wrong.returncode != 0
    assert 'differs from requested' in wrong.stderr


def test_preserved_wheel_bootstrap_cannot_install_missing_runtime():
    value = bash('set -euo pipefail; source Alps-Images/ROCm/install-alps-rocm-components.sh; '
                 'die() { echo "$*" >&2; exit 1; }; '
                 'rocm_sdk_distribution_present() { return 1; }; '
                 'ROCM_VERSION=10.1.0; ROCM_PYTHON=/does/not/exist; '
                 'ROCM_PRESERVE_COMPUTE=1; RCCL_GPU_TARGETS=gfx942; '
                 'ROCM_LIBRARIES_REPO=; ROCM_LIBRARIES_COMMIT=; install_rocm_sdk_wheels',check=False)
    assert value.returncode != 0
    assert 'refusing to install/replace' in value.stderr


def test_primus_profile_changes_invalidate_the_selected_base(tmp_path):
    for name in ('Alps-Images','ci-pipelines'):
        shutil.copytree(ROOT/name,tmp_path/name,ignore=shutil.ignore_patterns('__pycache__'))
    shutil.copyfile(ROOT/'.dockerignore',tmp_path/'.dockerignore')
    command='source ci-pipelines/helpers/meta.sh; rocm_base_refs primus 26.8'
    before=bash(command,cwd=tmp_path).stdout.split()[2]
    profile=tmp_path/'Alps-Images/ROCm/primus-26.8/profile.env'
    profile.write_text(profile.read_text().replace('ROCM_PRESERVE_COMPUTE="1"','ROCM_PRESERVE_COMPUTE="0"'))
    assert bash(command,cwd=tmp_path).stdout.split()[2] != before


def test_primus_app_uses_canonical_base_and_self_contained_tests():
    variant = 'megatron-rocm'
    base = bash('source ci-pipelines/helpers/meta.sh; rocm_base_refs primus 26.8').stdout.split()[2]
    fields = bash(f'source ci-pipelines/helpers/meta.sh; app_refs apertus-2 {variant}').stdout.split()
    assert fields[0] == base
    assert fields[1] == 'Alps-Images/apps/apertus-2/Containerfile.megatron.rocm'
    assert fields[3] == 'localhost/alps-images/apertus-2-megatron-rocm:alps7-dev'
    copy_paths = [line.split()[1] for line in (ROOT/fields[1]).read_text().splitlines()
                  if line.startswith('COPY ') and '/patches/' in line.split()[1]]
    assert copy_paths == [
        'Alps-Images/apps/apertus-2/patches/primus268/uccl/',
        'Alps-Images/apps/apertus-2/patches/primus268/fla/',
    ]
    script = bash(f'manual-build/manual-build.sh app apertus-2 {variant}').stdout
    assert f'--build-arg BASE_IMAGE="{base}"' in script
    tests = yaml.safe_load((ROOT/'Alps-Images/apps/apertus-2/ci.yaml').read_text())['tests'][variant]
    assert {test['name'] for test in tests} == {'stack-smoke', 'uccl-internode'}
    assert tests[0]['script'] == ['python3 /opt/tests/apertus-2/primus/check-stack.py']
    lifetime = next(test for test in tests if test['name'] == 'uccl-internode')
    assert lifetime['script'] == ['python3 /opt/tests/apertus-2/primus/uccl-lifetime-smoke.py']
    assert lifetime['variables']['SLURM_NTASKS_PER_NODE'] == '4'
    assert lifetime['variables']['SLURM_GPU_BIND'] == 'none'


def test_rocm_app_source_list_matches_containerfile_copies():
    app = 'Alps-Images/apps/apertus-2'
    recipe = (ROOT/app/'Containerfile.megatron.rocm').read_text()
    copied_sources = [
        fields[1].removeprefix(f'{app}/')
        for line in recipe.splitlines()
        if (fields := line.split()) and fields[0] == 'COPY' and fields[1].startswith(f'{app}/sources/')
    ]
    declared_sources = bash(
        f'source ci-pipelines/helpers/meta.sh; profile_value {app}/profile.env MEGATRON_ROCM_SOURCE_FILES'
    ).stdout.split()
    assert copied_sources
    assert sorted(declared_sources) == sorted(copied_sources)


def test_rocm_image_and_tests_do_not_bundle_the_reference():
    app = ROOT/'Alps-Images/apps/apertus-2'
    for pattern in ('sources/primus/vendor/*', 'sources/primus/configs/**/*',
                    'sources/primus/*-pins.sh', 'patches/primus268/megatron/*'):
        assert not any(path.is_file() for path in app.glob(pattern)), pattern
    recipe = (app/'Containerfile.megatron.rocm').read_text()
    assert '/opt/megatron-lm' not in recipe
    assert 'reference.env' not in recipe
    assert 'kda-gate.py' not in recipe
    assert 'reference.env' not in (app/'ci.yaml').read_text()


def test_primus_system_aql_policy_is_late_and_not_shared_network_policy():
    text=(ROOT/'Alps-Images/ROCm/Containerfile.primus-alps').read_text()
    policy=text.index('ENV DEBUG_CLR_AQL_DEV_QUEUE=0')
    assert text.index('--compare /opt/alps/primus-compute-before.json') < policy
    assert policy < text.index('ARG OCI_SOURCE=')
    assert 'DEBUG_CLR_AQL_DEV_QUEUE' not in (ROOT/'Alps-Images/common/alps-runtime.common.env').read_text()
    assert 'DEBUG_CLR_AQL_DEV_QUEUE' not in (ROOT/'Alps-Images/ROCm/Containerfile.rocm-alps').read_text()
    assert 'GPU_USE_DEVICE_QUEUE=' not in text



def test_primus_build_stages_keep_component_cache_boundaries():
    recipe=(ROOT/'Alps-Images/ROCm/Containerfile.primus-alps').read_text()
    check_copy = 'COPY Alps-Images/ROCm/${ROCM_VARIANT_DIR}/sources/check-compute.py /opt/alps/check-primus-compute.py'
    assert recipe.index('ARG ROCM_VARIANT_DIR') < recipe.index(check_copy) < recipe.index(
        'check-primus-compute.py --write'
    ) < recipe.index('install-alps-rocm-stack.sh bootstrap')
    assert recipe.index('sources/purge-network.sh') < recipe.index('install-alps-rocm-stack.sh boost')
    assert recipe.index('install-alps-rocm-stack.sh ucc') < recipe.index(
        'install-alps-rocm-stack.sh ompi'
    ) < recipe.index('install-alps-rocm-stack.sh aws-ofi')
    assert recipe.index('install-alps-rocm-stack.sh aws-ofi') < recipe.index('install-alps-rocm-stack.sh tests')
    cleanup=(ROOT/'Alps-Images/ROCm/primus-26.8/sources/purge-network.sh').read_text()
    assert 'install-alps-rocm-stack.sh purge' in cleanup


def test_primus_copy_sources_exist_in_build_context():
    recipe = ROOT/'Alps-Images/ROCm/Containerfile.primus-alps'
    for line in recipe.read_text().splitlines():
        if line.startswith('COPY '):
            _, source, _ = line.split()
            path = ROOT/source.replace('${ROCM_VARIANT_DIR}', 'primus-26.8')
            assert path.is_file() or any(child.is_file() for child in path.rglob('*')), line


def test_retired_primus_selectors_cannot_build():
    base = yaml.safe_load((ROOT/'Alps-Images/ROCm/ci.yaml').read_text())['variants']
    app = ROOT/'Alps-Images/apps/apertus-2'
    assert [entry['variant'] for entry in base if entry['name'] == 'primus'] == ['26.8']
    tests = yaml.safe_load((app/'ci.yaml').read_text())['tests']
    variants = bash('source Alps-Images/apps/apertus-2/profile.env; printf "%s" "$APP_VARIANTS"').stdout.split()
    assert [name for name in variants if name.endswith('-rocm')] == ['megatron-rocm']
    assert [name for name in tests if name.endswith('-rocm')] == ['megatron-rocm']
    assert bash('manual-build/manual-build.sh base rocm primus 26.3', check=False).returncode != 0
    assert bash('manual-build/manual-build.sh app apertus-2 megatron-primus263-rocm', check=False).returncode != 0
    assert bash('manual-build/manual-build.sh app apertus-2 megatron-primus268-rocm', check=False).returncode != 0


def test_primus_uses_shared_openmpi5_installer():
    text=(ROOT/'Alps-Images/ROCm/Containerfile.primus-alps').read_text()
    assert 'RUN bash /opt/alps/install-alps-rocm-stack.sh ompi\n' in text
    assert 'mpi-install.sh' not in text
    stack=(ROOT/'Alps-Images/ROCm/install-alps-rocm-stack.sh').read_text()
    assert re.search(r'ompi\)\s+build_ompi',stack)
    default=bash('unset OMPI_VER; source Alps-Images/common/alps-stack-versions.env; printf "%s" "$OMPI_VER"').stdout
    assert default.startswith('5.')
    common=(ROOT/'Alps-Images/common/install-alps-hpc-stack.sh').read_text()
    assert 'release/open-mpi/v5.0/' in common


def test_primus_inputs_follow_existing_hash_scopes(tmp_path):
    for name in ('Alps-Images','ci-pipelines'):
        shutil.copytree(ROOT/name,tmp_path/name,ignore=shutil.ignore_patterns('__pycache__'))
    shutil.copyfile(ROOT/'.dockerignore',tmp_path/'.dockerignore')
    commands=[f'rocm_base_refs {v["name"]} {v["variant"]}' for v in
              yaml.safe_load((ROOT/'Alps-Images/ROCm/ci.yaml').read_text())['variants']]
    rocm_app = 'app_refs apertus-2 megatron-rocm'
    commands.append(rocm_app)
    commands += ['app_refs apertus-2 '+v for v in ('megatron-base-cuda', 'megatron-cuda')]
    def refs():
        return {cmd:bash('source ci-pipelines/helpers/meta.sh; '+cmd,cwd=tmp_path).stdout.split()[2] for cmd in commands}
    before=refs()
    primus_only = {'rocm_base_refs primus 26.8', rocm_app}
    inputs = [(tmp_path/'Alps-Images/ROCm'/path, primus_only) for path in (
        'primus-26.8/sources/purge-network.sh', 'primus-26.8/sources/check-compute.py',
    )]
    # Base hashes deliberately cover the complete shared patch tree.
    # All registered bases, CUDA and ROCm, hash this tree.
    inputs.append((tmp_path/'Alps-Images/patches/libfabric/fi_writemsg.f826281.patch', set(commands)))
    app = tmp_path/'Alps-Images/apps/apertus-2'
    inputs += [
        (app/'patches/primus268/uccl/0001-alps-cxi-rocm-ep.patch', {rocm_app}),
        (app/'sources/megatron/versions.env', {'app_refs apertus-2 megatron-cuda'}),
        (app/'sources/requirements.txt', {'app_refs apertus-2 megatron-base-cuda'}),
        (app/'sources/primus/README.md', set()),
        (app/'README.md', set()),
    ]
    for path, expected in inputs:
        original=path.read_text()
        try:
            path.write_text(original+'\n# content-invalidation probe\n')
            after=refs()
            changed={cmd for cmd in commands if before[cmd]!=after[cmd]}
            assert changed == expected, path
        finally:
            path.write_text(original)


def test_rccl_test_hip_options_survive_cmake_deduplication(tmp_path):
    import shlex
    if not shutil.which('cmake') or not shutil.which('c++'):
        pytest.skip('CMake and a C++ compiler are needed to generate real compile commands')
    source=tmp_path/'projects/rccl-tests/src';source.mkdir(parents=True)
    (source/'common.cpp').write_text('int common() { return 0; }\n')
    (source/'perf.cpp').write_text('int main() { return 0; }\n')
    (source/'CMakeLists.txt').write_text(
        'cmake_minimum_required(VERSION 3.16)\nproject(rccl_flag_regression LANGUAGES CXX)\n'
        # Reproduce upstream HIP's existing language selection and duplicated options.
        'add_compile_options(-x hip)\nset(HIP_COMMON_SOURCES common.cpp)\n'
        'add_library(rccl_common OBJECT ${HIP_COMMON_SOURCES})\n'
        'add_executable(all_reduce_perf perf.cpp)\n')
    # Keep this regression entirely within pytest temporary storage.
    installer=(ROOT/'Alps-Images/ROCm/install-alps-rocm-components.sh').read_text()
    installer=installer.replace('/tmp/rccl-tests-force-include.h',str(tmp_path/'force-include.h'))
    helper=tmp_path/'components.sh';helper.write_text(installer)
    bash(f'source {helper}; ROCM_VERSION=10.1.0; RCCL_TESTS_GPU_TARGETS=gfx942; '
         f'ROCM_SYSTEMS_SRC_DIR={tmp_path}; patch_rocm_rccl_test_sources')
    subprocess.run(['cmake','-S',str(source),'-B',str(tmp_path/'build'),
                    '-DCMAKE_EXPORT_COMPILE_COMMANDS=ON'],check=True,capture_output=True,text=True)
    commands=json.loads((tmp_path/'build/compile_commands.json').read_text())
    assert len(commands)==2
    for item in commands:
        args=shlex.split(item['command'])
        assert '-xhip' in args and '--offload-arch=gfx942' in args
        assert all(args[i+1]=='hip' for i,arg in enumerate(args) if arg=='-x'),args


def attention_accuracy_policy():
    import runpy
    return runpy.run_path(str(ROOT/'Alps-Images/apps/apertus-2/tests/primus/attention-accuracy.py'))


def test_attention_policy_is_release_pinned_and_adds_global_error_guard():
    policy=attention_accuracy_policy()
    assert policy['UPSTREAM_REVISION']=='b4d9154d125e09efbe098d986e40fea3549c1244'
    result=policy['validate_gradient_error'](0.009,0.002,0.003,0.001)
    assert result['max_abs_bound']==0.02
    assert result['relative_l2_bound']==2**-7


@pytest.mark.parametrize('metrics,message', [
    ((float('nan'),0.002,0.003,0.001),'Nonfinite'),
    ((0.009,0.002,float('inf'),0.001),'Nonfinite'),
    ((-0.1,0.002,0.003,0.001),'negative'),
    ((0.009,0.002,0.02,0.001),'AITER gradient exceeds precision'),
    ((0.009,0.002,0.003,0.02),'math control exceeds precision'),
    ((0.1,0.002,0.003,0.001),'upstream BF16-control'),
])
def test_attention_policy_rejects_nonfinite_widespread_and_outlier_errors(metrics,message):
    with pytest.raises(AssertionError,match=message):
        attention_accuracy_policy()['validate_gradient_error'](*metrics)
