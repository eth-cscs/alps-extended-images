# Apertus2 vLLM on Alps

Apertus2 vLLM serving images built from `swiss-ai/vllm` release tags.
The CUDA/GH200 images use `pytorch-cuda:26.07-py3` and build the Apertus2 vLLM fork, UCCL EP/P2P, the `deep_ep` wrapper, NIXL 1.3.2 with its UCCL plugin, and Mooncake with the CXI transport from pinned sources.
The ROCm/MI300A image uses `pytorch-rocm:rocm10.0-ubuntu24.04-py3.12-torch2.13` and follows [`apps/vllm/Containerfile.rocm`](../vllm/Containerfile.rocm): AITER, UCCL-EP over CXI, and Mooncake with the CXI transport for KV transfer.
All images preserve the base Torch stack.

| Target | Image | Containerfile | vLLM tag | Wheel version |
|--------|-------|---------------|----------|---------------|
| `cuda` | `vllm-apertus2-cuda` | `Containerfile` | [`v0.28.0+Apertus2.2`](https://github.com/swiss-ai/vllm/releases/tag/v0.28.0%2BApertus2.2) | `0.28.0+apertus2.2` |
| `v031-cuda` | `vllm-apertus2-v031-cuda` | `Containerfile.v031` | [`v0.31.0+Apertus2.2`](https://github.com/swiss-ai/vllm/releases/tag/v0.31.0%2BApertus2.2) | `0.31.0+apertus2.2` |
| `v031-rocm` | `vllm-apertus2-v031-rocm` | `Containerfile.v031.rocm` | [`v0.31.0+Apertus2.2`](https://github.com/swiss-ai/vllm/releases/tag/v0.31.0%2BApertus2.2) | `0.31.0+apertus2.2` |

The two CUDA Containerfiles differ only in `VLLM_REF`, `VLLM_VERSION_OVERRIDE`, the `use_existing_torch.py` path (vLLM 0.31 moved it to `tools/`), and the vLLM patch step, which only the 0.28 target has.
`v0.31.0+Apertus2.2` adds Apertus 2 architecture versions 0.3 (`embedding_norm`) and 0.4 (`residual_gate` with `pre_affine`) from [swiss-ai/vllm#39](https://github.com/swiss-ai/vllm/pull/39).
The 0.28 target does not support them.
Each image sets `ALPS_VLLM_APERTUS2_VERSION` to the wheel version, and the build check and smoke test assert it.
vLLM 0.31 uses Model Runner V2 by default; set `VLLM_USE_V2_MODEL_RUNNER=0` to select V1.

All targets pin UCCL to `uccl-project/uccl@9254733c3b69f3054b8f828c646cde2965e599a6` (`main`, 2026-12-20).
It includes the runtime EP configuration overrides (#1056) and the CXI hybrid MR descriptor, proxy pinning, and warp quiet changes (#1137, #1139, #1143).
It also includes the CXI teardown close order fix (#1149), which prevents a libfabric crash when the NIXL UCCL backend recreates endpoints, and the EP RDMA scratch double-free fix (#1168).
Since #1152, EP init fails when the ranks of a group use different `Buffer` configurations, for example when `UCCL_EP_DISPATCH_CONFIG` is set on one rank only.

The `cuda` (vLLM 0.28) target applies `patches/cuda/vllm/` to the vLLM source before the build.
`0001-apertus2-kda-aligned-in-proj.patch` backports [swiss-ai/vllm#35](https://github.com/swiss-ai/vllm/pull/35): it puts `f_a` before `beta` in the fused KDA input projection and pads its TP-local row to a multiple of 16, so GH200 uses sm90 GEMM kernels for it.
Only the model file is backported; the upstream test changes are not in the image.
`v0.31.0+Apertus2.2` already includes swiss-ai/vllm#35, so the 0.31 targets do not apply the patch.

## Apertus 2 chat serving

All targets install the [apertus-common](https://github.com/swiss-ai/apertus-common#serve-with-vllm) vLLM plugin through `sources/install-apertus-common.sh`, pinned by `APERTUS_COMMON_REF` in each Containerfile.
The plugin registers the `apertus2` tokenizer mode, renderer, reasoning parser, and tool parser through the `vllm.general_plugins` entry point, so an Apertus 2 instruct checkpoint serves `/v1/chat/completions` without a chat template:

```bash
vllm serve <checkpoint> --tokenizer-mode apertus2 --reasoning-parser apertus2 \
  --enable-auto-tool-choice --tool-call-parser apertus2
```

The plugin is a temporary integration; read its README for the request options it rejects and the endpoints it does not cover.
Without these flags, vLLM serves as before.

apertus-common declares Python `>=3.13`, but the images run Python 3.12.
The installer uses `pip install --ignore-requires-python`, and the CUDA build check accepts this one `uv pip check` finding and no other.
The installer constrains `vllm`, `transformers`, and `torch` to the installed versions; the plugin only upgrades `tokenizers` to `0.23.3`.
The plugin targets vLLM 0.28, so `patches/common/apertus-common/` adapts it to vLLM 0.31; both patches change nothing on vLLM 0.28:

- `0001-vllm-031-protocol-import.patch` imports the OpenAI delta models from their vLLM 0.31 module and falls back to the vLLM 0.28 module.
- `0002-vllm-031-shared-parser-engine.patch` serves both `apertus2` parser flags with one `Apertus2Parser`.
  vLLM 0.28 collapses reasoning and tool adapters that share a parser engine into that engine; vLLM 0.31 composes them in a `DelegatingParser`, where the plugin refuses every request.
  The patch wraps `ParserManager.get_parser` for `apertus2` only, so `--tool-strict-level` does not apply to it.

The installer and the GPU smoke tests import every plugin module that vLLM loads, because `register()` only records module paths, and check that both flags select `Apertus2Parser`.
On ROCm, importing vLLM reads the GPU architecture, so the ROCm build sets `APERTUS_COMMON_VLLM_CHECK=0` and checks only the entry point; the ROCm GPU smoke test runs the other checks.

## ROCm image

The ROCm recipe reuses the `apps/vllm` ROCm build helpers, copied to `sources/` so that this app's content hash covers them.
It applies these `git format-patch` series from `patches/rocm/` with `git apply --check` before `git apply`:

| Directory | Patches | Source |
|-----------|---------|--------|
| `aiter/` | MI300A XCD count and GLM-5.3 tuning tables | Same as `apps/vllm/patches/rocm/aiter` (AITER `v0.1.23`) |
| `vllm/` | DeepEP HT CUDA-graph guard, bundled `triton_kernels`, bench cached tokens, two ROCm 10 build fixes | `apps/vllm/patches/{common,rocm}/vllm`, renumbered; all apply to `v0.31.0+Apertus2.2` |
| `uccl/` | Physical-rank CXI domain selection, shared-barrier cleanup, four ROCm build fixes | `apps/vllm/patches/{common,rocm}/uccl`, renumbered |

UCCL `1c9e39bb` differs from the `e22a3e8f` pin of `apps/vllm`:

- `0001-cxi-use-physical-gpu-rank.patch` is rebased: upstream still selects `cxi<local_rank>` from the logical device. The rebase also makes the NUMA lookup of #1139 use the physical rank.
- `0002-serialize-shared-barrier-cleanup.patch` is rebased: #1168 removed the `rdma_buffer_is_host_allocated` argument from its context.
- `serialize-cxi-initialization` is dropped: upstream serializes CXI setup across proxy threads (#1101, #1109).
- `rocm-check-runtime-topk-warp-capacity` is dropped: upstream checks the runtime top-k against the warp capacity (#1057).

ROCm tests in `tests-rocm/` check Apertus2 imports, the installed version, the apertus-common plugin, UCCL configuration overrides, and an SSSGLU Triton kernel on one GPU.
The Ray/RCCL UCCL-EP and AITER tests are copies of the `apps/vllm` tests.

## Mooncake

All targets build Mooncake `v0.3.13.post1` with the CXI transport through `sources/install-mooncake.sh`, a copy of the `apps/vllm` installer.
Mooncake links the libfabric of the base image, so it shares one libfabric instance with the NCCL/RCCL plugin.
`patches/common/mooncake/` holds the CXI topology discovery patch for the Store, the same patch as `apps/vllm/patches/common/mooncake`.
The CUDA images build Mooncake after NIXL and constrain it to the base Torch stack.
`tests/mooncake_smoke.sh` is a copy of the `apps/vllm` test.
It runs a host-memory and a GPU-memory self-transfer over CXI and a Store put/get on one node, and every target ships it.

## Serving examples

[Chonk and Megachonk examples](example/README.md) provide standalone `sbatch`
Bash launchers using the pinned, tested image and `allgather_reducescatter`.
They retain BF16 defaults and expose optional online FP8 scopes and Chonk EPLB.
The example EDF selects the validated content-hashed image. Override `CONTAINER_EDF`
to select another image. The moving `alps7-dev` tag requires CI promotion before use.

## Build and publish

Open a PR, then comment:

```text
cscs-ci run build-images
```

The existing pipeline discovers this app through `profile.env`, builds against
the canonical PyTorch 26.07 base, runs vetnode, the GPU import smoke test, and the Mooncake CXI test,
and promotes validated images to JFrog/GHCR under the repository's publish policy.
The stable JFrog refs are:

```text
jfrog.svc.cscs.ch/docker-group-csstaff/alps-images/vllm-apertus2-cuda:alps7-dev       # vLLM 0.28
jfrog.svc.cscs.ch/docker-group-csstaff/alps-images/vllm-apertus2-v031-cuda:alps7-dev  # vLLM 0.31
jfrog.svc.cscs.ch/docker-group-csstaff/alps-images/vllm-apertus2-v031-rocm:alps7-dev  # vLLM 0.31, ROCm
```

UCCL defaults to `UCCL_MAX_JOBS=8`. PR #64's follow-up build with 16 jobs failed
with `runtime/cgo: pthread_create failed: Resource temporarily unavailable`.
That trace does not establish an OOM kill. Its builder was an ARM64 Kubernetes
pod with a 400 GiB memory request/limit, not a Slurm CLI allocation. Eight jobs
reduce compiler concurrency; a new CI build must verify the mitigation.

## Runtime and validation

UCCL EP and P2P default to CXI with safe threading. NIXL uses its UCCL plugin
for disaggregated KV transfer. NCCL retains the base Alps AWS Libfabric plugin.
The runtime removes inherited NIXL wheels and installs source-built `nixl-cu13`
plus the `nixl` dispatcher. The build checks CUDA 13 binding selection, package
dependencies, and shared-library linkage. The shipped
GPU test checks Apertus2/GLM imports, the swiss-ai/vllm#35 shard order, the
apertus-common plugin, UCCL configuration overrides, and NIXL plugin discovery. It is not a multi-node serving validation.
