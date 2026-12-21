# `nemo-rl` container image

This image supports Megatron training and generation with Apertus2 MoE kernels.
It also includes the Apertus2 vLLM fork for generation. The pinned NeMo-RL,
Megatron-Core, Megatron-Bridge and Gym sources are installed in the image,
with release patches already applied. Normal launches need no source checkouts
or runtime patching.

## Examples

See [`example/`](example/README.md) for Chonk GSM8K training with AdamW or Muon/MD,
using Megatron training and either vLLM or Megatron generation.

[`example/vllm/nemo-gym/`](example/vllm/nemo-gym/) uses a remote NeMo Gym math
verifier.

[`blueprints/`](blueprints/README.md) describes the GSM8K examples in a machine-readable form,
for tools that launch them, such as the FirecREST UI.

## Build

Run the [manual-build workflow](../../../manual-build/README.md) from the
repository root. This workflow selects the canonical base image.

Build timestamps, commit metadata and image labels are applied at the end of the final runtime stage.
When the base image and component inputs are unchanged, metadata-only changes do not invalidate software-build layers.
The TorchMemorySaver preload is enabled after the final `RUN` because it requires the CUDA driver library supplied at runtime.
The vLLM requirements patch installs Humming without its optional CUDA wheel toolkit, preserving the CUDA toolkit supplied by the Alps base in both the builder and runtime stages.

## Runtime and additions

The image keeps the base image's Torch, Triton and NumPy versions.
It includes the remote Gym client. Gym can still create isolated server venvs
for local environments. See
[`sources/package-additions.in`](sources/package-additions.in) for package pins.

NemoLens 0.1.0 requires Python `>=3.13` in its package metadata.
This Python 3.12 image overrides that metadata for the NemoLens wheel only.
The SDK and OTLP exporters use the base OpenTelemetry 1.45.1 and protobuf 6.33.6 packages.
Ray's Prometheus exporter is pinned to `0.66b1` to match that SDK; the image build and package-additions smoke check its import and version.

The image preloads TorchMemorySaver's CUDA 13 hook. Applications still use its
region/pause/resume API. Set `LD_PRELOAD=` to disable the hook.
NemoRun's TorchX dependency uses the `urllib3` pin in `package-additions.in`.
The image does not include FlashMLA, Diffusers or qwen-vl-utils.

## Source stack and development

[`sources/install-training-stack.sh`](sources/install-training-stack.sh) pins the
source revisions, merges the NeMo fixes and applies [`patches/`](patches/) at build time. The image records source revisions,
patched tree hashes and patch checksums under `/opt/alps/`.

For development, use the launcher's
[development overrides](example/README.md#development-overrides) or external
experiment tools. Select a checkout or ref, PRs and patches for each component.
Put validated changes into the next image release.
Normal launches do not fetch or patch code.

Linters, type checkers and upstream test plugins are not added to the runtime
image. Install them only when needed, for example into a scratch-local venv:

```bash
uv venv --system-site-packages "$SCRATCH/tmp/nemo-rl-tests/venv"
uv pip install --python "$SCRATCH/tmp/nemo-rl-tests/venv/bin/python" \
  -r /opt/tests/nemo-rl/requirements.txt
```

## Smoke-test scope

`/opt/tests/nemo-rl/import-smoke.sh` checks GPU imports and selected packages.
It checks the loaded NCCL library against the version recorded by the Alps base image, independently of Python wheel package versions.
The FlashInfer test runs the cached SM90a FP16 `silu_and_mul` kernel.
The NemoLens test exports a trace in memory.
