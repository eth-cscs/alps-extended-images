# Apertus-2 on Primus 26.8

`megatron-rocm` builds against the canonical `primus-rocm:26.8` base.
It preserves the vendor compute stack and uses the base image's Alps RCCL, Open MPI 5, and CXI/libfabric.
The base defaults to `NCCL_P2P_DISABLE=1`; workload launchers can override it.

## Build inputs

- [`versions.env`](versions.env) pins the UCCL and Emerging Optimizers sources and the before/after hashes of the patched FLA backward file.
- [`requirements.lock`](requirements.lock) pins the input FLA and `fla-core` wheels by hash.
- [`uccl-requirements.lock`](uccl-requirements.lock) lists the Python dependencies needed by the native UCCL build.

Only UCCL EP and the DeepEP wrapper are built; the serving and P2P libraries are not.
The [UCCL patch history](../../UCCL-PATCH-HISTORY.md) explains the two active HIP/CXI and Torch-owned stream patches.
Upstream UCCL #1168 covers the RDMA scratch-ownership fix; the local stream patch still protects tensor storage released after buffer destruction.

The [KDA backward patch](../../patches/primus268/fla/0001-release-kda-backward-tensors-earlier.patch) reproduces signed Chonk change `6c70d55a71e7fb4fca7de990015f6a3046193762`.
It drops Python references after their last use without changing any Triton kernels or the KDA gate.
The build rejects any change to the input or resulting `chunk_bwd.py` bytes.

## Runtime and validation

The image does not install Megatron or ship workload-specific GEMM tables or FLA overlays.
The job supplies its own Megatron source and runtime settings.
The image exports `AITER_JIT_DIR=/opt/aiter-jit`, where only `module_aiter_core` for `gfx942`/228 CUs is prebuilt.
Use a writable private cache for additional JIT compilation:

```bash
export AITER_JIT_DIR="${TMPDIR}/aiter-rank-${SLURM_PROCID:-0}"
mkdir -p "$AITER_JIT_DIR"
cp -r --no-preserve=mode /opt/aiter-jit/. "$AITER_JIT_DIR/"
```

Build checks verify the installed packages, UCCL native linkage and applied patches, AITER seed metadata, and the base's vendor-compute fingerprints.
Scheduled CI checks RCCL linkage, Newton–Schulz, and AITER attention on one GPU, and exact BF16 UCCL dispatch/combine and buffer lifetime on two nodes.
Those are component checks; training, checkpoint/resume, numerical parity, and throughput require separate workload runs.
