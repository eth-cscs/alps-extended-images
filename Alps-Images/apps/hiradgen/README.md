# HiRAD-Gen

The [HiRAD-Gen](https://github.com/MeteoSwiss/HiRAD-Gen) app provides atmospheric downscaling with regression and diffusion models on GH200.
It extends the PhysicsNeMo base selected in [profile.env](profile.env).
Training and inference require external datasets and, for inference, trained checkpoints; these are not included in the image.

## Image contents and compatibility

The app installs a pinned HiRAD source revision and its weather-data, evaluation, and GRIB dependencies.
The source pin and upstream commit date are recorded in [Containerfile](Containerfile).
The image keeps the source under `/opt/hiradgen` and ships app validation under `/opt/tests/hiradgen`.
The editable installation keeps upstream Hydra configuration files and shell launchers available in that source tree.
The app retains the vendor Torch, NumPy, and pandas versions in the base Python environment; it does not add a runtime virtual environment.
Pinned Anemoi, Cartopy, Earthkit, ecCodes, and COSMO resource versions are listed in [sources/requirements.txt](sources/requirements.txt).

Compatibility patches are under [patches/](patches/):

- The local `meteodata-lab` build (`0.7.2+alps.numpy24`) relaxes its NumPy upper bound from `<2.4` to `<2.5`.
- The local `anemoi-transform` build (`0.5.2+alps.pandas3`) permits pandas 3 and fixes station-altitude assignment for its copy-on-write behavior.
- The local `covjsonkit` build (`0.2.28+alps.pandas3`) permits pandas 3 for Earthkit's CoverageJSON support.
- A HiRAD dataset patch preserves the channel axis when loading a single static field.
- A HiRAD trainer patch avoids repeated distributed initialization, uses Torch's current buffer-sync argument, and detaches loss metrics before aggregation.

Earthkit 0.x retains the field API required by these Anemoi releases.
The official ECMWF binary bundle supplies native ecCodes 2.47.3, CLI tools under `/opt/eccodes/bin`, and embedded samples and definitions.
The image registers the ecCodes and Eckit library directories with the dynamic loader; it does not install Ubuntu's older ecCodes package or replace user sample/definition paths.

## Build

Generate local build scripts from the repository root:

```bash
manual-build/manual-build.sh base cuda physicsnemo 26.11
manual-build/manual-build.sh app hiradgen cuda
```

Build the base before the app; see the [manual build workflow](../../../manual-build/README.md) for script execution and overrides.
CI builds the app from the canonical base ref only after base validation, then runs CUDA node checks, synthetic-data checks, and the distributed-training smoke test before promotion.

## Validation

### Single-GPU smoke

Run `/opt/tests/hiradgen/smoke.sh` inside a GPU-enabled container; the launcher sets a single-process rank layout even inside a Slurm or MPI allocation.
It checks entry-point configuration, synthetic regression/diffusion training, GRIB and CoverageJSON round trips, Anemoi/Zarr loading and transformations, regridding, and numerical weather operators.
The single-GPU checks do not need external datasets and do not measure forecast skill or multi-node training.

### Distributed training

The distributed-training test runs `/opt/tests/hiradgen/distributed_train.sh` once per Slurm task, with its rank layout and time limit configured in [ci.yaml](ci.yaml).
It generates deterministic node-local Anemoi/Zarr regular-grid fixtures and exercises the real `hirad.training.train` entry point, DDP, Adam, and checkpoint code without private datasets or downloaded weights.
The CI models disable unused-parameter detection with `training.perf.find_unused_parameters=false`; the driver checks that every trainable parameter receives a gradient.
Other training configurations retain upstream's default detection; use the Hydra override `+training.perf.find_unused_parameters=false` only when all trainable parameters participate in every step.
The launcher runs fresh and resumed regression training, then fresh diffusion training conditioned on the regression checkpoint and resumed diffusion training.
The driver checks rank/host/GPU placement, distinct rank inputs, finite losses and gradients, nonzero synchronized parameter updates, and restored optimizer state and training counters.
CI requires the image's `AWS Libfabric` NCCL network implementation with the CXI provider; missing OFI support must fail rather than fall back to TCP.
Checkpoints stay in a job-unique directory under the shared `CI_PROJECT_DIR` workspace; the driver verifies cross-node visibility and refuses to overwrite a previous run.
This is a short FP32 training-correctness smoke test, not a forecast-skill, production-data, convergence, or scaling benchmark.

For a single-node `torchrun --no-python` run, set:

- `HIRAD_DISTRIBUTED_EXPECTED_NODES=1`.
- `HIRAD_DISTRIBUTED_EXPECTED_WORLD_SIZE` to the local rank count.
- `HIRAD_DISTRIBUTED_REQUIRE_OFI=0`.
- `HIRAD_DISTRIBUTED_WORK_DIR` to a new shared checkpoint directory.

The launcher accepts standard `RANK`, `LOCAL_RANK`, `WORLD_SIZE`, `MASTER_ADDR`, and `MASTER_PORT` variables for local runs and never deletes an explicit work directory.
