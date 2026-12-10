"""Local Anemoi data and packaged Hydra configurations for real DDP training."""

from importlib.resources import files
from pathlib import Path

import numpy as np
import zarr
from hydra import compose, initialize_config_dir
from omegaconf import DictConfig, OmegaConf, open_dict


INPUT_CHANNELS = [
    "2t", "10u", "10v", "tcw", "t_850", "z_850", "u_850", "v_850",
    "t_500", "z_500", "u_500", "v_500", "tp",
]
OUTPUT_CHANNELS = ["2t", "10u", "10v", "tp"]
STATIC_CHANNELS = ["hsurf"]
START_DATE = "2020-01-01T00:00:00"
END_DATE = "2020-01-03T15:00:00"


def _write_store(path: Path, channels: list[str], side: int, margin: float) -> None:
    # The coarse grid extends beyond the target, but remains entirely inside the
    # dataset's 0.5-degree area selection. No interpolation extrapolation is needed.
    latitudes, longitudes = np.meshgrid(
        np.linspace(46.0 - margin, 47.0 + margin, side),
        np.linspace(7.0 - margin, 8.0 + margin, side),
        indexing="ij",
    )
    dates = np.arange(
        np.datetime64(START_DATE, "s"),
        np.datetime64(END_DATE, "s") + np.timedelta64(1, "h"),
        np.timedelta64(1, "h"),
    )
    time = np.arange(len(dates), dtype=np.float32)[:, None, None]
    x = (longitudes - 7.0).astype(np.float32)[None, :, :]
    y = (latitudes - 46.0).astype(np.float32)[None, :, :]
    values = np.empty((len(dates), len(channels), 1, side * side), dtype=np.float32)
    for index, channel in enumerate(channels):
        if channel == "hsurf":
            # Static in time, nonconstant in space: HiRAD computes its own std.
            field = np.broadcast_to(100.0 + 50.0 * x + 30.0 * y, (len(dates), side, side))
        else:
            # A strictly time-dependent component distinguishes every timestep,
            # including samples assigned to different InfiniteSampler ranks.
            field = (
                2.0 + index * 0.3 + time * (0.03 + index * 0.001)
                + 0.2 * x + 0.15 * y
                + 0.05 * np.sin((index + 1) * x + y + time * 0.1)
            )
        values[:, index, 0, :] = field.reshape(len(dates), -1)

    group = zarr.open_group(str(path), mode="w", zarr_format=2)
    group.attrs.update(
        variables=channels,
        frequency="1h",
        resolution="synthetic-regular-grid",
        field_shape=[side, side],
        start_date=START_DATE,
        end_date=END_DATE,
        missing_dates=[],
        constant_fields=[name for name in channels if name == "hsurf"],
    )
    group.create_array("data", data=values, chunks=(1, len(channels), 1, side * side))
    group.create_array("dates", data=dates)
    group.create_array("latitudes", data=latitudes.reshape(-1))
    group.create_array("longitudes", data=longitudes.reshape(-1))
    for name, operation in {
        "mean": np.mean,
        "stdev": np.std,
        "minimum": np.min,
        "maximum": np.max,
    }.items():
        group.create_array(name, data=operation(values, axis=(0, 2, 3)))


def create_fixture(directory: Path) -> None:
    """Write input.zarr (64x13x1x256) and target.zarr (64x5x1x4096).

    Stores contain 64 matching hourly samples, physical coordinates, field shapes,
    and per-variable statistics; the target's fifth variable is static orography.
    Each rank should use its own temporary directory, not the checkpoint root.
    """
    directory.mkdir(parents=True, exist_ok=True)
    _write_store(directory / "input.zarr", INPUT_CHANNELS, side=16, margin=0.25)
    _write_store(directory / "target.zarr", OUTPUT_CHANNELS + STATIC_CHANNELS, side=64, margin=0.0)


def training_config(
    work_dir: Path,
    fixture_dir: Path,
    stage: str,
    total_images: int,
    world_size: int,
) -> DictConfig:
    """Compose the installed HiRAD config for a fresh or resumed training phase.

    ``total_images`` is the cumulative target, not additional images on resume.
    The trainer appends checkpoints_{stage} to work_dir/{stage}; diffusion loads
    work_dir/regression/checkpoints_regression using HiRAD's normal loader.
    Architecture and checkpoint metadata are independent of duration and rank.
    """
    if stage not in {"regression", "diffusion"}:
        raise ValueError(f"Unsupported training stage: {stage}")
    if world_size < 1 or total_images < 1 or total_images % world_size:
        raise ValueError("total_images must be a positive multiple of world_size")

    config_dir = str(files("hirad").joinpath("conf"))
    with initialize_config_dir(version_base=None, config_dir=config_dir):
        cfg = compose(config_name=f"training_era_cosmo_{stage}")

    with open_dict(cfg):
        cfg.dataset.input_anemoi_dataset_path = str((fixture_dir / "input.zarr").resolve())
        cfg.dataset.target_anemoi_dataset_path = str((fixture_dir / "target.zarr").resolve())
        cfg.dataset.input_channel_names = INPUT_CHANNELS
        cfg.dataset.output_channel_names = OUTPUT_CHANNELS
        cfg.dataset.static_channel_names = STATIC_CHANNELS
        # Synthetic values use their actual store statistics, not precipitation
        # transforms fitted to the production data distribution.
        cfg.dataset.transform_channels = []
        cfg.dataset.transform_input_means = {}
        cfg.dataset.transform_input_stdevs = {}
        cfg.dataset.transform_output_means = {}
        cfg.dataset.transform_output_stdevs = {}
        # HiRAD doubles this to eight date-conditioning features.
        cfg.dataset.n_month_hour_channels = 4
        cfg.dataset.start_date = START_DATE
        cfg.dataset.end_date = END_DATE
        cfg.dataset.trim_edge = 0
        cfg.dataset.validation = False
        cfg.dataset.validation_start_date = START_DATE
        cfg.dataset.validation_end_date = END_DATE

        cfg.model.name = stage
        cfg.model.model_args.model_channels = 64
        cfg.model.model_args.channel_mult = [1, 2, 2, 2]
        cfg.model.model_args.num_blocks = 3
        cfg.model.model_args.attn_resolutions = []
        cfg.model.model_args.dropout = 0.0
        cfg.model.model_args.gridtype = "sinusoidal"
        cfg.model.model_args.N_grid_channels = 4

        cfg.training.hp.training_duration = total_images
        cfg.training.hp.batch_size_per_gpu = 1
        cfg.training.hp.total_batch_size = world_size
        cfg.training.hp.lr = 0.0002
        cfg.training.hp.lr_rampup = 0
        cfg.training.hp.lr_decay = 1
        cfg.training.hp.grad_clip_threshold = None
        cfg.training.perf.fp_optimizations = "fp32"
        cfg.training.perf.dataloader_workers = 0
        cfg.training.perf.songunet_checkpoint_level = 0
        cfg.training.perf.use_apex_gn = False
        cfg.training.perf.torch_compile = False
        # Both CI models use every trainable parameter; the observer checks this.
        cfg.training.perf.find_unused_parameters = False
        cfg.training.perf.profile_mode = False
        cfg.training.io.checkpoint_dir = str((work_dir / stage).resolve())
        # Periodic work is never reached; the real trainer still saves at done.
        cfg.training.io.print_progress_freq = total_images + world_size
        cfg.training.io.save_checkpoint_freq = total_images + world_size
        cfg.training.io.validation_freq = total_images + world_size
        cfg.training.io.validation_steps = 0
        if stage == "diffusion":
            cfg.training.io.regression_checkpoint_path = str(
                (work_dir / "regression" / "checkpoints_regression").resolve()
            )
        cfg.logging.method = None
        cfg.logging.uri = None
        cfg.logging.log_images = False

    OmegaConf.resolve(cfg)
    return cfg
