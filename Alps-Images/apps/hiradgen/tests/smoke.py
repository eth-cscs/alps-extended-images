#!/usr/bin/env python3
"""Small installed-API check; no forecast data, pretrained weights, or skill claims."""

from pathlib import Path

import eccodes
import numpy as np
import xarray as xr
from meteodatalab import data_source, grib_decoder
from meteodatalab.operators import atmo
import torch
from omegaconf import OmegaConf

from hirad.distributed import DistributedManager
from hirad.datasets.base import ChannelMetadata
from hirad.losses import RegressionLoss, ResidualLoss
from hirad.models import EDMPrecondSuperResolution, UNet
from hirad.utils.inference_utils import save_image_as_grib


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def check_configs():
    training = OmegaConf.load("training.yaml")
    generation = OmegaConf.load("generation.yaml")
    require(training.model.name == "regression", "Training model config did not compose")
    for config, sections in (
        (training, ("dataset", "model", "training", "logging")),
        (generation, ("dataset", "sampler", "generation")),
    ):
        for section in sections:
            require(section in config and len(config[section]) > 0, f"Missing config: {section}")
    print("Installed training/generation entry points and nested YAML configs: OK")


def optimizer_step(name, model, loss_values, expected_shape):
    require(loss_values.shape == expected_shape, f"{name}: incorrect loss shape")
    require(loss_values.is_cuda, f"{name}: loss is not on CUDA")
    loss = loss_values.mean()
    require(torch.isfinite(loss).item() and loss.item() > 0, f"{name}: invalid loss")
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    gradients = [p for p in model.parameters() if p.grad is not None]
    require(bool(gradients), f"{name}: no parameter gradients")
    for parameter in gradients:
        require(parameter.grad.is_cuda, f"{name}: gradient is not on CUDA")
        require(torch.isfinite(parameter.grad).all().item(), f"{name}: non-finite gradient")
    probe = max(gradients, key=lambda p: p.grad.abs().max().item())
    require(probe.grad.abs().max().item() > 0, f"{name}: all gradients are zero")
    before = probe.detach().clone()
    optimizer.step()
    require(not torch.equal(before, probe.detach()), f"{name}: optimizer did not update weights")
    require(torch.isfinite(probe).all().item(), f"{name}: non-finite updated weights")
    print(f"{name}: CUDA forward/backward/Adam OK (loss={loss.item():.6f})")


def check_cuda_models():
    require(torch.cuda.is_available(), "CUDA is required; CPU fallback is not a valid smoke test")
    torch.manual_seed(2025)
    torch.cuda.manual_seed_all(2025)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)

    # Use the same startup API as the installed training/generation entry points.
    DistributedManager.initialize()
    manager = DistributedManager()
    require(manager.cuda and manager.device.type == "cuda", "HiRAD did not select CUDA")
    require(manager.world_size == 1 and not manager.distributed, "Expected one process")
    device = manager.device
    print(f"CUDA device: {torch.cuda.get_device_name(device)}; Torch {torch.__version__}")

    conditioning_channels, output_channels, grid_channels = 2, 2, 4
    target = torch.randn(1, output_channels, 16, 16, device=device)
    conditioning = torch.randn(1, conditioning_channels, 16, 16, device=device)
    model_args = dict(
        img_resolution=16,
        # HiRAD's training manager includes positional channels in this count.
        img_in_channels=conditioning_channels + grid_channels,
        img_out_channels=output_channels,
        model_type="SongUNetPosEmbd",
        N_grid_channels=grid_channels,
        model_channels=16,
        channel_mult=[1, 2],
        num_blocks=1,
        attn_resolutions=[8],
        dropout=0.0,
        use_fp16=False,
        use_apex_gn=False,
    )
    regression = UNet(**model_args, embedding_type="zero").to(device).train()
    with torch.no_grad():
        prediction = regression(torch.zeros_like(target), conditioning)
    require(prediction.shape == target.shape and prediction.is_cuda, "Invalid regression output")
    require(torch.isfinite(prediction).all().item(), "Non-finite regression output")
    optimizer_step(
        "UNet/RegressionLoss", regression,
        RegressionLoss()(regression, target, conditioning), target.shape,
    )

    regression.eval().requires_grad_(False)
    diffusion = EDMPrecondSuperResolution(**model_args, embedding_type="positional").to(device).train()
    with torch.no_grad():
        denoised = diffusion(target, conditioning, torch.ones(1, device=device))
    require(denoised.shape == target.shape and denoised.is_cuda, "Invalid EDM output")
    require(torch.isfinite(denoised).all().item(), "Non-finite EDM output")
    optimizer_step(
        "EDMPrecondSuperResolution/ResidualLoss", diffusion,
        ResidualLoss(regression_net=regression)(diffusion, target, conditioning), target.shape,
    )
    torch.cuda.synchronize(device)
    DistributedManager.cleanup()


def write_template(path, short_name, shape):
    """Make public ecCodes samples into the files HiRAD's real writer consumes."""
    height, width = shape
    handle = eccodes.codes_grib_new_from_samples("regular_ll_sfc_grib2")
    try:
        for key, value in (
            ("Ni", width), ("Nj", height),
            ("latitudeOfFirstGridPointInDegrees", 50.0),
            ("longitudeOfFirstGridPointInDegrees", 5.0),
            ("latitudeOfLastGridPointInDegrees", 50.0 - (height - 1) / 10),
            ("longitudeOfLastGridPointInDegrees", 5.0 + (width - 1) / 10),
            ("iDirectionIncrementInDegrees", 0.1),
            ("jDirectionIncrementInDegrees", 0.1),
            ("jScansPositively", 0),
            ("dataDate", 20010101), ("dataTime", 0),
            ("stepType", "accum" if short_name == "tp" else "instant"),
            ("shortName", short_name),
            ("packingType", "grid_simple"), ("bitsPerValue", 24),
        ):
            eccodes.codes_set(handle, key, value)
        if short_name == "tp":
            eccodes.codes_set(handle, "startStep", 0)
        eccodes.codes_set(handle, "endStep", 1)
        eccodes.codes_set_values(handle, np.arange(height * width, dtype=np.float64) / 8)
        with path.open("ab") as stream:
            eccodes.codes_write(handle, stream)
    finally:
        eccodes.codes_release(handle)


def check_grib_messages(path, expected):
    """Decode independently of both writers, including HiRAD's missing halo."""
    shape = (41, 42)
    interior = (slice(19, -19), slice(19, -19))
    with path.open("rb") as stream:
        for short_name, level_type, level, step_type, values in expected:
            handle = eccodes.codes_grib_new_from_file(stream)
            require(handle is not None, f"{path}: missing {short_name} GRIB message")
            try:
                for key, value in (
                    ("edition", 2), ("gridType", "regular_ll"),
                    ("Ni", shape[1]), ("Nj", shape[0]),
                    ("shortName", short_name), ("typeOfLevel", level_type), ("level", level),
                    ("dataDate", 20250101), ("dataTime", 600),
                    ("validityDate", 20250101), ("validityTime", 900),
                    ("stepType", step_type), ("bitmapPresent", 1),
                ):
                    require(eccodes.codes_get(handle, key) == value, f"{path}: mismatch in {key}")
                # The meteodata encoder may express the same lead in minutes.
                step_unit = eccodes.codes_get(handle, "stepUnits")
                require(step_unit in (0, 1), f"Unexpected GRIB time unit: {step_unit}")
                hours_per_unit = 1 / 60 if step_unit == 0 else 1
                start = eccodes.codes_get(handle, "startStep") * hours_per_unit
                end = eccodes.codes_get(handle, "endStep") * hours_per_unit
                require(start == (0 if step_type == "accum" else 3), "Incorrect interval start")
                require(end == 3, "Incorrect forecast lead")
                decoded = eccodes.codes_get_values(handle).reshape(shape)
                # The generic getter returns packed bytes; request one integer per point.
                bitmap = eccodes.codes_get_long_array(handle, "bitmap").reshape(shape)
                valid = np.zeros(shape, dtype=bool)
                valid[interior] = True
                np.testing.assert_array_equal(bitmap, valid)
                np.testing.assert_allclose(decoded[interior], values, rtol=0, atol=1e-5)
                latitudes = eccodes.codes_get_array(handle, "latitudes").reshape(shape)
                longitudes = eccodes.codes_get_array(handle, "longitudes").reshape(shape)
                np.testing.assert_allclose(
                    latitudes, np.broadcast_to(50 - np.arange(shape[0])[:, None] / 10, shape),
                    rtol=0, atol=1e-6,
                )
                np.testing.assert_allclose(
                    longitudes, np.broadcast_to(5 + np.arange(shape[1])[None, :] / 10, shape),
                    rtol=0, atol=1e-6,
                )
            finally:
                eccodes.codes_release(handle)
        require(eccodes.codes_grib_new_from_file(stream) is None, f"{path}: extra GRIB message")


def check_grib():
    # This HiRAD revision writes through Earthkit/ecCodes, not meteodata-lab.
    # Then exercise meteodata's actual decode/encode APIs on the resulting field.
    templates = Path("templates")
    templates.mkdir()
    shape = (41, 42)  # HiRAD co2 writer adds a 19-point halo to our 3x4 image.
    for short_name in ("2t", "z"):
        write_template(templates / "ifs-levtype=sfc.grib", short_name, shape)
    for filename, short_name in (
        ("co2-typeOfLevel=heightAboveGround.grib", "2t"),
        ("co2-typeOfLevel=surface.grib", "z"),
        ("co2-shortName=TOT_PREC.grib", "tp"),
    ):
        write_template(templates / filename, short_name, shape)

    temperature = 270 + np.arange(12, dtype=np.float64).reshape(3, 4) / 8
    precipitation = np.arange(12, dtype=np.float64).reshape(3, 4) / 16
    geopotential = 980 + np.arange(12, dtype=np.float64).reshape(3, 4) / 4
    output = Path("hirad-prediction.grib2")
    save_image_as_grib(
        str(output), 20250101, 600, 3, str(templates),
        [ChannelMetadata("2t"), ChannelMetadata("tp")], [ChannelMetadata("FIS")],
        np.stack((temperature, precipitation)), geopotential[None, ...], grid="co2",
    )
    check_grib_messages(output, (
        ("2t", "heightAboveGround", 2, "instant", temperature),
        ("tp", "surface", 0, "accum", precipitation),
        ("z", "surface", 0, "instant", geopotential),
    ))

    fields = grib_decoder.load(data_source.FileDataSource(datafiles=[str(output)]), {})
    require(set(fields) == {"2t", "tp", "z"}, "Meteodata decoded unexpected parameters")
    field = fields["2t"]
    require(field.parameter["shortName"] == "2t", "Meteodata lost temperature metadata")
    np.testing.assert_array_equal(field.ref_time.values, [np.datetime64("2025-01-01T06:00")])
    np.testing.assert_array_equal(field.lead_time.values, [np.timedelta64(3, "h")])
    np.testing.assert_array_equal(field.valid_time.values, [[np.datetime64("2025-01-01T09:00")]])
    np.testing.assert_array_equal(field.z.values, [2])
    plane = field.isel(ref_time=0, lead_time=0, z=0)
    require(plane.dims == ("y", "x") and plane.shape == shape, "Meteodata grid changed")
    valid = np.zeros(shape, dtype=bool)
    valid[19:-19, 19:-19] = True
    np.testing.assert_array_equal(np.isfinite(plane.values), valid)
    np.testing.assert_allclose(plane.values[valid].reshape(3, 4), temperature, rtol=0, atol=1e-5)
    np.testing.assert_allclose(plane.lat[:, 0], 50 - np.arange(shape[0]) / 10, rtol=0, atol=1e-6)
    np.testing.assert_allclose(plane.lon[0, :], 5 + np.arange(shape[1]) / 10, rtol=0, atol=1e-6)

    # Change real decoded values, preserving the template metadata used by save().
    rewritten = field + 1.5
    rewritten.attrs = field.attrs.copy()
    roundtrip = Path("meteodata-temperature.grib2")
    with roundtrip.open("wb") as stream:
        grib_decoder.save(rewritten, stream, bits_per_value=24)
    check_grib_messages(roundtrip, (
        ("2t", "heightAboveGround", 2, "instant", temperature + 1.5),
    ))
    print(f"HiRAD GRIB writer and meteodata decode/encode; native ecCodes "
          f"{eccodes.codes_get_api_version()}: OK")


def check_weather_operators():
    # NumPy-backed data, including mixed-phase masks and the humidity denominator
    # clamp, exercise real numerical paths rather than package imports.
    temperatures = np.array([[240.0, 261.66], [273.16, 293.16]], dtype=np.float64)
    water = atmo.pv_sw(temperatures)
    ice = atmo.pv_si(temperatures)
    require(water.shape == temperatures.shape and water.dtype == np.float64, "Invalid vapour array")
    require(np.isfinite(water).all() and np.isfinite(ice).all(), "Non-finite saturation pressure")
    np.testing.assert_allclose(water[1, 0], 611.21, rtol=0, atol=1e-10)
    np.testing.assert_allclose(ice[1, 0], 611.21, rtol=0, atol=1e-10)
    require(np.all(np.diff(water.ravel()) > 0), "Saturation pressure is not monotonic")
    require(ice[0, 0] < water[0, 0] and ice[1, 1] > water[1, 1], "Invalid ice/water relation")
    mixed = atmo.pv_sm(xr.DataArray(temperatures, dims=("y", "x")))
    np.testing.assert_allclose(
        mixed.values,
        [[ice[0, 0], 0.25 * water[0, 1] + 0.75 * ice[0, 1]], [water[1, 0], water[1, 1]]],
        rtol=1e-12, atol=1e-10,
    )
    pressure = np.array([[100000.0], [80000.0]], dtype=np.float64)
    humidity = atmo.qv_pvp(water, pressure)
    require(humidity.shape == temperatures.shape and np.all(humidity > 0), "Invalid humidity")
    np.testing.assert_allclose(atmo.pv_qp(humidity, pressure), water, rtol=1e-12, atol=1e-10)
    np.testing.assert_array_equal(atmo.qv_pvp(np.zeros_like(water), pressure), 0)
    # When p - (1 - Rd/Rv) * pv < 1 Pa, the documented floor is active.
    ratio = 287.05 / 461.51
    np.testing.assert_allclose(
        atmo.qv_pvp(np.array([1000.0]), np.array([1.0])),
        [ratio * 1000], rtol=1e-12,
    )
    print(f"Meteodata saturation/mixed-phase/humidity operators with NumPy {np.__version__}: OK")


if __name__ == "__main__":
    check_configs()
    check_cuda_models()
    check_grib()
    check_weather_operators()
    print("HiRAD-Gen synthetic single-GPU smoke: PASS")
