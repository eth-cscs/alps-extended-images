#!/usr/bin/env python3
"""Offline compatibility checks for the HiRAD weather-data dependencies."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import earthkit.data as ekd
import eccodes as ec
import numpy as np
import pandas as pd
import xarray as xr
import zarr
from numpy.testing import assert_allclose
from pandas.testing import assert_frame_equal

from covjsonkit.api import Covjsonkit
from anemoi.datasets import open_dataset
from anemoi.transform.fields import new_field_with_metadata, new_fieldlist_from_list
from anemoi.transform.filters import create_filter_by_name as create_filter


def check_covjson() -> None:
    # Exercise pandas datetime parsing across actual CoverageJSON serialization.
    dimensions = ("latitude", "longitude", "levelist", "number", "datetime", "t")
    times = pd.date_range("2020-01-01", periods=3, freq="h")
    values = (np.arange(6, dtype=np.float64) + 273.25).reshape(1, 1, 1, 2, 1, 3)
    dataset = xr.Dataset(
        {"2t": (dimensions, values)},
        coords={
            "latitude": [46.0],
            "longitude": [7.0],
            "levelist": [0.0],
            "number": [1, 2],
            "datetime": ["2020-01-01T00:00:00Z"],
            "t": times,
        },
        attrs={"class": "od", "levtype": "sfc", "Forecast date": "2020-01-01T00:00:00Z"},
    )
    coverage = Covjsonkit().encode("CoverageCollection", "PointSeries").from_xarray(dataset)
    decoded = Covjsonkit().decode(json.loads(json.dumps(coverage, allow_nan=False))).to_xarray()
    assert_allclose(decoded["2t"].sel(number=[1, 2]).transpose(*dimensions), values)
    np.testing.assert_array_equal(decoded.t.to_numpy(), times.to_numpy())
    assert decoded.attrs["Forecast date"] == dataset.attrs["Forecast date"]


def check_datasets(directory: Path) -> None:
    # Read legacy training stores through the vendor Zarr 3 implementation.
    path = directory / "training.zarr"
    values = np.arange(16, dtype=np.float32).reshape(2, 2, 1, 4)
    dates = np.array(["2020-01-01T00:00:00", "2020-01-01T01:00:00"], dtype="datetime64[s]")
    group = zarr.open_group(str(path), mode="w", zarr_format=2)
    group.attrs.update(variables=["2t", "tp"], frequency="1h", resolution="synthetic", missing_dates=[])
    group.create_array("data", data=values, chunks=(1, 2, 1, 4))
    group.create_array("dates", data=dates)
    group.create_array("latitudes", data=np.array([46.0, 46.0, 47.0, 47.0]))
    group.create_array("longitudes", data=np.array([7.0, 8.0, 7.0, 8.0]))
    for name, operation in {
        "mean": np.mean,
        "stdev": np.std,
        "minimum": np.min,
        "maximum": np.max,
    }.items():
        group.create_array(name, data=operation(values, axis=(0, 2, 3)))
    dataset = open_dataset(str(path), select=["tp"])
    assert dataset.variables == ["tp"]
    assert_allclose(dataset[:, :, 0, :], values[:, 1:2, 0, :])
    assert_allclose(dataset.statistics["mean"], [9.5])
    np.testing.assert_array_equal(dataset.dates, dates)


def check_tabular(directory: Path) -> None:
    # Real local NetCDF, nearest-orography lookup, and copy-on-write assignment.
    # Duplicate/non-default labels distinguish positional assignment from .loc.
    orography = directory / "orography.nc"
    xr.Dataset(
        {"z": (("latitude", "longitude"), [[100.0, 200.0], [300.0, 400.0]])},
        coords={"latitude": [46.0, 47.0], "longitude": [7.0, 8.0]},
    ).to_netcdf(orography, engine="scipy")
    frame = pd.DataFrame(
        {
            "latitude": [46.0, 47.0, 46.0, 47.0],
            "longitude": [7.0, 8.0, 8.0, 7.0],
            "stalt": [np.nan, 9999.0, 42.0, np.nan],
        },
        index=[19, 19, 7, 4],
    )
    before = frame.copy(deep=True)
    shallow = frame.copy(deep=False)
    result = create_filter("fill_orography", orography_file=str(orography)).forward(shallow)
    assert result is shallow
    assert_allclose(result["stalt"], [100.0, 400.0, 42.0, 300.0])
    assert_frame_equal(frame, before)
    assert result.index.equals(frame.index)

    transformed = create_filter(
        "apply_column_transformations",
        root={"source_column": "stalt", "function": "sqrt"},
        restored={"source_column": "root", "function": "log"},
    ).forward(result)
    assert_allclose(transformed["root"], np.sqrt(result["stalt"]))
    assert_allclose(transformed["restored"], np.log(np.sqrt(result["stalt"])))
    assert "root" not in result
    clipped = create_filter("clip", root=[8.0, 15.0]).forward(transformed)
    assert_allclose(clipped["root"], [10.0, 15.0, 8.0, 15.0])

    # pandas 3 inferred datetime resolution, string columns, grouping, idxmin,
    # nearest-row selection and concatenation through the real SuperOb filter.
    observations = pd.DataFrame(
        {
            "date": pd.to_datetime(["2020-01-01 00:05", "2020-01-01 00:10", "2020-01-01 01:05"]),
            "latitude": [45.0, 45.0, 45.0],
            "longitude": [45.0, 45.0, 45.0],
            "reporttype": ["synop", "synop", "synop"],
            "station": ["A", "B", "C"],
            "temperature": [280.0, 284.0, 290.0],
        }
    )
    aggregated = create_filter(
        "superob",
        grid="h1",
        timeslot_length=3600,
        columns_to_take_nearest=["date", "station"],
        columns_to_groupby=["reporttype"],
    ).forward(observations.copy())
    assert_allclose(aggregated["temperature"], [282.0, 290.0])
    assert aggregated["station"].tolist() == ["A", "C"]
    assert aggregated["reporttype"].tolist() == ["synop", "synop"]
    masked = create_filter("exclude_dates", temperature=[20200101, 20200101]).forward(aggregated)
    assert masked["temperature"].isna().all()


def write_grib(path: Path) -> None:
    with path.open("wb") as output:
        for param_id, base in [(167, 273.15), (134, 100000.0)]:
            handle = ec.codes_grib_new_from_samples("regular_ll_sfc_grib2")
            try:
                for key, value in {
                    "Ni": 4,
                    "Nj": 3,
                    "latitudeOfFirstGridPointInDegrees": 50.0,
                    "longitudeOfFirstGridPointInDegrees": 0.0,
                    "latitudeOfLastGridPointInDegrees": 48.0,
                    "longitudeOfLastGridPointInDegrees": 3.0,
                    "iDirectionIncrementInDegrees": 1.0,
                    "jDirectionIncrementInDegrees": 1.0,
                    "dataDate": 20200101,
                    "dataTime": 0,
                    "step": 3,
                    "paramId": param_id,
                    "bitsPerValue": 24,
                }.items():
                    ec.codes_set(handle, key, value)
                ec.codes_set_values(handle, base + np.arange(12, dtype=np.float64))
                ec.codes_write(handle, output)
            finally:
                ec.codes_release(handle)


def check_fields(directory: Path) -> None:
    grib = directory / "synthetic.grib"
    write_grib(grib)
    fields = ekd.from_source("file", str(grib)).to_fieldlist()
    assert len(fields) == 2
    original = fields.sel(param="2t")[0].to_numpy(flatten=True)
    scaler = create_filter("rescale", param="2t", scale=1.0, offset=-273.15)
    scaled = scaler.forward(fields)
    assert_allclose(scaled.sel(param="2t")[0].to_numpy(flatten=True), np.arange(12), atol=2e-5)
    assert_allclose(scaled.sel(param="sp")[0].to_numpy(), fields.sel(param="sp")[0].to_numpy())
    assert_allclose(scaler.backward(scaled).sel(param="2t")[0].to_numpy(flatten=True), original)
    assert_allclose(fields.sel(param="2t")[0].to_numpy(flatten=True), original)

    # Same field/list metadata wrapper used by HiRAD's ifs-hres-files source.
    stamped = new_fieldlist_from_list(
        [new_field_with_metadata(field, date=20200102, time=600, step=6) for field in fields]
    )
    assert stamped.sel(param="2t")[0].metadata("date") == 20200102
    assert stamped.sel(param="2t")[0].metadata("time") == 600
    assert stamped.sel(param="2t")[0].metadata("step") == 6
    assert fields[0].metadata("date") == 20200101
    assert_allclose(stamped.sel(param="2t")[0].to_numpy(flatten=True), original)

    # Actual sparse matrix regridding without network inventories or MIR.
    latitudes, longitudes = fields[0].grid_points()
    matrix = directory / "matrix.npz"
    out_latitudes = np.array([50.0, 48.0])
    out_longitudes = np.array([0.5, 2.5])
    np.savez(
        matrix,
        matrix_data=np.full(4, 0.5),
        matrix_indices=np.array([0, 1, 10, 11]),
        matrix_indptr=np.array([0, 2, 4]),
        matrix_shape=np.array([2, 12]),
        in_latitudes=latitudes,
        in_longitudes=longitudes,
        out_latitudes=out_latitudes,
        out_longitudes=out_longitudes,
    )
    regridded = create_filter("regrid", matrix=str(matrix)).forward(scaled)
    assert_allclose(regridded.sel(param="2t")[0].to_numpy(flatten=True), [0.5, 10.5], atol=2e-5)
    assert_allclose(regridded.sel(param="sp")[0].to_numpy(flatten=True), [100000.5, 100010.5])
    output_latitudes, output_longitudes = regridded[0].grid_points()
    assert_allclose(output_latitudes, out_latitudes)
    assert_allclose(output_longitudes, out_longitudes)


if __name__ == "__main__":
    with TemporaryDirectory(prefix="hirad-anemoi-") as temporary:
        directory = Path(temporary)
        check_covjson()
        check_datasets(directory)
        check_tabular(directory)
        check_fields(directory)
    print("Weather dataset, CoverageJSON, tabular, GRIB transformation and regridding checks passed")
