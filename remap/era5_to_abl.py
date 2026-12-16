#!/usr/bin/env python3
# Copyright Inria, 2026
# SPDX-License-Identifier: EUPL-1.2-or-later

"""
Unified ERA5 -> ABL preprocessing pipeline.

The user-facing workflow is intentionally reduced to a single command:

    python era5_to_abl.py era5_to_abl.json

For each ERA5 time record the script performs, in memory:

  A. reconstruct the ERA5 hybrid vertical geometry;
  B. remap u, v, theta and qv onto the ABL finite-volume grid;
  C. diagnose Exner pressure and moist-air density on ABL cell centers;
  D. extrapolate the nearest ocean column over land, including ERA5 SST;
  E. append the result directly to the daily production NetCDF file.

No intermediate NetCDF file is written by default. The processing is done one
ERA5 time record at a time so memory usage does not grow with the number of
forcing times.
"""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import numpy as np
import xarray as xr
from netCDF4 import Dataset
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree

try:
    from numba import njit, prange
    NUMBA_AVAILABLE = True
except ImportError:
    NUMBA_AVAILABLE = False

    def njit(*args, **kwargs):
        def decorator(func):
            return func
        return decorator

    def prange(*args):
        return range(*args)


# -----------------------------------------------------------------------------
# Physical constants
# -----------------------------------------------------------------------------

GRAV = 9.80665
R_DRY = 287.05
R_VAP = 461.495
CP_DRY = 1005.0
P_REF = 1.0e5
EARTH_RADIUS_KM = 6371.0

KAPPA = R_DRY / CP_DRY
DELTA = R_VAP / R_DRY - 1.0


# -----------------------------------------------------------------------------
# Configuration / paths
# -----------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Remap ERA5 model-level data directly onto the ABL grid."
    )
    parser.add_argument(
        "config",
        nargs="?",
        default=DEFAULT_CONFIG,
        help="ERA5-to-ABL JSON configuration file.",
    )
    return parser.parse_args()


def load_json(filename: str | Path) -> dict:
    with Path(filename).open("r", encoding="utf-8") as stream:
        return json.load(stream)


def resolve_path(base_dir: Path, value: str | Path) -> Path:
    path = Path(value)
    if not path.is_absolute():
        path = base_dir / path
    return path.resolve()


def validate_config(config: dict) -> None:
    required = {
        "era5_config",
        "hybrid_coefficients",
        "abl_grid",
    }
    missing = required - set(config)
    if missing:
        raise ValueError(
            "Missing configuration keys: " + ", ".join(sorted(missing))
        )

    remap = config.get("vertical_remapping", {})
    u_method = str(remap.get("u", "pchip")).lower()
    v_method = str(remap.get("v", "pchip")).lower()
    if u_method != v_method:
        raise ValueError("u and v must use the same vertical interpolation method.")
    if u_method not in ("linear", "pchip"):
        raise ValueError("Wind interpolation must be 'linear' or 'pchip'.")

    land = config.get("land_extrapolation", {})
    if bool(land.get("enabled", True)):
        method = str(land.get("method", "nearest_ocean")).lower()
        if method != "nearest_ocean":
            raise ValueError("Only land_extrapolation.method='nearest_ocean' is supported.")

    ps_filter = config.get("surface_pressure_filter", {})
    if bool(ps_filter.get("enabled", False)):
        sigma = float(ps_filter.get("sigma_gridpoints", 1.0))
        truncate = float(ps_filter.get("truncate", 3.0))
        if sigma <= 0.0:
            raise ValueError("surface_pressure_filter.sigma_gridpoints must be > 0.")
        if truncate <= 0.0:
            raise ValueError("surface_pressure_filter.truncate must be > 0.")
        if not bool(land.get("enabled", True)):
            raise ValueError(
                "surface_pressure_filter requires land_extrapolation.enabled=true "
                "so that the permanent marine mask is available."
            )


# -----------------------------------------------------------------------------
# ERA5 input helpers
# -----------------------------------------------------------------------------

def standardize_coordinates(ds: xr.Dataset) -> xr.Dataset:
    rename = {}
    if "lat" in ds.coords and "latitude" not in ds.coords:
        rename["lat"] = "latitude"
    if "lon" in ds.coords and "longitude" not in ds.coords:
        rename["lon"] = "longitude"
    if "valid_time" in ds.coords and "time" not in ds.coords:
        rename["valid_time"] = "time"
    if rename:
        ds = ds.rename(rename)

    if "latitude" not in ds.coords or "longitude" not in ds.coords:
        raise KeyError(
            f"Missing latitude/longitude coordinates: {list(ds.coords)}"
        )

    lon = (ds["longitude"] + 180.0) % 360.0 - 180.0
    return ds.assign_coords(longitude=lon).sortby("longitude").sortby("latitude")


def check_same_grid(
    reference: xr.Dataset,
    other: xr.Dataset,
    *,
    name: str,
    atol: float = 1.0e-3,
) -> xr.Dataset:
    for dim in ("latitude", "longitude"):
        if reference.sizes[dim] != other.sizes[dim]:
            raise RuntimeError(f"{name}: {dim} size differs.")

    if not np.allclose(
        reference.latitude.values,
        other.latitude.values,
        rtol=0.0,
        atol=atol,
    ):
        raise RuntimeError(f"{name}: latitude grid differs.")

    if not np.allclose(
        reference.longitude.values,
        other.longitude.values,
        rtol=0.0,
        atol=atol,
    ):
        raise RuntimeError(f"{name}: longitude grid differs.")

    return other.assign_coords(
        latitude=reference.latitude,
        longitude=reference.longitude,
    )


def find_name(ds: xr.Dataset, candidates: tuple[str, ...], *, kind: str) -> str:
    available = set(ds.variables) | set(ds.coords)
    for candidate in candidates:
        if candidate in available:
            return candidate
    raise KeyError(
        f"Could not find {kind}; tried {candidates}. Available: {sorted(available)}"
    )


def model_level_name(da: xr.DataArray) -> str:
    for name in ("hybrid", "level", "model_level", "lev"):
        if name in da.dims or name in da.coords:
            return name
    raise KeyError(f"Cannot identify model-level dimension for {da.name}: {da.dims}")


def field_2d(da: xr.DataArray, *, name: str | None = None) -> np.ndarray:
    label = name or da.name or "field"
    work = da.squeeze(drop=True)
    extra = [d for d in work.dims if d not in ("latitude", "longitude")]
    if extra:
        raise RuntimeError(
            f"{label}: expected 2-D horizontal field, got dims={work.dims}."
        )
    work = work.transpose("latitude", "longitude")
    return np.asarray(work.values, dtype=np.float64)


def to_level_lat_lon(da: xr.DataArray) -> np.ndarray:
    lev = model_level_name(da)
    work = da.squeeze(drop=True).transpose(lev, "latitude", "longitude")
    return np.asarray(work.values, dtype=np.float64)


def selected_level_numbers(da: xr.DataArray) -> np.ndarray:
    lev = model_level_name(da)
    return np.asarray(da[lev].values).astype(int)


@dataclass(frozen=True)
class Era5TimeSlice:
    time: np.datetime64
    u: xr.DataArray
    v: xr.DataArray
    t: xr.DataArray
    q: xr.DataArray
    lnsp: xr.DataArray
    sst: xr.DataArray
    sea_ice_cover: xr.DataArray


def _find_single_file(data_dir: Path, pattern: str) -> Path:
    matches = sorted(data_dir.glob(pattern))
    if len(matches) != 1:
        raise RuntimeError(
            f"Expected one file matching {pattern!r} in {data_dir}; "
            f"found {[p.name for p in matches]}."
        )
    return matches[0]


def _parse_filename_time(path: Path) -> np.datetime64:
    match = re.search(r"(\d{8})\.(\d{2})\.nc$", path.name)
    if match is None:
        raise ValueError(f"Cannot parse time from {path.name}")
    date, hour = match.groups()
    return np.datetime64(
        f"{date[:4]}-{date[4:6]}-{date[6:8]}T{hour}:00:00"
    )


def _names(ds_ml: xr.Dataset, ds_lnsp: xr.Dataset):
    return (
        find_name(ds_ml, ("u",), kind="u"),
        find_name(ds_ml, ("v",), kind="v"),
        find_name(ds_ml, ("t",), kind="temperature"),
        find_name(ds_ml, ("q",), kind="specific humidity"),
        find_name(ds_lnsp, ("lnsp",), kind="lnsp"),
    )


def iter_grouped_files(data_dir: Path) -> Iterator[Era5TimeSlice]:
    ml_path = _find_single_file(data_dir, "model_levels_uvtq_*.nc")
    lnsp_path = _find_single_file(data_dir, "model_levels_lnsp_*.nc")
    sfc_path = _find_single_file(data_dir, "surface_levels_*.nc")

    with (
        xr.open_dataset(ml_path) as ds_ml_raw,
        xr.open_dataset(lnsp_path) as ds_lnsp_raw,
        xr.open_dataset(sfc_path) as ds_sfc_raw,
    ):
        ds_ml = standardize_coordinates(ds_ml_raw)
        ds_lnsp = standardize_coordinates(ds_lnsp_raw)
        ds_sfc = standardize_coordinates(ds_sfc_raw)

        ds_lnsp = check_same_grid(ds_ml, ds_lnsp, name="lnsp")
        ds_sfc = check_same_grid(ds_ml, ds_sfc, name="surface")

        u_name, v_name, t_name, q_name, lnsp_name = _names(ds_ml, ds_lnsp)
        sst_name = find_name(
            ds_sfc,
            ("sst", "sea_surface_temperature"),
            kind="sea-surface temperature",
        )
        sea_ice_name = find_name(
            ds_sfc,
            ("siconc", "ci", "sea_ice_cover", "sea_ice_area_fraction"),
            kind="sea-ice area fraction",
        )

        times = np.asarray(ds_ml.time.values)
        if "time" in ds_lnsp.coords:
            times = np.intersect1d(times, ds_lnsp.time.values)
        if "time" in ds_sfc.coords:
            times = np.intersect1d(times, ds_sfc.time.values)

        for time in np.sort(times):
            yield Era5TimeSlice(
                time=np.datetime64(time),
                u=ds_ml[u_name].sel(time=time),
                v=ds_ml[v_name].sel(time=time),
                t=ds_ml[t_name].sel(time=time),
                q=ds_ml[q_name].sel(time=time),
                lnsp=(
                    ds_lnsp[lnsp_name].sel(time=time)
                    if "time" in ds_lnsp[lnsp_name].dims
                    else ds_lnsp[lnsp_name]
                ),
                sst=(
                    ds_sfc[sst_name].sel(time=time)
                    if "time" in ds_sfc[sst_name].dims
                    else ds_sfc[sst_name]
                ),
                sea_ice_cover=(
                    ds_sfc[sea_ice_name].sel(time=time)
                    if "time" in ds_sfc[sea_ice_name].dims
                    else ds_sfc[sea_ice_name]
                ),
            )


def iter_per_time_files(data_dir: Path) -> Iterator[Era5TimeSlice]:
    ml_files = sorted(data_dir.glob("model_levels_uvtq_????????.??.nc"))
    if not ml_files:
        raise RuntimeError(f"No per-time ERA5 files found in {data_dir}.")

    for ml_path in ml_files:
        suffix = ml_path.name.removeprefix("model_levels_uvtq_")
        lnsp_path = data_dir / f"model_levels_lnsp_{suffix}"
        sfc_path = data_dir / f"surface_levels_{suffix}"

        if not lnsp_path.exists() or not sfc_path.exists():
            raise FileNotFoundError(
                f"Missing matching lnsp/surface file for {ml_path.name}."
            )

        with (
            xr.open_dataset(ml_path) as ds_ml_raw,
            xr.open_dataset(lnsp_path) as ds_lnsp_raw,
            xr.open_dataset(sfc_path) as ds_sfc_raw,
        ):
            ds_ml = standardize_coordinates(ds_ml_raw)
            ds_lnsp = standardize_coordinates(ds_lnsp_raw)
            ds_sfc = standardize_coordinates(ds_sfc_raw)

            ds_lnsp = check_same_grid(ds_ml, ds_lnsp, name=f"lnsp {suffix}")
            ds_sfc = check_same_grid(ds_ml, ds_sfc, name=f"surface {suffix}")

            u_name, v_name, t_name, q_name, lnsp_name = _names(ds_ml, ds_lnsp)
            sst_name = find_name(
                ds_sfc,
                ("sst", "sea_surface_temperature"),
                kind="sea-surface temperature",
            )
            sea_ice_name = find_name(
                ds_sfc,
                ("siconc", "ci", "sea_ice_cover", "sea_ice_area_fraction"),
                kind="sea-ice area fraction",
            )

            if "time" in ds_ml.coords:
                time_values = np.asarray(ds_ml.time.values).reshape(-1)
                if time_values.size != 1:
                    raise RuntimeError(f"Expected one time in {ml_path.name}.")
                time = np.datetime64(time_values[0])
            else:
                time = _parse_filename_time(ml_path)

            def first_time(da: xr.DataArray) -> xr.DataArray:
                return da.isel(time=0) if "time" in da.dims else da

            yield Era5TimeSlice(
                time=time,
                u=first_time(ds_ml[u_name]),
                v=first_time(ds_ml[v_name]),
                t=first_time(ds_ml[t_name]),
                q=first_time(ds_ml[q_name]),
                lnsp=first_time(ds_lnsp[lnsp_name]),
                sst=first_time(ds_sfc[sst_name]),
                sea_ice_cover=first_time(ds_sfc[sea_ice_name]),
            )


def iter_era5_slices(config: dict, data_dir: Path) -> Iterator[Era5TimeSlice]:
    if "single_ncdf_file" in config:
        grouped = bool(config["single_ncdf_file"])
    elif "single_grib_file" in config:
        grouped = bool(config["single_grib_file"])
    else:
        raise KeyError("ERA5 configuration must define 'single_ncdf_file'.")

    if grouped:
        yield from iter_grouped_files(data_dir)
    else:
        yield from iter_per_time_files(data_dir)


# -----------------------------------------------------------------------------
# Stage A: ERA5 vertical reconstruction
# -----------------------------------------------------------------------------

def load_hybrid_coefficients(filename: str | Path):
    with np.load(filename) as data:
        a_half = np.asarray(data["a_half"], dtype=np.float64)
        b_half = np.asarray(data["b_half"], dtype=np.float64)
    if a_half.shape != (138,) or b_half.shape != (138,):
        raise ValueError("Expected 138 ERA5 L137 half-level A/B coefficients.")
    return a_half, b_half


def compute_half_level_pressure(
    surface_pressure: np.ndarray,
    a_half: np.ndarray,
    b_half: np.ndarray,
    level_min: int,
    level_max: int,
):
    half_numbers = np.arange(level_min - 1, level_max + 1, dtype=int)
    p_half = (
        a_half[half_numbers, None, None]
        + b_half[half_numbers, None, None] * surface_pressure[None, :, :]
    )
    return half_numbers, p_half


def compute_full_level_pressure(p_half: np.ndarray) -> np.ndarray:
    return 0.5 * (p_half[:-1] + p_half[1:])


def compute_potential_temperature(
    temperature: np.ndarray,
    pressure: np.ndarray,
) -> np.ndarray:
    return temperature * (P_REF / pressure) ** KAPPA


def reconstruct_vertical_geometry(
    temperature: np.ndarray,
    specific_humidity: np.ndarray,
    p_half: np.ndarray,
    levels: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    if levels[-1] != 137:
        raise ValueError(
            "Height reconstruction requires the downloaded range to include model level 137."
        )

    nlev = levels.size
    if temperature.shape[0] != nlev:
        raise ValueError("Temperature level count does not match level coordinate.")
    if p_half.shape[0] != nlev + 1:
        raise ValueError("p_half must have nlevel+1 vertical interfaces.")

    height_center = np.empty_like(temperature, dtype=np.float64)
    height_interface = np.empty(p_half.shape, dtype=np.float64)
    height_interface[-1] = 0.0

    phi_rel_half_lower = np.zeros_like(temperature[0], dtype=np.float64)

    for k in range(nlev - 1, -1, -1):
        p_upper = p_half[k]
        p_lower = p_half[k + 1]
        if np.any(p_upper <= 0.0):
            raise ValueError(f"Non-positive pressure above level {levels[k]}.")

        dlog_p = np.log(p_lower / p_upper)
        alpha = 1.0 - p_upper / (p_lower - p_upper) * dlog_p
        t_virtual = temperature[k] * (1.0 + DELTA * specific_humidity[k])

        phi_rel_full = phi_rel_half_lower + R_DRY * t_virtual * alpha
        height_center[k] = phi_rel_full / GRAV

        phi_rel_half_upper = (
            phi_rel_half_lower + R_DRY * t_virtual * dlog_p
        )
        height_interface[k] = phi_rel_half_upper / GRAV
        phi_rel_half_lower = phi_rel_half_upper

    return height_center, height_interface


# -----------------------------------------------------------------------------
# ABL grid
# -----------------------------------------------------------------------------

def read_abl_grid(filename: str | Path):
    with xr.open_dataset(filename) as ds:
        if "ght" not in ds or "ghw" not in ds:
            raise KeyError(f"{filename} must contain variables 'ght' and 'ghw'.")
        ght = np.asarray(ds["ght"].values, dtype=np.float64).squeeze()
        ghw = np.asarray(ds["ghw"].values, dtype=np.float64).squeeze()
        attrs = dict(ds.attrs)

    if ght.ndim != 1 or ghw.ndim != 1:
        raise ValueError("ght and ghw must be one-dimensional.")
    if ght.size != ghw.size:
        raise ValueError("Expected ght and ghw to have identical lengths.")
    if not np.isclose(ghw[0], 0.0, atol=1.0e-12):
        raise ValueError(f"Expected ghw[0]=0, got {ghw[0]}.")
    if np.any(np.diff(ghw) <= 0.0):
        raise ValueError("ABL interfaces ghw must be strictly increasing.")

    ght_active = ght[1:].copy()
    if ght_active.size != ghw.size - 1:
        raise ValueError("Inconsistent ABL center/interface dimensions.")
    if np.any(ght_active <= ghw[:-1]) or np.any(ght_active >= ghw[1:]):
        raise ValueError("Each active ABL center must lie inside its ghw cell.")

    return ght_active, ghw, attrs


# -----------------------------------------------------------------------------
# Stage B: conservative PLM scalar remapping
# -----------------------------------------------------------------------------

@njit(cache=True)
def _minmod3(a: float, b: float, c: float) -> float:
    if a > 0.0 and b > 0.0 and c > 0.0:
        return min(a, b, c)
    if a < 0.0 and b < 0.0 and c < 0.0:
        return max(a, b, c)
    return 0.0


@njit(cache=True)
def _limited_plm_slopes(
    z_interface: np.ndarray,
    q: np.ndarray,
) -> np.ndarray:
    n = q.size
    slopes = np.zeros(n, dtype=np.float64)
    if n < 3:
        return slopes

    zmid = 0.5 * (z_interface[:-1] + z_interface[1:])

    for i in range(1, n - 1):
        dl = (q[i] - q[i - 1]) / (zmid[i] - zmid[i - 1])
        dr = (q[i + 1] - q[i]) / (zmid[i + 1] - zmid[i])
        dc = (q[i + 1] - q[i - 1]) / (zmid[i + 1] - zmid[i - 1])
        slope = _minmod3(2.0 * dl, dc, 2.0 * dr)

        dz = z_interface[i + 1] - z_interface[i]
        half_dz = 0.5 * dz
        qmin = min(q[i - 1], q[i], q[i + 1])
        qmax = max(q[i - 1], q[i], q[i + 1])

        if slope > 0.0:
            smax = min(
                (qmax - q[i]) / half_dz,
                (q[i] - qmin) / half_dz,
            )
            slope = min(slope, smax)
        elif slope < 0.0:
            sabs_max = min(
                (q[i] - qmin) / half_dz,
                (qmax - q[i]) / half_dz,
            )
            slope = max(slope, -sabs_max)

        slopes[i] = slope

    slopes[0] = 0.0
    slopes[-1] = 0.0
    return slopes


@njit(cache=True)
def _integrate_plm_interval(
    z_interface: np.ndarray,
    q: np.ndarray,
    slopes: np.ndarray,
    za: float,
    zb: float,
) -> float:
    total = 0.0
    n = q.size

    for i in range(n):
        zl = z_interface[i]
        zr = z_interface[i + 1]
        left = max(za, zl)
        right = min(zb, zr)
        if right <= left:
            continue

        zmid = 0.5 * (zl + zr)
        total += (
            q[i] * (right - left)
            + 0.5
            * slopes[i]
            * (
                (right - zmid) * (right - zmid)
                - (left - zmid) * (left - zmid)
            )
        )

    return total


@njit(cache=True)
def _remap_conservative_column(
    z_src_interface: np.ndarray,
    q_src: np.ndarray,
    z_tgt_interface: np.ndarray,
) -> tuple[np.ndarray, float, int]:
    nt = z_tgt_interface.size - 1
    q_tgt = np.empty(nt, dtype=np.float64)

    if (
        z_tgt_interface[0] < z_src_interface[0] - 1.0e-8
        or z_tgt_interface[-1] > z_src_interface[-1] + 1.0e-8
    ):
        for j in range(nt):
            q_tgt[j] = np.nan
        return q_tgt, np.nan, 1

    slopes = _limited_plm_slopes(z_src_interface, q_src)
    target_integral = 0.0

    for j in range(nt):
        zl = z_tgt_interface[j]
        zr = z_tgt_interface[j + 1]
        dz = zr - zl
        integral = _integrate_plm_interval(
            z_src_interface,
            q_src,
            slopes,
            zl,
            zr,
        )
        q_tgt[j] = integral / dz
        target_integral += integral

    source_integral = _integrate_plm_interval(
        z_src_interface,
        q_src,
        slopes,
        z_tgt_interface[0],
        z_tgt_interface[-1],
    )
    denom = max(abs(source_integral), 1.0e-30)
    relative_error = (target_integral - source_integral) / denom
    return q_tgt, relative_error, 0


@njit(parallel=True, cache=True)
def remap_two_scalars_columns(
    z_src_interface: np.ndarray,
    scalar1_src: np.ndarray,
    scalar2_src: np.ndarray,
    z_tgt_interface: np.ndarray,
):
    ncol = scalar1_src.shape[1]
    nt = z_tgt_interface.size - 1

    out1 = np.empty((nt, ncol), dtype=np.float64)
    out2 = np.empty((nt, ncol), dtype=np.float64)
    err1 = np.empty(ncol, dtype=np.float64)
    err2 = np.empty(ncol, dtype=np.float64)
    status = np.empty(ncol, dtype=np.int8)

    for c in prange(ncol):
        q1, e1, s1 = _remap_conservative_column(
            z_src_interface[:, c], scalar1_src[:, c], z_tgt_interface
        )
        q2, e2, s2 = _remap_conservative_column(
            z_src_interface[:, c], scalar2_src[:, c], z_tgt_interface
        )
        out1[:, c] = q1
        out2[:, c] = q2
        err1[c] = e1
        err2[c] = e2
        status[c] = max(s1, s2)

    return out1, out2, err1, err2, status


# -----------------------------------------------------------------------------
# Stage B: wind interpolation (linear or PCHIP)
# -----------------------------------------------------------------------------

@njit(cache=True)
def _linear_interp_column(
    z_src: np.ndarray,
    q_src: np.ndarray,
    z_tgt: np.ndarray,
) -> np.ndarray:
    ns = z_src.size
    nt = z_tgt.size
    out = np.empty(nt, dtype=np.float64)

    for j in range(nt):
        z = z_tgt[j]
        if z <= z_src[0]:
            out[j] = q_src[0]
            continue
        if z >= z_src[-1]:
            out[j] = q_src[-1]
            continue

        i = 0
        while i < ns - 2 and z > z_src[i + 1]:
            i += 1

        weight = (z - z_src[i]) / (z_src[i + 1] - z_src[i])
        out[j] = (1.0 - weight) * q_src[i] + weight * q_src[i + 1]

    return out


@njit(parallel=True, cache=True)
def remap_two_winds_columns_linear(
    z_src_center: np.ndarray,
    u_src: np.ndarray,
    v_src: np.ndarray,
    z_tgt_center: np.ndarray,
):
    ncol = u_src.shape[1]
    nt = z_tgt_center.size
    u_out = np.empty((nt, ncol), dtype=np.float64)
    v_out = np.empty((nt, ncol), dtype=np.float64)

    for c in prange(ncol):
        u_out[:, c] = _linear_interp_column(
            z_src_center[:, c], u_src[:, c], z_tgt_center
        )
        v_out[:, c] = _linear_interp_column(
            z_src_center[:, c], v_src[:, c], z_tgt_center
        )

    return u_out, v_out


@njit(cache=True)
def _pchip_derivatives(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    n = x.size
    d = np.zeros(n, dtype=np.float64)

    if n == 1:
        return d

    h = np.empty(n - 1, dtype=np.float64)
    delta = np.empty(n - 1, dtype=np.float64)
    for i in range(n - 1):
        h[i] = x[i + 1] - x[i]
        delta[i] = (y[i + 1] - y[i]) / h[i]

    if n == 2:
        d[0] = delta[0]
        d[1] = delta[0]
        return d

    for i in range(1, n - 1):
        if (
            delta[i - 1] == 0.0
            or delta[i] == 0.0
            or delta[i - 1] * delta[i] <= 0.0
        ):
            d[i] = 0.0
        else:
            w1 = 2.0 * h[i] + h[i - 1]
            w2 = h[i] + 2.0 * h[i - 1]
            d[i] = (w1 + w2) / (
                w1 / delta[i - 1] + w2 / delta[i]
            )

    d0 = (
        (2.0 * h[0] + h[1]) * delta[0]
        - h[0] * delta[1]
    ) / (h[0] + h[1])
    if d0 * delta[0] <= 0.0:
        d0 = 0.0
    elif delta[0] * delta[1] < 0.0 and abs(d0) > 3.0 * abs(delta[0]):
        d0 = 3.0 * delta[0]

    dn = (
        (2.0 * h[-1] + h[-2]) * delta[-1]
        - h[-1] * delta[-2]
    ) / (h[-1] + h[-2])
    if dn * delta[-1] <= 0.0:
        dn = 0.0
    elif delta[-1] * delta[-2] < 0.0 and abs(dn) > 3.0 * abs(delta[-1]):
        dn = 3.0 * delta[-1]

    d[0] = d0
    d[-1] = dn
    return d


@njit(cache=True)
def _pchip_interp_column(
    x_src: np.ndarray,
    y_src: np.ndarray,
    x_tgt: np.ndarray,
) -> np.ndarray:
    nsrc = x_src.size
    ntgt = x_tgt.size
    out = np.empty(ntgt, dtype=np.float64)
    deriv = _pchip_derivatives(x_src, y_src)

    for j in range(ntgt):
        x = x_tgt[j]
        if x <= x_src[0]:
            out[j] = y_src[0]
            continue
        if x >= x_src[-1]:
            out[j] = y_src[-1]
            continue

        i = 0
        while i < nsrc - 2 and x > x_src[i + 1]:
            i += 1

        h = x_src[i + 1] - x_src[i]
        t = (x - x_src[i]) / h
        h00 = 2.0 * t**3 - 3.0 * t**2 + 1.0
        h10 = t**3 - 2.0 * t**2 + t
        h01 = -2.0 * t**3 + 3.0 * t**2
        h11 = t**3 - t**2

        out[j] = (
            h00 * y_src[i]
            + h10 * h * deriv[i]
            + h01 * y_src[i + 1]
            + h11 * h * deriv[i + 1]
        )

    return out


@njit(parallel=True, cache=True)
def remap_two_winds_columns_pchip(
    z_src_center: np.ndarray,
    u_src: np.ndarray,
    v_src: np.ndarray,
    z_tgt_center: np.ndarray,
):
    ncol = u_src.shape[1]
    nt = z_tgt_center.size
    u_out = np.empty((nt, ncol), dtype=np.float64)
    v_out = np.empty((nt, ncol), dtype=np.float64)

    for c in prange(ncol):
        u_out[:, c] = _pchip_interp_column(
            z_src_center[:, c], u_src[:, c], z_tgt_center
        )
        v_out[:, c] = _pchip_interp_column(
            z_src_center[:, c], v_src[:, c], z_tgt_center
        )

    return u_out, v_out


def prepare_source_columns(
    height_center: np.ndarray,
    height_interface: np.ndarray,
    theta: np.ndarray,
    qv: np.ndarray,
    u: np.ndarray,
    v: np.ndarray,
):
    # ERA5 is top -> bottom. Remapping kernels use increasing height.
    zc = np.ascontiguousarray(
        height_center[::-1].reshape(height_center.shape[0], -1)
    )
    zi = np.ascontiguousarray(
        height_interface[::-1].reshape(height_interface.shape[0], -1)
    )
    theta_col = np.ascontiguousarray(
        theta[::-1].reshape(theta.shape[0], -1)
    )
    qv_col = np.ascontiguousarray(
        qv[::-1].reshape(qv.shape[0], -1)
    )
    u_col = np.ascontiguousarray(
        u[::-1].reshape(u.shape[0], -1)
    )
    v_col = np.ascontiguousarray(
        v[::-1].reshape(v.shape[0], -1)
    )

    if np.any(np.diff(zi, axis=0) <= 0.0):
        raise RuntimeError("ERA5 interface heights are not strictly increasing.")
    if np.any(np.diff(zc, axis=0) <= 0.0):
        raise RuntimeError("ERA5 center heights are not strictly increasing.")

    return zi, zc, theta_col, qv_col, u_col, v_col


# -----------------------------------------------------------------------------
# Stage C: thermodynamics on ABL grid
# -----------------------------------------------------------------------------

def compute_thermodynamics_one_time(
    theta: np.ndarray,
    qv: np.ndarray,
    surface_pressure: np.ndarray,
    ght: np.ndarray,
    ghw: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return Exner pressure and density at ABL cell centers."""
    theta_v = theta * (1.0 + DELTA * qv)
    nlev, ny, nx = theta_v.shape

    exner_w = np.full((nlev + 1, ny, nx), np.nan, dtype=np.float64)
    exner_t = np.full((nlev, ny, nx), np.nan, dtype=np.float64)

    valid_ps = np.isfinite(surface_pressure) & (surface_pressure > 0.0)
    exner_surface = np.full_like(surface_pressure, np.nan, dtype=np.float64)
    exner_surface[valid_ps] = (surface_pressure[valid_ps] / P_REF) ** KAPPA
    exner_w[0] = exner_surface

    for k in range(nlev):
        theta_vk = theta_v[k]
        valid = (
            np.isfinite(exner_w[k])
            & np.isfinite(theta_vk)
            & (theta_vk > 0.0)
        )

        dz_cell = ghw[k + 1] - ghw[k]
        dz_center = ght[k] - ghw[k]

        decrement_cell = np.full_like(theta_vk, np.nan, dtype=np.float64)
        decrement_center = np.full_like(theta_vk, np.nan, dtype=np.float64)
        decrement_cell[valid] = GRAV * dz_cell / (CP_DRY * theta_vk[valid])
        decrement_center[valid] = GRAV * dz_center / (CP_DRY * theta_vk[valid])

        exner_w[k + 1] = exner_w[k] - decrement_cell
        exner_t[k] = exner_w[k] - decrement_center

    valid = (
        np.isfinite(exner_t)
        & (exner_t > 0.0)
        & np.isfinite(theta_v)
        & (theta_v > 0.0)
    )

    density = np.full_like(exner_t, np.nan, dtype=np.float64)
    density[valid] = (
        P_REF
        / (R_DRY * theta_v[valid])
        * exner_t[valid] ** (1.0 / KAPPA - 1.0)
    )

    return exner_t, density


# -----------------------------------------------------------------------------
# Stage D: nearest-ocean extrapolation
# -----------------------------------------------------------------------------

def find_surface_file(era5_config: dict, era5_config_file: Path, data_dir: Path) -> Path:
    grouped = bool(
        era5_config.get(
            "single_ncdf_file",
            era5_config.get("single_grib_file", True),
        )
    )
    if grouped:
        matches = sorted(data_dir.glob("surface_levels_*.nc"))
    else:
        matches = sorted(data_dir.glob("surface_levels_????????.??.nc"))

    if not matches:
        raise FileNotFoundError(f"No ERA5 surface NetCDF file found in {data_dir}.")
    if grouped and len(matches) != 1:
        raise RuntimeError(
            "Expected one grouped surface_levels_*.nc file, found: "
            + ", ".join(p.name for p in matches)
        )
    return matches[0]


def find_lsm_name(ds: xr.Dataset) -> str:
    for name in ("lsm", "land_sea_mask"):
        if name in ds.variables:
            return name
    raise KeyError("Could not find land-sea mask ('lsm' or 'land_sea_mask').")


def first_horizontal_field(da: xr.DataArray) -> xr.DataArray:
    work = da
    for dim in list(work.dims):
        if dim not in ("latitude", "longitude"):
            work = work.isel({dim: 0})
    work = work.squeeze(drop=True)
    if set(work.dims) != {"latitude", "longitude"}:
        raise RuntimeError(
            f"Could not reduce {da.name} to a horizontal field: {work.dims}."
        )
    return work.transpose("latitude", "longitude")


def read_land_sea_mask(surface_file: Path):
    with xr.open_dataset(surface_file) as ds_raw:
        ds = standardize_coordinates(ds_raw)
        name = find_lsm_name(ds)
        lsm = np.asarray(first_horizontal_field(ds[name]).values, dtype=np.float64)
        lat = np.asarray(ds.latitude.values, dtype=np.float64)
        lon = np.asarray(ds.longitude.values, dtype=np.float64)
    return lsm, lat, lon


def spherical_xyz(latitude: np.ndarray, longitude: np.ndarray) -> np.ndarray:
    lat_rad = np.deg2rad(latitude)
    lon_rad = np.deg2rad(longitude)
    cos_lat = np.cos(lat_rad)
    return np.column_stack(
        (
            cos_lat * np.cos(lon_rad),
            cos_lat * np.sin(lon_rad),
            np.sin(lat_rad),
        )
    )


def build_nearest_ocean_map(
    lat: np.ndarray,
    lon: np.ndarray,
    ocean_mask: np.ndarray,
):
    ny = lat.size
    nx = lon.size
    lon2d, lat2d = np.meshgrid(lon, lat)
    lat_flat = lat2d.ravel()
    lon_flat = lon2d.ravel()
    ocean_flat = ocean_mask.ravel()

    ocean_indices = np.flatnonzero(ocean_flat)
    if ocean_indices.size == 0:
        raise RuntimeError("No ocean points found in the selected ERA5 domain.")

    xyz_all = spherical_xyz(lat_flat, lon_flat)
    tree = cKDTree(xyz_all[ocean_indices])
    chord_distance, nearest_local = tree.query(xyz_all, k=1)
    nearest_flat = ocean_indices[nearest_local].astype(np.int64)

    all_indices = np.arange(ny * nx, dtype=np.int64)
    nearest_flat[ocean_flat] = all_indices[ocean_flat]

    chord_half = np.clip(0.5 * chord_distance, 0.0, 1.0)
    distance_km = EARTH_RADIUS_KM * (2.0 * np.arcsin(chord_half))
    distance_km[ocean_flat] = 0.0

    return nearest_flat.reshape(ny, nx), distance_km.reshape(ny, nx)


def extrapolate_3d_field(
    field: np.ndarray,
    ocean_mask: np.ndarray,
    nearest_ocean_flat: np.ndarray,
) -> np.ndarray:
    nlev, ny, nx = field.shape
    result = np.asarray(field, dtype=np.float32).copy()
    flat = result.reshape(nlev, ny * nx)
    ocean_flat = ocean_mask.ravel()
    land_indices = np.flatnonzero(~ocean_flat)
    source_indices = nearest_ocean_flat.ravel()[land_indices]
    flat[:, land_indices] = flat[:, source_indices]
    return result


def extrapolate_2d_field(
    field: np.ndarray,
    ocean_mask: np.ndarray,
    nearest_ocean_flat: np.ndarray,
) -> np.ndarray:
    """Fill land points of a surface field from the nearest ocean point."""
    ny, nx = field.shape
    result = np.asarray(field, dtype=np.float32).copy()
    flat = result.reshape(ny * nx)
    ocean_flat = ocean_mask.ravel()
    land_indices = np.flatnonzero(~ocean_flat)
    source_indices = nearest_ocean_flat.ravel()[land_indices]
    flat[land_indices] = flat[source_indices]
    return result


def is_global_longitude_grid(lon: np.ndarray) -> bool:
    """Return True when the longitude coordinate covers essentially 360 degrees."""
    lon = np.asarray(lon, dtype=np.float64)
    if lon.size < 2:
        return False
    dlon = float(np.median(np.diff(lon)))
    coverage = float(lon[-1] - lon[0] + abs(dlon))
    return coverage >= 359.0


def masked_filter_log_surface_pressure(
    surface_pressure: np.ndarray,
    marine_mask: np.ndarray,
    lon: np.ndarray,
    *,
    sigma_gridpoints: float = 1.0,
    truncate: float = 3.0,
) -> np.ndarray:
    """
    Gaussian-filter ln(surface pressure) using marine points only.

    The normalized masked convolution is

        G(M ln(ps)) / G(M)

    where M is one only on finite marine points.  Land values therefore never
    enter the filter.  The returned field is defined only on marine points;
    permanent land is NaN.  Longitude is periodic for a global grid.
    """
    ps = np.asarray(surface_pressure, dtype=np.float64)
    mask = np.asarray(marine_mask, dtype=bool)
    if ps.shape != mask.shape:
        raise ValueError(
            f"surface pressure shape {ps.shape} differs from marine mask {mask.shape}."
        )

    valid = mask & np.isfinite(ps) & (ps > 0.0)
    if not np.any(valid):
        raise RuntimeError("No finite positive marine surface pressure values to filter.")

    logp_weighted = np.zeros_like(ps, dtype=np.float64)
    logp_weighted[valid] = np.log(ps[valid])
    weights = valid.astype(np.float64)

    lon_mode = "wrap" if is_global_longitude_grid(lon) else "nearest"
    mode = ("nearest", lon_mode)

    numerator = gaussian_filter(
        logp_weighted, sigma=sigma_gridpoints, mode=mode, truncate=truncate
    )
    denominator = gaussian_filter(
        weights, sigma=sigma_gridpoints, mode=mode, truncate=truncate
    )

    result = np.full_like(ps, np.nan, dtype=np.float64)
    usable = mask & (denominator > 1.0e-12)
    result[usable] = np.exp(numerator[usable] / denominator[usable])
    return result


def fill_missing_sst_nearest_valid(
    sst: np.ndarray,
    lat: np.ndarray,
    lon: np.ndarray,
) -> tuple[np.ndarray, int, float]:
    """Fill missing ERA5 SST values from the nearest finite ERA5 SST.

    The donor set is defined only by ``isfinite(sst)`` and is deliberately
    independent of the land-sea-mask threshold.  Existing finite ERA5 SST
    values are never modified.  This handles coastal mask inconsistencies
    where ERA5 SST can be missing at a grid point even though the ABL marine
    mask classifies that point as water.

    Returns
    -------
    result : ndarray
        SST with all missing values filled from the nearest finite donor.
    n_filled : int
        Number of values filled.
    max_distance_km : float
        Maximum great-circle distance to a donor among filled points.
    """
    field = np.asarray(sst, dtype=np.float64)
    valid_source = np.isfinite(field)
    missing = ~valid_source
    n_filled = int(np.count_nonzero(missing))

    if n_filled == 0:
        return np.asarray(field, dtype=np.float32).copy(), 0, 0.0

    if not np.any(valid_source):
        raise RuntimeError(
            "No finite ERA5 SST values are available for this analysis time."
        )

    nearest_valid_flat, distance_km = build_nearest_ocean_map(
        lat, lon, valid_source
    )

    result = np.asarray(field, dtype=np.float32).copy()
    flat = result.ravel()
    missing_indices = np.flatnonzero(missing.ravel())
    source_indices = nearest_valid_flat.ravel()[missing_indices]
    flat[missing_indices] = flat[source_indices]

    max_distance_km = float(np.max(distance_km.ravel()[missing_indices]))

    if np.any(~np.isfinite(result)):
        raise RuntimeError(
            "SST nearest-neighbour filling left non-finite values."
        )

    return result, n_filled, max_distance_km


# -----------------------------------------------------------------------------
# Stage E: direct daily NetCDF writer
# -----------------------------------------------------------------------------

class DailyForcingWriter:
    def __init__(
        self,
        output_dir: Path,
        filename_prefix: str,
        lat: np.ndarray,
        lon: np.ndarray,
        ght: np.ndarray,
        grid_attrs: dict,
        lsm: np.ndarray | None = None,
        *,
        compression_level: int = 2,
        auxiliary_surface_method: str = "copy_first_level",
    ):
        self.output_dir = output_dir
        self.filename_prefix = filename_prefix
        self.lat = lat
        self.lon = lon
        self.ght = ght
        self.grid_attrs = grid_attrs
        self.lsm = None if lsm is None else np.asarray(lsm, dtype=np.float32)
        self.compression_level = compression_level
        self.auxiliary_surface_method = auxiliary_surface_method
        self.current_day = None
        self.nc = None
        self.time_index = 0

        self.output_dir.mkdir(parents=True, exist_ok=True)

    def close(self):
        if self.nc is not None:
            self.nc.close()
            self.nc = None
            self.current_day = None
            self.time_index = 0

    def _open_day(self, day: np.datetime64):
        self.close()

        day_text = np.datetime_as_string(day, unit="D")
        year, month, day_number = day_text.split("-")
        tag = f"y{year}m{month}d{day_number}"
        output_file = self.output_dir / f"{self.filename_prefix}_{tag}.nc"

        nz = self.ght.size
        ny = self.lat.size
        nx = self.lon.size

        nc = Dataset(output_file, "w", format="NETCDF4")
        nc.createDimension("time", None)
        nc.createDimension("jpka", nz + 1)
        nc.createDimension("lat", ny)
        nc.createDimension("lon", nx)

        time_var = nc.createVariable("time", "f8", ("time",))
        time_var.standard_name = "time"
        time_var.units = f"hours since {day_text} 00:00:00"
        time_var.calendar = "proleptic_gregorian"
        time_var.axis = "T"

        lat_var = nc.createVariable("lat", "f8", ("lat",))
        lat_var[:] = self.lat
        lat_var.standard_name = "latitude"
        lat_var.long_name = "latitude"
        lat_var.units = "degrees_north"
        lat_var.axis = "Y"

        lon_var = nc.createVariable("lon", "f8", ("lon",))
        lon_var[:] = self.lon
        lon_var.standard_name = "longitude"
        lon_var.long_name = "longitude"
        lon_var.units = "degrees_east"
        lon_var.axis = "X"

        ght_legacy = np.empty(nz + 1, dtype=np.float64)
        ght_legacy[0] = 0.0
        ght_legacy[1:] = self.ght
        ght_var = nc.createVariable("ght", "f8", ("jpka",))
        ght_var[:] = ght_legacy
        ght_var.long_name = "ABL vertical coordinate"
        ght_var.units = "m"
        ght_var.axis = "Z"
        ght_var.positive = "up"

        metadata = {
            "uwnd": ("eastward wind", "m s-1"),
            "vwnd": ("northward wind", "m s-1"),
            "humi": ("specific humidity", "kg kg-1"),
            "tpot": ("potential temperature", "K"),
            "exnr": ("Exner pressure", "1"),
            "rhom": ("density of moist air", "kg m-3"),
        }

        for name, (long_name, units) in metadata.items():
            var = nc.createVariable(
                name,
                "f4",
                ("time", "jpka", "lat", "lon"),
                zlib=True,
                complevel=self.compression_level,
                fill_value=np.float32(np.nan),
            )
            var.long_name = long_name
            var.units = units

        sst_var = nc.createVariable(
            "sst",
            "f4",
            ("time", "lat", "lon"),
            zlib=True,
            complevel=self.compression_level,
            fill_value=np.float32(np.nan),
        )
        sst_var.standard_name = "sea_surface_temperature"
        sst_var.long_name = "ERA5 sea-surface temperature; missing values filled from nearest finite ERA5 SST"
        sst_var.units = "K"

        sp_var = nc.createVariable(
            "sp",
            "f4",
            ("time", "lat", "lon"),
            zlib=True,
            complevel=self.compression_level,
            fill_value=np.float32(np.nan),
        )
        sp_var.standard_name = "surface_air_pressure"
        sp_var.long_name = "ERA5 surface pressure; optional nearest-marine extrapolation over permanent land"
        sp_var.units = "Pa"

        siconc_var = nc.createVariable(
            "siconc",
            "f4",
            ("time", "lat", "lon"),
            zlib=True,
            complevel=self.compression_level,
            fill_value=np.float32(np.nan),
        )
        siconc_var.standard_name = "sea_ice_area_fraction"
        siconc_var.long_name = "ERA5 sea-ice area fraction"
        siconc_var.units = "1"
        siconc_var.valid_min = np.float32(0.0)
        siconc_var.valid_max = np.float32(1.0)

        if self.lsm is not None:
            lsm_var = nc.createVariable(
                "lsm",
                "f4",
                ("lat", "lon"),
                zlib=True,
                complevel=self.compression_level,
                fill_value=np.float32(np.nan),
            )
            lsm_var.standard_name = "land_area_fraction"
            lsm_var.long_name = "ERA5 land-sea mask / land area fraction"
            lsm_var.units = "1"
            lsm_var.valid_min = np.float32(0.0)
            lsm_var.valid_max = np.float32(1.0)
            lsm_var[:, :] = self.lsm

        nc.title = "ERA5 atmospheric forcing on the ABL vertical grid"
        nc.source = "ERA5"
        nc.Conventions = "CF-1.8"
        nc.vertical_convention = (
            "jpka dimension has n_physical_levels+1 entries; index 0 is an "
            "auxiliary surface slot and indices 1: are physical ABL cell centers"
        )
        nc.auxiliary_surface_method = self.auxiliary_surface_method

        for key in ("jpka", "hmax", "theta_s", "hc", "z1"):
            if key in self.grid_attrs:
                setattr(nc, key, self.grid_attrs[key])

        nc.jpka_physical = int(nz)
        nc.jpka_dimension_size = int(nz + 1)

        self.current_day = day
        self.nc = nc
        self.time_index = 0
        print(f"  opened final file: {output_file}")

    def _with_auxiliary_slot(self, field: np.ndarray) -> np.ndarray:
        nz, ny, nx = field.shape
        out = np.empty((nz + 1, ny, nx), dtype=np.float32)
        out[1:] = field.astype(np.float32, copy=False)

        if self.auxiliary_surface_method == "copy_first_level":
            out[0] = out[1]
        elif self.auxiliary_surface_method == "nan":
            out[0] = np.nan
        elif self.auxiliary_surface_method == "zero":
            out[0] = 0.0
        else:
            raise ValueError(
                "auxiliary_surface_method must be 'copy_first_level', 'nan' or 'zero'."
            )

        return out

    def append(
        self,
        time: np.datetime64,
        *,
        u: np.ndarray,
        v: np.ndarray,
        theta: np.ndarray,
        qv: np.ndarray,
        exner: np.ndarray,
        density: np.ndarray,
        sst: np.ndarray,
        surface_pressure: np.ndarray,
        sea_ice_cover: np.ndarray,
    ):
        time_ns = np.datetime64(time, "ns")
        day = time_ns.astype("datetime64[D]")

        if self.nc is None or day != self.current_day:
            self._open_day(day)

        hours = (
            (time_ns - day.astype("datetime64[ns]")).astype("timedelta64[s]").astype(np.int64)
            / 3600.0
        )

        j = self.time_index
        self.nc.variables["time"][j] = hours

        fields = {
            "uwnd": u,
            "vwnd": v,
            "humi": qv,
            "tpot": theta,
            "exnr": exner,
            "rhom": density,
        }

        for name, field in fields.items():
            self.nc.variables[name][j, :, :, :] = self._with_auxiliary_slot(field)

        self.nc.variables["sst"][j, :, :] = np.asarray(sst, dtype=np.float32)
        self.nc.variables["sp"][j, :, :] = np.asarray(
            surface_pressure, dtype=np.float32
        )
        self.nc.variables["siconc"][j, :, :] = np.asarray(
            sea_ice_cover, dtype=np.float32
        )

        self.nc.sync()
        self.time_index += 1


# -----------------------------------------------------------------------------
# Optional lightweight diagnostics
# -----------------------------------------------------------------------------

def print_remap_diagnostics(
    err_theta: np.ndarray,
    err_qv: np.ndarray,
    status: np.ndarray,
):
    valid = status == 0
    if np.any(valid):
        print(
            "  max |theta conservation error| = "
            f"{np.nanmax(np.abs(err_theta[valid])):.3e}"
        )
        print(
            "  max |qv conservation error|    = "
            f"{np.nanmax(np.abs(err_qv[valid])):.3e}"
        )

    nbad = int(np.count_nonzero(~valid))
    if nbad:
        print(f"  WARNING: {nbad} columns do not fully cover the ABL domain.")


# -----------------------------------------------------------------------------
# Main unified pipeline
# -----------------------------------------------------------------------------

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from abl_config import stage_config, DEFAULT_CONFIG

def main() -> None:
    args = parse_args()

    config_file = Path(args.config).resolve()
    config = stage_config(config_file, "remap")
    validate_config(config)
    base_dir = config_file.parent

    era5_config_file = resolve_path(base_dir, config["era5_config"])
    hybrid_file = resolve_path(base_dir, config["hybrid_coefficients"])
    abl_grid_file = resolve_path(base_dir, config["abl_grid"])

    era5_config = load_json(era5_config_file)

    if "data_dir" in config:
        data_dir = resolve_path(base_dir, config["data_dir"])
    else:
        if "output_dir" not in era5_config:
            raise ValueError(
                "No data_dir in era5_to_abl.json and no output_dir in era5.json."
            )
        data_dir = resolve_path(era5_config_file.parent, era5_config["output_dir"])

    output_options = config.get("output", {})
    final_output_dir = resolve_path(
        base_dir,
        output_options.get("directory", "../final"),
    )
    filename_prefix = str(output_options.get("filename_prefix", "ABL_ERA5"))
    compression_level = int(output_options.get("compression_level", 2))
    auxiliary_method = str(
        output_options.get("auxiliary_surface_method", "copy_first_level")
    )

    remap_options = config.get("vertical_remapping", {})
    wind_method = str(remap_options.get("u", "pchip")).lower()
    qv_floor = float(remap_options.get("qv_floor", 0.0))

    land_options = config.get("land_extrapolation", {})
    land_enabled = bool(land_options.get("enabled", True))
    ocean_lsm_max = float(land_options.get("ocean_lsm_max", 0.5))
    extrapolate_surface_pressure = bool(
        land_options.get("extrapolate_surface_pressure", False)
    )

    if extrapolate_surface_pressure and not land_enabled:
        raise ValueError(
            "land_extrapolation.extrapolate_surface_pressure=true requires "
            "land_extrapolation.enabled=true."
        )

    ps_filter_options = config.get("surface_pressure_filter", {})
    ps_filter_enabled = bool(ps_filter_options.get("enabled", False))
    ps_filter_sigma = float(ps_filter_options.get("sigma_gridpoints", 1.0))
    ps_filter_truncate = float(ps_filter_options.get("truncate", 3.0))

    diagnostics = config.get("diagnostics", {})
    verbose_diagnostics = bool(diagnostics.get("verbose", True))

    for path, label in (
        (era5_config_file, "ERA5 config"),
        (hybrid_file, "hybrid coefficients"),
        (abl_grid_file, "ABL grid"),
        (data_dir, "ERA5 data directory"),
    ):
        if not path.exists():
            raise FileNotFoundError(f"{label} not found: {path}")

    print(f"ERA5 configuration   : {era5_config_file}")
    print(f"ERA5 data directory  : {data_dir}")
    print(f"Hybrid coefficients  : {hybrid_file}")
    print(f"ABL grid              : {abl_grid_file}")
    print(f"Final output dir      : {final_output_dir}")
    print(f"Wind interpolation    : {wind_method}")
    print(
        "Acceleration          : "
        + ("Numba parallel" if NUMBA_AVAILABLE else "Python fallback")
    )

    a_half, b_half = load_hybrid_coefficients(hybrid_file)
    ght, ghw, grid_attrs = read_abl_grid(abl_grid_file)

    # Build the static permanent-land -> marine map once from ERA5 lsm.
    # Sea ice does NOT alter this atmospheric extrapolation mask.
    nearest_ocean_flat = None
    ocean_mask = None
    lat_lsm = None
    lon_lsm = None

    if land_enabled:
        surface_file = find_surface_file(era5_config, era5_config_file, data_dir)
        lsm, lat_lsm, lon_lsm = read_land_sea_mask(surface_file)
        ocean_mask = np.isfinite(lsm) & (lsm < ocean_lsm_max)
        nearest_ocean_flat, distance_km = build_nearest_ocean_map(
            lat_lsm, lon_lsm, ocean_mask
        )
        land_distances = distance_km[~ocean_mask]
        print(f"Marine criterion      : lsm < {ocean_lsm_max}")
        print(
            "Surface-p land fill   : "
            + ("enabled" if extrapolate_surface_pressure else "disabled")
        )
        print(
            f"Marine points         : {np.count_nonzero(ocean_mask)} / {ocean_mask.size}"
        )
        if ps_filter_enabled:
            print(
                "Surface-p filter     : masked Gaussian on ln(ps), "
                f"sigma={ps_filter_sigma:g} grid point(s), "
                f"truncate={ps_filter_truncate:g}"
            )
        if land_distances.size:
            print(
                "Nearest-ocean distance : "
                f"mean={np.mean(land_distances):.1f} km, "
                f"max={np.max(land_distances):.1f} km"
            )

    writer = None
    levels_ref = None
    lat_ref = None
    lon_ref = None

    try:
        for record in iter_era5_slices(era5_config, data_dir):
            time_text = np.datetime_as_string(record.time, unit="h")
            print(f"Processing {time_text}")

            levels = selected_level_numbers(record.t)
            if np.any(np.diff(levels) <= 0):
                raise RuntimeError(f"ERA5 levels must increase downward: {levels}")
            if levels[-1] != 137:
                raise RuntimeError("The selected ERA5 level range must end at 137.")

            lat = np.asarray(record.t.latitude.values, dtype=np.float64)
            lon = np.asarray(record.t.longitude.values, dtype=np.float64)

            if levels_ref is None:
                levels_ref = levels.copy()
                lat_ref = lat.copy()
                lon_ref = lon.copy()

                if land_enabled:
                    if lat_ref.shape != lat_lsm.shape or lon_ref.shape != lon_lsm.shape:
                        raise RuntimeError("ERA5 model/surface grid dimensions differ.")
                    if not np.allclose(lat_ref, lat_lsm, rtol=0.0, atol=1.0e-3):
                        raise RuntimeError("ERA5 model/surface latitude grids differ.")
                    if not np.allclose(lon_ref, lon_lsm, rtol=0.0, atol=1.0e-3):
                        raise RuntimeError("ERA5 model/surface longitude grids differ.")

                writer = DailyForcingWriter(
                    final_output_dir,
                    filename_prefix,
                    lat_ref,
                    lon_ref,
                    ght,
                    grid_attrs,
                    lsm=lsm if land_enabled else None,
                    compression_level=compression_level,
                    auxiliary_surface_method=auxiliary_method,
                )
            else:
                if not np.array_equal(levels, levels_ref):
                    raise RuntimeError("ERA5 model levels vary between input records.")
                if not np.allclose(lat, lat_ref, rtol=0.0, atol=1.0e-12):
                    raise RuntimeError("Latitude grid varies between input records.")
                if not np.allclose(lon, lon_ref, rtol=0.0, atol=1.0e-12):
                    raise RuntimeError("Longitude grid varies between input records.")

            # Stage A ---------------------------------------------------------
            u_src = to_level_lat_lon(record.u)
            v_src = to_level_lat_lon(record.v)
            temp = to_level_lat_lon(record.t)
            qv_src_raw = to_level_lat_lon(record.q)
            surface_pressure = np.exp(field_2d(record.lnsp, name="lnsp"))

            # Optional coastal smoothing of surface pressure.  The filter is
            # applied to ln(ps), uses marine values only, and leaves permanent
            # land undefined.  When enabled, the filtered marine pressure is
            # also used consistently in the hybrid-pressure reconstruction.
            if ps_filter_enabled:
                ps_raw = surface_pressure
                surface_pressure = masked_filter_log_surface_pressure(
                    ps_raw,
                    ocean_mask,
                    lon_ref,
                    sigma_gridpoints=ps_filter_sigma,
                    truncate=ps_filter_truncate,
                )
                delta_ps = surface_pressure[ocean_mask] - ps_raw[ocean_mask]
                if verbose_diagnostics:
                    print(
                        "  masked ln(ps) filter: "
                        f"rms(delta ps)={np.sqrt(np.nanmean(delta_ps**2)):.3f} Pa, "
                        f"max|delta ps|={np.nanmax(np.abs(delta_ps)):.3f} Pa"
                    )

            sst = field_2d(record.sst, name="sst")
            sea_ice_cover = field_2d(record.sea_ice_cover, name="sea_ice_cover")
            sea_ice_cover = np.clip(sea_ice_cover, 0.0, 1.0)

            _, p_half = compute_half_level_pressure(
                surface_pressure,
                a_half,
                b_half,
                int(levels[0]),
                int(levels[-1]),
            )
            pressure = compute_full_level_pressure(p_half)
            theta_src = compute_potential_temperature(temp, pressure)
            height_center, height_interface = reconstruct_vertical_geometry(
                temp,
                qv_src_raw,
                p_half,
                levels,
            )

            # Stage B ---------------------------------------------------------
            zi, zc, theta_col, qv_col, u_col, v_col = prepare_source_columns(
                height_center,
                height_interface,
                theta_src,
                qv_src_raw,
                u_src,
                v_src,
            )

            negative_qv = np.isfinite(qv_col) & (qv_col < qv_floor)
            n_negative = int(np.count_nonzero(negative_qv))
            if n_negative:
                qv_min_raw = float(np.nanmin(qv_col))
                print(
                    f"  qv: clipping {n_negative} values below {qv_floor:.3e}; "
                    f"raw minimum={qv_min_raw:.3e}"
                )
                qv_col = qv_col.copy()
                qv_col[negative_qv] = qv_floor

            theta_tgt_col, qv_tgt_col, err_theta, err_qv, status = (
                remap_two_scalars_columns(
                    zi,
                    theta_col,
                    qv_col,
                    ghw,
                )
            )

            if wind_method == "linear":
                u_tgt_col, v_tgt_col = remap_two_winds_columns_linear(
                    zc,
                    u_col,
                    v_col,
                    ght,
                )
            else:
                u_tgt_col, v_tgt_col = remap_two_winds_columns_pchip(
                    zc,
                    u_col,
                    v_col,
                    ght,
                )

            if verbose_diagnostics:
                print_remap_diagnostics(err_theta, err_qv, status)

            nabl = ght.size
            nlat = lat_ref.size
            nlon = lon_ref.size

            theta_tgt = theta_tgt_col.reshape(nabl, nlat, nlon)
            qv_tgt = qv_tgt_col.reshape(nabl, nlat, nlon)
            u_tgt = u_tgt_col.reshape(nabl, nlat, nlon)
            v_tgt = v_tgt_col.reshape(nabl, nlat, nlon)

            # Stage C ---------------------------------------------------------
            exner_tgt, density_tgt = compute_thermodynamics_one_time(
                theta_tgt,
                qv_tgt,
                surface_pressure,
                ght,
                ghw,
            )

            # Stage D ---------------------------------------------------------
            if land_enabled:
                u_tgt = extrapolate_3d_field(u_tgt, ocean_mask, nearest_ocean_flat)
                v_tgt = extrapolate_3d_field(v_tgt, ocean_mask, nearest_ocean_flat)
                theta_tgt = extrapolate_3d_field(
                    theta_tgt, ocean_mask, nearest_ocean_flat
                )
                qv_tgt = extrapolate_3d_field(qv_tgt, ocean_mask, nearest_ocean_flat)
                exner_tgt = extrapolate_3d_field(
                    exner_tgt, ocean_mask, nearest_ocean_flat
                )
                density_tgt = extrapolate_3d_field(
                    density_tgt, ocean_mask, nearest_ocean_flat
                )
                sst, n_sst_filled, max_sst_fill_distance_km = (
                    fill_missing_sst_nearest_valid(
                        sst, lat_ref, lon_ref
                    )
                )
                if n_sst_filled:
                    print(
                        "  SST nearest-valid fill: "
                        f"{n_sst_filled} points, "
                        f"max donor distance={max_sst_fill_distance_km:.2f} km; "
                        f"remaining NaNs={np.count_nonzero(~np.isfinite(sst))}"
                    )

                # Surface pressure output can optionally be extrapolated over
                # permanent land using exactly the same permanent-land ->
                # nearest-marine mapping as the atmospheric profiles.  The
                # source field is the already filtered pressure when the
                # masked ln(ps) filter is enabled.
                #
                # This extrapolation is performed only for the final surface
                # field.  The ABL thermodynamic reconstruction above has
                # already been completed, and exner/density over permanent
                # land are filled from the same nearest marine column.
                surface_pressure = np.asarray(
                    surface_pressure,
                    dtype=np.float32,
                ).copy()

                if extrapolate_surface_pressure:
                    surface_pressure = extrapolate_2d_field(
                        surface_pressure,
                        ocean_mask,
                        nearest_ocean_flat,
                    )
                else:
                    surface_pressure[~ocean_mask] = np.nan

                # Sea-ice concentration is a time-dependent property of marine
                # grid points.  Never replace marine values from neighbouring
                # ocean columns.  It is simply set to zero on permanent land,
                # where sea-ice area fraction is not physically meaningful.
                sea_ice_cover = np.asarray(sea_ice_cover, dtype=np.float32).copy()
                sea_ice_cover[~ocean_mask] = 0.0

            # Stage E ---------------------------------------------------------
            writer.append(
                record.time,
                u=u_tgt,
                v=v_tgt,
                theta=theta_tgt,
                qv=qv_tgt,
                exner=exner_tgt,
                density=density_tgt,
                sst=sst,
                surface_pressure=surface_pressure,
                sea_ice_cover=sea_ice_cover,
            )

    finally:
        if writer is not None:
            writer.close()

    if writer is None:
        raise RuntimeError("No ERA5 records were processed.")

    print()
    print("ERA5 -> ABL preprocessing completed successfully.")


if __name__ == "__main__":
    main()
