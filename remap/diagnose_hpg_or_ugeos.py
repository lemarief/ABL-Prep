#!/usr/bin/env python3
"""
Diagnose the large-scale horizontal pressure-gradient term on an ABL-ERA5 grid.

For each ABL_ERA5_*.nc file, compute over the marine domain

    pgfx = cp * theta_v * d(exner)/dx
    pgfy = cp * theta_v * d(exner)/dy

where

    theta_v = theta * (1 + (Rv/Rd - 1) qv).

The derivatives are evaluated on the regular latitude/longitude grid using
marine points only:
  * centered differences when both adjacent marine neighbours are available;
  * one-sided differences when only one adjacent marine neighbour is available;
  * NaN when no valid neighbour exists in that direction.

After the marine calculation, pgfx and pgfy are extrapolated over permanent
land from the nearest marine grid point where the corresponding pressure
gradient is finite.

The stored quantities do NOT include the minus sign appearing in the momentum
equation. Thus the pressure-gradient acceleration is

    -pgfx, -pgfy.

No sea-ice mask is applied: sea-ice points are marine points, consistently
with the ABL preprocessing strategy.

Example
-------
python diagnose_pressure_gradient.py pressure_gradient.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from netCDF4 import Dataset
from scipy.spatial import cKDTree
from scipy.ndimage import gaussian_filter1d


EARTH_RADIUS = 6_371_000.0
RD_DEFAULT = 287.05
RV_DEFAULT = 461.495
CP_DEFAULT = 1005.0
OMEGA_DEFAULT = 7.2921150e-5


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("config", nargs="?", default=DEFAULT_CONFIG, help="JSON configuration file")
    return p.parse_args()


def load_config(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def xyz_from_latlon(lat_deg, lon_deg):
    lat = np.deg2rad(np.asarray(lat_deg, dtype=np.float64))
    lon = np.deg2rad(np.asarray(lon_deg, dtype=np.float64))
    clat = np.cos(lat)
    return np.column_stack(
        (clat * np.cos(lon), clat * np.sin(lon), np.sin(lat))
    )


def marine_mask_from_lsm(lsm, threshold):
    return np.isfinite(lsm) & (lsm < threshold)


def nearest_valid_fill(field2d, donor_mask, target_mask, lat2d, lon2d):
    """
    Fill target_mask from nearest finite donor_mask point on the sphere.
    Existing donor values are untouched.
    """
    out = np.array(field2d, dtype=np.float64, copy=True)
    donors = donor_mask & np.isfinite(out)
    targets = target_mask & ~np.isfinite(out)

    # For land extrapolation we actually want all requested land points filled,
    # including those whose initial value happens to be finite.
    targets = target_mask

    if not np.any(targets):
        return out
    if not np.any(donors):
        raise RuntimeError("No finite marine donor is available for extrapolation.")

    donor_xyz = xyz_from_latlon(lat2d[donors], lon2d[donors])
    target_xyz = xyz_from_latlon(lat2d[targets], lon2d[targets])
    tree = cKDTree(donor_xyz)
    _, idx = tree.query(target_xyz, k=1)

    donor_values = out[donors]
    out[targets] = donor_values[idx]
    return out


def periodic_longitude(lon):
    lon = np.asarray(lon, dtype=np.float64)
    if lon.size < 3:
        return False
    dlon = np.median(np.abs(np.diff(lon)))
    span = np.abs(lon[-1] - lon[0]) + dlon
    return np.isclose(span, 360.0, atol=max(0.1 * dlon, 1.0e-6))


def lon_delta_rad(lon_from, lon_to):
    """Shortest signed longitude increment from lon_from to lon_to [rad]."""
    d = np.deg2rad(lon_to - lon_from)
    return (d + np.pi) % (2.0 * np.pi) - np.pi



def masked_gaussian_exner(exner, marine, lat, lon, radius, length_scale_km):
    """
    Gaussian smoothing of Exner over marine points only.

    The requested Gaussian sigma is a physical length scale. The meridional
    pass therefore uses a constant sigma in grid points, while the zonal pass
    uses a latitude-dependent sigma proportional to 1/cos(latitude).

    Normalized convolution is used in each pass so land values never
    contribute to the filtered marine field. Longitude is periodic only for a
    global grid.
    """
    field = np.asarray(exner, dtype=np.float64)
    marine_valid = marine & np.isfinite(field)

    if length_scale_km <= 0.0:
        return np.where(marine_valid, field, np.nan)

    ny, nx = field.shape
    if ny < 2 or nx < 2:
        return np.where(marine_valid, field, np.nan)

    dlat = float(np.median(np.abs(np.diff(lat))))
    dlon = float(np.median(np.abs(np.diff(lon))))
    if dlat <= 0.0 or dlon <= 0.0:
        raise ValueError("Latitude/longitude coordinates must be non-degenerate.")

    length_m = 1000.0 * float(length_scale_km)
    dy = radius * np.deg2rad(dlat)
    sigma_y = length_m / dy

    values = np.where(marine_valid, field, 0.0)
    weights = marine_valid.astype(np.float64)

    # Meridional normalized Gaussian pass. Never wrap across the poles.
    if sigma_y > 1.0e-12:
        values = gaussian_filter1d(
            values, sigma=sigma_y, axis=0, mode="nearest", truncate=3.0
        )
        weights = gaussian_filter1d(
            weights, sigma=sigma_y, axis=0, mode="nearest", truncate=3.0
        )

    # Zonal normalized Gaussian pass with a physical sigma at each latitude.
    global_lon = periodic_longitude(lon)
    mode_x = "wrap" if global_lon else "nearest"
    out_num = np.empty_like(values)
    out_den = np.empty_like(weights)

    for j in range(ny):
        dx = radius * max(abs(np.cos(np.deg2rad(lat[j]))), 1.0e-6) * np.deg2rad(dlon)
        sigma_x = length_m / dx
        if sigma_x > 1.0e-12:
            out_num[j, :] = gaussian_filter1d(
                values[j, :], sigma=sigma_x, mode=mode_x, truncate=3.0
            )
            out_den[j, :] = gaussian_filter1d(
                weights[j, :], sigma=sigma_x, mode=mode_x, truncate=3.0
            )
        else:
            out_num[j, :] = values[j, :]
            out_den[j, :] = weights[j, :]

    filtered = np.full_like(field, np.nan)
    good = marine & (out_den > 1.0e-12)
    filtered[good] = out_num[good] / out_den[good]
    return filtered


def pressure_gradient_level(exner, marine, lat, lon, radius):
    """
    Horizontal derivatives on one constant-height ABL level.

    exner shape: (ny, nx)
    marine shape: (ny, nx)
    """
    exner = np.asarray(exner, dtype=np.float64)
    ny, nx = exner.shape
    dpx = np.full((ny, nx), np.nan, dtype=np.float64)
    dpy = np.full((ny, nx), np.nan, dtype=np.float64)

    global_lon = periodic_longitude(lon)

    # x derivative.
    for j in range(ny):
        phi = np.deg2rad(lat[j])
        metric = radius * np.cos(phi)
        if abs(metric) < 1.0:
            continue

        for i in range(nx):
            if not marine[j, i] or not np.isfinite(exner[j, i]):
                continue

            il = i - 1
            ir = i + 1
            if global_lon:
                il %= nx
                ir %= nx

            left_ok = (
                0 <= il < nx
                and marine[j, il]
                and np.isfinite(exner[j, il])
            )
            right_ok = (
                0 <= ir < nx
                and marine[j, ir]
                and np.isfinite(exner[j, ir])
            )

            if left_ok and right_ok:
                dlambda = lon_delta_rad(lon[il], lon[ir])
                dx = metric * dlambda
                if dx != 0.0:
                    dpx[j, i] = (exner[j, ir] - exner[j, il]) / dx
            elif right_ok:
                dlambda = lon_delta_rad(lon[i], lon[ir])
                dx = metric * dlambda
                if dx != 0.0:
                    dpx[j, i] = (exner[j, ir] - exner[j, i]) / dx
            elif left_ok:
                dlambda = lon_delta_rad(lon[il], lon[i])
                dx = metric * dlambda
                if dx != 0.0:
                    dpx[j, i] = (exner[j, i] - exner[j, il]) / dx

    # y derivative. Latitude need not be ascending.
    for j in range(ny):
        jb = j - 1
        jt = j + 1
        for i in range(nx):
            if not marine[j, i] or not np.isfinite(exner[j, i]):
                continue

            below_ok = (
                jb >= 0
                and marine[jb, i]
                and np.isfinite(exner[jb, i])
            )
            above_ok = (
                jt < ny
                and marine[jt, i]
                and np.isfinite(exner[jt, i])
            )

            if below_ok and above_ok:
                dy = radius * np.deg2rad(lat[jt] - lat[jb])
                if dy != 0.0:
                    dpy[j, i] = (exner[jt, i] - exner[jb, i]) / dy
            elif above_ok:
                dy = radius * np.deg2rad(lat[jt] - lat[j])
                if dy != 0.0:
                    dpy[j, i] = (exner[jt, i] - exner[j, i]) / dy
            elif below_ok:
                dy = radius * np.deg2rad(lat[j] - lat[jb])
                if dy != 0.0:
                    dpy[j, i] = (exner[j, i] - exner[jb, i]) / dy

    return dpx, dpy


def ensure_output_variable(nc, name, template, long_name):
    if name in nc.variables:
        return nc.variables[name]

    kwargs = {}
    if hasattr(template, "filters"):
        try:
            filters = template.filters()
            if filters and filters.get("zlib", False):
                kwargs["zlib"] = True
                kwargs["complevel"] = filters.get("complevel", 4)
                kwargs["shuffle"] = filters.get("shuffle", True)
        except Exception:
            pass

    var = nc.createVariable(
        name,
        "f4",
        template.dimensions,
        fill_value=np.float32(9.96921e36),
        **kwargs,
    )
    var.long_name = long_name
    var.units = "m s-2"
    var.coordinates = "lon lat"
    var.sign_convention = (
        "Stored without the minus sign: momentum pressure-gradient acceleration "
        "is -pgf"
    )
    return var


def process_file(path, cfg):
    pgcfg = cfg.get("pressure_gradient", {})
    cp = float(pgcfg.get("cp", CP_DEFAULT))
    rd = float(pgcfg.get("rd", RD_DEFAULT))
    rv = float(pgcfg.get("rv", RV_DEFAULT))
    radius = float(pgcfg.get("earth_radius", EARTH_RADIUS))
    lsm_max = float(pgcfg.get("ocean_lsm_max", 0.5))
    overwrite = bool(pgcfg.get("overwrite", False))

    output_mode = str(
        pgcfg.get("output_mode", "pressure_gradient")
    ).strip().lower()

    if output_mode not in ("pressure_gradient", "geostrophic_wind"):
        raise ValueError(
            "pressure_gradient.output_mode must be "
            "'pressure_gradient' or 'geostrophic_wind'."
        )

    omega = float(pgcfg.get("omega", OMEGA_DEFAULT))
    min_abs_f = float(pgcfg.get("min_abs_f", 2.0e-5))

    smooth_cfg = pgcfg.get("smoothing", {})
    smoothing_enabled = bool(smooth_cfg.get("enabled", False))
    smoothing_length_km = float(smooth_cfg.get("length_scale_km", 50.0))

    if smoothing_enabled and smoothing_length_km <= 0.0:
        raise ValueError(
            "pressure_gradient.smoothing.length_scale_km must be > 0 "
            "when smoothing is enabled."
        )

    delta = rv / rd - 1.0

    print(f"\nProcessing {path}")
    print(f"  Output mode: {output_mode}")
    if output_mode == "geostrophic_wind":
        print(f"  Minimum |f|: {min_abs_f:.3e} s-1")
    if smoothing_enabled:
        print(
            f"  Exner marine Gaussian smoothing: "
            f"sigma length={smoothing_length_km:g} km"
        )
    else:
        print("  Exner marine Gaussian smoothing: disabled")

    with Dataset(path, "r+") as nc:
        for name in ("exnr", "tpot", "humi", "lsm", "lat", "lon"):
            if name not in nc.variables:
                raise KeyError(f"{path}: required variable {name!r} is missing.")

        exnr_var = nc.variables["exnr"]
        theta_var = nc.variables["tpot"]
        qv_var = nc.variables["humi"]
        lsm = np.asarray(nc.variables["lsm"][:], dtype=np.float64)
        lat = np.asarray(nc.variables["lat"][:], dtype=np.float64)
        lon = np.asarray(nc.variables["lon"][:], dtype=np.float64)

        if exnr_var.ndim != 4:
            raise ValueError("Expected exnr(time,jpka,lat,lon).")

        nt, nz, ny, nx = exnr_var.shape
        if lsm.shape != (ny, nx):
            raise ValueError(
                f"lsm shape {lsm.shape} does not match horizontal grid {(ny, nx)}."
            )

        marine = marine_mask_from_lsm(lsm, lsm_max)
        land = ~marine

        lon2d, lat2d = np.meshgrid(lon, lat)

        if output_mode == "pressure_gradient":
            out_x_name = "uhpg"
            out_y_name = "vhpg"
            out_x_long = "large-scale cp*theta_v*d(exner)/dx"
            out_y_long = "large-scale cp*theta_v*d(exner)/dy"
            out_units = "m s-2"
        else:
            out_x_name = "uhpg"
            out_y_name = "vhpg"
            out_x_long = "large-scale geostrophic zonal wind"
            out_y_long = "large-scale geostrophic meridional wind"
            out_units = "m s-1"

        out_x_exists = out_x_name in nc.variables
        out_y_exists = out_y_name in nc.variables
        if (out_x_exists or out_y_exists) and not overwrite:
            raise RuntimeError(
                f"{path}: {out_x_name}/{out_y_name} already exist. "
                "Set pressure_gradient.overwrite=true to recompute them."
            )

        out_x_var = (
            nc.variables[out_x_name]
            if out_x_exists
            else ensure_output_variable(nc, out_x_name, exnr_var, out_x_long)
        )
        out_y_var = (
            nc.variables[out_y_name]
            if out_y_exists
            else ensure_output_variable(nc, out_y_name, exnr_var, out_y_long)
        )

        nc.horizontal_pressure_forcing = output_mode
        for var, long_name in ((out_x_var, out_x_long), (out_y_var, out_y_long)):
            var.long_name = long_name
            var.sign_convention = ("Stored without minus sign; momentum acceleration is negative"
                                   if output_mode == "pressure_gradient" else "Geostrophic wind component")
            for attr in ("omega", "min_abs_f", "exner_smoothing_length_km"):
                if attr in var.ncattrs():
                    var.delncattr(attr)
        out_x_var.units = out_units
        out_y_var.units = out_units
        out_x_var.cp = cp
        out_y_var.cp = cp
        out_x_var.ocean_lsm_max = lsm_max
        out_y_var.ocean_lsm_max = lsm_max
        out_x_var.exner_smoothing_enabled = int(smoothing_enabled)
        out_y_var.exner_smoothing_enabled = int(smoothing_enabled)
        if smoothing_enabled:
            out_x_var.exner_smoothing_length_km = smoothing_length_km
            out_y_var.exner_smoothing_length_km = smoothing_length_km
        if output_mode == "geostrophic_wind":
            out_x_var.omega = omega
            out_y_var.omega = omega
            out_x_var.min_abs_f = min_abs_f
            out_y_var.min_abs_f = min_abs_f
        out_x_var.processing = (
            "finite differences on marine points; unresolved coastal marine values "
            "filled from nearest valid marine diagnostic; then nearest-marine "
            "extrapolation over land"
        )
        out_y_var.processing = (
            "finite differences on marine points; unresolved coastal marine values "
            "filled from nearest valid marine diagnostic; then nearest-marine "
            "extrapolation over land"
        )

        # jpka=0 is an auxiliary slot in the ABL files. Compute physical levels
        # 1..nz-1, then copy level 1 into slot 0 to preserve the ABL convention.
        for it in range(nt):
            print(f"  time {it+1}/{nt}")

            for k in range(1, nz):
                exner = np.asarray(exnr_var[it, k, :, :], dtype=np.float64)
                theta = np.asarray(theta_var[it, k, :, :], dtype=np.float64)
                qv = np.asarray(qv_var[it, k, :, :], dtype=np.float64)

                theta_v = theta * (1.0 + delta * qv)

                if smoothing_enabled:
                    exner_for_gradient = masked_gaussian_exner(
                        exner,
                        marine,
                        lat,
                        lon,
                        radius,
                        smoothing_length_km,
                    )
                else:
                    exner_for_gradient = exner

                dex_dx, dex_dy = pressure_gradient_level(
                    exner_for_gradient, marine, lat, lon, radius
                )

                fx = cp * theta_v * dex_dx
                fy = cp * theta_v * dex_dy

                # First complete the smoothed pressure-gradient diagnostic over
                # the marine domain. Geostrophic conversion, if requested, is
                # performed only after this step.
                fx_donors = marine & np.isfinite(fx)
                fy_donors = marine & np.isfinite(fy)

                missing_fx_marine = marine & ~np.isfinite(fx)
                missing_fy_marine = marine & ~np.isfinite(fy)

                nfill_fx_marine = int(np.count_nonzero(missing_fx_marine))
                nfill_fy_marine = int(np.count_nonzero(missing_fy_marine))

                if nfill_fx_marine:
                    fx = nearest_valid_fill(
                        fx, fx_donors, missing_fx_marine, lat2d, lon2d
                    )

                if nfill_fy_marine:
                    fy = nearest_valid_fill(
                        fy, fy_donors, missing_fy_marine, lat2d, lon2d
                    )

                if nfill_fx_marine or nfill_fy_marine:
                    print(
                        f"    k={k}: marine NN fallback "
                        f"pgfx={nfill_fx_marine}, pgfy={nfill_fy_marine}"
                    )

                if output_mode == "pressure_gradient":
                    out_x = fx
                    out_y = fy
                    valid_output_marine = marine
                else:
                    # Geostrophic balance:
                    # ug = -fy/f ; vg = fx/f
                    fcor_1d = 2.0 * omega * np.sin(np.deg2rad(lat))
                    fcor = np.broadcast_to(fcor_1d[:, None], (ny, nx))
                    valid_f = np.abs(fcor) >= min_abs_f

                    out_x = np.full_like(fx, np.nan)
                    out_y = np.full_like(fy, np.nan)
                    geo_valid = marine & valid_f & np.isfinite(fx) & np.isfinite(fy)

                    out_x[geo_valid] = -fy[geo_valid] / fcor[geo_valid]
                    out_y[geo_valid] =  fx[geo_valid] / fcor[geo_valid]
                    valid_output_marine = marine & valid_f

                out_x_donors = valid_output_marine & np.isfinite(out_x)
                out_y_donors = valid_output_marine & np.isfinite(out_y)

                out_x = nearest_valid_fill(
                    out_x, out_x_donors, land, lat2d, lon2d
                )
                out_y = nearest_valid_fill(
                    out_y, out_y_donors, land, lat2d, lon2d
                )

                if output_mode == "pressure_gradient":
                    required_mask = np.ones_like(marine, dtype=bool)
                else:
                    required_mask = land | valid_output_marine

                nbad_x = int(np.count_nonzero(required_mask & ~np.isfinite(out_x)))
                nbad_y = int(np.count_nonzero(required_mask & ~np.isfinite(out_y)))
                if nbad_x or nbad_y:
                    raise RuntimeError(
                        f"{path}, time={it}, k={k}: output still contains "
                        f"{nbad_x} non-finite {out_x_name} and "
                        f"{nbad_y} non-finite {out_y_name} values."
                    )

                out_x_var[it, k, :, :] = out_x.astype(np.float32)
                out_y_var[it, k, :, :] = out_y.astype(np.float32)

            if nz > 1:
                out_x_var[it, 0, :, :] = out_x_var[it, 1, :, :]
                out_y_var[it, 0, :, :] = out_y_var[it, 1, :, :]

        if output_mode == "pressure_gradient":
            diagnostic_text = (
                "uhpg,vhpg = cp*theta_v*horizontal_gradient(exnr); "
                "marine diagnosis followed by nearest-marine land extrapolation"
            )
        else:
            diagnostic_text = (
                "uhpg,vhpg from geostrophic balance applied after the smoothed "
                "marine pressure-gradient diagnostic; nearest-marine land "
                "extrapolation; equatorial band excluded where |f| < min_abs_f"
            )
        nc.setncattr("pressure_gradient_diagnostic", diagnostic_text)

    print("  done")


import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from abl_config import stage_config, DEFAULT_CONFIG

def main():
    args = parse_args()
    cfg = stage_config(args.config, "pressure")

    input_dir = Path(cfg.get("input_dir", ".")).expanduser()
    pattern = cfg.get("file_pattern", "ABL_ERA5_*.nc")

    files = sorted(input_dir.glob(pattern))
    if not files:
        raise FileNotFoundError(
            f"No files matching {pattern!r} found in {input_dir}."
        )

    print(f"Found {len(files)} file(s)")
    for path in files:
        process_file(path, cfg)


if __name__ == "__main__":
    main()
