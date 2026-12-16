#!/usr/bin/env python3
# Copyright Inria, 2026
# SPDX-License-Identifier: EUPL-1.2-or-later

"""
Add ECMWF bulk diagnostics and stationary TKE turbulence coefficients to
existing daily ABL_ERA5_*.nc files.

The script is intentionally separate from era5_to_abl.py.

Required input fields in each ABL_ERA5 file
-------------------------------------------
    uwnd(time, jpka, lat, lon)
    vwnd(time, jpka, lat, lon)
    humi(time, jpka, lat, lon)
    tpot(time, jpka, lat, lon)
    sst(time, lat, lon)
    sp(time, lat, lon)
    ght(jpka)

Sea ice is currently ignored by the physics: the ECMWF ocean bulk formula is
applied everywhere where the required input fields are finite. The siconc
field, if present, is not used.

The first physical atmospheric level is assumed to be jpka index 1; index 0 is
the auxiliary surface slot used by the ABL files.

The TKE closure is iterated to a stationary solution independently for each
ERA5 analysis time. Horizontal latitude bands are processed separately to
bound memory usage while retaining Fortran/OpenMP processing across all
columns in each band.

Output variables appended to the same NetCDF files
--------------------------------------------------
Surface:
    cd, ch, ce, bulk_wind, ustar

3-D:
    tke, avm, avt, mxlm, mxld

The existing variables are never overwritten.
"""

from __future__ import annotations

import argparse
import ctypes
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from netCDF4 import Dataset

from abl_tke import ABLTKE, TKEParameters


# -----------------------------------------------------------------------------
# Constants used by the previously validated NEMO/ECMWF bulk implementation
# -----------------------------------------------------------------------------

R_DRY = 287.05
R_VAP = 461.495
REPS0 = R_DRY / R_VAP
T0 = 273.15
QSAT_SALT_FACTOR = 0.98


# -----------------------------------------------------------------------------
# ECMWF bulk ctypes wrapper
# -----------------------------------------------------------------------------

class ECMWFBulk:
    """ctypes interface to turb_ecmwf_c in libecmwf_bulk.so."""

    def __init__(self, library: str | Path):
        library = Path(library).expanduser().resolve()

        if not library.exists():
            raise FileNotFoundError(f"Bulk library not found: {library}")

        self.lib = ctypes.CDLL(str(library))

        arr2 = np.ctypeslib.ndpointer(
            dtype=np.float64,
            ndim=2,
            flags=("F_CONTIGUOUS", "ALIGNED"),
        )

        self.bulk = self.lib.turb_ecmwf_c
        self.bulk.argtypes = [
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            arr2,  # z
            arr2,  # ts
            arr2,  # theta_air
            arr2,  # qs
            arr2,  # qair
            arr2,  # wind
            arr2,  # cd
            arr2,  # ch
            arr2,  # ce
            arr2,  # ub
            arr2,  # z0
        ]
        self.bulk.restype = None

    @staticmethod
    def _f(array):
        return np.asfortranarray(array, dtype=np.float64)

    def __call__(
        self,
        z,
        sst,
        theta_air,
        qs,
        qair,
        wind,
        *,
        niter=5,
    ):
        arrays = [
            self._f(a)
            for a in (z, sst, theta_air, qs, qair, wind)
        ]

        shape = arrays[0].shape

        if len(shape) != 2:
            raise ValueError(f"Bulk arrays must be 2-D, got {shape}.")

        if any(a.shape != shape for a in arrays[1:]):
            raise ValueError("All bulk input arrays must have the same shape.")

        nx, ny = shape

        cd = np.empty(shape, dtype=np.float64, order="F")
        ch = np.empty(shape, dtype=np.float64, order="F")
        ce = np.empty(shape, dtype=np.float64, order="F")
        ub = np.empty(shape, dtype=np.float64, order="F")
        z0 = np.empty(shape, dtype=np.float64, order="F")

        self.bulk(
            nx,
            ny,
            int(niter),
            *arrays,
            cd,
            ch,
            ce,
            ub,
            z0,
        )

        return cd, ch, ce, ub, z0


# -----------------------------------------------------------------------------
# Thermodynamics for q_sat over seawater
# -----------------------------------------------------------------------------

def e_sat_goff(temperature):
    """NEMO sbc_phy Goff saturation vapour pressure [Pa]."""
    ta = np.maximum(
        np.asarray(temperature, dtype=np.float64),
        180.0,
    )

    tmp = T0 / ta

    exponent = (
        10.79574 * (1.0 - tmp)
        - 5.028 * np.log10(ta / T0)
        + 1.50475e-4
        * (1.0 - 10.0 ** (-8.2969 * (ta / T0 - 1.0)))
        + 0.42873e-3
        * (10.0 ** (4.76955 * (1.0 - tmp)) - 1.0)
        + 0.78614
    )

    return 100.0 * 10.0**exponent


def q_sat_seawater(sst, surface_pressure):
    """Saturation specific humidity over seawater."""
    es = e_sat_goff(sst)

    qsat = (
        REPS0
        * es
        / (
            surface_pressure
            - (1.0 - REPS0) * es
        )
    )

    return QSAT_SALT_FACTOR * qsat


# -----------------------------------------------------------------------------
# Configuration
# -----------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Append ECMWF bulk + stationary TKE turbulence fields "
            "to ABL_ERA5_*.nc files."
        )
    )
    parser.add_argument(
        "config",
        nargs="?",
        default=DEFAULT_CONFIG,
    )
    return parser.parse_args()


def load_json(filename):
    with Path(filename).open("r", encoding="utf-8") as stream:
        return json.load(stream)


def resolve(base, value):
    path = Path(value)
    if not path.is_absolute():
        path = base / path
    return path.resolve()


# -----------------------------------------------------------------------------
# ABL grid
# -----------------------------------------------------------------------------

def read_grid(filename):
    with Dataset(filename, "r") as nc:
        if "ghw" not in nc.variables or "e3w" not in nc.variables:
            raise KeyError(
                f"{filename} must contain ghw and e3w."
            )

        ghw = np.asarray(
            nc.variables["ghw"][:],
            dtype=np.float64,
        ).squeeze()

        e3w = np.asarray(
            nc.variables["e3w"][:],
            dtype=np.float64,
        ).squeeze()

    if ghw.ndim != 1 or e3w.ndim != 1:
        raise ValueError("ghw and e3w must be one-dimensional.")

    if ghw.size != e3w.size:
        raise ValueError(
            f"ghw/e3w sizes differ: {ghw.size} versus {e3w.size}."
        )

    return (
        np.asfortranarray(ghw),
        np.asfortranarray(e3w),
    )


# -----------------------------------------------------------------------------
# NetCDF output helpers
# -----------------------------------------------------------------------------

SURFACE_OUTPUTS = {
    "cd": (
        "ECMWF bulk drag coefficient",
        "1",
    ),
    "ch": (
        "ECMWF bulk sensible heat transfer coefficient",
        "1",
    ),
    "ce": (
        "ECMWF bulk moisture transfer coefficient",
        "1",
    ),
    "bulk_wind": (
        "ECMWF bulk wind speed including gustiness",
        "m s-1",
    ),
    "ustar": (
        "friction velocity diagnosed from ECMWF bulk",
        "m s-1",
    ),
    "z0": (
        "ECMWF bulk aerodynamic roughness length",
        "m",
    ),
}

PROFILE_OUTPUTS = {
    "tke": (
        "stationary turbulent kinetic energy",
        "m2 s-2",
    ),
    "avm": (
        "stationary turbulent momentum viscosity",
        "m2 s-1",
    ),
    "avt": (
        "stationary turbulent scalar diffusivity",
        "m2 s-1",
    ),
    "mxlm": (
        "TKE momentum mixing length",
        "m",
    ),
    "mxld": (
        "TKE dissipation mixing length",
        "m",
    ),
}


def ensure_output_variables(
    nc,
    *,
    compression_level,
):
    for name, (long_name, units) in SURFACE_OUTPUTS.items():
        if name not in nc.variables:
            var = nc.createVariable(
                name,
                "f4",
                ("time", "lat", "lon"),
                zlib=True,
                complevel=compression_level,
                fill_value=np.float32(np.nan),
            )
            var.long_name = long_name
            var.units = units

    for name, (long_name, units) in PROFILE_OUTPUTS.items():
        if name not in nc.variables:
            var = nc.createVariable(
                name,
                "f4",
                ("time", "jpka", "lat", "lon"),
                zlib=True,
                complevel=compression_level,
                fill_value=np.float32(np.nan),
            )
            var.long_name = long_name
            var.units = units

    nc.turbulence_processing = (
        "ECMWF ocean bulk followed by stationary ABL TKE closure"
    )
    nc.turbulence_sea_ice_treatment = (
        "sea ice currently ignored; ocean bulk applied everywhere after preprocessing has supplied finite surface inputs"
    )


# -----------------------------------------------------------------------------
# Array layout helpers
# -----------------------------------------------------------------------------

def profile_to_fortran(a):
    """
    Convert (jpka, lat, lon) -> Fortran-contiguous (jpka, lon, lat).
    """
    return np.asfortranarray(
        np.transpose(
            np.asarray(a, dtype=np.float64),
            (0, 2, 1),
        )
    )


def surface_to_fortran(a):
    """
    Convert (lat, lon) -> Fortran-contiguous (lon, lat).
    """
    return np.asfortranarray(
        np.asarray(a, dtype=np.float64).T
    )


def profile_from_fortran(a):
    """
    Convert (jpka, lon, lat) -> (jpka, lat, lon).
    """
    return np.asarray(
        np.transpose(a, (0, 2, 1)),
        dtype=np.float32,
    )


def surface_from_fortran(a):
    """
    Convert (lon, lat) -> (lat, lon).
    """
    return np.asarray(
        a.T,
        dtype=np.float32,
    )


# -----------------------------------------------------------------------------
# Processing
# -----------------------------------------------------------------------------

def process_file(
    filename,
    *,
    grid_ghw,
    grid_e3w,
    bulk,
    tke_model,
    bulk_niter,
    lat_chunk,
    maxiter,
    atol,
    rtol,
    miniter,
    compression_level,
):
    required = (
        "uwnd",
        "vwnd",
        "humi",
        "tpot",
        "sst",
        "sp",
        "ght",
    )

    print()
    print(f"File: {filename}")

    with Dataset(filename, "a") as nc:
        missing = [
            name
            for name in required
            if name not in nc.variables
        ]

        if missing:
            raise KeyError(
                f"{filename}: missing variables {missing}"
            )

        if tuple(nc.variables["uwnd"].dimensions) != (
            "time",
            "jpka",
            "lat",
            "lon",
        ):
            raise RuntimeError(
                f"{filename}: unexpected uwnd dimensions "
                f"{nc.variables['uwnd'].dimensions}"
            )

        nt = len(nc.dimensions["time"])
        nz = len(nc.dimensions["jpka"])
        ny = len(nc.dimensions["lat"])
        nx = len(nc.dimensions["lon"])

        if grid_ghw.size != nz or grid_e3w.size != nz:
            raise RuntimeError(
                f"{filename}: jpka={nz}, but grid has "
                f"ghw={grid_ghw.size}, e3w={grid_e3w.size}."
            )

        ght = np.asarray(
            nc.variables["ght"][:],
            dtype=np.float64,
        ).squeeze()

        if ght.size != nz:
            raise RuntimeError(
                f"{filename}: ght size {ght.size} != jpka {nz}."
            )

        if nz < 2:
            raise RuntimeError(
                "ABL file must contain auxiliary index 0 and "
                "at least one physical level."
            )

        k_bulk = 1
        z_bulk_value = float(ght[k_bulk])

        ensure_output_variables(
            nc,
            compression_level=compression_level,
        )

        for jt in range(nt):
            print(
                f"  time {jt + 1}/{nt}:",
                end=" ",
                flush=True,
            )

            total_iterations = []
            max_error = 0.0

            for j0 in range(0, ny, lat_chunk):
                j1 = min(
                    j0 + lat_chunk,
                    ny,
                )

                # Read one latitude band.
                u_raw = np.asarray(
                    nc.variables["uwnd"][
                        jt, :, j0:j1, :
                    ],
                    dtype=np.float64,
                )
                v_raw = np.asarray(
                    nc.variables["vwnd"][
                        jt, :, j0:j1, :
                    ],
                    dtype=np.float64,
                )
                theta_raw = np.asarray(
                    nc.variables["tpot"][
                        jt, :, j0:j1, :
                    ],
                    dtype=np.float64,
                )
                qv_raw = np.asarray(
                    nc.variables["humi"][
                        jt, :, j0:j1, :
                    ],
                    dtype=np.float64,
                )

                sst_raw = np.asarray(
                    nc.variables["sst"][
                        jt, j0:j1, :
                    ],
                    dtype=np.float64,
                )
                sp_raw = np.asarray(
                    nc.variables["sp"][
                        jt, j0:j1, :
                    ],
                    dtype=np.float64,
                )

                # Bulk inputs at first physical ABL center.
                u1 = u_raw[k_bulk]
                v1 = v_raw[k_bulk]
                theta1 = theta_raw[k_bulk]
                qv1 = qv_raw[k_bulk]
                wind = np.hypot(
                    u1,
                    v1,
                )

                valid = (
                    np.isfinite(u1)
                    & np.isfinite(v1)
                    & np.isfinite(theta1)
                    & np.isfinite(qv1)
                    & np.isfinite(sst_raw)
                    & np.isfinite(sp_raw)
                    & (sp_raw > 0.0)
                )

                if not np.all(valid):
                    nbad = int(valid.size - np.count_nonzero(valid))
                    counts = {
                        "u": int(np.count_nonzero(~np.isfinite(u1))),
                        "v": int(np.count_nonzero(~np.isfinite(v1))),
                        "theta": int(np.count_nonzero(~np.isfinite(theta1))),
                        "qv": int(np.count_nonzero(~np.isfinite(qv1))),
                        "sst": int(np.count_nonzero(~np.isfinite(sst_raw))),
                        "sp": int(np.count_nonzero(~np.isfinite(sp_raw))),
                        "sp<=0": int(np.count_nonzero(np.isfinite(sp_raw) & (sp_raw <= 0.0))),
                    }
                    details = ", ".join(
                        f"{name}={count}"
                        for name, count in counts.items()
                        if count
                    )
                    raise RuntimeError(
                        f"{filename}, time={jt}, latitude band {j0}:{j1}: "
                        f"{nbad} points lack valid inputs required by Bulk+TKE. "
                        f"Breakdown: {details}. "
                        "No SST fallback is applied here; fix missing surface "
                        "fields in era5_to_abl.py."
                    )

                qs = q_sat_seawater(
                    sst_raw,
                    sp_raw,
                )

                # Bulk wrapper uses (nx, ny-band).
                z_bulk = np.full(
                    (nx, j1 - j0),
                    z_bulk_value,
                    dtype=np.float64,
                    order="F",
                )

                cd, ch, ce, ub, z0_f = bulk(
                    z_bulk,
                    surface_to_fortran(sst_raw),
                    surface_to_fortran(theta1),
                    surface_to_fortran(qs),
                    surface_to_fortran(qv1),
                    surface_to_fortran(wind),
                    niter=bulk_niter,
                )

                wind_f = surface_to_fortran(
                    wind
                )

                # NEMO bulk stress convention:
                #   ustar^2 = Cd * Ub * |U|
                ustar2 = (
                    cd
                    * ub
                    * wind_f
                )

                ustar = np.sqrt(
                    np.maximum(
                        ustar2,
                        0.0,
                    )
                )

                # Convert profiles to the layout expected by the Fortran
                # TKE domain wrapper: (nz, nx, ny-band).
                u_f = profile_to_fortran(u_raw)
                v_f = profile_to_fortran(v_raw)
                theta_f = profile_to_fortran(theta_raw)
                qv_f = profile_to_fortran(qv_raw)

                solution = tke_model.solve_stationary(
                    u_f,
                    v_f,
                    theta_f,
                    qv_f,
                    np.asfortranarray(
                        ustar2,
                        dtype=np.float64,
                    ),
                    z0_f,
                    grid_e3w,
                    grid_ghw,
                    maxiter=maxiter,
                    atol=atol,
                    rtol=rtol,
                    miniter=miniter,
                )

                if not solution.converged:
                    raise RuntimeError(
                        f"{filename}, time={jt}, latitude band "
                        f"{j0}:{j1}: stationary TKE did not converge "
                        f"after {solution.iterations} iterations; "
                        f"error={solution.error:.6e}."
                    )

                total_iterations.append(
                    solution.iterations
                )
                max_error = max(
                    max_error,
                    float(solution.error),
                )

                # Append surface bulk diagnostics.
                nc.variables["cd"][
                    jt, j0:j1, :
                ] = surface_from_fortran(cd)

                nc.variables["ch"][
                    jt, j0:j1, :
                ] = surface_from_fortran(ch)

                nc.variables["ce"][
                    jt, j0:j1, :
                ] = surface_from_fortran(ce)

                nc.variables["bulk_wind"][
                    jt, j0:j1, :
                ] = surface_from_fortran(ub)

                nc.variables["ustar"][
                    jt, j0:j1, :
                ] = surface_from_fortran(ustar)

                nc.variables["z0"][
                    jt, j0:j1, :
                ] = surface_from_fortran(z0_f)

                # Append stationary TKE diagnostics.
                for name, value in (
                    ("tke", solution.tke),
                    ("avm", solution.avm),
                    ("avt", solution.avt),
                    ("mxlm", solution.mxlm),
                    ("mxld", solution.mxld),
                ):
                    nc.variables[name][
                        jt, :, j0:j1, :
                    ] = profile_from_fortran(
                        value
                    )

                nc.sync()

            if total_iterations:
                print(
                    "converged; "
                    f"iterations={min(total_iterations)}.."
                    f"{max(total_iterations)}, "
                    f"max error={max_error:.3e}"
                )
            else:
                print("no latitude bands processed")


import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from abl_config import stage_config, DEFAULT_CONFIG

def main():
    args = parse_args()

    config_file = Path(
        args.config
    ).resolve()
    config = stage_config(config_file, "turbulence")
    base_dir = config_file.parent

    input_dir = resolve(
        base_dir,
        config["input_dir"],
    )
    grid_file = resolve(
        base_dir,
        config["abl_grid"],
    )
    bulk_library = resolve(
        base_dir,
        config["bulk_library"],
    )
    tke_library = resolve(
        base_dir,
        config["tke_library"],
    )

    file_pattern = config.get(
        "file_pattern",
        "ABL_ERA5_*.nc",
    )

    files = sorted(
        input_dir.glob(
            file_pattern
        )
    )

    if not files:
        raise FileNotFoundError(
            f"No files matching {file_pattern!r} in {input_dir}."
        )

    bulk_options = config.get(
        "bulk",
        {},
    )
    tke_options = config.get(
        "tke",
        {},
    )
    io_options = config.get(
        "io",
        {},
    )

    bulk_niter = int(
        bulk_options.get(
            "niter",
            5,
        )
    )

    required_tke_parameters = (
        "nn_amxl",
        "dt",
        "Ceps",
        "Cm",
        "Ct",
        "Ce",
        "Rod",
        "Ric",
    )

    missing = [
        key
        for key in required_tke_parameters
        if key not in tke_options
    ]

    if missing:
        raise ValueError(
            "Missing required TKE configuration values: "
            + ", ".join(missing)
        )

    parameters = TKEParameters(
        nn_amxl=int(tke_options["nn_amxl"]),
        dt=float(tke_options["dt"]),
        Ceps=float(tke_options["Ceps"]),
        Cm=float(tke_options["Cm"]),
        Ct=float(tke_options["Ct"]),
        Ce=float(tke_options["Ce"]),
        Rod=float(tke_options["Rod"]),
        Ric=float(tke_options["Ric"]),
        rctv0=float(
            tke_options.get(
                "rctv0",
                R_VAP / R_DRY - 1.0,
            )
        ),
        vkarmn=float(
            tke_options.get(
                "vkarmn",
                0.4,
            )
        ),
    )

    maxiter = int(
        tke_options.get(
            "maxiter",
            30000,
        )
    )
    miniter = int(
        tke_options.get(
            "miniter",
            2,
        )
    )
    atol = float(
        tke_options.get(
            "atol",
            1.0e-10,
        )
    )
    rtol = float(
        tke_options.get(
            "rtol",
            1.0e-7,
        )
    )

    lat_chunk = int(
        io_options.get(
            "latitude_chunk",
            32,
        )
    )
    compression_level = int(
        io_options.get(
            "compression_level",
            2,
        )
    )

    if lat_chunk <= 0:
        raise ValueError(
            "io.latitude_chunk must be > 0."
        )

    grid_ghw, grid_e3w = read_grid(
        grid_file
    )

    bulk = ECMWFBulk(
        bulk_library
    )

    tke_model = ABLTKE(
        tke_library,
        parameters,
    )

    print(f"Input directory       : {input_dir}")
    print(f"Files                 : {len(files)}")
    print(f"ABL grid              : {grid_file}")
    print(f"Bulk library          : {bulk_library}")
    print(f"TKE library           : {tke_library}")
    print(f"Latitude chunk        : {lat_chunk}")
    print("TKE z0                : diagnosed by ECMWF bulk")
    print(
        "Sea-ice treatment     : ignored "
        "(ocean bulk used everywhere)"
    )

    for filename in files:
        process_file(
            filename,
            grid_ghw=grid_ghw,
            grid_e3w=grid_e3w,
            bulk=bulk,
            tke_model=tke_model,
            bulk_niter=bulk_niter,
            lat_chunk=lat_chunk,
            maxiter=maxiter,
            atol=atol,
            rtol=rtol,
            miniter=miniter,
            compression_level=compression_level,
        )

    print()
    print("Bulk + stationary TKE processing completed successfully.")


if __name__ == "__main__":
    main()
