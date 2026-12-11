#!/usr/bin/env python3
"""
Visual inspection of one ABL-ERA5 column.

For a selected horizontal grid point (i,j) and time record, plot:
  1. u, v and wind speed
  2. potential temperature and virtual potential temperature
  3. TKE
  4. turbulent viscosity/diffusivity avm and avt

Grid convention
---------------
i : longitude index
j : latitude index

The ABL files use a jpka+1 convention:
  jpka = 0  : auxiliary surface slot
  jpka >= 1 : physical atmospheric cell centers

Wind and thermodynamic profiles are therefore plotted from jpka=1 upward.
For TKE/avm/avt, jpka=0 is retained because it may contain a meaningful
surface boundary value from the TKE closure.

Usage example
-------------
python plot_abl_turbulence_column.py \
    ABL_ERA5_y2011m09d02.nc \
    --i 100 --j 80 --time-index 0

Optionally:
    --zmax 1500
    --output-prefix column_test
    --show

python3 plot_abl_turbulence_column.py ../final/ABL_ERA5_y2011m09d02.nc --i 188 --j 160 --time-index 0 --show
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from netCDF4 import Dataset, num2date


R_DRY = 287.05
R_VAP = 461.495
DELTA = R_VAP / R_DRY - 1.0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot wind, theta_v and TKE turbulence profiles at one ABL grid point."
    )
    parser.add_argument("file", help="ABL_ERA5_*.nc file")
    parser.add_argument("--i", type=int, required=True, help="Longitude index")
    parser.add_argument("--j", type=int, required=True, help="Latitude index")
    parser.add_argument(
        "--time-index",
        type=int,
        default=0,
        help="Time-record index (default: 0)",
    )
    parser.add_argument(
        "--zmax",
        type=float,
        default=None,
        help="Optional maximum displayed height [m]",
    )
    parser.add_argument(
        "--output-prefix",
        default="abl_column",
        help="Output PNG prefix",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Display figure interactively in addition to saving it",
    )
    return parser.parse_args()


def require_variable(nc: Dataset, name: str):
    if name not in nc.variables:
        raise KeyError(
            f"Required variable {name!r} is absent from {nc.filepath()}."
        )
    return nc.variables[name]


def finite_range(a: np.ndarray) -> str:
    values = np.asarray(a)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return "no finite values"
    return f"{values.min():.6g} .. {values.max():.6g}"


def main() -> None:
    args = parse_args()
    filename = Path(args.file).resolve()

    with Dataset(filename, "r") as nc:
        # Required atmospheric fields.
        u_var = require_variable(nc, "uwnd")
        v_var = require_variable(nc, "vwnd")
        q_var = require_variable(nc, "humi")
        theta_var = require_variable(nc, "tpot")
        ght_var = require_variable(nc, "ght")

        # Required turbulence fields.
        tke_var = require_variable(nc, "tke")
        avm_var = require_variable(nc, "avm")
        avt_var = require_variable(nc, "avt")

        nt = u_var.shape[0]
        nz = u_var.shape[1]
        ny = u_var.shape[2]
        nx = u_var.shape[3]

        if not (0 <= args.i < nx):
            raise IndexError(f"i={args.i} outside valid range 0..{nx-1}")
        if not (0 <= args.j < ny):
            raise IndexError(f"j={args.j} outside valid range 0..{ny-1}")
        if not (0 <= args.time_index < nt):
            raise IndexError(
                f"time-index={args.time_index} outside valid range 0..{nt-1}"
            )

        # A failed/incomplete turbulence run can leave unlimited-time
        # turbulence variables with zero records.
        for name, var in (
            ("tke", tke_var),
            ("avm", avm_var),
            ("avt", avt_var),
        ):
            if var.shape[0] <= args.time_index:
                raise RuntimeError(
                    f"{name} contains only {var.shape[0]} time records, "
                    f"but time-index={args.time_index} was requested. "
                    "The Bulk+TKE processing appears incomplete for this file."
                )

        z = np.asarray(ght_var[:], dtype=np.float64)
        u = np.asarray(
            u_var[args.time_index, :, args.j, args.i],
            dtype=np.float64,
        )
        v = np.asarray(
            v_var[args.time_index, :, args.j, args.i],
            dtype=np.float64,
        )
        qv = np.asarray(
            q_var[args.time_index, :, args.j, args.i],
            dtype=np.float64,
        )
        theta = np.asarray(
            theta_var[args.time_index, :, args.j, args.i],
            dtype=np.float64,
        )

        tke = np.asarray(
            tke_var[args.time_index, :, args.j, args.i],
            dtype=np.float64,
        )
        avm = np.asarray(
            avm_var[args.time_index, :, args.j, args.i],
            dtype=np.float64,
        )
        avt = np.asarray(
            avt_var[args.time_index, :, args.j, args.i],
            dtype=np.float64,
        )

        # For moist air with dry air + water vapour only:
        # theta_v = theta * (1 + delta q_v),
        # delta = Rv/Rd - 1.
        theta_v = theta * (1.0 + DELTA * qv)
        wind_speed = np.hypot(u, v)

        lon = (
            float(nc.variables["lon"][args.i])
            if "lon" in nc.variables
            else np.nan
        )
        lat = (
            float(nc.variables["lat"][args.j])
            if "lat" in nc.variables
            else np.nan
        )

        time_label = f"record {args.time_index}"
        if "time" in nc.variables:
            time_var = nc.variables["time"]
            try:
                date = num2date(
                    time_var[args.time_index],
                    units=time_var.units,
                    calendar=getattr(
                        time_var,
                        "calendar",
                        "standard",
                    ),
                    only_use_cftime_datetimes=False,
                    only_use_python_datetimes=True,
                )
                time_label = date.strftime("%Y-%m-%d %H:%M UTC")
            except Exception:
                pass

        # Optional surface diagnostics.
        surface_diag = []
        for name in ("sst", "sp", "ustar", "z0", "siconc", "lsm"):
            if name not in nc.variables:
                continue
            var = nc.variables[name]
            try:
                if var.ndim == 3:
                    value = float(
                        var[
                            args.time_index,
                            args.j,
                            args.i,
                        ]
                    )
                elif var.ndim == 2:
                    value = float(
                        var[
                            args.j,
                            args.i,
                        ]
                    )
                else:
                    continue
                surface_diag.append((name, value))
            except Exception:
                pass

    # Physical atmospheric centers: skip auxiliary slot 0.
    kphys = slice(1, None)
    zphys = z[kphys]

    if args.zmax is not None:
        z_limit = float(args.zmax)
    else:
        z_limit = float(np.nanmax(z))

    fig, axes = plt.subplots(
        1,
        4,
        figsize=(15.0, 6.5),
        sharey=True,
    )

    # Wind.
    ax = axes[0]
    ax.plot(u[kphys], zphys, label="u")
    ax.plot(v[kphys], zphys, label="v")
    ax.plot(wind_speed[kphys], zphys, label="|U|")
    ax.set_xlabel(r"Wind [m s$^{-1}$]")
    ax.set_ylabel("Height [m]")
    ax.set_title("Wind")
    ax.grid(True)
    ax.legend()

    # Potential temperature / virtual potential temperature.
    ax = axes[1]
    ax.plot(theta[kphys], zphys, label=r"$\theta$")
    ax.plot(theta_v[kphys], zphys, label=r"$\theta_v$")
    ax.set_xlabel("Temperature [K]")
    ax.set_title("Thermodynamic stratification")
    ax.grid(True)
    ax.legend()

    # TKE: retain surface point at z=0.
    ax = axes[2]
    ax.plot(tke, z)
    ax.set_xlabel(r"TKE [m$^2$ s$^{-2}$]")
    ax.set_title("Turbulent kinetic energy")
    ax.grid(True)

    # Eddy coefficients: retain surface point if meaningful.
    ax = axes[3]
    ax.plot(avm, z, label=r"$K_m$")
    ax.plot(avt, z, label=r"$K_t$")
    ax.set_xlabel(r"Diffusivity [m$^2$ s$^{-1}$]")
    ax.set_title("Turbulent mixing")
    ax.grid(True)
    ax.legend()

    for ax in axes:
        ax.set_ylim(0.0, z_limit)

    title = (
        f"{filename.name} — i={args.i}, j={args.j} "
        f"(lon={lon:.4f}, lat={lat:.4f}) — {time_label}"
    )
    fig.suptitle(title)
    fig.tight_layout()

    output = Path(
        f"{args.output_prefix}_i{args.i}_j{args.j}_t{args.time_index}.png"
    )
    fig.savefig(output, dpi=160)

    print()
    print("Selected column")
    print("=" * 72)
    print(f"file       : {filename}")
    print(f"i, j       : {args.i}, {args.j}")
    print(f"lon, lat   : {lon:.6f}, {lat:.6f}")
    print(f"time       : {time_label}")
    print(f"theta_v    : {finite_range(theta_v[kphys])} K")
    print(f"|U|        : {finite_range(wind_speed[kphys])} m s-1")
    print(f"TKE        : {finite_range(tke)} m2 s-2")
    print(f"avm        : {finite_range(avm)} m2 s-1")
    print(f"avt        : {finite_range(avt)} m2 s-1")

    if surface_diag:
        print()
        print("Surface diagnostics")
        for name, value in surface_diag:
            print(f"{name:<10} : {value:.8g}")

    print()
    print(f"Figure     : {output.resolve()}")

    if args.show:
        plt.show()
    else:
        plt.close(fig)


if __name__ == "__main__":
    main()
