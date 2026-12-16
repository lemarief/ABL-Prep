# Copyright Inria, 2026
# SPDX-License-Identifier: EUPL-1.2-or-later
#
from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
from netCDF4 import Dataset


logger = logging.getLogger(__name__)


def init_target_grid(
    jpka: int,
    hmax: float,
    hc: float,
    theta_s: float,
    *,
    force_z1: bool = False,
    z1: float | None = None,
    tol: float = 1.0e-12,
    maxiter: int = 100,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """
    Initialize the ABL vertical grid.

    The indexing follows the associated Fortran implementation:
    all vertical arrays have size ``jpka + 1``, with index 0
    corresponding to the lower boundary.

    Parameters
    ----------
    jpka : int
        Number of vertical intervals. Arrays have size ``jpka + 1``.
    hmax : float
        Maximum height of the vertical grid, in meters.
    hc : float
        Linear contribution to the vertical stretching, in meters.
    theta_s : float
        Stretching parameter.
    force_z1 : bool, optional
        If True, adjust ``theta_s`` so that the first T-level is
        located at ``z1``.
    z1 : float or None, optional
        Target height of the first T-level, in meters.
        Required when ``force_z1=True``.
    tol : float, optional
        Absolute convergence tolerance for the Newton iteration.
    maxiter : int, optional
        Maximum number of Newton iterations.

    Returns
    -------
    ght : ndarray
        Heights of T-points, shape ``(jpka + 1,)``.
    ghw : ndarray
        Heights of W-points, shape ``(jpka + 1,)``.
    e3t : ndarray
        Vertical scale factors at T-points, shape ``(jpka + 1,)``.
    e3w : ndarray
        Vertical scale factors at W-points, shape ``(jpka + 1,)``.
    theta_s : float
        Effective stretching parameter, possibly adjusted to enforce
        the first T-level height.

    Notes
    -----
    The vertical transformation is

    .. math::

        z(s) = h_c s
             + \\frac{h_{max} - h_c}{\\sinh(\\theta_s)}
               \\sinh(\\theta_s s),

    where ``s`` varies from 0 to 1.
    """

    _validate_grid_parameters(
        jpka=jpka,
        hmax=hmax,
        hc=hc,
        theta_s=theta_s,
        force_z1=force_z1,
        z1=z1,
        tol=tol,
        maxiter=maxiter,
    )

    ds = 1.0 / jpka

    if force_z1:
        theta_s = _compute_theta_s(
            jpka=jpka,
            hmax=hmax,
            hc=hc,
            z1=z1,
            theta_s_initial=theta_s,
            tol=tol,
            maxiter=maxiter,
        )

        logger.info(
            "Updated vertical-grid stretching parameter: "
            "theta_s=%g, hc=%g m, hmax=%g m",
            theta_s,
            hc,
            hmax,
        )

    # Allocate arrays.
    #
    # The jpka + 1 convention is deliberately retained for
    # consistency with the associated Fortran implementation.
    ght = np.zeros(jpka + 1, dtype=np.float64)
    ghw = np.zeros(jpka + 1, dtype=np.float64)
    e3t = np.zeros(jpka + 1, dtype=np.float64)
    e3w = np.zeros(jpka + 1, dtype=np.float64)

    cff = (hmax - hc) / np.sinh(theta_s)

    # Fortran indices jk = 1, ..., jpka.
    jk = np.arange(1, jpka + 1, dtype=np.float64)

    # W-points: s = jk / jpka
    sc_w = ds * jk

    # T-points: s = (jk - 1/2) / jpka
    sc_t = ds * (jk - 0.5)

    ghw[1:] = (
        hc * sc_w
        + cff * np.sinh(theta_s * sc_w)
    )

    ght[1:] = (
        hc * sc_t
        + cff * np.sinh(theta_s * sc_t)
    )

    # Lower boundary.
    ghw[0] = 0.0
    ght[0] = 0.0

    # Vertical scale factors at T-points.
    e3t[1:] = np.diff(ghw)

    # Vertical scale factors at W-points.
    e3w[:-1] = np.diff(ght)
    e3w[-1] = ghw[-1] - ght[-1]

    return ght, ghw, e3t, e3w, theta_s


def _compute_theta_s(
    jpka: int,
    hmax: float,
    hc: float,
    z1: float,
    theta_s_initial: float,
    tol: float,
    maxiter: int,
) -> float:
    """
    Determine theta_s so that the first T-level is located at z1.

    A Newton iteration is used to solve the nonlinear stretching
    equation.
    """
    sc_t = 0.5 / jpka
    alpha = (z1 - hc * sc_t) / (hmax - hc)

    x = theta_s_initial

    for iteration in range(1, maxiter + 1):
        sinh_x = np.sinh(x)
        sinh_scx = np.sinh(sc_t * x)

        f = sinh_scx / sinh_x - alpha

        if abs(f) <= tol:
            logger.debug(
                "Newton iteration converged in %d iterations.",
                iteration,
            )
            return x

        cosh_x = np.cosh(x)
        cosh_scx = np.cosh(sc_t * x)

        df = (
            sc_t * cosh_scx
            - sinh_scx * cosh_x / sinh_x
        ) / sinh_x

        if abs(df) <= np.finfo(float).eps:
            raise RuntimeError(
                "Newton iteration failed: derivative is too close to zero."
            )

        x -= f / df

        if not np.isfinite(x):
            raise RuntimeError(
                "Newton iteration failed: non-finite theta_s encountered."
            )

    raise RuntimeError(
        "Newton iteration did not converge after "
        f"{maxiter} iterations."
    )


def _validate_grid_parameters(
    *,
    jpka: int,
    hmax: float,
    hc: float,
    theta_s: float,
    force_z1: bool,
    z1: float | None,
    tol: float,
    maxiter: int,
) -> None:
    """Validate parameters used to construct the vertical grid."""

    if jpka <= 0:
        raise ValueError("jpka must be strictly positive.")

    if hmax <= 0.0:
        raise ValueError("hmax must be strictly positive.")

    if not 0.0 <= hc < hmax:
        raise ValueError(
            "hc must satisfy 0 <= hc < hmax."
        )

    if theta_s <= 0.0:
        raise ValueError("theta_s must be strictly positive.")

    if tol <= 0.0:
        raise ValueError("tol must be strictly positive.")

    if maxiter <= 0:
        raise ValueError("maxiter must be strictly positive.")

    if force_z1:
        if z1 is None:
            raise ValueError(
                "z1 must be provided when force_z1=True."
            )

        if z1 <= 0.0:
            raise ValueError(
                "z1 must be strictly positive."
            )

        if z1 >= hmax:
            raise ValueError(
                "z1 must be smaller than hmax."
            )


def write_grid_file(
    jpka: int,
    ght: np.ndarray,
    ghw: np.ndarray,
    e3t: np.ndarray,
    e3w: np.ndarray,
    filename: str | Path,
) -> None:
    """
    Write the ABL vertical grid to a NetCDF file.

    Parameters
    ----------
    jpka : int
        Number of vertical intervals.
    ght : ndarray
        Heights of T-points.
    ghw : ndarray
        Heights of W-points.
    e3t : ndarray
        Vertical scale factors at T-points.
    e3w : ndarray
        Vertical scale factors at W-points.
    filename : str or Path
        Output NetCDF filename.
    """

    expected_shape = (jpka + 1,)

    for name, array in {
        "ght": ght,
        "ghw": ghw,
        "e3t": e3t,
        "e3w": e3w,
    }.items():
        if array.shape != expected_shape:
            raise ValueError(
                f"{name} has shape {array.shape}; "
                f"expected {expected_shape}."
            )

    filename = Path(filename)

    # Create output directory if necessary.
    filename.parent.mkdir(parents=True, exist_ok=True)

    with Dataset(filename, mode="w", format="NETCDF4") as nc:
        nc.createDimension("jpka", jpka + 1)

        ght_var = nc.createVariable(
            "ght",
            "f8",
            ("jpka",),
        )
        ght_var.units = "m"
        ght_var.long_name = "Height of T-points above surface"
        ght_var.positive = "up"

        ghw_var = nc.createVariable(
            "ghw",
            "f8",
            ("jpka",),
        )
        ghw_var.units = "m"
        ghw_var.long_name = "Height of W-points above surface"
        ghw_var.positive = "up"

        e3t_var = nc.createVariable(
            "e3t",
            "f8",
            ("jpka",),
        )
        e3t_var.units = "m"
        e3t_var.long_name = "Vertical scale factor at T-points"

        e3w_var = nc.createVariable(
            "e3w",
            "f8",
            ("jpka",),
        )
        e3w_var.units = "m"
        e3w_var.long_name = "Vertical scale factor at W-points"

        ght_var[:] = ght
        ghw_var[:] = ghw
        e3t_var[:] = e3t
        e3w_var[:] = e3w

        nc.title = "ABL model vertical grid"
        nc.history = "Created by the ABL preprocessing package"

    logger.info("NetCDF vertical-grid file written to %s", filename)


def load_config(filename: str | Path) -> dict:
    """Load vertical-grid configuration from a JSON file."""
    filename = Path(filename)

    with filename.open("r", encoding="utf-8") as file:
        return json.load(file)


import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from abl_config import stage_config, DEFAULT_CONFIG

def main() -> None:
    """Command-line entry point."""
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("config", nargs="?", default=DEFAULT_CONFIG)
    config = stage_config(parser.parse_args().config, "grid")

    ght, ghw, e3t, e3w, theta_s = init_target_grid(
        jpka=config["jpka"],
        hmax=config["hmax"],
        hc=config["hc"],
        theta_s=config["theta_s"],
        force_z1=config.get("force_z1", False),
        z1=config.get("z1"),
    )

    write_grid_file(
        jpka=config["jpka"],
        ght=ght,
        ghw=ghw,
        e3t=e3t,
        e3w=e3w,
        filename=config["outfile"],
    )

    logger.info("Effective theta_s = %.15g", theta_s)


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s: %(message)s",
    )
    main()
