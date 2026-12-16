#!/usr/bin/env python3
# Copyright Inria, 2026
# SPDX-License-Identifier: EUPL-1.2-or-later

"""
Python ctypes interface to the standalone ABL TKE closure.

The Fortran library is expected to export:

    abl_tke_config_c
    abl_tke_step_domain_c

Fortran arrays have shape (nz, nx, ny).  The wrapper accepts NumPy arrays
with the same logical shape and converts them to Fortran-contiguous float64
arrays when necessary.
"""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class TKEParameters:
    nn_amxl: int
    dt: float
    Ceps: float
    Cm: float
    Ct: float
    Ce: float
    Rod: float
    Ric: float
    rctv0: float = 461.495 / 287.05 - 1.0
    vkarmn: float = 0.4


@dataclass
class TKESolution:
    tke: np.ndarray
    avm: np.ndarray
    avt: np.ndarray
    mxlm: np.ndarray
    mxld: np.ndarray
    converged: bool
    iterations: int
    error: float


class ABLTKE:
    """ctypes interface to libabl_tke.so."""

    def __init__(self, library: str | Path, parameters: TKEParameters):
        library = Path(library).expanduser().resolve()
        if not library.exists():
            raise FileNotFoundError(f"TKE library not found: {library}")

        self.lib = ctypes.CDLL(str(library))
        self.parameters = parameters

        self._array1_f = np.ctypeslib.ndpointer(
            dtype=np.float64, ndim=1, flags=("F_CONTIGUOUS", "ALIGNED")
        )
        self._array2_f = np.ctypeslib.ndpointer(
            dtype=np.float64, ndim=2, flags=("F_CONTIGUOUS", "ALIGNED")
        )
        self._array3_f = np.ctypeslib.ndpointer(
            dtype=np.float64, ndim=3, flags=("F_CONTIGUOUS", "ALIGNED")
        )

        self._config = self.lib.abl_tke_config_c
        self._config.argtypes = [
            ctypes.c_int,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_double,
        ]
        self._config.restype = None

        self._step = self.lib.abl_tke_step_domain_c
        self._step.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
            self._array3_f,  # u
            self._array3_f,  # v
            self._array3_f,  # theta
            self._array3_f,  # qv
            self._array2_f,  # ustar2
            self._array2_f,  # z0
            self._array1_f,  # e3w
            self._array1_f,  # ghw
            self._array3_f,  # tke
            self._array3_f,  # avm
            self._array3_f,  # avt
            self._array3_f,  # mxlm
            self._array3_f,  # mxld
        ]
        self._step.restype = None

        p = parameters
        self._config(
            int(p.nn_amxl),
            float(p.dt),
            float(p.Ceps),
            float(p.Cm),
            float(p.Ct),
            float(p.Ce),
            float(p.Rod),
            float(p.Ric),
            float(p.rctv0),
            float(p.vkarmn),
        )

    @staticmethod
    def _f64(a: np.ndarray) -> np.ndarray:
        return np.asfortranarray(a, dtype=np.float64)

    @staticmethod
    def _check_profile_shape(name: str, a: np.ndarray, shape: tuple[int, int, int]):
        if a.shape != shape:
            raise ValueError(f"{name}: expected shape {shape}, got {a.shape}")

    def step(
        self,
        u: np.ndarray,
        v: np.ndarray,
        theta: np.ndarray,
        qv: np.ndarray,
        ustar2: np.ndarray,
        z0: np.ndarray,
        e3w: np.ndarray,
        ghw: np.ndarray,
        *,
        tke: np.ndarray,
        avm: np.ndarray,
        avt: np.ndarray,
        mxlm: np.ndarray,
        mxld: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Advance the TKE closure by one pseudo-time step over the whole domain.

        All 3-D arrays use shape (nz, nx, ny).
        """

        u = self._f64(u)
        v = self._f64(v)
        theta = self._f64(theta)
        qv = self._f64(qv)

        if u.ndim != 3:
            raise ValueError(f"u must be 3-D (nz,nx,ny), got {u.shape}")

        shape = u.shape
        nz, nx, ny = shape

        for name, a in (("v", v), ("theta", theta), ("qv", qv)):
            self._check_profile_shape(name, a, shape)

        ustar2 = self._f64(ustar2)
        z0 = self._f64(z0)
        if ustar2.shape != (nx, ny):
            raise ValueError(f"ustar2: expected {(nx, ny)}, got {ustar2.shape}")
        if z0.shape != (nx, ny):
            raise ValueError(f"z0: expected {(nx, ny)}, got {z0.shape}")

        e3w = self._f64(np.asarray(e3w).reshape(-1))
        ghw = self._f64(np.asarray(ghw).reshape(-1))
        if e3w.size != nz or ghw.size != nz:
            raise ValueError(
                f"e3w and ghw must contain nz={nz} values; "
                f"got {e3w.size} and {ghw.size}"
            )

        tke = self._f64(tke)
        avm = self._f64(avm)
        avt = self._f64(avt)
        mxlm = self._f64(mxlm)
        mxld = self._f64(mxld)

        for name, a in (
            ("tke", tke), ("avm", avm), ("avt", avt),
            ("mxlm", mxlm), ("mxld", mxld),
        ):
            self._check_profile_shape(name, a, shape)

        self._step(
            nz, nx, ny,
            u, v, theta, qv,
            ustar2, z0,
            e3w, ghw,
            tke, avm, avt, mxlm, mxld,
        )

        return tke, avm, avt, mxlm, mxld

    def solve_stationary(
        self,
        u: np.ndarray,
        v: np.ndarray,
        theta: np.ndarray,
        qv: np.ndarray,
        ustar2: np.ndarray,
        z0: np.ndarray,
        e3w: np.ndarray,
        ghw: np.ndarray,
        *,
        tke0: np.ndarray | None = None,
        maxiter: int = 10000,
        atol: float = 1.0e-10,
        rtol: float = 1.0e-7,
        miniter: int = 2,
    ) -> TKESolution:
        """
        Iterate the TKE equation to a stationary solution.

        Convergence criterion:

            max(|e_new-e_old|) <= atol + rtol*max(|e_new|)

        The criterion is global over the supplied horizontal domain.
        """

        u = self._f64(u)
        if u.ndim != 3:
            raise ValueError("u must have shape (nz,nx,ny)")
        shape = u.shape

        # The Fortran closure enforces its own TKE floor.  A small positive
        # initialization avoids a completely quiescent zero state.
        if tke0 is None:
            tke = np.full(shape, 1.0e-6, dtype=np.float64, order="F")
        else:
            tke = self._f64(tke0)

        avm = np.full(shape, 1.0e-4, dtype=np.float64, order="F")
        avt = np.full(shape, 1.0e-5, dtype=np.float64, order="F")
        mxlm = np.zeros(shape, dtype=np.float64, order="F")
        mxld = np.zeros(shape, dtype=np.float64, order="F")

        error = np.inf
        converged = False

        for iteration in range(1, maxiter + 1):
            old = tke.copy(order="F")

            tke, avm, avt, mxlm, mxld = self.step(
                u, v, theta, qv, ustar2, z0, e3w, ghw,
                tke=tke, avm=avm, avt=avt, mxlm=mxlm, mxld=mxld,
            )

            delta = np.abs(tke - old)
            error = float(np.nanmax(delta))
            scale = float(np.nanmax(np.abs(tke)))
            threshold = atol + rtol * scale

            if iteration >= miniter and error <= threshold:
                converged = True
                break

        return TKESolution(
            tke=tke,
            avm=avm,
            avt=avt,
            mxlm=mxlm,
            mxld=mxld,
            converged=converged,
            iterations=iteration,
            error=error,
        )
