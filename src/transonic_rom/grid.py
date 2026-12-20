"""Stretched Cartesian grid, wake-slit metrics, quadrature weights, and Hicks-Henne airfoil geometry."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

import numpy as np
import scipy.sparse as sp

HH_PEAKS: tuple[float, ...] = (0.20, 0.38, 0.54, 0.72)


@dataclass(frozen=True)
class TSPGrid:
    """Stretched Cartesian mesh and discrete quadrature operator for the 2-D TSP PDE."""

    x_grid: np.ndarray
    y_grid: np.ndarray
    nx: int
    ny: int
    j_lo: int
    j_up: int
    i_te: int
    n_phi: int
    n_dof: int
    dx_f: np.ndarray
    dx_c: np.ndarray
    dy_f: np.ndarray
    dy_c: np.ndarray
    af_mask: np.ndarray
    wake_mask: np.ndarray
    x_chord: np.ndarray
    cell_vol: np.ndarray
    w_diag: np.ndarray
    sqrt_w: np.ndarray
    sparsity_pattern: sp.csc_matrix


def build_stretched_grid(
    n_le: int = 20,
    n_af: int = 51,
    n_te: int = 20,
    n_half_y: int = 22,
    farfield_x: float = 8.0,
    dy0: float = 0.025,
    y_growth: float = 1.16,
    gamma_weight: float = 0.05,
) -> TSPGrid:
    """Construct a stretched non-uniform Cartesian TSP grid with internal airfoil/wake slit."""
    s_le = np.linspace(1.0, 0.0, n_le, endpoint=False)
    x_le = -farfield_x * (s_le ** 2.2)
    x_af = np.linspace(0.0, 1.0, n_af)
    s_te = np.linspace(0.0, 1.0, n_te + 1)[1:]
    x_te = 1.0 + farfield_x * (s_te ** 2.2)
    x_grid = np.concatenate([x_le, x_af, x_te])
    nx = len(x_grid)

    dy_half = dy0 * (y_growth ** np.arange(n_half_y))
    y_pos = np.cumsum(dy_half) - 0.5 * dy_half[0]
    y_grid = np.concatenate([-y_pos[::-1], y_pos])
    ny = len(y_grid)

    j_lo, j_up = ny // 2 - 1, ny // 2
    i_te = int(np.argmin(np.abs(x_grid - 1.0)))
    n_phi = nx * ny
    n_dof = n_phi + 1

    dx_f = np.diff(x_grid)
    dx_c = np.zeros(nx)
    dx_c[1:-1] = 0.5 * (x_grid[2:] - x_grid[:-2])
    dx_c[0], dx_c[-1] = dx_f[0], dx_f[-1]

    dy_f = np.diff(y_grid)
    dy_c = np.zeros(ny)
    dy_c[1:-1] = 0.5 * (y_grid[2:] - y_grid[:-2])
    dy_c[0], dy_c[-1] = dy_f[0], dy_f[-1]

    af_mask = (x_grid >= 0.0) & (x_grid <= 1.0)
    wake_mask = x_grid > 1.0
    x_chord = x_grid[af_mask]

    cell_vol = np.outer(dx_c, dy_c).ravel()
    w_diag = np.append(cell_vol / np.sum(cell_vol), gamma_weight)
    sqrt_w = np.sqrt(w_diag)

    rows: list[int] = []
    cols: list[int] = []
    idx_grid = np.arange(n_phi).reshape(nx, ny)
    g_idx = n_phi
    for i in range(nx):
        for j in range(ny):
            rc = int(idx_grid[i, j])
            rows.extend([rc, rc])
            cols.extend([rc, g_idx])
            for di, dj in [(-2, 0), (-1, 0), (1, 0), (2, 0), (0, -1), (0, 1)]:
                if 0 <= i + di < nx and 0 <= j + dj < ny:
                    rows.append(rc)
                    cols.append(int(idx_grid[i + di, j + dj]))
    for di in (-1, 0, 1):
        rows.extend([g_idx, g_idx])
        cols.extend([int(idx_grid[i_te + di, j_up]), int(idx_grid[i_te + di, j_lo])])
    rows.append(g_idx)
    cols.append(g_idx)
    sparsity_pattern = sp.csc_matrix(
        (np.ones(len(rows)), (rows, cols)),
        shape=(n_dof, n_dof),
    )

    return TSPGrid(
        x_grid=x_grid,
        y_grid=y_grid,
        nx=nx,
        ny=ny,
        j_lo=j_lo,
        j_up=j_up,
        i_te=i_te,
        n_phi=n_phi,
        n_dof=n_dof,
        dx_f=dx_f,
        dx_c=dx_c,
        dy_f=dy_f,
        dy_c=dy_c,
        af_mask=af_mask,
        wake_mask=wake_mask,
        x_chord=x_chord,
        cell_vol=cell_vol,
        w_diag=w_diag,
        sqrt_w=sqrt_w,
        sparsity_pattern=sparsity_pattern,
    )


def airfoil_geometry(
    xc: np.ndarray,
    bumps: Sequence[float] | np.ndarray | None = None,
    hh_peaks: Sequence[float] = HH_PEAKS,
    thickness: float = 0.12,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """
    Evaluate NACA symmetric airfoil ordinates, slopes, and enclosed area with Hicks-Henne bumps.

    Returns
    -------
    yu, yl : np.ndarray
        Upper and lower surface ordinates y(x/c).
    dyu, dyl : np.ndarray
        Upper and lower surface chordwise slopes dy/dx.
    area : float
        Enclosed cross-sectional area in chord-squared units.
    """
    xs = np.clip(xc, 0.0, 1.0)
    xs_safe = np.clip(xc, 0.020, 0.998)
    scale = 5.0 * thickness  # 0.6 for NACA 0012
    yt = scale * (
        0.2969 * np.sqrt(xs)
        - 0.1260 * xs
        - 0.3516 * (xs ** 2)
        + 0.2843 * (xs ** 3)
        - 0.1036 * (xs ** 4)
    )
    dyt = scale * (
        0.5 * 0.2969 / np.sqrt(xs_safe)
        - 0.1260
        - 2.0 * 0.3516 * xs_safe
        + 3.0 * 0.2843 * (xs_safe ** 2)
        - 4.0 * 0.1036 * (xs_safe ** 3)
    )
    yu, yl = yt.copy(), -yt.copy()
    dyu, dyl = dyt.copy(), -dyt.copy()

    if bumps is not None:
        h_dx = 1e-5
        for amp, xp in zip(bumps, hh_peaks):
            if abs(float(amp)) > 0.0:
                ep = math.log(0.5) / math.log(float(xp))
                yu = yu + float(amp) * (np.sin(np.pi * (xs ** ep)) ** 3)
                bp = np.sin(np.pi * (np.clip(xc + h_dx, 0.0, 1.0) ** ep)) ** 3
                bm = np.sin(np.pi * (np.clip(xc - h_dx, 0.0, 1.0) ** ep)) ** 3
                dyu = dyu + float(amp) * (bp - bm) / (2.0 * h_dx)

    area = float(np.trapezoid(yu - yl, xc))
    return yu, yl, dyu, dyl, area


DEFAULT_GRID: TSPGrid = build_stretched_grid()
_, _, _, _, AREA_NACA0012 = airfoil_geometry(np.linspace(0.0, 1.0, 201))
