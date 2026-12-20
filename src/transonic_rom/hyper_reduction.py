"""Intrusive Galerkin, Gauss-Newton LSPG, and Pivoted-QR QDEIM hyper-reduction solvers."""

from __future__ import annotations

import time
from typing import Sequence

import numpy as np
import scipy.linalg as la

from .grid import DEFAULT_GRID, TSPGrid
from .tsp_solver import make_tsp_residual, postprocess_state


def build_qdeim_sensors(
    residual_snapshots: np.ndarray,
    n_basis: int = 22,
    n_sensors: int | None = 65,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Construct collateral residual basis U_res and QDEIM interpolation indices via pivoted QR
    (Drmac & Gugercin, SIAM J. Sci. Comput., 2016).

    Parameters
    ----------
    residual_snapshots : np.ndarray, shape (N_dof, M_res)
        Off-manifold PDE residual snapshots.
    n_basis : int
        Collateral residual basis rank r_res.
    n_sensors : int or None
        Total interpolation sensors m >= r_res. If None or equal to r_res, returns exact
        square QDEIM sensors (m = r_res); if m > r_res, augments with highest-variance
        oversampled Gappy-QDEIM shock sensors.

    Returns
    -------
    u_res : np.ndarray, shape (N_dof, r_eff)
    qdeim_idx : np.ndarray, shape (m,)
    """
    u_full, s_vals, _ = la.svd(residual_snapshots, full_matrices=False)
    pos_rank = int(np.sum(s_vals > 1e-14 * max(float(s_vals[0]), 1e-30)))
    r_eff = min(n_basis, u_full.shape[1], max(pos_rank, 1))
    u_res = u_full[:, :r_eff]

    _, _, piv = la.qr(u_res.T, pivoting=True)
    m_target = r_eff if n_sensors is None else max(int(n_sensors), r_eff)

    if m_target == r_eff:
        qdeim_idx = np.asarray(piv[:r_eff], dtype=int)
    else:
        base_idx = list(dict.fromkeys(int(i) for i in piv[:r_eff]))
        res_var = np.sum(residual_snapshots ** 2, axis=1)
        chosen = set(base_idx)
        for idx in np.argsort(res_var)[::-1]:
            i_int = int(idx)
            if i_int not in chosen:
                base_idx.append(i_int)
                chosen.add(i_int)
            if len(base_idx) >= m_target:
                break
        qdeim_idx = np.asarray(base_idx[:m_target], dtype=int)

    return u_res, qdeim_idx


def qdeim_interpolate(
    u_res: np.ndarray,
    qdeim_idx: np.ndarray,
    sampled_values: np.ndarray,
) -> np.ndarray:
    """
    Evaluate the QDEIM oblique projector reconstruction:
        f_hat = U_res @ (U_res[qdeim_idx, :])^+ @ sampled_values.

    For any vector f = U_res @ c in span(U_res), qdeim_interpolate(U_res, p, f[p]) == f identically.
    """
    u_sub = u_res[qdeim_idx, :]
    if u_sub.shape[0] == u_sub.shape[1]:
        coeffs = la.solve(u_sub, sampled_values)
    else:
        coeffs = la.pinv(u_sub) @ sampled_values
    return u_res @ coeffs


def build_collateral_qdeim_from_pod(
    z_snapshots: np.ndarray,
    params: np.ndarray,
    z_mean: np.ndarray,
    phi_pod: np.ndarray,
    trunc_ranks: Sequence[int] = (3, 7),
    n_basis: int = 22,
    n_sensors: int = 65,
    stride: int = 2,
    grid: TSPGrid = DEFAULT_GRID,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate off-manifold truncated POD residual snapshots and extract QDEIM basis & sensors."""
    r_snaps: list[np.ndarray] = []
    for j in range(0, z_snapshots.shape[1], stride):
        m_j, a_j = float(params[j, 0]), float(params[j, 1])
        fn_j = make_tsp_residual(m_j, a_j, eps_s=0.080, grid=grid)
        for r_trunc in trunc_ranks:
            r_use = min(int(r_trunc), phi_pod.shape[1])
            phi_rt = phi_pod[:, :r_use]
            z_proj = z_mean + phi_rt @ (phi_rt.T @ (grid.w_diag * (z_snapshots[:, j] - z_mean)))
            r_snaps.append(fn_j(z_proj))

    r_mat = np.column_stack(r_snaps)
    u_res, qdeim_idx = build_qdeim_sensors(r_mat, n_basis=n_basis, n_sensors=n_sensors)
    return u_res, qdeim_idx, r_mat


def solve_intrusive_rom(
    mach: float,
    alpha_deg: float,
    z_mean: np.ndarray,
    phi_r: np.ndarray,
    bumps: Sequence[float] | np.ndarray | None = None,
    mode: str = "lspg",
    qdeim_idx: np.ndarray | None = None,
    u_res: np.ndarray | None = None,
    a_init: np.ndarray | None = None,
    grid: TSPGrid = DEFAULT_GRID,
    max_iter: int = 16,
) -> dict:
    """
    Solve reduced coordinate vector a in R^r for state z_hat = z_mean + phi_r @ a using:
      - 'galerkin': phi_r^T W R(z_mean + phi_r a) = 0
      - 'lspg':     min_a || W^{1/2} R(z_mean + phi_r a) ||_2^2 via Gauss-Newton
      - 'qdeim':    min_a || (U_res[qdeim_idx, :])^+ R(z_mean + phi_r a)[qdeim_idx] ||_2^2
    """
    if mode not in ("galerkin", "lspg", "qdeim"):
        raise ValueError(f"Unsupported ROM projection mode: {mode!r}")

    t0 = time.perf_counter()
    r_dim = phi_r.shape[1]
    a = np.zeros(r_dim, dtype=float) if a_init is None else a_init.astype(float).copy()
    fn = make_tsp_residual(mach, alpha_deg, bumps, eps_s=0.080, grid=grid)

    p_u_pinv = None
    if mode == "qdeim":
        if qdeim_idx is None or u_res is None:
            raise ValueError("mode='qdeim' requires both qdeim_idx and u_res.")
        p_u_pinv = la.pinv(u_res[qdeim_idx, :])

    eps_fd = 1e-6
    converged = False
    for _ in range(max_iter):
        z_cur = z_mean + phi_r @ a
        r0 = fn(z_cur)
        j_phi = np.zeros((grid.n_dof, r_dim))
        for k in range(r_dim):
            j_phi[:, k] = (fn(z_cur + eps_fd * phi_r[:, k]) - r0) / eps_fd

        if mode == "galerkin":
            g_red = phi_r.T @ (grid.w_diag * r0)
            h_red = phi_r.T @ (grid.w_diag[:, None] * j_phi)
            if la.norm(g_red, np.inf) < 1e-9:
                converged = True
                break
            da = la.lstsq(h_red + 1e-10 * np.eye(r_dim), -g_red)[0]
            a = a + 0.65 * np.clip(da, -0.5, 0.5)

        elif mode == "lspg":
            rw = grid.sqrt_w * r0
            jw = grid.sqrt_w[:, None] * j_phi
            g_red = jw.T @ rw
            if la.norm(g_red, np.inf) < 1e-9:
                converged = True
                break
            da = la.lstsq(jw, -rw)[0]
            step = 1.0
            n0 = la.norm(rw)
            while step > 0.06 and la.norm(grid.sqrt_w * fn(z_mean + phi_r @ (a + step * da))) > n0:
                step *= 0.5
            a = a + step * da

        elif mode == "qdeim":
            assert p_u_pinv is not None and qdeim_idx is not None
            rq = p_u_pinv @ r0[qdeim_idx]
            jq = p_u_pinv @ j_phi[qdeim_idx, :]
            g_red = jq.T @ rq
            if la.norm(g_red, np.inf) < 1e-9:
                converged = True
                break
            da = la.lstsq(jq, -rq)[0]
            step = 1.0
            n0 = la.norm(rq)
            while step > 0.06 and la.norm(p_u_pinv @ fn(z_mean + phi_r @ (a + step * da))[qdeim_idx]) > n0:
                step *= 0.5
            a = a + step * da

    z_rom = z_mean + phi_r @ a
    r_full = fn(z_rom)
    out = postprocess_state(z_rom, mach, alpha_deg, bumps, grid=grid)
    out["reduced_coords"] = a.copy()
    out["res_full_l2"] = float(la.norm(grid.sqrt_w * r_full))
    out["res_full_inf"] = float(np.max(np.abs(r_full)))
    out["wall_s"] = time.perf_counter() - t0
    out["converged"] = converged
    return out
