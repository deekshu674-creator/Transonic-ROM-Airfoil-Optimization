"""Conservative Murman-Cole Transonic Small-Perturbation (TSP) PDE residual and sparse Newton solver."""

from __future__ import annotations

import math
import time
from typing import Callable, Sequence

import numpy as np
from scipy.optimize._numdiff import approx_derivative
import scipy.sparse.linalg as spla

from .grid import DEFAULT_GRID, TSPGrid, airfoil_geometry

GAMMA_GAS: float = 1.4


def make_tsp_residual(
    mach: float,
    alpha_deg: float,
    bumps: Sequence[float] | np.ndarray | None = None,
    eps_s: float = 0.080,
    grid: TSPGrid = DEFAULT_GRID,
    gamma: float = GAMMA_GAS,
) -> Callable[[np.ndarray], np.ndarray]:
    """
    Construct the discrete conservative Murman-Cole TSP residual operator R(z).

    The state vector z in R^{N_phi + 1} packs the perturbation velocity potential phi(x_i, y_j)
    and trailing-edge Kutta circulation jump Gamma.
    """
    alpha = math.radians(alpha_deg)
    beta2 = 1.0 - (mach ** 2)
    k_nl = (gamma + 1.0) * (mach ** 2)
    b_ff = math.sqrt(max(abs(beta2), 0.04))

    dyu_full = np.zeros(grid.nx)
    dyl_full = np.zeros(grid.nx)
    _, _, dyu_af, dyl_af, _ = airfoil_geometry(grid.x_chord, bumps)
    dyu_full[grid.af_mask] = dyu_af
    dyl_full[grid.af_mask] = dyl_af

    def residual(state: np.ndarray) -> np.ndarray:
        phi = state[:-1].reshape(grid.nx, grid.ny)
        circ = state[-1]
        res = np.zeros_like(phi)

        # Compressible Prandtl-Glauert point-vortex outer Dirichlet condition
        for idx_b, xb, yb in [
            ((0, slice(None)), grid.x_grid[0], grid.y_grid),
            ((-1, slice(None)), grid.x_grid[-1], grid.y_grid),
            ((slice(None), 0), grid.x_grid, grid.y_grid[0]),
            ((slice(None), -1), grid.x_grid, grid.y_grid[-1]),
        ]:
            th = np.arctan2(b_ff * yb, xb - 0.25)
            phi_ff = (circ / (2.0 * np.pi)) * np.where(th >= 0.0, np.pi - th, -np.pi - th)
            res[idx_b] = phi[idx_b] - phi_ff

        # Conservative Murman-Cole type-dependent longitudinal flux
        u_int = (phi[1:, 1:-1] - phi[:-1, 1:-1]) / grid.dx_f[:, None]
        flux_int = beta2 * u_int - 0.5 * k_nl * (u_int ** 2)
        a_cell = beta2 - k_nl * 0.5 * (u_int[1:, :] + u_int[:-1, :])
        mu_all = np.vstack([
            np.zeros((1, grid.ny - 2)),
            0.5 * (1.0 - np.tanh(a_cell / eps_s)),
        ])
        flux_tilde = (1.0 - mu_all) * flux_int + mu_all * np.vstack([flux_int[0:1, :], flux_int[:-1, :]])
        df_dx = (flux_tilde[1:, :] - flux_tilde[:-1, :]) / grid.dx_c[1:-1, None]

        # Transverse flux with thin-airfoil tangency slit and wake potential-jump cut
        v_int = (phi[1:-1, 1:] - phi[1:-1, :-1]) / grid.dy_f[None, :]
        v_top, v_bot = v_int[:, 1:].copy(), v_int[:, :-1].copy()
        af_in, wk_in = grid.af_mask[1:-1], grid.wake_mask[1:-1]
        v_top[af_in, grid.j_lo - 1] = dyl_full[1:-1][af_in] - alpha
        v_bot[af_in, grid.j_up - 1] = dyu_full[1:-1][af_in] - alpha
        v_slit_wk = (phi[1:-1, grid.j_up][wk_in] - phi[1:-1, grid.j_lo][wk_in] - circ) / grid.dy_f[grid.j_lo]
        v_top[wk_in, grid.j_lo - 1] = v_slit_wk
        v_bot[wk_in, grid.j_up - 1] = v_slit_wk

        res[1:-1, 1:-1] = df_dx + (v_top - v_bot) / grid.dy_c[1:-1][None, :]

        # Kutta condition enforcing smooth trailing-edge circulation jump
        phi_te_u = phi[grid.i_te, grid.j_up] - 0.5 * grid.dy_f[grid.j_lo] * (dyu_full[grid.i_te] - alpha)
        phi_te_l = phi[grid.i_te, grid.j_lo] + 0.5 * grid.dy_f[grid.j_lo] * (dyl_full[grid.i_te] - alpha)
        return np.append(res.ravel(), circ - (phi_te_u - phi_te_l))

    return residual


def postprocess_state(
    state: np.ndarray,
    mach: float,
    alpha_deg: float,
    bumps: Sequence[float] | np.ndarray | None = None,
    grid: TSPGrid = DEFAULT_GRID,
    gamma: float = GAMMA_GAS,
) -> dict:
    """Compute pressure coefficients, lift, circulation, Murman-Cole wave drag, and shock foot x_s/c."""
    phi = state[:-1].reshape(grid.nx, grid.ny)
    circ = float(state[-1])
    u_field = np.gradient(phi, grid.x_grid, axis=0)
    cp_field = -2.0 * u_field
    cp_u = cp_field[grid.af_mask, grid.j_up]
    cp_l = cp_field[grid.af_mask, grid.j_lo]
    cl = float(np.trapezoid(cp_l - cp_u, grid.x_chord))

    k_nl = (gamma + 1.0) * (mach ** 2)
    u_crit = (1.0 - (mach ** 2)) / max(k_nl, 1e-12)
    cp_crit = -2.0 * u_crit

    # Murman-Cole third-order shock entropy / wave-drag integral
    u_int = (phi[1:, 1:-1] - phi[:-1, 1:-1]) / grid.dx_f[:, None]
    du = u_int[1:, :] - u_int[:-1, :]
    u_mid = 0.5 * (u_int[1:, :] + u_int[:-1, :])
    sup_wt = 0.5 * (1.0 + np.tanh((u_mid - u_crit) / 0.025))
    comp = np.maximum(-du, 0.0)
    cd_wave = ((gamma + 1.0) / 12.0) * (mach ** 2) * float(
        np.sum(sup_wt * (comp ** 3) * grid.dy_c[1:-1][None, :])
    )

    # Continuous steep-compression shock-foot detector x_s/c
    sh_mask = (grid.x_chord >= 0.16) & (grid.x_chord <= 0.88)
    dcpu_dx = np.gradient(cp_u, grid.x_chord)
    xc_sh = grid.x_chord[sh_mask]
    g_sh = np.maximum(dcpu_dx[sh_mask], 0.0) ** 4
    if np.min(cp_u) < cp_crit and np.sum(g_sh) > 1e-12:
        xs_loc = float(np.sum(xc_sh * g_sh) / np.sum(g_sh))
    else:
        xs_loc = 0.25

    return {
        "state": state.copy(),
        "mach": float(mach),
        "alpha_deg": float(alpha_deg),
        "cp_field": cp_field,
        "cp_u": cp_u,
        "cp_l": cp_l,
        "cp_crit": cp_crit,
        "CL": cl,
        "Gamma": circ,
        "CD_wave": cd_wave,
        "CD_wave_cts": cd_wave * 1e4,
        "x_shock": xs_loc,
    }


def solve_fom(
    mach: float,
    alpha_deg: float,
    bumps: Sequence[float] | np.ndarray | None = None,
    z_init: np.ndarray | None = None,
    grid: TSPGrid = DEFAULT_GRID,
    tol: float = 1e-11,
    max_iter: int = 20,
) -> dict:
    """
    Solve the conservative Murman-Cole TSP full-order model via sparse damped Newton continuation.
    """
    t0 = time.perf_counter()
    z = np.zeros(grid.n_dof) if z_init is None else z_init.copy()
    schedules = (0.14, 0.080) if mach >= 0.71 else (0.080,)
    tot_iters = 0

    for eps_s in schedules:
        fn = make_tsp_residual(mach, alpha_deg, bumps, eps_s=eps_s, grid=grid)
        for _ in range(max_iter):
            r = fn(z)
            nrm_inf = float(np.max(np.abs(r)))
            if nrm_inf < tol:
                break
            nrm2 = float(np.linalg.norm(r))
            jac = approx_derivative(fn, z, method="2-point", sparsity=grid.sparsity_pattern)
            dz = spla.spsolve(jac.tocsc(), -r)
            step = 1.0
            while step > 0.04 and float(np.linalg.norm(fn(z + step * dz))) > (1.0 - 0.05 * step) * nrm2:
                step *= 0.5
            z = z + step * dz
            tot_iters += 1

    fn_fin = make_tsp_residual(mach, alpha_deg, bumps, eps_s=0.080, grid=grid)
    res_inf = float(np.max(np.abs(fn_fin(z))))
    out = postprocess_state(z, mach, alpha_deg, bumps, grid=grid)
    out["res_inf"] = res_inf
    out["iters"] = tot_iters
    out["wall_s"] = time.perf_counter() - t0
    return out


def retrim_alpha(
    mach: float,
    cl_target: float,
    bumps: Sequence[float] | np.ndarray | None = None,
    alpha0: float = 1.40,
    z0: np.ndarray | None = None,
    grid: TSPGrid = DEFAULT_GRID,
    tol_cl: float = 2e-4,
    max_secant: int = 6,
) -> tuple[float, dict, int]:
    """Secant re-trim of angle of attack alpha_deg so that CL matches cl_target."""
    evals = 0
    a_c = float(alpha0)
    s_c = solve_fom(mach, a_c, bumps=bumps, z_init=z0, grid=grid)
    evals += 1
    if abs(s_c["CL"] - cl_target) < tol_cl:
        return a_c, s_c, evals

    a_p = a_c + 0.05
    s_p = solve_fom(mach, a_p, bumps=bumps, z_init=s_c["state"], grid=grid)
    evals += 1

    for _ in range(max_secant):
        if abs(s_c["CL"] - cl_target) < tol_cl:
            break
        slope = (s_p["CL"] - s_c["CL"]) / (a_p - a_c)
        a_new = a_c + (cl_target - s_c["CL"]) / slope
        a_p, s_p = a_c, s_c
        a_c = float(a_new)
        s_c = solve_fom(mach, a_c, bumps=bumps, z_init=s_p["state"], grid=grid)
        evals += 1

    return a_c, s_c, evals
