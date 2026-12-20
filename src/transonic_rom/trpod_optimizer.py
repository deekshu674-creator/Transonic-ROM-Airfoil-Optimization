"""Adaptive Trust-Region Proper Orthogonal Decomposition (TRPOD) transonic shape optimizer."""

from __future__ import annotations

from typing import Sequence

import numpy as np
from scipy.optimize import minimize

from .grid import AREA_NACA0012, DEFAULT_GRID, TSPGrid, airfoil_geometry
from .hyper_reduction import solve_intrusive_rom
from .pod import build_weighted_pod
from .tsp_solver import retrim_alpha, solve_fom


def penalized_wave_drag_objective(
    sol_dict: dict,
    bumps_vec: Sequence[float] | np.ndarray,
    cl_target: float = 0.320,
    min_area_ratio: float = 0.99,
    grid: TSPGrid = DEFAULT_GRID,
) -> float:
    """Augmented lift- and enclosed-area-constrained transonic wave-drag objective (in counts)."""
    _, _, _, _, area_b = airfoil_geometry(grid.x_chord, bumps_vec)
    area_def = max(0.0, min_area_ratio * AREA_NACA0012 - area_b) / AREA_NACA0012
    return float(
        sol_dict["CD_wave_cts"]
        + 2500.0 * ((sol_dict["CL"] - cl_target) ** 2)
        + 1500.0 * (area_def ** 2)
    )


def run_trpod_optimization(
    mach_opt: float = 0.768,
    cl_target: float = 0.320,
    max_outer_iters: int = 12,
    run_direct_fom_benchmark: bool = True,
    z_init_guess: np.ndarray | None = None,
    grid: TSPGrid = DEFAULT_GRID,
) -> dict:
    """
    Execute lift- and cross-sectional-area-constrained transonic wave-drag optimization
    using Adaptive Trust-Region POD (TRPOD) with online FOM filter verification and SVD enrichment.
    """
    # 1. Trim baseline NACA 0012 (b = 0) to exact CL_target
    a_trim, base_opt_fom, _ = retrim_alpha(
        mach_opt, cl_target, bumps=[0.0, 0.0, 0.0, 0.0], alpha0=1.40, z0=z_init_guess, grid=grid
    )

    x0_opt = np.array([0.0, 0.0, 0.0, 0.0, a_trim], dtype=float)
    fom_db_x: list[np.ndarray] = [x0_opt.copy()]
    fom_db_z: list[np.ndarray] = [base_opt_fom["state"].copy()]
    fom_db_sol: list[dict] = [base_opt_fom]

    init_perturbs = [
        [+0.0030, 0.0, 0.0, 0.0, 0.0],
        [-0.0030, 0.0, 0.0, 0.0, 0.0],
        [0.0, +0.0030, 0.0, 0.0, 0.0],
        [0.0, -0.0030, 0.0, 0.0, 0.0],
        [0.0, 0.0, +0.0030, 0.0, 0.0],
        [0.0, 0.0, -0.0030, 0.0, 0.0],
        [0.0, 0.0, 0.0, +0.0030, 0.0],
        [0.0, 0.0, 0.0, 0.0, +0.15],
        [0.0, 0.0, 0.0, 0.0, -0.15],
    ]
    for dx_p in init_perturbs:
        xp = x0_opt + np.array(dx_p, dtype=float)
        sp_sol = solve_fom(mach_opt, float(xp[4]), bumps=xp[:4].tolist(), z_init=base_opt_fom["state"], grid=grid)
        fom_db_x.append(xp)
        fom_db_z.append(sp_sol["state"])
        fom_db_sol.append(sp_sol)

    s_scale = np.array([0.004, 0.004, 0.004, 0.004, 0.25], dtype=float)
    xk = x0_opt.copy()
    jk_fom = penalized_wave_drag_objective(base_opt_fom, xk[:4], cl_target=cl_target, grid=grid)
    delta_k = 0.55
    n_fom_trpod = len(fom_db_z)

    trpod_hist: list[dict] = [{
        "iter": 0,
        "J_fom": jk_fom,
        "CDw_cts": base_opt_fom["CD_wave_cts"],
        "CL": base_opt_fom["CL"],
        "Delta": delta_k,
        "rho": 1.0,
        "accepted": True,
        "n_snaps": len(fom_db_z),
        "fom_evals": n_fom_trpod,
    }]
    curr_sol = base_opt_fom

    for k_tr in range(1, max_outer_iters + 1):
        z_mat_k = np.column_stack(fom_db_z)
        zm_k, phi_k_all, _, _ = build_weighted_pod(z_mat_k, use_weights=True, weights=grid.w_diag)
        r_k = min(14, max(1, phi_k_all.shape[1] - 1))
        phi_rk = phi_k_all[:, :r_k]
        j_best = int(np.argmin([np.linalg.norm(x_prev - xk) for x_prev in fom_db_x]))
        a_curr = phi_rk.T @ (grid.w_diag * (fom_db_z[j_best] - zm_k))

        def rom_merit(s_norm: np.ndarray) -> float:
            x_try = xk + s_norm * s_scale
            x_try[:4] = np.clip(x_try[:4], -0.0085, 0.0085)
            x_try[4] = float(np.clip(x_try[4], 0.40, 2.20))
            r_sol = solve_intrusive_rom(
                mach_opt,
                float(x_try[4]),
                zm_k,
                phi_rk,
                bumps=x_try[:4].tolist(),
                mode="galerkin",
                a_init=a_curr,
                grid=grid,
            )
            return penalized_wave_drag_objective(r_sol, x_try[:4], cl_target=cl_target, grid=grid)

        m0 = rom_merit(np.zeros(5))
        bnds_s = [(-delta_k, delta_k)] * 5
        res_sub = minimize(
            rom_merit,
            np.zeros(5),
            method="L-BFGS-B",
            bounds=bnds_s,
            options={"maxiter": 14, "eps": 2e-3, "ftol": 1e-5},
        )
        s_star = res_sub.x
        m_star = float(res_sub.fun)

        x_cand = xk + s_star * s_scale
        x_cand[:4] = np.clip(x_cand[:4], -0.0085, 0.0085)
        x_cand[4] = float(np.clip(x_cand[4], 0.40, 2.20))

        fom_cand = solve_fom(mach_opt, float(x_cand[4]), bumps=x_cand[:4].tolist(), z_init=fom_db_z[-1], grid=grid)
        n_fom_trpod += 1
        j_cand = penalized_wave_drag_objective(fom_cand, x_cand[:4], cl_target=cl_target, grid=grid)

        pred_red = max(m0 - m_star, 1e-8)
        act_red = jk_fom - j_cand
        rho_k = act_red / pred_red

        accepted = bool(act_red > 1e-4 and rho_k >= 0.15)
        if accepted:
            xk = x_cand.copy()
            jk_fom = j_cand
            curr_sol = fom_cand

        fom_db_x.append(x_cand.copy())
        fom_db_z.append(fom_cand["state"].copy())
        fom_db_sol.append(fom_cand)

        if rho_k > 0.75:
            delta_k = min(1.35 * delta_k, 1.25)
        elif rho_k < 0.25:
            delta_k = max(0.55 * delta_k, 0.12)

        trpod_hist.append({
            "iter": k_tr,
            "J_fom": jk_fom,
            "CDw_cts": curr_sol["CD_wave_cts"],
            "CL": curr_sol["CL"],
            "Delta": delta_k,
            "rho": float(np.clip(rho_k, -1.5, 2.0)),
            "accepted": accepted,
            "n_snaps": len(fom_db_z),
            "fom_evals": n_fom_trpod,
        })
        if k_tr >= 6 and np.linalg.norm(s_star, np.inf) < 0.04:
            break

    # Final exact CL trim polish
    xk[4], opt_trpod_sol, cnt_trim = retrim_alpha(
        mach_opt, cl_target, bumps=xk[:4].tolist(), alpha0=float(xk[4]), z0=fom_db_z[-1], grid=grid
    )
    n_fom_trpod += cnt_trim

    z_final_db = np.column_stack(fom_db_z)
    zm_fin, phi_fin, _, _ = build_weighted_pod(z_final_db, use_weights=True, weights=grid.w_diag)

    direct_result = None
    if run_direct_fom_benchmark:
        fom_evals_direct = [0]
        direct_hist_obj: list[float] = []

        def direct_fom_obj(s_norm: np.ndarray) -> float:
            fom_evals_direct[0] += 1
            x_try = x0_opt + s_norm * s_scale
            x_try[:4] = np.clip(x_try[:4], -0.0085, 0.0085)
            x_try[4] = float(np.clip(x_try[4], 0.40, 2.20))
            sol_d = solve_fom(
                mach_opt, float(x_try[4]), bumps=x_try[:4].tolist(), z_init=base_opt_fom["state"], grid=grid
            )
            val = penalized_wave_drag_objective(sol_d, x_try[:4], cl_target=cl_target, grid=grid)
            direct_hist_obj.append(val)
            return val

        res_direct = minimize(
            direct_fom_obj,
            np.zeros(5),
            method="L-BFGS-B",
            bounds=[(-2.1, 2.1)] * 5,
            options={"maxiter": 14, "eps": 2e-3, "ftol": 1e-5},
        )
        x_dir = x0_opt + res_direct.x * s_scale
        x_dir[:4] = np.clip(x_dir[:4], -0.0085, 0.0085)
        x_dir[4], opt_direct_sol, cnt_d = retrim_alpha(
            mach_opt, cl_target, bumps=x_dir[:4].tolist(), alpha0=float(x_dir[4]), z0=opt_trpod_sol["state"], grid=grid
        )
        fom_evals_direct[0] += cnt_d
        direct_result = {
            "x_opt": x_dir,
            "solution": opt_direct_sol,
            "fom_evals": fom_evals_direct[0],
            "history_obj": direct_hist_obj,
        }

    _, _, _, _, area_opt = airfoil_geometry(np.linspace(0.0, 1.0, 201), xk[:4].tolist())
    red_pct = 100.0 * (base_opt_fom["CD_wave_cts"] - opt_trpod_sol["CD_wave_cts"]) / max(base_opt_fom["CD_wave_cts"], 1e-12)

    return {
        "mach_opt": mach_opt,
        "cl_target": cl_target,
        "baseline_alpha_deg": float(a_trim),
        "baseline_sol": base_opt_fom,
        "x_opt": xk,
        "opt_sol": opt_trpod_sol,
        "area_baseline": AREA_NACA0012,
        "area_opt": area_opt,
        "cdw_reduction_pct": red_pct,
        "n_fom_trpod": n_fom_trpod,
        "history": trpod_hist,
        "final_pod_mean": zm_fin,
        "final_pod_modes": phi_fin,
        "direct_fom": direct_result,
    }
