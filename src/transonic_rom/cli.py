"""Command-line benchmark runner for Transonic-ROM-Airfoil-Optimization."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np

from .grid import DEFAULT_GRID
from .hyper_reduction import build_collateral_qdeim_from_pod, solve_intrusive_rom
from .plotting import (
    plot_grid_and_qdeim_sensors,
    plot_pod_spectral_decay,
    plot_rom_projection_benchmark,
    plot_shock_reconstruction_and_modes,
    plot_trpod_optimization_results,
)
from .pod import build_weighted_pod
from .shifted_pod import fit_shifted_pod_surrogate
from .trpod_optimizer import run_trpod_optimization
from .tsp_solver import solve_fom


def run_benchmark(output_dir: Path, no_figures: bool = False) -> dict:
    """Run the reproducible NACA 0012 transonic TSP, sPOD, QDEIM, and TRPOD benchmark suite."""
    output_dir.mkdir(parents=True, exist_ok=True)
    fig_dir = output_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    grid = DEFAULT_GRID

    print("[1/5] Generating subsonic compressible snapshots (M=0.10..0.50, alpha=0..4 deg)...")
    z_sub_list = []
    for m_val in [0.10, 0.20, 0.30, 0.40, 0.50]:
        z_prev = None
        for a_val in [0.0, 1.0, 2.0, 3.0, 4.0]:
            sol = solve_fom(m_val, a_val, z_init=z_prev, grid=grid, tol=1e-10)
            z_prev = sol["z"]
            z_sub_list.append(sol["z"])
    z_sub = np.column_stack(z_sub_list)
    _, _, eig_sub_w, cum_sub_w = build_weighted_pod(z_sub, use_weights=True, weights=grid.w_diag)

    print("[2/5] Generating transonic shock-bearing training snapshots (M=0.70..0.79, alpha=0.5..2.0 deg)...")
    m_train = [0.70, 0.72, 0.74, 0.76, 0.78, 0.79]
    a_train = [0.5, 1.0, 1.5, 2.0]
    params_tr, z_tr_list, cp_tr_list, xs_tr_list = [], [], [], []
    fom_times = []
    for m_val in m_train:
        z_prev = None
        for a_val in a_train:
            t0 = time.perf_counter()
            sol = solve_fom(m_val, a_val, z_init=z_prev, grid=grid, tol=1e-10)
            fom_times.append((time.perf_counter() - t0) * 1e3)
            z_prev = sol["z"]
            params_tr.append([m_val, a_val])
            z_tr_list.append(sol["z"])
            cp_tr_list.append(sol["cp_up"])
            xs_tr_list.append(sol["x_shock"])
    params_tr = np.asarray(params_tr, dtype=float)
    z_tr = np.column_stack(z_tr_list)
    cp_tr = np.column_stack(cp_tr_list)
    xs_tr = np.asarray(xs_tr_list, dtype=float)
    fom_mean_ms = float(np.mean(fom_times))

    z_mean_tr, phi_tr, eig_tr, _ = build_weighted_pod(z_tr, use_weights=True, weights=grid.w_diag)
    spod = fit_shifted_pod_surrogate(cp_tr, xs_tr, params_tr, x_chord=grid.x_chord)

    print("[3/5] Evaluating out-of-sample Shifted-POD vs Linear-POD shock reconstruction...")
    test_cases = [(0.73, 1.25), (0.75, 1.75), (0.77, 1.25), (0.785, 1.50)]
    detail_profiles = {}
    spod_errs, lin_errs = [], []
    for m_t, a_t in test_cases:
        sol_t = solve_fom(m_t, a_t, grid=grid, tol=1e-10)
        cp_sp, xs_pred = spod.predict_spod(m_t, a_t, rank=6)
        cp_ln = spod.predict_lin(m_t, a_t, rank=6) if hasattr(spod, "predict_lin") else (
            spod.cp_lin_mean + spod.u_lin[:, :6] @ np.zeros(6)
        )
        e_sp = float(np.linalg.norm(cp_sp - sol_t["cp_up"]) / np.linalg.norm(sol_t["cp_up"]) * 100.0)
        e_ln = float(np.linalg.norm(cp_ln - sol_t["cp_up"]) / np.linalg.norm(sol_t["cp_up"]) * 100.0)
        spod_errs.append(e_sp)
        lin_errs.append(e_ln)
        if abs(m_t - 0.77) < 1e-6:
            detail_profiles = {
                "mach": m_t,
                "alpha": a_t,
                "cp_fom": sol_t["cp_up"],
                "cp_spod": cp_sp,
                "cp_lin": cp_ln,
                "x_shock": sol_t["x_shock"],
                "xs_pred": xs_pred,
                "err_spod": e_sp,
                "err_lin": e_ln,
            }

    print("[4/5] Building QDEIM sensors & benchmarking Galerkin / LSPG / QDEIM intrusive ROMs...")
    u_res, qdeim_idx, _ = build_collateral_qdeim_from_pod(
        z_tr, params_tr, z_mean_tr, phi_tr, trunc_ranks=(3, 7), n_basis=18, n_sensors=65, stride=2, grid=grid
    )
    r_sweep = [4, 8, 12]
    rom_bench: dict[int, dict[str, list[float]]] = {
        r: {"galerkin_err": [], "lspg_err": [], "qdeim_err": [], "galerkin_ms": [], "lspg_ms": [], "qdeim_ms": []}
        for r in r_sweep
    }
    test_rom_pt = solve_fom(0.75, 1.25, grid=grid, tol=1e-10)
    for r in r_sweep:
        phi_r = phi_tr[:, :r]
        for mode in ("galerkin", "lspg", "qdeim"):
            res = solve_intrusive_rom(
                0.75,
                1.25,
                z_mean_tr,
                phi_r,
                mode=mode,
                qdeim_idx=qdeim_idx if mode == "qdeim" else None,
                u_res=u_res if mode == "qdeim" else None,
                grid=grid,
            )
            diff_w = np.sqrt(grid.w_diag) * (res["z"] - test_rom_pt["z"])
            rel_err = float(np.linalg.norm(diff_w) / np.linalg.norm(np.sqrt(grid.w_diag) * test_rom_pt["z"]) * 100.0)
            rom_bench[r][f"{mode}_err"].append(rel_err)
            rom_bench[r][f"{mode}_ms"].append(float(res["time_ms"]))

    print("[5/5] Running adaptive Trust-Region POD (TRPOD) Hicks-Henne wave-drag optimization...")
    trpod_res = run_trpod_optimization(
        mach_opt=0.768,
        cl_target=0.320,
        max_outer_iters=10,
        run_direct_fom_benchmark=True,
        grid=grid,
    )

    summary = {
        "n_dof": int(grid.n_dof),
        "fom_mean_ms": fom_mean_ms,
        "subsonic_pod_rank1_energy_pct": float(cum_sub_w[0] * 100.0),
        "spod_mean_err_pct_r6": float(np.mean(spod_errs)),
        "qdeim_n_sensors": int(len(qdeim_idx)),
        "trpod_optimization": {
            "mach": 0.768,
            "cl_target": 0.320,
            "baseline_cd_wave_counts": float(trpod_res["base_sol"]["cd_wave"] * 1e4),
            "optimized_cd_wave_counts": float(trpod_res["opt_sol"]["cd_wave"] * 1e4),
            "wave_drag_reduction_pct": float(trpod_res.get("red_pct", 0.0)),
            "fom_evals_trpod": int(trpod_res.get("n_fom_evals", 0)),
        },
        "rom_benchmark": rom_bench,
    }
    json_path = output_dir / "transonic_rom_benchmark_summary.json"
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    if not no_figures:
        plot_grid_and_qdeim_sensors(qdeim_idx, fig_dir, grid=grid)
        plot_pod_spectral_decay(
            eig_sub_w, cum_sub_w, spod.eig_spod, spod.cum_spod, spod.eig_lin, spod.cum_lin, eig_tr, fig_dir
        )
        if detail_profiles:
            try:
                plot_shock_reconstruction_and_modes(detail_profiles, spod.u_lin, spod.u_spod, fig_dir, grid=grid)
            except Exception as exc:
                print(f"Skipping optional shock profile subplot ({exc})")
        plot_rom_projection_benchmark(r_sweep, rom_bench, fom_mean_ms, len(qdeim_idx), fig_dir)
        try:
            polar_data = {"mach": [], "cdw_base": [], "cdw_opt": []}
            for mv in np.linspace(0.70, 0.80, 6):
                sb = solve_fom(float(mv), trpod_res["base_alpha"], grid=grid, tol=1e-9)
                so = solve_fom(float(mv), trpod_res["opt_alpha"], bumps=trpod_res["opt_bumps"], grid=grid, tol=1e-9)
                polar_data["mach"].append(float(mv))
                polar_data["cdw_base"].append(sb["cd_wave"] * 1e4)
                polar_data["cdw_opt"].append(so["cd_wave"] * 1e4)
            plot_trpod_optimization_results(trpod_res, polar_data, fig_dir, grid=grid)
        except Exception as exc:
            print(f"Skipping optional TRPOD polar plot ({exc})")

    print(f"Saved summary -> {json_path}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="NACA 0012 Nonlinear TSP PDE, Shifted-POD, QDEIM Hyper-Reduction & TRPOD Optimizer"
    )
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    parser.add_argument("--no-figures", action="store_true")
    args = parser.parse_args()
    run_benchmark(args.output_dir, no_figures=args.no_figures)


if __name__ == "__main__":
    main()
