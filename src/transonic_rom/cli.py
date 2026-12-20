"""Command-line benchmark runner for Transonic-ROM-Airfoil-Optimization."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .grid import DEFAULT_GRID
from .hyper_reduction import build_collateral_qdeim_from_pod, solve_intrusive_rom
from .plotting import (
    plot_grid_and_qdeim_sensors,
    plot_pod_spectral_decay,
    plot_rom_projection_benchmark,
)
from .pod import build_weighted_pod
from .shifted_pod import fit_shifted_pod_surrogate
from .tsp_solver import solve_fom


def run_benchmark(output_dir: Path, no_figures: bool = False) -> dict:
    """Run the reproducible NACA 0012 transonic TSP, sPOD, and QDEIM benchmark suite."""
    output_dir.mkdir(parents=True, exist_ok=True)
    fig_dir = output_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    grid = DEFAULT_GRID

    print("[1/4] Generating subsonic compressible snapshots (M=0.10..0.50, alpha=0..4 deg)...")
    z_sub_list = []
    for m_val in [0.10, 0.20, 0.30, 0.40, 0.50]:
        z_prev = None
        for a_val in [0.0, 1.0, 2.0, 3.0, 4.0]:
            sol = solve_fom(m_val, a_val, z_init=z_prev, grid=grid, tol=1e-10)
            z_prev = sol["state"]
            z_sub_list.append(sol["state"])
    z_sub = np.column_stack(z_sub_list)
    _, _, eig_sub_w, cum_sub_w = build_weighted_pod(z_sub, use_weights=True, weights=grid.w_diag)

    print("[2/4] Generating transonic shock-bearing training snapshots (M=0.70..0.79, alpha=0.5..2.0 deg)...")
    m_train = [0.70, 0.72, 0.74, 0.76, 0.78, 0.79]
    a_train = [0.5, 1.0, 1.5, 2.0]
    params_tr, z_tr_list, cp_tr_list, xs_tr_list, fom_ms = [], [], [], [], []
    for m_val in m_train:
        z_prev = None
        for a_val in a_train:
            sol = solve_fom(m_val, a_val, z_init=z_prev, grid=grid, tol=1e-10)
            fom_ms.append(sol["wall_s"] * 1e3)
            z_prev = sol["state"]
            params_tr.append([m_val, a_val])
            z_tr_list.append(sol["state"])
            cp_tr_list.append(sol["cp_u"])
            xs_tr_list.append(sol["x_shock"])
    params_tr = np.asarray(params_tr, dtype=float)
    z_tr = np.column_stack(z_tr_list)
    cp_tr = np.column_stack(cp_tr_list)
    xs_tr = np.asarray(xs_tr_list, dtype=float)
    fom_mean_ms = float(np.mean(fom_ms))

    z_mean_tr, phi_tr, eig_tr, _ = build_weighted_pod(z_tr, use_weights=True, weights=grid.w_diag)
    spod = fit_shifted_pod_surrogate(cp_tr, xs_tr, params_tr, x_chord=grid.x_chord)

    print("[3/4] Evaluating out-of-sample Shifted-POD vs Linear-POD shock reconstruction...")
    test_cases = [(0.73, 1.25), (0.75, 1.75), (0.77, 1.25), (0.785, 1.50)]
    spod_errs, lin_errs = [], []
    for m_t, a_t in test_cases:
        sol_t = solve_fom(m_t, a_t, grid=grid, tol=1e-10)
        cp_sp, _ = spod.predict_spod(m_t, a_t, rank=6)
        cp_ln = spod.predict_linear_pod(m_t, a_t, rank=6)
        spod_errs.append(float(np.linalg.norm(cp_sp - sol_t["cp_u"]) / np.linalg.norm(sol_t["cp_u"]) * 100.0))
        lin_errs.append(float(np.linalg.norm(cp_ln - sol_t["cp_u"]) / np.linalg.norm(sol_t["cp_u"]) * 100.0))

    print("[4/4] Building QDEIM sensors & benchmarking Galerkin / LSPG / QDEIM intrusive ROMs...")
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
            z_rom = res["state"] if "state" in res else res["z"]
            t_ms = float(res.get("wall_s", 0.0) * 1e3) if "wall_s" in res else float(res.get("time_ms", 0.0))
            diff_w = np.sqrt(grid.w_diag) * (z_rom - test_rom_pt["state"])
            rel_err = float(
                np.linalg.norm(diff_w) / np.linalg.norm(np.sqrt(grid.w_diag) * test_rom_pt["state"]) * 100.0
            )
            rom_bench[r][f"{mode}_err"].append(rel_err)
            rom_bench[r][f"{mode}_ms"].append(t_ms)

    summary = {
        "n_dof": int(grid.n_dof),
        "fom_mean_ms": fom_mean_ms,
        "subsonic_pod_rank1_energy_pct": float(cum_sub_w[0] * 100.0),
        "spod_mean_err_pct_r6": float(np.mean(spod_errs)),
        "linear_pod_mean_err_pct_r6": float(np.mean(lin_errs)),
        "qdeim_n_sensors": int(len(qdeim_idx)),
        "sample_transonic_shock": {
            "mach": 0.75,
            "alpha_deg": 1.25,
            "CL": float(test_rom_pt["CL"]),
            "CD_wave_cts": float(test_rom_pt["CD_wave_cts"]),
            "x_shock": float(test_rom_pt["x_shock"]),
            "res_inf": float(test_rom_pt["res_inf"]),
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
        plot_rom_projection_benchmark(r_sweep, rom_bench, fom_mean_ms, len(qdeim_idx), fig_dir)

    print(
        f"Summary: subsonic rank-1 energy={summary['subsonic_pod_rank1_energy_pct']:.2f}% | "
        f"sPOD err={summary['spod_mean_err_pct_r6']:.2f}% vs linPOD={summary['linear_pod_mean_err_pct_r6']:.2f}% | "
        f"QDEIM sensors={summary['qdeim_n_sensors']}"
    )
    print(f"Saved summary -> {json_path}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="NACA 0012 Nonlinear TSP PDE, Shifted-POD & QDEIM Hyper-Reduction Benchmark"
    )
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    parser.add_argument("--no-figures", action="store_true")
    args = parser.parse_args()
    run_benchmark(args.output_dir, no_figures=args.no_figures)


if __name__ == "__main__":
    main()
