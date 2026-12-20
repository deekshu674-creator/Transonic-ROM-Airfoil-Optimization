"""Self-contained publication-quality Matplotlib plotting routines for transonic ROM benchmarks."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np

from .grid import DEFAULT_GRID, TSPGrid, airfoil_geometry

PALETTE: dict[str, str] = {
    "blue": "#004488",
    "red": "#BB5566",
    "green": "#009988",
    "orange": "#EE7733",
    "purple": "#AA3377",
    "cyan": "#33BBEE",
    "gray": "#555555",
}


def apply_publication_style() -> None:
    """Configure deterministic, clean academic vector/raster Matplotlib rcParams."""
    plt.rcParams.update({
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif", "STIXGeneral"],
        "mathtext.fontset": "stix",
        "axes.labelsize": 8.5,
        "axes.titlesize": 9.0,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "legend.fontsize": 6.2,
        "axes.grid": True,
        "grid.alpha": 0.28,
        "grid.linestyle": "--",
        "axes.spines.top": True,
        "axes.spines.right": True,
    })


def save_figure(fig: plt.Figure, out_dir: Path, stem: str, dpi: int = 300) -> Path:
    """Save figure as high-resolution PNG and close cleanly."""
    out_dir.mkdir(parents=True, exist_ok=True)
    png_path = out_dir / f"{stem}.png"
    fig.savefig(png_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return png_path


def plot_grid_and_qdeim_sensors(
    qdeim_idx: np.ndarray,
    out_dir: Path,
    grid: TSPGrid = DEFAULT_GRID,
) -> Path:
    """Render stretched TSP grid, NACA 0012 slit, QDEIM magic sensors, and TRPOD loop schematic."""
    apply_publication_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.95), gridspec_kw={"width_ratios": [1.0, 1.25]})

    yu_b, yl_b, _, _, _ = airfoil_geometry(grid.x_chord)
    for xv in grid.x_grid[::2]:
        if -0.45 <= xv <= 1.45:
            ax1.axvline(xv, color="#D5DBDB", lw=0.45, zorder=1)
    for yv in grid.y_grid:
        if -0.55 <= yv <= 0.55:
            ax1.axhline(yv, color="#D5DBDB", lw=0.45, zorder=1)
    ax1.fill_between(grid.x_chord, yl_b, yu_b, color="#2C3E50", zorder=4, label="NACA 0012 Foil")

    q_phi = qdeim_idx[qdeim_idx < grid.n_phi]
    qi, qj = np.unravel_index(q_phi, (grid.nx, grid.ny))
    qx, qy = grid.x_grid[qi], grid.y_grid[qj]
    in_box = (qx >= -0.42) & (qx <= 1.42) & (np.abs(qy) <= 0.52)
    ax1.scatter(
        qx[in_box],
        qy[in_box],
        s=15,
        c=PALETTE["red"],
        edgecolors="black",
        linewidths=0.4,
        zorder=5,
        label=f"QDEIM Sensors ($m={len(qdeim_idx)}$)",
    )
    ax1.set_xlim(-0.42, 1.42)
    ax1.set_ylim(-0.52, 0.52)
    ax1.set_xlabel("Chordwise Coordinate $x/c$")
    ax1.set_ylabel("Normal Coordinate $y/c$")
    ax1.set_title("(a) Stretched TSP Grid & QDEIM Sensors", fontweight="bold")
    ax1.legend(loc="upper right", fontsize=6.0)

    ax2.set_xlim(0.0, 1.07)
    ax2.set_ylim(-0.04, 1.0)
    ax2.axis("off")
    ax2.set_title("(b) Adaptive TRPOD-ROM Optimization Loop", fontweight="bold")
    boxes = [
        (0.45, 0.88, 0.84, 0.13, "1. Initial Murman-Cole FOM Snapshots $\\mathbf{Z}_0 \\in \\mathbb{R}^{N \\times M_0}$", "#EBF5FB"),
        (0.45, 0.67, 0.84, 0.13, "2. Cell-Weighted POD $\\boldsymbol{\\Phi}_r$ ($\\boldsymbol{\\Phi}_r^\\mathsf{T} \\mathbf{W} \\boldsymbol{\\Phi}_r = \\mathbf{I}_r$) & QDEIM $\\mathbf{P}$", "#E8F8F5"),
        (0.45, 0.46, 0.84, 0.13, "3. Trust-Region Subproblem $\\min_{\\|\\mathbf{s}\\| \\leq \\Delta_k} m_k(\\mathbf{x}_k + \\mathbf{s})$ (ROM)", "#FEF9E7"),
        (0.45, 0.25, 0.84, 0.13, "4. Exact FOM Verification $\\rho_k = \\Delta J_{\\mathrm{FOM}} / \\Delta m_k$ & Radius $\\Delta_{k+1}$", "#FDEDEC"),
        (0.45, 0.05, 0.82, 0.11, "5. Basis Enrichment $\\mathbf{Z}_{k+1} \\leftarrow [\\mathbf{Z}_k, \\mathbf{z}_{\\mathrm{FOM}}]$ Until $\\|\\mathbf{s}_k\\| < \\varepsilon$", "#EAFAF1"),
    ]
    for cx, cy, bw, bh, tx, fc in boxes:
        ax2.add_patch(
            FancyBboxPatch(
                (cx - bw / 2, cy - bh / 2),
                bw,
                bh,
                boxstyle="round,pad=0.012",
                facecolor=fc,
                edgecolor="#2C3E50",
                lw=0.85,
            )
        )
        ax2.text(cx, cy, tx, ha="center", va="center", fontsize=5.8, fontweight="bold")
    for yt, yb in [(0.81, 0.74), (0.60, 0.53), (0.39, 0.32), (0.18, 0.11)]:
        ax2.annotate("", xy=(0.45, yb), xytext=(0.45, yt), arrowprops=dict(arrowstyle="->", lw=0.85))
    ax2.plot([0.87, 0.94, 0.94, 0.87], [0.05, 0.05, 0.67, 0.67], color=PALETTE["blue"], lw=0.95)
    ax2.annotate("", xy=(0.87, 0.67), xytext=(0.93, 0.67), arrowprops=dict(arrowstyle="->", lw=0.95, color=PALETTE["blue"]))
    ax2.text(0.995, 0.36, "Enrich SVD", rotation=90, ha="center", va="center", fontsize=5.8, color=PALETTE["blue"], fontweight="bold")

    plt.tight_layout(pad=0.55)
    return save_figure(fig, out_dir, "fig01_grid_qdeim_and_trpod_architecture")


def plot_pod_spectral_decay(
    eig_sub_w: np.ndarray,
    cum_sub_w: np.ndarray,
    eig_spod: np.ndarray,
    cum_spod: np.ndarray,
    eig_cp_lin: np.ndarray,
    cum_cp_lin: np.ndarray,
    eig_tr: np.ndarray,
    out_dir: Path,
) -> Path:
    """Plot Kolmogorov n-width eigenvalue decay and cumulative captured energy."""
    apply_publication_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.95))
    n_m = min(20, len(eig_sub_w), len(eig_spod), len(eig_cp_lin), len(eig_tr))
    k_modes = np.arange(1, n_m + 1)

    ax1.semilogy(k_modes, eig_sub_w[:n_m] / eig_sub_w[0], "-o", color=PALETTE["green"], lw=1.8, ms=3.8, label="Subsonic Smooth ($M_\\infty \\in [0.10, 0.50]$)")
    ax1.semilogy(k_modes, eig_spod[:n_m] / eig_spod[0], "--s", color=PALETTE["blue"], lw=1.8, ms=3.8, label="Transonic Shock-Aligned sPOD ($C_p$)")
    ax1.semilogy(k_modes, eig_cp_lin[:n_m] / eig_cp_lin[0], "-.^", color=PALETTE["red"], lw=1.8, ms=3.8, label="Transonic Standard Linear POD ($C_p$)")
    ax1.semilogy(k_modes, eig_tr[:n_m] / eig_tr[0], ":d", color=PALETTE["purple"], lw=1.5, ms=3.5, label="Transonic Full-Field $\\mathbf{W}$-POD ($\\phi$)")
    ax1.set_ylim(1e-10, 2.0)
    ax1.set_xlabel("POD Mode Index $i$")
    ax1.set_ylabel("Normalized Eigenvalue $\\lambda_i / \\lambda_1$")
    ax1.set_title("(a) Kolmogorov $n$-Width Spectral Decay", fontweight="bold")
    ax1.legend(loc="lower left", fontsize=5.9)

    n_c = min(16, n_m)
    ax2.plot(k_modes[:n_c], 100.0 * cum_sub_w[:n_c], "-o", color=PALETTE["green"], lw=1.8, ms=3.8, label="Subsonic Smooth $\\mathbf{W}$-POD")
    ax2.plot(k_modes[:n_c], 100.0 * cum_spod[:n_c], "--s", color=PALETTE["blue"], lw=1.8, ms=3.8, label="Transonic Shock-Aligned sPOD")
    ax2.plot(k_modes[:n_c], 100.0 * cum_cp_lin[:n_c], "-.^", color=PALETTE["red"], lw=1.8, ms=3.8, label="Transonic Standard Linear POD")
    ax2.axhline(99.9, color="gray", ls=":", lw=1.0, label="99.9% Energy Threshold")
    ax2.set_ylim(88.0, 100.2)
    ax2.set_xlabel("Retained Basis Dimension $r$")
    ax2.set_ylabel("Cumulative Captured Energy $E_r$ (%)")
    ax2.set_title("(b) Cumulative Modal Energy $E_r$", fontweight="bold")
    ax2.legend(loc="lower right", fontsize=6.0)

    plt.tight_layout(pad=0.55)
    return save_figure(fig, out_dir, "fig02_pod_spectral_decay_and_kolmogorov_barrier")


def plot_shock_reconstruction_and_modes(
    detail_profiles: dict,
    u_lin: np.ndarray,
    u_spod: np.ndarray,
    out_dir: Path,
    grid: TSPGrid = DEFAULT_GRID,
) -> Path:
    """Plot transonic Cp shock reconstruction (Linear POD Gibbs oscillations vs sPOD) and modes."""
    apply_publication_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.95))
    dp = detail_profiles
    xc = grid.x_chord

    ax1.plot(xc, dp["cp_fom_u"], "-", color="black", lw=2.0, label="Converged Murman-Cole FOM ($u$)")
    ax1.plot(xc, dp["cp_fom_l"], "-", color="#7F8C8D", lw=1.2, label="Converged Murman-Cole FOM ($l$)")
    ax1.plot(xc, dp["cp_lin_r5"], "--", color=PALETTE["red"], lw=1.6, label="Standard Linear POD ($r=5$, Gibbs)")
    ax1.plot(xc, dp["cp_spod_r5"], "-.", color=PALETTE["blue"], lw=1.8, label="Shock-Aligned sPOD ($r=5$)")
    ax1.axhline(dp["cp_crit"], color=PALETTE["orange"], ls=":", lw=1.1, label=f"Sonic $C_p^* = {dp['cp_crit']:.2f}$")
    ax1.invert_yaxis()
    ax1.set_xlabel("Chordwise Station $x/c$")
    ax1.set_ylabel("Surface Pressure Coefficient $C_p$")
    ax1.set_title(f"(a) Out-of-Sample Shock ($M={dp['M']:.3f},\\,\\alpha={dp['alpha']:.2f}^\\circ$)", fontweight="bold")
    ax1.legend(loc="lower right", fontsize=5.8)

    for m_idx, col, ls in [(0, PALETTE["blue"], "-"), (1, PALETTE["red"], "--"), (2, PALETTE["green"], "-.")]:
        ax2.plot(xc, u_lin[:, m_idx], ls=ls, color=col, lw=1.5, alpha=0.85, label=f"Linear POD Mode $\\psi_{m_idx + 1}(x)$")
    ax2.plot(xc, u_spod[:, 1], ":", color="black", lw=1.6, label="Registered sPOD Mode $\\tilde{\\psi}_2(\\xi)$")
    ax2.set_xlabel("Chordwise / Reference Coordinate $x/c,\\,\\xi$")
    ax2.set_ylabel("Normalized Modal Amplitude")
    ax2.set_title("(b) Localized Shock Derivative Modes", fontweight="bold")
    ax2.legend(loc="upper right", fontsize=5.9)

    plt.tight_layout(pad=0.55)
    return save_figure(fig, out_dir, "fig03_shock_gibbs_vs_shifted_pod_modes")


def plot_rom_projection_benchmark(
    r_sweep: Sequence[int],
    rom_bench: dict[int, dict[str, list[float]]],
    fom_mean_ms: float,
    m_qdeim: int,
    out_dir: Path,
) -> Path:
    """Plot Galerkin vs Gauss-Newton LSPG vs QDEIM-LSPG vs sPOD-RBF accuracy and runtime."""
    apply_publication_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.95))

    gal_err = [float(np.mean(rom_bench[r]["gal_cp_rmse"])) for r in r_sweep]
    lspg_err = [float(np.mean(rom_bench[r]["lspg_cp_rmse"])) for r in r_sweep]
    qdeim_err = [float(np.mean(rom_bench[r]["qdeim_cp_rmse"])) for r in r_sweep]
    spod_err = [float(np.mean(rom_bench[r]["sPOD_cp_rmse"])) for r in r_sweep]

    ax1.semilogy(r_sweep, gal_err, "-^", color=PALETTE["red"], lw=1.8, ms=4.5, label="Standard Galerkin POD ($\\boldsymbol{\\Phi}^\\mathsf{T}\\mathbf{W}\\mathbf{R}=0$)")
    ax1.semilogy(r_sweep, lspg_err, "-o", color=PALETTE["blue"], lw=1.9, ms=4.5, label="Gauss-Newton LSPG ($\\min \\|\\mathbf{W}^{1/2}\\mathbf{R}\\|_2$)")
    ax1.semilogy(r_sweep, qdeim_err, "--s", color=PALETTE["green"], lw=1.7, ms=4.2, label=f"QDEIM Hyper-LSPG ($m={m_qdeim}$)")
    ax1.semilogy(r_sweep, spod_err, "-.D", color=PALETTE["purple"], lw=1.7, ms=4.0, label="Non-Intrusive sPOD-RBF")
    ax1.set_xticks(list(r_sweep))
    ax1.set_xlabel("Reduced Basis Dimension $r$")
    ax1.set_ylabel("Mean Out-of-Sample $C_p$ RMSE")
    ax1.set_title("(a) Projection Stability Across Rank $r$", fontweight="bold")
    ax1.legend(loc="upper right", fontsize=5.8)

    r_ref = 8 if 8 in rom_bench else list(r_sweep)[len(r_sweep) // 2]
    methods_b = ["Murman-Cole\nFOM", f"Galerkin\n($r={r_ref}$)", f"Full LSPG\n($r={r_ref}$)", f"QDEIM-LSPG\n($r={r_ref},\\,m={m_qdeim}$)"]
    times_b = [
        fom_mean_ms,
        float(np.mean(rom_bench[r_ref]["gal_time_ms"])),
        float(np.mean(rom_bench[r_ref]["lspg_time_ms"])),
        float(np.mean(rom_bench[r_ref]["qdeim_time_ms"])),
    ]
    cl_errs_b = [
        0.0,
        float(np.mean(rom_bench[r_ref]["gal_cl_err"])),
        float(np.mean(rom_bench[r_ref]["lspg_cl_err"])),
        float(np.mean(rom_bench[r_ref]["qdeim_cl_err"])),
    ]
    x_b = np.arange(len(methods_b))
    ax2_r = ax2.twinx()
    ax2.bar(x_b - 0.17, times_b, width=0.32, color=PALETTE["blue"], edgecolor="black", lw=0.6, label="Online Solve Time (ms)")
    ax2_r.bar(x_b + 0.17, cl_errs_b, width=0.32, color=PALETTE["orange"], edgecolor="black", lw=0.6, label="Mean $|\\Delta C_L|/C_L$ (%)")
    ax2.set_yscale("log")
    ax2.set_ylim(0.5, max(times_b) * 4.5)
    ax2_r.set_ylim(0.0, max(max(cl_errs_b) * 1.35, 0.5))
    ax2_r.grid(False)
    ax2.set_xticks(x_b)
    ax2.set_xticklabels(methods_b, fontsize=6.3)
    ax2.set_ylabel("Online Evaluation Wall Time (ms)", color=PALETTE["blue"])
    ax2_r.set_ylabel("Out-of-Sample Lift Error (%)", color=PALETTE["orange"])
    ax2.set_title(f"(b) Speedup vs. $C_L$ Accuracy ($r={r_ref}$)", fontweight="bold")
    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=5.8)

    plt.tight_layout(pad=0.55)
    return save_figure(fig, out_dir, "fig04_galerkin_vs_lspg_qdeim_benchmark")


def plot_trpod_optimization_results(
    trpod_res: dict,
    polar_data: dict,
    out_dir: Path,
    grid: TSPGrid = DEFAULT_GRID,
) -> tuple[Path, Path, Path]:
    """Render Figures 5, 6, and 7 for TRPOD shock weakening, convergence, and 2D field contours."""
    apply_publication_style()
    base_sol = trpod_res["baseline_sol"]
    opt_sol = trpod_res["opt_sol"]
    m_opt = trpod_res["mach_opt"]
    cl_target = trpod_res["cl_target"]
    xc = grid.x_chord

    # Figure 5: Shock weakening Cp & Wave-Drag Polar
    fig5, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.95))
    ax1.plot(xc, base_sol["cp_u"], "-", color=PALETTE["red"], lw=1.9, label=f"Baseline NACA 0012 ($C_{{D,w}}={base_sol['CD_wave_cts']:.2f}$ cts)")
    ax1.plot(xc, base_sol["cp_l"], "--", color=PALETTE["red"], lw=1.1, alpha=0.7)
    ax1.plot(xc, opt_sol["cp_u"], "-", color=PALETTE["blue"], lw=1.9, label=f"TRPOD Optimized ($C_{{D,w}}={opt_sol['CD_wave_cts']:.2f}$ cts)")
    ax1.plot(xc, opt_sol["cp_l"], "--", color=PALETTE["blue"], lw=1.1, alpha=0.7)
    ax1.axhline(base_sol["cp_crit"], color="gray", ls=":", lw=1.0, label=f"Sonic $C_p^* = {base_sol['cp_crit']:.2f}$")
    ax1.invert_yaxis()
    ax1.set_xlabel("Chordwise Station $x/c$")
    ax1.set_ylabel("Surface Pressure Coefficient $C_p$")
    ax1.set_title(f"(a) Shock Weakening ($M={m_opt},\\,C_L={cl_target:.2f}$)", fontweight="bold")
    ax1.legend(loc="lower right", fontsize=5.8)

    ax2.plot(polar_data["base_cl"], polar_data["base_cdw"], "-o", color=PALETTE["red"], lw=1.8, ms=4.0, label="Baseline NACA 0012 (FOM)")
    ax2.plot(polar_data["opt_cl"], polar_data["opt_cdw"], "-s", color=PALETTE["blue"], lw=1.8, ms=4.2, label="Optimized Supercritical (FOM)")
    ax2.plot(polar_data["rom_cl"], polar_data["rom_cdw"], "--^", color=PALETTE["green"], lw=1.5, ms=4.0, label="Enriched POD-Galerkin ROM ($r=10$)")
    ax2.axvline(cl_target, color="gray", ls=":", lw=1.0, label=f"Design $C_{{L,\\mathrm{{target}}}} = {cl_target:.2f}$")
    ax2.set_xlabel("Lift Coefficient $C_L$")
    ax2.set_ylabel("Transonic Wave Drag $C_{D,w}$ (counts)")
    ax2.set_title(f"(b) Transonic Wave-Drag Polar ($M={m_opt}$)", fontweight="bold")
    ax2.legend(loc="upper left", fontsize=5.9)
    plt.tight_layout(pad=0.55)
    p5 = save_figure(fig5, out_dir, "fig05_trpod_shock_weakening_and_drag_polar")

    # Figure 6: TRPOD convergence history & FOM query efficiency
    fig6, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.95))
    hist = trpod_res["history"]
    it_tr = [h["iter"] for h in hist]
    cdw_tr = [h["CDw_cts"] for h in hist]
    del_tr = [h["Delta"] for h in hist]
    fom_cnt_tr = [h["fom_evals"] for h in hist]

    ax1.plot(it_tr, cdw_tr, "-o", color=PALETTE["blue"], lw=1.9, ms=4.5, label="Accepted FOM $C_{D,w}$ (counts)")
    ax1_r = ax1.twinx()
    ax1_r.step(it_tr, del_tr, where="post", color=PALETTE["red"], ls="--", lw=1.5, label="Trust Radius $\\Delta_k$")
    ax1_r.grid(False)
    ax1.set_xlabel("TRPOD Outer Iteration $k$")
    ax1.set_ylabel("Wave Drag $C_{D,w}$ (counts)", color=PALETTE["blue"])
    ax1_r.set_ylabel("Normalized Trust Radius $\\Delta_k$", color=PALETTE["red"])
    ax1.set_title("(a) TRPOD Wave-Drag & Radius History", fontweight="bold")
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax1_r.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=6.0)

    ax2.plot(
        fom_cnt_tr,
        [h["J_fom"] for h in hist],
        "-s",
        color=PALETTE["blue"],
        lw=1.9,
        ms=4.5,
        label=f"Adaptive TRPOD ({trpod_res['n_fom_trpod']} FOM solves)",
    )
    if trpod_res["direct_fom"] is not None:
        d_hist = trpod_res["direct_fom"]["history_obj"]
        fom_dir_x = np.arange(1, len(d_hist) + 1)
        best_dir = np.minimum.accumulate(d_hist)
        ax2.plot(
            fom_dir_x,
            best_dir,
            "--",
            color=PALETTE["red"],
            lw=1.6,
            label=f"Direct FOM L-BFGS-B ({trpod_res['direct_fom']['fom_evals']} FOM solves)",
        )
    ax2.set_xlabel("Cumulative High-Fidelity FOM PDE Evaluations")
    ax2.set_ylabel("Augmented Objective $J_{\\mathrm{pen}}(\\mathbf{x})$")
    ax2.set_title("(b) FOM Query Efficiency Benchmark", fontweight="bold")
    ax2.legend(loc="upper right", fontsize=6.0)
    plt.tight_layout(pad=0.55)
    p6 = save_figure(fig6, out_dir, "fig06_trpod_convergence_and_fom_efficiency")

    # Figure 7: 2D Transonic Field Cp Contours & Supersonic Pocket Elimination
    fig7, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.85), sharey=True)
    x_mask_2d = (grid.x_grid >= -0.25) & (grid.x_grid <= 1.25)
    y_mask_2d = (grid.y_grid >= -0.02) & (grid.y_grid <= 0.85)
    xg_p, yg_p = np.meshgrid(grid.x_grid[x_mask_2d], grid.y_grid[y_mask_2d], indexing="ij")
    cp_b_2d = base_sol["cp_field"][np.ix_(x_mask_2d, y_mask_2d)]
    cp_o_2d = opt_sol["cp_field"][np.ix_(x_mask_2d, y_mask_2d)]
    vmin_cp, vmax_cp = -1.12, 0.45
    levels_cp = np.linspace(vmin_cp, vmax_cp, 22)

    ax1.contourf(xg_p, yg_p, np.clip(cp_b_2d, vmin_cp, vmax_cp), levels=levels_cp, cmap="RdBu_r")
    ax1.contour(xg_p, yg_p, cp_b_2d, levels=[base_sol["cp_crit"]], colors="black", linewidths=1.5, linestyles="--")
    yu0, _, _, _, _ = airfoil_geometry(xc, [0.0, 0.0, 0.0, 0.0])
    ax1.fill_between(xc, 0.0, yu0, color="#2C3E50", zorder=5)
    ax1.set_xlabel("Chordwise Coordinate $x/c$")
    ax1.set_ylabel("Upper Field Height $y/c$")
    ax1.set_title(f"(a) Baseline NACA 0012 ($C_{{D,w}}={base_sol['CD_wave_cts']:.2f}$ cts)", fontweight="bold")
    ax1.text(
        0.28,
        0.25,
        "Sonic Pocket\n$C_p < C_p^*$",
        fontsize=6.2,
        fontweight="bold",
        color="white",
        bbox=dict(boxstyle="round,pad=0.12", fc="#C0392B", ec="none", alpha=0.82),
    )

    cf2 = ax2.contourf(xg_p, yg_p, np.clip(cp_o_2d, vmin_cp, vmax_cp), levels=levels_cp, cmap="RdBu_r")
    ax2.contour(xg_p, yg_p, cp_o_2d, levels=[opt_sol["cp_crit"]], colors="black", linewidths=1.5, linestyles="--")
    yu_opt, _, _, _, _ = airfoil_geometry(xc, trpod_res["x_opt"][:4].tolist())
    ax2.fill_between(xc, 0.0, yu_opt, color="#2C3E50", zorder=5)
    ax2.set_xlabel("Chordwise Coordinate $x/c$")
    ax2.set_title(f"(b) TRPOD Supercritical ($C_{{D,w}}={opt_sol['CD_wave_cts']:.2f}$ cts)", fontweight="bold")

    cbar = fig7.colorbar(cf2, ax=[ax1, ax2], pad=0.02, fraction=0.035)
    cbar.set_label("Pressure Coefficient $C_p(x,y)$", fontsize=7.5)
    cbar.ax.tick_params(labelsize=6.5)
    p7 = save_figure(fig7, out_dir, "fig07_transonic_field_sonic_pocket_comparison")

    return p5, p6, p7
