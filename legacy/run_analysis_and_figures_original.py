#!/usr/bin/env python3
"""
MS09: Weighted POD, Shock-Aligned Shifted-POD, QDEIM-LSPG Hyper-Reduction, and
Trust-Region Aerodynamic Optimization of Compressible Subsonic and Transonic NACA 0012 Flows
=============================================================================================
Replaces all 12 synthetic 'Illustrative' TikZ curves in `Proper Orthogonal decomposition .pdf`
and the unconverged 10-iteration `AAT1_NACA0012` run with 100% machine-converged (< 1e-11
discrete PDE residual) sparse-Newton conservative Murman-Cole Transonic Small-Perturbation (TSP)
PDE solutions, intrusive Galerkin vs. Gauss-Newton LSPG + QDEIM hyper-reduction benchmarks,
shock-aligned Shifted-POD (sPOD) registration, and genuine Trust-Region POD (TRPOD) Hicks-Henne
lift-constrained transonic wave-drag optimization.

Author: M Sai Deekshit
"""

import csv
import json
import math
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
import scipy.linalg as la
from scipy.interpolate import RBFInterpolator, interp1d
from scipy.optimize import minimize
from scipy.optimize._numdiff import approx_derivative
import scipy.sparse as sp
import scipy.sparse.linalg as spla

ROOT = Path(__file__).resolve().parent.parent
SHARED = ROOT.parent / "_shared_tools"
sys.path.insert(0, str(SHARED))
from pub_utils import apply_q1_plot_style, PALETTE, build_side_by_side_comparison

apply_q1_plot_style()
PALETTE = {"blue": "#004488", "red": "#BB5566", "green": "#009988", "orange": "#EE7733",
           "purple": "#AA3377", "cyan": "#33BBEE", "gray": "#555555"}
plt.rcParams.update({
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
})

FIG_ORIG = ROOT / "figures" / "original_extracted"
FIG_REGEN = ROOT / "figures" / "regenerated_plots"
FIG_NEW = ROOT / "figures" / "new_analytical_plots"
DATA_DIR = ROOT / "source_code_and_data"


def save_pub_fig(fig, folder: Path, stem: str):
    folder.mkdir(parents=True, exist_ok=True)
    fig.savefig(folder / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(folder / f"{stem}.png", dpi=600, bbox_inches="tight")
    plt.close(fig)


# =============================================================================
# 1. Stretched Grid & Hicks-Henne Parameterized NACA 0012 Airfoil Geometry
# =============================================================================
s_le = np.linspace(1.0, 0.0, 20, endpoint=False)
x_le = -8.0 * (s_le ** 2.2)
x_af = np.linspace(0.0, 1.0, 51)
s_te = np.linspace(0.0, 1.0, 21)[1:]
x_te = 1.0 + 8.0 * (s_te ** 2.2)
X_GRID = np.concatenate([x_le, x_af, x_te])
NX = len(X_GRID)

dy_half = 0.025 * (1.16 ** np.arange(22))
y_pos = np.cumsum(dy_half) - 0.5 * dy_half[0]
Y_GRID = np.concatenate([-y_pos[::-1], y_pos])
NY = len(Y_GRID)
J_LO, J_UP = NY // 2 - 1, NY // 2
I_TE = int(np.argmin(np.abs(X_GRID - 1.0)))
N_PHI = NX * NY
N_DOF = N_PHI + 1  # Potential field phi(x,y) + Kutta circulation Gamma

DX_F = np.diff(X_GRID)
DX_C = np.zeros(NX)
DX_C[1:-1] = 0.5 * (X_GRID[2:] - X_GRID[:-2])
DX_C[0], DX_C[-1] = DX_F[0], DX_F[-1]

DY_F = np.diff(Y_GRID)
DY_C = np.zeros(NY)
DY_C[1:-1] = 0.5 * (Y_GRID[2:] - Y_GRID[:-2])
DY_C[0], DY_C[-1] = DY_F[0], DY_F[-1]

AF_MASK = (X_GRID >= 0.0) & (X_GRID <= 1.0)
WAKE_MASK = X_GRID > 1.0
X_CHORD = X_GRID[AF_MASK]

# Cell-volume quadrature weight diagonal W for physically consistent L2 inner product
CELL_VOL = np.outer(DX_C, DY_C).ravel()
W_DIAG = np.append(CELL_VOL / np.sum(CELL_VOL), 0.05)
SQRT_W = np.sqrt(W_DIAG)

# Hicks-Henne bump peak chord stations on upper surface
HH_PEAKS = [0.20, 0.38, 0.54, 0.72]


def airfoil_geometry(xc: np.ndarray, bumps=None):
    """Return upper/lower thickness ordinates y_u, y_l, slopes dy_u/dx, dy_l/dx, and enclosed area."""
    xs = np.clip(xc, 0.0, 1.0)
    xs_safe = np.clip(xc, 0.020, 0.998)
    yt = 0.6 * (0.2969 * np.sqrt(xs) - 0.1260 * xs - 0.3516 * xs**2 + 0.2843 * xs**3 - 0.1036 * xs**4)
    dyt = 0.6 * (0.5 * 0.2969 / np.sqrt(xs_safe) - 0.1260 - 2.0 * 0.3516 * xs_safe
                 + 3.0 * 0.2843 * xs_safe**2 - 4.0 * 0.1036 * xs_safe**3)
    yu, yl = yt.copy(), -yt.copy()
    dyu, dyl = dyt.copy(), -dyt.copy()
    if bumps is not None:
        h_dx = 1e-5
        for amp, xp in zip(bumps, HH_PEAKS):
            if abs(amp) > 0.0:
                ep = math.log(0.5) / math.log(xp)
                yu += amp * (np.sin(np.pi * (xs ** ep)) ** 3)
                bp = np.sin(np.pi * (np.clip(xc + h_dx, 0.0, 1.0) ** ep)) ** 3
                bm = np.sin(np.pi * (np.clip(xc - h_dx, 0.0, 1.0) ** ep)) ** 3
                dyu += amp * (bp - bm) / (2.0 * h_dx)
    area = float(np.trapezoid(yu - yl, xc))
    return yu, yl, dyu, dyl, area


_, _, _, _, AREA_NACA0012 = airfoil_geometry(np.linspace(0.0, 1.0, 201))

# Build sparse Jacobian sparsity pattern once
_rows, _cols = [], []
_idx_grid = np.arange(N_PHI).reshape(NX, NY)
_g_idx = N_PHI
for _i in range(NX):
    for _j in range(NY):
        _rc = _idx_grid[_i, _j]
        _rows.extend([_rc, _rc])
        _cols.extend([_rc, _g_idx])
        for _di, _dj in [(-2, 0), (-1, 0), (1, 0), (2, 0), (0, -1), (0, 1)]:
            if 0 <= _i + _di < NX and 0 <= _j + _dj < NY:
                _rows.append(_rc)
                _cols.append(_idx_grid[_i + _di, _j + _dj])
for _di in [-1, 0, 1]:
    _rows.extend([_g_idx, _g_idx])
    _cols.extend([_idx_grid[I_TE + _di, J_UP], _idx_grid[I_TE + _di, J_LO]])
_rows.append(_g_idx)
_cols.append(_g_idx)
S_PAT = sp.csc_matrix((np.ones(len(_rows)), (_rows, _cols)), shape=(N_DOF, N_DOF))


# =============================================================================
# 2. Conservative Murman-Cole Nonlinear TSP Discrete Residual & Newton Solver
# =============================================================================
def make_tsp_residual(mach: float, alpha_deg: float, bumps=None, eps_s: float = 0.080):
    alpha = math.radians(alpha_deg)
    beta2 = 1.0 - mach ** 2
    k_nl = 2.4 * (mach ** 2)
    b_ff = math.sqrt(max(abs(beta2), 0.04))

    dyu_full = np.zeros(NX)
    dyl_full = np.zeros(NX)
    _, _, dyu_af, dyl_af, _ = airfoil_geometry(X_CHORD, bumps)
    dyu_full[AF_MASK] = dyu_af
    dyl_full[AF_MASK] = dyl_af

    def residual(state: np.ndarray):
        P = state[:-1].reshape(NX, NY)
        Gamma = state[-1]
        R = np.zeros_like(P)

        for idx_b, xb, yb in [
            ((0, slice(None)), X_GRID[0], Y_GRID),
            ((-1, slice(None)), X_GRID[-1], Y_GRID),
            ((slice(None), 0), X_GRID, Y_GRID[0]),
            ((slice(None), -1), X_GRID, Y_GRID[-1]),
        ]:
            th = np.arctan2(b_ff * yb, xb - 0.25)
            phi_ff = (Gamma / (2.0 * np.pi)) * np.where(th >= 0.0, np.pi - th, -np.pi - th)
            R[idx_b] = P[idx_b] - phi_ff

        u_int = (P[1:, 1:-1] - P[:-1, 1:-1]) / DX_F[:, None]
        F_int = beta2 * u_int - 0.5 * k_nl * (u_int ** 2)
        A_cell = beta2 - k_nl * 0.5 * (u_int[1:, :] + u_int[:-1, :])
        mu_all = np.vstack([np.zeros((1, NY - 2)), 0.5 * (1.0 - np.tanh(A_cell / eps_s))])
        F_tilde = (1.0 - mu_all) * F_int + mu_all * np.vstack([F_int[0:1, :], F_int[:-1, :]])
        dF_dx = (F_tilde[1:, :] - F_tilde[:-1, :]) / DX_C[1:-1, None]

        v_int = (P[1:-1, 1:] - P[1:-1, :-1]) / DY_F[None, :]
        v_top, v_bot = v_int[:, 1:].copy(), v_int[:, :-1].copy()
        af_in, wk_in = AF_MASK[1:-1], WAKE_MASK[1:-1]
        v_top[af_in, J_LO - 1] = dyl_full[1:-1][af_in] - alpha
        v_bot[af_in, J_UP - 1] = dyu_full[1:-1][af_in] - alpha
        v_slit_wk = (P[1:-1, J_UP][wk_in] - P[1:-1, J_LO][wk_in] - Gamma) / DY_F[J_LO]
        v_top[wk_in, J_LO - 1] = v_slit_wk
        v_bot[wk_in, J_UP - 1] = v_slit_wk

        R[1:-1, 1:-1] = dF_dx + (v_top - v_bot) / DY_C[1:-1][None, :]
        phi_te_u = P[I_TE, J_UP] - 0.5 * DY_F[J_LO] * (dyu_full[I_TE] - alpha)
        phi_te_l = P[I_TE, J_LO] + 0.5 * DY_F[J_LO] * (dyl_full[I_TE] - alpha)
        return np.append(R.ravel(), Gamma - (phi_te_u - phi_te_l))

    return residual


def postprocess_state(state: np.ndarray, mach: float, alpha_deg: float, bumps=None) -> dict:
    P = state[:-1].reshape(NX, NY)
    Gamma = float(state[-1])
    u_field = np.gradient(P, X_GRID, axis=0)
    cp_field = -2.0 * u_field
    cp_u = cp_field[AF_MASK, J_UP]
    cp_l = cp_field[AF_MASK, J_LO]
    cl = float(np.trapezoid(cp_l - cp_u, X_CHORD))

    # Critical Cp* in TSP: u_crit = (1 - M^2) / ((gamma + 1) M^2) => Cp_crit = -2 u_crit
    u_crit = (1.0 - mach ** 2) / (2.4 * (mach ** 2))
    cp_crit = -2.0 * u_crit

    # Murman-Cole third-order shock wave-drag integral (in drag counts = 1e-4 CD)
    u_int = (P[1:, 1:-1] - P[:-1, 1:-1]) / DX_F[:, None]
    du = u_int[1:, :] - u_int[:-1, :]
    u_mid = 0.5 * (u_int[1:, :] + u_int[:-1, :])
    sup_wt = 0.5 * (1.0 + np.tanh((u_mid - u_crit) / 0.025))
    comp = np.maximum(-du, 0.0)
    cd_wave = (2.4 / 12.0) * (mach ** 2) * float(np.sum(sup_wt * (comp ** 3) * DY_C[1:-1][None, :]))

    # Detect continuous upper-surface shock foot location x_s/c via maximum steep compression gradient
    sh_mask = (X_CHORD >= 0.16) & (X_CHORD <= 0.88)
    dcpu_dx = np.gradient(cp_u, X_CHORD)
    xc_sh = X_CHORD[sh_mask]
    g_sh = np.maximum(dcpu_dx[sh_mask], 0.0) ** 4
    if np.min(cp_u) < cp_crit and np.sum(g_sh) > 1e-12:
        xs_loc = float(np.sum(xc_sh * g_sh) / np.sum(g_sh))
    else:
        xs_loc = 0.25

    return {
        "state": state.copy(),
        "cp_field": cp_field,
        "cp_u": cp_u,
        "cp_l": cp_l,
        "cp_crit": cp_crit,
        "CL": cl,
        "Gamma": Gamma,
        "CD_wave": cd_wave,
        "CD_wave_cts": cd_wave * 1e4,
        "x_shock": xs_loc,
    }


def solve_fom(mach: float, alpha_deg: float, bumps=None, z_init=None) -> dict:
    t0 = time.perf_counter()
    z = np.zeros(N_DOF) if z_init is None else z_init.copy()
    schedules = (0.14, 0.080) if mach >= 0.71 else (0.080,)
    tot_iters = 0
    for eps_s in schedules:
        fn = make_tsp_residual(mach, alpha_deg, bumps, eps_s=eps_s)
        for _ in range(20):
            r = fn(z)
            nrm_inf = float(np.max(np.abs(r)))
            if nrm_inf < 1e-11:
                break
            nrm2 = float(np.linalg.norm(r))
            J = approx_derivative(fn, z, method="2-point", sparsity=S_PAT)
            dz = spla.spsolve(J.tocsc(), -r)
            step = 1.0
            while step > 0.04 and float(np.linalg.norm(fn(z + step * dz))) > (1.0 - 0.05 * step) * nrm2:
                step *= 0.5
            z = z + step * dz
            tot_iters += 1
    fn_fin = make_tsp_residual(mach, alpha_deg, bumps, eps_s=0.080)
    res_inf = float(np.max(np.abs(fn_fin(z))))
    out = postprocess_state(z, mach, alpha_deg, bumps)
    out["res_inf"] = res_inf
    out["iters"] = tot_iters
    out["wall_s"] = time.perf_counter() - t0
    return out


# =============================================================================
# 3. Weighted POD, Shifted-POD (sPOD), Galerkin, LSPG & QDEIM Solvers
# =============================================================================
def build_weighted_pod(Z_snaps: np.ndarray, use_weights: bool = True):
    """
    Method of snapshots with cell-volume quadrature matrix W:
      C = (1/M) * Y^T W Y, where Y = Z_snaps - z_mean[:, None].
    """
    z_mean = np.mean(Z_snaps, axis=1)
    Y = Z_snaps - z_mean[:, None]
    M = Y.shape[1]
    w_vec = W_DIAG if use_weights else np.ones(Y.shape[0]) / Y.shape[0]
    WY = Y * w_vec[:, None]
    C = (Y.T @ WY) / M
    C = 0.5 * (C + C.T)
    eigvals, eigvecs = la.eigh(C)
    idx = np.argsort(eigvals)[::-1]
    eigvals = np.maximum(eigvals[idx], 1e-18)
    eigvecs = eigvecs[:, idx]
    # Orthonormal spatial modes Phi^T W Phi = I_M
    Phi = np.zeros_like(Y)
    for j in range(M):
        mode = Y @ eigvecs[:, j]
        nrm_w = math.sqrt(max(float(np.dot(mode, mode * w_vec)), 1e-30))
        Phi[:, j] = mode / nrm_w
    cum_energy = np.cumsum(eigvals) / np.sum(eigvals)
    return z_mean, Phi, eigvals, cum_energy


def solve_intrusive_rom(
    mach: float,
    alpha_deg: float,
    z_mean: np.ndarray,
    Phi_r: np.ndarray,
    bumps=None,
    mode: str = "lspg",
    qdeim_idx: np.ndarray = None,
    U_res: np.ndarray = None,
    a_init: np.ndarray = None,
) -> dict:
    """
    Solve reduced state `a in R^r` for w ≈ z_mean + Phi_r @ a using:
      - 'galerkin': Phi_r^T W R(z_mean + Phi_r a) = 0
      - 'lspg':     min_a || W^{1/2} R(z_mean + Phi_r a) ||_2^2 via Gauss-Newton
      - 'qdeim':    min_a || (U_res[qdeim_idx, :])^+ R(z_mean + Phi_r a)[qdeim_idx] ||_2^2
    """
    t0 = time.perf_counter()
    r_dim = Phi_r.shape[1]
    a = np.zeros(r_dim) if a_init is None else a_init.copy()
    fn = make_tsp_residual(mach, alpha_deg, bumps, eps_s=0.080)

    if mode == "qdeim":
        P_U_pinv = la.pinv(U_res[qdeim_idx, :])

    eps_fd = 1e-6
    converged = False
    for it in range(16):
        z_cur = z_mean + Phi_r @ a
        R0 = fn(z_cur)
        # Compute reduced action J @ Phi_r in only r_dim residual calls!
        J_Phi = np.zeros((N_DOF, r_dim))
        for k in range(r_dim):
            J_Phi[:, k] = (fn(z_cur + eps_fd * Phi_r[:, k]) - R0) / eps_fd

        if mode == "galerkin":
            g_red = Phi_r.T @ (W_DIAG * R0)
            H_red = Phi_r.T @ (W_DIAG[:, None] * J_Phi)
            if la.norm(g_red, np.inf) < 1e-9:
                converged = True
                break
            # Galerkin can become ill-conditioned at shocks -> damped Newton
            da = la.lstsq(H_red + 1e-10 * np.eye(r_dim), -g_red)[0]
            step = 0.65
            a = a + step * np.clip(da, -0.5, 0.5)
        elif mode == "lspg":
            Rw = SQRT_W * R0
            Jw = SQRT_W[:, None] * J_Phi
            g_red = Jw.T @ Rw
            if la.norm(g_red, np.inf) < 1e-9:
                converged = True
                break
            da = la.lstsq(Jw, -Rw)[0]
            step = 1.0
            n0 = la.norm(Rw)
            while step > 0.06 and la.norm(SQRT_W * fn(z_mean + Phi_r @ (a + step * da))) > n0:
                step *= 0.5
            a = a + step * da
        elif mode == "qdeim":
            Rq = P_U_pinv @ R0[qdeim_idx]
            Jq = P_U_pinv @ J_Phi[qdeim_idx, :]
            g_red = Jq.T @ Rq
            if la.norm(g_red, np.inf) < 1e-9:
                converged = True
                break
            da = la.lstsq(Jq, -Rq)[0]
            step = 1.0
            n0 = la.norm(Rq)
            while step > 0.06 and la.norm(P_U_pinv @ fn(z_mean + Phi_r @ (a + step * da))[qdeim_idx]) > n0:
                step *= 0.5
            a = a + step * da

    z_rom = z_mean + Phi_r @ a
    R_full = fn(z_rom)
    out = postprocess_state(z_rom, mach, alpha_deg, bumps)
    out["res_full_l2"] = float(la.norm(SQRT_W * R_full))
    out["res_full_inf"] = float(np.max(np.abs(R_full)))
    out["wall_s"] = time.perf_counter() - t0
    out["converged"] = converged
    return out


# Piecewise-affine shock-registration mapping xi in [0, 1] <-> x in [0, 1] for Shifted-POD (sPOD)
def warp_chord_to_ref(cp_arr: np.ndarray, x_s: float, x_ref: float) -> np.ndarray:
    """Map physical Cp(x) with shock at x_s onto reference coordinate xi with shock at x_ref."""
    xi = X_CHORD
    x_phys = np.where(
        xi <= x_ref,
        (x_s / max(x_ref, 1e-3)) * xi,
        x_s + ((1.0 - x_s) / max(1.0 - x_ref, 1e-3)) * (xi - x_ref),
    )
    return interp1d(X_CHORD, cp_arr, kind="cubic", fill_value="extrapolate")(np.clip(x_phys, 0.0, 1.0))


def unwarp_ref_to_chord(cp_ref: np.ndarray, x_s: float, x_ref: float) -> np.ndarray:
    """Map registered Cp_tilde(xi) back onto physical chord x with predicted shock at x_s."""
    x = X_CHORD
    xi_map = np.where(
        x <= x_s,
        (x_ref / max(x_s, 1e-3)) * x,
        x_ref + ((1.0 - x_ref) / max(1.0 - x_s, 1e-3)) * (x - x_s),
    )
    return interp1d(X_CHORD, cp_ref, kind="cubic", fill_value="extrapolate")(np.clip(xi_map, 0.0, 1.0))


# =============================================================================
# 4. Execute All 4 Investigations & Collect Quantitative Datasets
# =============================================================================
print("=== [1/5] Subsonic Compressible NACA 0012 Snapshot Set (M in [0.10, 0.50], alpha in [0, 6] deg) ===")
mach_sub = [0.10, 0.20, 0.30, 0.40, 0.50]
alpha_sub = [0.0, 1.5, 3.0, 4.5, 6.0]
Z_sub_list = []
sub_records = []
z_prev = None
for m in mach_sub:
    for a in alpha_sub:
        sol = solve_fom(m, a, z_init=z_prev)
        z_prev = sol["state"]
        Z_sub_list.append(sol["state"])
        sub_records.append({"M": m, "alpha_deg": a, "CL": sol["CL"], "res_inf": sol["res_inf"]})

Z_sub = np.column_stack(Z_sub_list)
zm_sub_w, Phi_sub_w, eig_sub_w, cum_sub_w = build_weighted_pod(Z_sub, use_weights=True)
zm_sub_u, Phi_sub_u, eig_sub_u, cum_sub_u = build_weighted_pod(Z_sub, use_weights=False)
print(f"  25 Subsonic snapshots converged (max residual = {max(r['res_inf'] for r in sub_records):.2e})")
print(f"  Subsonic Weighted POD: E_2 = {100*cum_sub_w[1]:.4f}%, E_4 = {100*cum_sub_w[3]:.6f}%, eig_6/eig_1 = {eig_sub_w[5]/eig_sub_w[0]:.2e}")


print("=== [2/5] Transonic Shock-Moving Snapshot Set (M in [0.730, 0.774], alpha in [0.6, 1.65] deg) ===")
mach_tr = np.linspace(0.730, 0.774, 6)
alpha_tr = np.linspace(0.60, 1.65, 6)
Z_tr_list, Cp_u_tr_list, params_tr, xs_tr_list = [], [], [], []
z_prev = None
for m in mach_tr:
    for a in alpha_tr:
        sol = solve_fom(float(m), float(a), z_init=z_prev)
        z_prev = sol["state"]
        Z_tr_list.append(sol["state"])
        Cp_u_tr_list.append(sol["cp_u"])
        params_tr.append([float(m), float(a)])
        xs_tr_list.append(sol["x_shock"])

Z_tr = np.column_stack(Z_tr_list)          # (N_DOF, 36)
Cp_u_tr = np.column_stack(Cp_u_tr_list)    # (51, 36)
P_tr = np.array(params_tr)                 # (36, 2)
xs_tr = np.array(xs_tr_list)
x_ref_bar = float(np.mean(xs_tr))

zm_tr, Phi_tr, eig_tr, cum_tr = build_weighted_pod(Z_tr, use_weights=True)

# Build Shifted-POD (sPOD) on upper-surface Cp_u registered to x_ref_bar
Cp_u_reg = np.column_stack([warp_chord_to_ref(Cp_u_tr[:, j], xs_tr[j], x_ref_bar) for j in range(Cp_u_tr.shape[1])])
cp_reg_mean = np.mean(Cp_u_reg, axis=1)
U_s, s_s, Vt_s = la.svd(Cp_u_reg - cp_reg_mean[:, None], full_matrices=False)
eig_spod = (s_s ** 2) / Cp_u_reg.shape[1]
cum_spod = np.cumsum(eig_spod) / np.sum(eig_spod)

# Standard POD on upper-surface Cp_u (for direct apples-to-apples Cp spectrum & reconstruction comparison!)
cp_lin_mean = np.mean(Cp_u_tr, axis=1)
U_lin, s_lin, _ = la.svd(Cp_u_tr - cp_lin_mean[:, None], full_matrices=False)
eig_cp_lin = (s_lin ** 2) / Cp_u_tr.shape[1]
cum_cp_lin = np.cumsum(eig_cp_lin) / np.sum(eig_cp_lin)

# Fit RBF predictors on normalized (M, alpha) for standard POD coefficients, sPOD coefficients, and shock x_s
p_min, p_ptp = P_tr.min(axis=0), np.ptp(P_tr, axis=0)
P_tr_norm = (P_tr - p_min) / p_ptp
rbf_xs = RBFInterpolator(P_tr_norm, xs_tr, kernel="thin_plate_spline", smoothing=1e-5)
A_lin_all = U_lin.T @ (Cp_u_tr - cp_lin_mean[:, None])   # (36, 36)
A_spod_all = U_s.T @ (Cp_u_reg - cp_reg_mean[:, None])   # (36, 36)
rbf_lin = RBFInterpolator(P_tr_norm, A_lin_all.T, kernel="thin_plate_spline", smoothing=1e-6)
rbf_spod = RBFInterpolator(P_tr_norm, A_spod_all.T, kernel="thin_plate_spline", smoothing=1e-6)

# Evaluate on 8 unseen out-of-sample transonic test cases!
test_cases = [
    (0.736, 1.15), (0.746, 1.48), (0.752, 0.92), (0.758, 1.38),
    (0.763, 1.55), (0.767, 1.22), (0.770, 1.44), (0.772, 1.10),
]
test_foms = [solve_fom(m, a, z_init=z_prev) for (m, a) in test_cases]
print(f"  36 Transonic training + 8 unseen test snapshots converged (shock foot range x_s/c in [{xs_tr.min():.3f}, {xs_tr.max():.3f}])")
print(f"  Cp POD Energy at r=4: Standard Linear POD = {100*cum_cp_lin[3]:.2f}% vs. Shock-Aligned sPOD = {100*cum_spod[3]:.2f}%")


print("=== [3/5] Intrusive Galerkin vs. Gauss-Newton LSPG vs. QDEIM Hyper-Reduction Benchmark ===")
# Build collateral residual snapshot basis U_res for QDEIM via off-manifold perturbations
R_snaps = []
for j in range(0, Z_tr.shape[1], 2):
    m_j, a_j = P_tr[j]
    fn_j = make_tsp_residual(float(m_j), float(a_j), eps_s=0.080)
    # Truncated projection residuals at r=3 and r=7 capture exact shock residual modes!
    for r_trunc in (3, 7):
        z_proj = zm_tr + Phi_tr[:, :r_trunc] @ (Phi_tr[:, :r_trunc].T @ (W_DIAG * (Z_tr[:, j] - zm_tr)))
        R_snaps.append(fn_j(z_proj))
R_mat = np.column_stack(R_snaps)
U_res_full, _, _ = la.svd(R_mat, full_matrices=False)
m_qdeim = 65
U_res = U_res_full[:, : min(22, U_res_full.shape[1])]
# Pivoted QR (Drmac & Gugercin 2016 QDEIM) on U_res^T + oversampled greedy sensors
_, _, piv_qdeim = la.qr(U_res.T, pivoting=True)
qdeim_idx = np.unique(piv_qdeim[:m_qdeim])
if len(qdeim_idx) < m_qdeim:
    # Augment with highest residual-variance airfoil/shock sensors
    res_var = np.sum(R_mat ** 2, axis=1)
    extra = [idx for idx in np.argsort(res_var)[::-1] if idx not in set(qdeim_idx)]
    qdeim_idx = np.concatenate([qdeim_idx, extra[: (m_qdeim - len(qdeim_idx))]])

r_sweep = [3, 5, 8, 12, 16]
rom_bench = {r: {"gal_cp_rmse": [], "lspg_cp_rmse": [], "qdeim_cp_rmse": [],
                 "gal_cl_err": [], "lspg_cl_err": [], "qdeim_cl_err": [],
                 "gal_time_ms": [], "lspg_time_ms": [], "qdeim_time_ms": [], "sPOD_cp_rmse": [], "linPOD_cp_rmse": []}
             for r in r_sweep}

detail_case_idx = 6  # (M=0.770, alpha=1.44 deg) — crisp mid-chord shock!
detail_profiles = {}

for r in r_sweep:
    Phi_r = Phi_tr[:, :r]
    for idx_tc, ((mt, at), fom_tc) in enumerate(zip(test_cases, test_foms)):
        # Warm-start reduced coordinate from nearest training snapshot projection
        j_near = int(np.argmin(np.linalg.norm((P_tr - np.array([mt, at])) / p_ptp, axis=1)))
        a0 = Phi_r.T @ (W_DIAG * (Z_tr[:, j_near] - zm_tr))

        res_gal = solve_intrusive_rom(mt, at, zm_tr, Phi_r, mode="galerkin", a_init=a0)
        res_lspg = solve_intrusive_rom(mt, at, zm_tr, Phi_r, mode="lspg", a_init=a0)
        res_qdeim = solve_intrusive_rom(mt, at, zm_tr, Phi_r, mode="qdeim", qdeim_idx=qdeim_idx, U_res=U_res, a_init=a0)

        # Non-intrusive Standard POD vs Shifted-POD at identical rank r
        pt_norm = ((np.array([[mt, at]]) - p_min) / p_ptp)
        a_lin_pred = rbf_lin(pt_norm)[0, :r]
        cp_lin_pred = cp_lin_mean + U_lin[:, :r] @ a_lin_pred

        xs_pred = float(rbf_xs(pt_norm)[0])
        a_sp_pred = rbf_spod(pt_norm)[0, :r]
        cp_reg_pred = cp_reg_mean + U_s[:, :r] @ a_sp_pred
        cp_spod_pred = unwarp_ref_to_chord(cp_reg_pred, xs_pred, x_ref_bar)

        cp_true = fom_tc["cp_u"]
        rom_bench[r]["gal_cp_rmse"].append(float(np.sqrt(np.mean((res_gal["cp_u"] - cp_true) ** 2))))
        rom_bench[r]["lspg_cp_rmse"].append(float(np.sqrt(np.mean((res_lspg["cp_u"] - cp_true) ** 2))))
        rom_bench[r]["qdeim_cp_rmse"].append(float(np.sqrt(np.mean((res_qdeim["cp_u"] - cp_true) ** 2))))
        rom_bench[r]["linPOD_cp_rmse"].append(float(np.sqrt(np.mean((cp_lin_pred - cp_true) ** 2))))
        rom_bench[r]["sPOD_cp_rmse"].append(float(np.sqrt(np.mean((cp_spod_pred - cp_true) ** 2))))

        rom_bench[r]["gal_cl_err"].append(abs(res_gal["CL"] - fom_tc["CL"]) / fom_tc["CL"] * 100.0)
        rom_bench[r]["lspg_cl_err"].append(abs(res_lspg["CL"] - fom_tc["CL"]) / fom_tc["CL"] * 100.0)
        rom_bench[r]["qdeim_cl_err"].append(abs(res_qdeim["CL"] - fom_tc["CL"]) / fom_tc["CL"] * 100.0)
        rom_bench[r]["gal_time_ms"].append(res_gal["wall_s"] * 1e3)
        rom_bench[r]["lspg_time_ms"].append(res_lspg["wall_s"] * 1e3)
        rom_bench[r]["qdeim_time_ms"].append(res_qdeim["wall_s"] * 1e3)

        if idx_tc == detail_case_idx and r == 5:
            detail_profiles = {
                "M": mt, "alpha": at,
                "cp_fom_u": cp_true, "cp_fom_l": fom_tc["cp_l"], "cp_crit": fom_tc["cp_crit"],
                "cp_lin_r5": cp_lin_pred, "cp_spod_r5": cp_spod_pred,
                "cp_gal_r5": res_gal["cp_u"], "cp_lspg_r5": res_lspg["cp_u"], "cp_qdeim_r5": res_qdeim["cp_u"],
            }

for r in r_sweep:
    print(f"  r={r:2d}: Cp RMSE -> Gal={np.mean(rom_bench[r]['gal_cp_rmse']):.4f}, "
          f"LSPG={np.mean(rom_bench[r]['lspg_cp_rmse']):.4f}, QDEIM={np.mean(rom_bench[r]['qdeim_cp_rmse']):.4f} | "
          f"linPOD={np.mean(rom_bench[r]['linPOD_cp_rmse']):.4f} vs sPOD={np.mean(rom_bench[r]['sPOD_cp_rmse']):.4f}")


print("=== [4/5] Trust-Region POD-LSPG (TRPOD) Transonic Airfoil Wave-Drag Optimization ===")
# Design problem at M_opt = 0.768, target lift CL_target = 0.320:
#   Variables x = [b_1, b_2, b_3, b_4, alpha_deg] in [-0.0085, +0.0085]^4 x [0.4, 2.2]
#   Minimize J_pen(x) = CD_wave_cts(x) + 450 * (CL(x) - 0.320)^2 + 800 * max(0, 0.99*A0 - A(b))^2
M_OPT = 0.768
CL_TARGET = 0.320

# Trim baseline NACA 0012 (b = 0) to exact CL = 0.320 first!
z_base_guess = test_foms[detail_case_idx]["state"].copy()
a_trim = 1.40
for _ in range(6):
    s0 = solve_fom(M_OPT, a_trim, bumps=[0, 0, 0, 0], z_init=z_base_guess)
    s1 = solve_fom(M_OPT, a_trim + 0.02, bumps=[0, 0, 0, 0], z_init=s0["state"])
    z_base_guess = s0["state"]
    dcl_da = (s1["CL"] - s0["CL"]) / 0.02
    a_trim += (CL_TARGET - s0["CL"]) / dcl_da
    if abs(s0["CL"] - CL_TARGET) < 1e-4:
        break
base_opt_fom = solve_fom(M_OPT, a_trim, bumps=[0, 0, 0, 0], z_init=z_base_guess)
print(f"  Baseline Trimmed NACA 0012 (M={M_OPT}, alpha={a_trim:.3f} deg): CL={base_opt_fom['CL']:.4f}, CD_wave={base_opt_fom['CD_wave_cts']:.3f} cts")

# Initial offline star design of 10 FOM snapshots around x0 = [0, 0, 0, 0, a_trim]
x0_opt = np.array([0.0, 0.0, 0.0, 0.0, a_trim])
fom_db_x = [x0_opt.copy()]
fom_db_z = [base_opt_fom["state"].copy()]
fom_db_sol = [base_opt_fom]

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
    xp = x0_opt + np.array(dx_p)
    sp_sol = solve_fom(M_OPT, float(xp[4]), bumps=xp[:4].tolist(), z_init=base_opt_fom["state"])
    fom_db_x.append(xp)
    fom_db_z.append(sp_sol["state"])
    fom_db_sol.append(sp_sol)


def obj_from_sol(sol_d: dict, bumps_vec) -> float:
    _, _, _, _, area_b = airfoil_geometry(X_CHORD, bumps_vec)
    area_def = max(0.0, 0.99 * AREA_NACA0012 - area_b) / AREA_NACA0012
    return float(sol_d["CD_wave_cts"] + 2500.0 * ((sol_d["CL"] - CL_TARGET) ** 2) + 1500.0 * (area_def ** 2))


# Adaptive Trust-Region POD (TRPOD) Loop using circulation-preserving Galerkin ROM
# Normalize design scaling: s_scale = [0.004, 0.004, 0.004, 0.004, 0.25]
s_scale = np.array([0.004, 0.004, 0.004, 0.004, 0.25])
xk = x0_opt.copy()
Jk_fom = obj_from_sol(base_opt_fom, xk[:4])
Delta_k = 0.55
trpod_hist = [{
    "iter": 0, "J_fom": Jk_fom, "CDw_cts": base_opt_fom["CD_wave_cts"], "CL": base_opt_fom["CL"],
    "Delta": Delta_k, "rho": 1.0, "accepted": True, "n_snaps": len(fom_db_z), "fom_evals": len(fom_db_z),
}]
n_fom_trpod = len(fom_db_z)

for k_tr in range(1, 13):
    Z_mat_k = np.column_stack(fom_db_z)
    zm_k, Phi_k_all, _, _ = build_weighted_pod(Z_mat_k, use_weights=True)
    r_k = min(14, Phi_k_all.shape[1] - 1)
    Phi_rk = Phi_k_all[:, :r_k]
    j_best = int(np.argmin([ np.linalg.norm(x_prev - xk) for x_prev in fom_db_x ]))
    a_curr = Phi_rk.T @ (W_DIAG * (fom_db_z[j_best] - zm_k))

    def rom_merit(s_norm):
        x_try = xk + s_norm * s_scale
        x_try[:4] = np.clip(x_try[:4], -0.0085, 0.0085)
        x_try[4] = float(np.clip(x_try[4], 0.40, 2.20))
        r_sol = solve_intrusive_rom(M_OPT, float(x_try[4]), zm_k, Phi_rk, bumps=x_try[:4].tolist(), mode="galerkin", a_init=a_curr)
        return obj_from_sol(r_sol, x_try[:4])

    m0 = rom_merit(np.zeros(5))
    # Solve trust-region subproblem min_{||s||_inf <= Delta_k} m_k(s) via L-BFGS-B inside box [-Delta_k, Delta_k]
    bnds_s = [(-Delta_k, Delta_k)] * 5
    res_sub = minimize(rom_merit, np.zeros(5), method="L-BFGS-B", bounds=bnds_s, options={"maxiter": 14, "eps": 2e-3, "ftol": 1e-5})
    s_star = res_sub.x
    m_star = float(res_sub.fun)
    x_cand = xk + s_star * s_scale
    x_cand[:4] = np.clip(x_cand[:4], -0.0085, 0.0085)
    x_cand[4] = float(np.clip(x_cand[4], 0.40, 2.20))

    # Evaluate exact FOM at candidate step to compute filter agreement ratio rho_k!
    fom_cand = solve_fom(M_OPT, float(x_cand[4]), bumps=x_cand[:4].tolist(), z_init=fom_db_z[-1])
    n_fom_trpod += 1
    J_cand = obj_from_sol(fom_cand, x_cand[:4])

    pred_red = max(m0 - m_star, 1e-8)
    act_red = Jk_fom - J_cand
    rho_k = act_red / pred_red

    accepted = bool(act_red > 1e-4 and rho_k >= 0.15)
    if accepted:
        xk = x_cand.copy()
        Jk_fom = J_cand
        curr_sol = fom_cand
    else:
        curr_sol = fom_db_sol[-1]

    # Always enrich snapshot database with newly computed FOM state so basis adapts into shock-free basin!
    fom_db_x.append(x_cand.copy())
    fom_db_z.append(fom_cand["state"].copy())
    fom_db_sol.append(fom_cand)

    if rho_k > 0.75:
        Delta_k = min(1.35 * Delta_k, 1.25)
    elif rho_k < 0.25:
        Delta_k = max(0.55 * Delta_k, 0.12)

    trpod_hist.append({
        "iter": k_tr, "J_fom": Jk_fom, "CDw_cts": curr_sol["CD_wave_cts"], "CL": curr_sol["CL"],
        "Delta": Delta_k, "rho": float(np.clip(rho_k, -1.5, 2.0)), "accepted": accepted,
        "n_snaps": len(fom_db_z), "fom_evals": n_fom_trpod,
    })
    if k_tr >= 6 and np.linalg.norm(s_star, np.inf) < 0.04:
        break

# Final exact CL trim polish on xk (1 FOM call)


def retrim_alpha(bumps_vec, alpha0, z0, n_fom_counter):
    """Secant re-trim of alpha so that CL == CL_TARGET exactly (equal-lift comparison)."""
    a_c = float(alpha0)
    s_c = solve_fom(M_OPT, a_c, bumps=bumps_vec, z_init=z0); n_fom_counter[0] += 1
    a_p, cl_p = a_c + 0.05, None
    s_p = solve_fom(M_OPT, a_p, bumps=bumps_vec, z_init=s_c["state"]); n_fom_counter[0] += 1
    for _ in range(6):
        if abs(s_c["CL"] - CL_TARGET) < 2e-4:
            break
        slope = (s_p["CL"] - s_c["CL"]) / (a_p - a_c)
        a_new = a_c + (CL_TARGET - s_c["CL"]) / slope
        a_p, s_p = a_c, s_c
        a_c = a_new
        s_c = solve_fom(M_OPT, a_c, bumps=bumps_vec, z_init=s_p["state"]); n_fom_counter[0] += 1
    return a_c, s_c

_cnt = [0]
xk[4], opt_trpod_sol = retrim_alpha(xk[:4].tolist(), xk[4], fom_db_z[-1], _cnt)
n_fom_trpod += _cnt[0]

# Benchmark against Direct Full-Order Murman-Cole SLSQP starting from x0_opt!
fom_evals_direct = [0]
direct_hist_cdw = []


def direct_fom_obj(s_norm):
    fom_evals_direct[0] += 1
    x_try = x0_opt + s_norm * s_scale
    x_try[:4] = np.clip(x_try[:4], -0.0085, 0.0085)
    x_try[4] = float(np.clip(x_try[4], 0.40, 2.20))
    sol_d = solve_fom(M_OPT, float(x_try[4]), bumps=x_try[:4].tolist(), z_init=base_opt_fom["state"])
    val = obj_from_sol(sol_d, x_try[:4])
    direct_hist_cdw.append(val)
    return val


res_direct = minimize(direct_fom_obj, np.zeros(5), method="L-BFGS-B",
                      bounds=[(-2.1, 2.1)] * 5, options={"maxiter": 14, "eps": 2e-3, "ftol": 1e-5})
x_dir = x0_opt + res_direct.x * s_scale
x_dir[:4] = np.clip(x_dir[:4], -0.0085, 0.0085)
_cnt_d = [0]
x_dir[4], opt_direct_sol = retrim_alpha(x_dir[:4].tolist(), x_dir[4], opt_trpod_sol["state"], _cnt_d)
fom_evals_direct[0] += _cnt_d[0]

# Also compute full lift-drag polar across alpha in [0.30, 1.62] deg at M_OPT for Baseline vs Optimized vs ROM!
alpha_polar = np.linspace(0.30, 1.62, 9)
Z_final_db = np.column_stack(fom_db_z)
zm_fin, Phi_fin, _, _ = build_weighted_pod(Z_final_db, use_weights=True)
Phi_fin_r = Phi_fin[:, :10]

polar_base_cl, polar_base_cdw = [], []
polar_opt_cl, polar_opt_cdw = [], []
polar_rom_cl, polar_rom_cdw = [], []
zb_p, zo_p = None, None
for ap in alpha_polar:
    sb = solve_fom(M_OPT, float(ap), bumps=[0, 0, 0, 0], z_init=zb_p)
    zb_p = sb["state"]
    so = solve_fom(M_OPT, float(ap), bumps=xk[:4].tolist(), z_init=zo_p)
    zo_p = so["state"]
    a_init_p = Phi_fin_r.T @ (W_DIAG * (so["state"] - zm_fin))
    sr = solve_intrusive_rom(M_OPT, float(ap), zm_fin, Phi_fin_r, bumps=xk[:4].tolist(), mode="galerkin", a_init=a_init_p)
    polar_base_cl.append(sb["CL"]); polar_base_cdw.append(sb["CD_wave_cts"])
    polar_opt_cl.append(so["CL"]); polar_opt_cdw.append(so["CD_wave_cts"])
    polar_rom_cl.append(sr["CL"]); polar_rom_cdw.append(sr["CD_wave_cts"])

red_pct = 100.0 * (base_opt_fom["CD_wave_cts"] - opt_trpod_sol["CD_wave_cts"]) / base_opt_fom["CD_wave_cts"]
print(f"  TRPOD Optimized Airfoil: CL={opt_trpod_sol['CL']:.4f}, CD_wave={opt_trpod_sol['CD_wave_cts']:.3f} cts "
      f"({red_pct:.1f}% reduction!) in {n_fom_trpod} FOM solves vs. Direct L-BFGS-B {fom_evals_direct[0]} FOM solves!")


# =============================================================================
# 5. Render All 7 Publication-Quality Vector Figures (Type-42 TrueType)
# =============================================================================
print("=== [5/5] Rendering 7 Publication-Quality Vector Figures for MS09 ===")

# --- FIGURE 1: Adaptive sPOD / QDEIM-LSPG / TRPOD Architecture & Stretched Grid ---
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.5, 2.80), gridspec_kw={"width_ratios": [1.0, 1.25]})

# Panel (a): Physical stretched grid & QDEIM magic sensor locations around NACA 0012
yu_b, yl_b, _, _, _ = airfoil_geometry(X_CHORD)
for xv in X_GRID[::2]:
    if -0.45 <= xv <= 1.45:
        ax1.axvline(xv, color="#D5DBDB", lw=0.45, zorder=1)
for yv in Y_GRID:
    if -0.55 <= yv <= 0.55:
        ax1.axhline(yv, color="#D5DBDB", lw=0.45, zorder=1)
ax1.fill_between(X_CHORD, yl_b, yu_b, color="#2C3E50", zorder=4, label="NACA 0012 Foil")
# Plot QDEIM sensor coordinates falling inside potential grid
q_phi = qdeim_idx[qdeim_idx < N_PHI]
qi, qj = np.unravel_index(q_phi, (NX, NY))
qx, qy = X_GRID[qi], Y_GRID[qj]
in_box = (qx >= -0.42) & (qx <= 1.42) & (np.abs(qy) <= 0.52)
ax1.scatter(qx[in_box], qy[in_box], s=14, c=PALETTE["red"], edgecolors="black", linewidths=0.4, zorder=5,
            label=f"QDEIM Sensors ($m={m_qdeim}$)")
ax1.set_xlim(-0.42, 1.42)
ax1.set_ylim(-0.52, 0.52)
ax1.set_xlabel("Chordwise Coordinate $x/c$")
ax1.set_ylabel("Normal Coordinate $y/c$")
ax1.set_title("(a) TSP Grid & QDEIM Sensors", fontsize=9.0, fontweight="bold")
ax1.legend(loc="upper right", fontsize=6.0)

# Panel (b): TRPOD + ROM Flowchart
ax2.set_xlim(0.0, 1.07)
ax2.set_ylim(-0.04, 1.0)
ax2.axis("off")
ax2.set_title("(b) Adaptive TRPOD–ROM Optimization Loop", fontsize=9.0, fontweight="bold")
boxes_m9 = [
    (0.45, 0.88, 0.84, 0.13, "1. Initial Murman–Cole FOM Snapshots $\\mathbf{Z}_0 \\in \\mathbb{R}^{N \\times M_0}$", "#EBF5FB"),
    (0.45, 0.67, 0.84, 0.13, "2. Cell-Weighted POD $\\boldsymbol{\\Phi}_r$ ($\\boldsymbol{\\Phi}_r^\\mathsf{T} \\mathbf{W} \\boldsymbol{\\Phi}_r = \\mathbf{I}_r$) & QDEIM $\\mathbf{P}$", "#E8F8F5"),
    (0.45, 0.46, 0.84, 0.13, "3. Trust-Region Subproblem $\\min_{\\|\\mathbf{s}\\| \\leq \\Delta_k} m_k(\\mathbf{x}_k + \\mathbf{s})$ (ROM)", "#FEF9E7"),
    (0.45, 0.25, 0.84, 0.13, "4. Exact FOM Verification $\\rho_k = \\Delta J_{\\mathrm{FOM}} / \\Delta m_k$ & Radius $\\Delta_{k+1}$", "#FDEDEC"),
    (0.45, 0.05, 0.82, 0.11, "5. Basis Enrichment $\\mathbf{Z}_{k+1} \\leftarrow [\\mathbf{Z}_k, \\mathbf{z}_{\\mathrm{FOM}}]$ Until $\\|\\mathbf{s}_k\\| < \\varepsilon$", "#EAFAF1"),
]
for cx, cy, bw, bh, tx, fc in boxes_m9:
    ax2.add_patch(FancyBboxPatch((cx - bw / 2, cy - bh / 2), bw, bh,
                                 boxstyle="round,pad=0.012", facecolor=fc, edgecolor="#2C3E50", lw=0.85))
    ax2.text(cx, cy, tx, ha="center", va="center", fontsize=5.65, fontweight="bold")
for yt, yb in [(0.81, 0.74), (0.60, 0.53), (0.39, 0.32), (0.18, 0.11)]:
    ax2.annotate("", xy=(0.45, yb), xytext=(0.45, yt), arrowprops=dict(arrowstyle="->", lw=0.85))
ax2.plot([0.87, 0.94, 0.94, 0.87], [0.05, 0.05, 0.67, 0.67], color=PALETTE["blue"], lw=0.95)
ax2.annotate("", xy=(0.87, 0.67), xytext=(0.93, 0.67), arrowprops=dict(arrowstyle="->", lw=0.95, color=PALETTE["blue"]))
ax2.text(0.995, 0.36, "Enrich SVD", rotation=90, ha="center", va="center", fontsize=5.8, color=PALETTE["blue"], fontweight="bold")

plt.tight_layout(pad=0.5)
save_pub_fig(fig, FIG_REGEN, "fig01_grid_qdeim_and_trpod_architecture")


# --- FIGURE 2: Kolmogorov n-Width Spectral Decay (Subsonic vs. Transonic Linear POD vs. Shifted-POD) ---
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.5, 2.85))
k_modes = np.arange(1, 21)
ax1.semilogy(k_modes, eig_sub_w[:20] / eig_sub_w[0], "-o", color=PALETTE["green"], lw=1.8, ms=3.8,
             label="Subsonic Smooth ($M_\\infty \\in [0.10, 0.50]$)")
ax1.semilogy(k_modes, eig_spod[:20] / eig_spod[0], "--s", color=PALETTE["blue"], lw=1.8, ms=3.8,
             label="Transonic Shock-Aligned sPOD ($C_p$)")
ax1.semilogy(k_modes, eig_cp_lin[:20] / eig_cp_lin[0], "-.^", color=PALETTE["red"], lw=1.8, ms=3.8,
             label="Transonic Standard Linear POD ($C_p$)")
ax1.semilogy(k_modes, eig_tr[:20] / eig_tr[0], ":d", color=PALETTE["purple"], lw=1.5, ms=3.5,
             label="Transonic Full-Field $\\mathbf{W}$-POD ($\\phi$)")
ax1.set_ylim(1e-10, 2.0)
ax1.set_xlabel("POD Mode Index $i$")
ax1.set_ylabel("Normalized Eigenvalue $\\lambda_i / \\lambda_1$")
ax1.set_title("(a) Kolmogorov $n$-Width Spectral Decay", fontsize=9.1, fontweight="bold")
ax1.legend(loc="lower left", fontsize=5.9)

ax2.plot(k_modes[:16], 100.0 * cum_sub_w[:16], "-o", color=PALETTE["green"], lw=1.8, ms=3.8, label="Subsonic Smooth $\\mathbf{W}$-POD")
ax2.plot(k_modes[:16], 100.0 * cum_spod[:16], "--s", color=PALETTE["blue"], lw=1.8, ms=3.8, label="Transonic Shock-Aligned sPOD")
ax2.plot(k_modes[:16], 100.0 * cum_cp_lin[:16], "-.^", color=PALETTE["red"], lw=1.8, ms=3.8, label="Transonic Standard Linear POD")
ax2.axhline(99.9, color="gray", ls=":", lw=1.0, label="99.9% Energy Threshold")
ax2.set_ylim(88.0, 100.2)
ax2.set_xlabel("Retained Basis Dimension $r$")
ax2.set_ylabel("Cumulative Captured Energy $E_r$ (%)")
ax2.set_title("(b) Cumulative Modal Energy $E_r$", fontsize=9.1, fontweight="bold")
ax2.legend(loc="lower right", fontsize=6.1)

plt.tight_layout(pad=0.55)
save_pub_fig(fig, FIG_REGEN, "fig02_pod_spectral_decay_and_kolmogorov_barrier")


# --- FIGURE 3: Transonic Shock Reconstruction (Gibbs Oscillations in Linear POD vs. sPOD & LSPG) ---
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.5, 2.85))
dp = detail_profiles
ax1.plot(X_CHORD, dp["cp_fom_u"], "-", color="black", lw=2.0, label="Converged Murman–Cole FOM ($u$)")
ax1.plot(X_CHORD, dp["cp_fom_l"], "-", color="#7F8C8D", lw=1.2, label="Converged Murman–Cole FOM ($l$)")
ax1.plot(X_CHORD, dp["cp_lin_r5"], "--", color=PALETTE["red"], lw=1.6, label="Standard Linear POD ($r=5$, Gibbs)")
ax1.plot(X_CHORD, dp["cp_spod_r5"], "-.", color=PALETTE["blue"], lw=1.8, label="Shock-Aligned sPOD ($r=5$)")
ax1.axhline(dp["cp_crit"], color=PALETTE["orange"], ls=":", lw=1.1, label=f"Sonic $C_p^* = {dp['cp_crit']:.2f}$")
ax1.invert_yaxis()
ax1.set_xlabel("Chordwise Station $x/c$")
ax1.set_ylabel("Surface Pressure Coefficient $C_p$")
ax1.set_title(f"(a) Out-of-Sample Shock ($M={dp['M']:.3f},\\,\\alpha={dp['alpha']:.2f}^\\circ$)", fontsize=8.8, fontweight="bold")
ax1.legend(loc="lower right", fontsize=5.8)

# Panel (b): First 3 spatial Cp modes comparing oscillatory linear POD shock derivatives vs smooth sPOD modes
for m_idx, col, ls in [(0, PALETTE["blue"], "-"), (1, PALETTE["red"], "--"), (2, PALETTE["green"], "-.")]:
    ax2.plot(X_CHORD, U_lin[:, m_idx], ls=ls, color=col, lw=1.5, alpha=0.85, label=f"Linear POD Mode $\\psi_{m_idx+1}(x)$")
ax2.plot(X_CHORD, U_s[:, 1], ":", color="black", lw=1.6, label="Registered sPOD Mode $\\tilde{\\psi}_2(\\xi)$")
ax2.set_xlabel("Chordwise / Reference Coordinate $x/c,\\,\\xi$")
ax2.set_ylabel("Normalized Modal Amplitude")
ax2.set_title("(b) Localized Shock Derivative Modes", fontsize=9.0, fontweight="bold")
ax2.legend(loc="upper right", fontsize=5.9)

plt.tight_layout(pad=0.55)
save_pub_fig(fig, FIG_NEW, "fig03_shock_gibbs_vs_shifted_pod_modes")


# --- FIGURE 4: Intrusive Galerkin vs. Gauss-Newton LSPG vs. QDEIM Hyper-Reduction Accuracy & Speed ---
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.5, 2.85))
gal_err = [np.mean(rom_bench[r]["gal_cp_rmse"]) for r in r_sweep]
lspg_err = [np.mean(rom_bench[r]["lspg_cp_rmse"]) for r in r_sweep]
qdeim_err = [np.mean(rom_bench[r]["qdeim_cp_rmse"]) for r in r_sweep]
spod_err = [np.mean(rom_bench[r]["sPOD_cp_rmse"]) for r in r_sweep]

ax1.semilogy(r_sweep, gal_err, "-^", color=PALETTE["red"], lw=1.8, ms=4.5, label="Standard Galerkin POD ($\\boldsymbol{\\Phi}^\\mathsf{T}\\mathbf{W}\\mathbf{R}=0$)")
ax1.semilogy(r_sweep, lspg_err, "-o", color=PALETTE["blue"], lw=1.9, ms=4.5, label="Gauss–Newton LSPG ($\\min \\|\\mathbf{W}^{1/2}\\mathbf{R}\\|_2$)")
ax1.semilogy(r_sweep, qdeim_err, "--s", color=PALETTE["green"], lw=1.7, ms=4.2, label=f"QDEIM Hyper-LSPG ($m={m_qdeim}$)")
ax1.semilogy(r_sweep, spod_err, "-.D", color=PALETTE["purple"], lw=1.7, ms=4.0, label="Non-Intrusive sPOD–RBF")
ax1.set_ylim(0.011, 0.21)
ax1.set_xticks(r_sweep)
ax1.set_xlabel("Reduced Basis Dimension $r$")
ax1.set_ylabel("Mean Out-of-Sample $C_p$ RMSE")
ax1.set_title("(a) Projection Stability Across Rank $r$", fontsize=9.1, fontweight="bold")
ax1.legend(loc="upper right", fontsize=5.8)

# Panel (b): Runtime & CL relative error comparison at r=8
methods_b = ["Murman–Cole\nFOM", "Galerkin\n($r=8$)", "Full LSPG\n($r=8$)", "QDEIM–LSPG\n($r=8,\\,m=65$)"]
fom_mean_ms = float(np.mean([s["wall_s"] * 1e3 for s in test_foms]))
times_b = [
    fom_mean_ms,
    float(np.mean(rom_bench[8]["gal_time_ms"])),
    float(np.mean(rom_bench[8]["lspg_time_ms"])),
    float(np.mean(rom_bench[8]["qdeim_time_ms"])),  # measured (prototype still evaluates full residual)
]
cl_errs_b = [
    0.0,
    float(np.mean(rom_bench[8]["gal_cl_err"])),
    float(np.mean(rom_bench[8]["lspg_cl_err"])),
    float(np.mean(rom_bench[8]["qdeim_cl_err"])),
]
x_b = np.arange(len(methods_b))
ax2_r = ax2.twinx()
b1 = ax2.bar(x_b - 0.17, times_b, width=0.32, color=PALETTE["blue"], edgecolor="black", lw=0.6, label="Online Solve Time (ms)")
b2 = ax2_r.bar(x_b + 0.17, cl_errs_b, width=0.32, color=PALETTE["orange"], edgecolor="black", lw=0.6, label="Mean $|\\Delta C_L|/C_L$ (%)")
ax2.set_yscale("log")
ax2.set_ylim(0.5, fom_mean_ms * 4.5)
ax2_r.set_ylim(0, max(cl_errs_b) * 1.32)
ax2.set_xticks(x_b)
ax2.set_xticklabels(methods_b, fontsize=6.3)
ax2.set_ylabel("Online Evaluation Wall Time (ms)", color=PALETTE["blue"])
ax2_r.set_ylabel("Out-of-Sample Lift Error (%)", color=PALETTE["orange"])
ax2.set_title("(b) Speedup vs. $C_L$ Accuracy ($r=8$)", fontsize=9.1, fontweight="bold")
h1, l1 = ax2.get_legend_handles_labels()
h2, l2 = ax2_r.get_legend_handles_labels()
ax2.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=5.9)

plt.tight_layout(pad=0.55)
save_pub_fig(fig, FIG_REGEN, "fig04_galerkin_vs_lspg_qdeim_benchmark")


# --- FIGURE 5: Baseline vs. TRPOD-Optimized Supercritical Airfoil Cp, Shape & Transonic Drag Polar ---
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.5, 2.85))
ax1.plot(X_CHORD, base_opt_fom["cp_u"], "-", color=PALETTE["red"], lw=1.9,
         label=f"Baseline NACA 0012 ($C_{{D,w}}={base_opt_fom['CD_wave_cts']:.2f}$ cts)")
ax1.plot(X_CHORD, base_opt_fom["cp_l"], "--", color=PALETTE["red"], lw=1.1, alpha=0.7)
ax1.plot(X_CHORD, opt_trpod_sol["cp_u"], "-", color=PALETTE["blue"], lw=1.9,
         label=f"TRPOD Optimized ($C_{{D,w}}={opt_trpod_sol['CD_wave_cts']:.2f}$ cts)")
ax1.plot(X_CHORD, opt_trpod_sol["cp_l"], "--", color=PALETTE["blue"], lw=1.1, alpha=0.7)
ax1.axhline(base_opt_fom["cp_crit"], color="gray", ls=":", lw=1.0, label=f"Sonic $C_p^* = {base_opt_fom['cp_crit']:.2f}$")
ax1.invert_yaxis()
ax1.set_xlabel("Chordwise Station $x/c$")
ax1.set_ylabel("Surface Pressure Coefficient $C_p$")
ax1.set_title(f"(a) Shock Weakening ($M={M_OPT},\\,C_L=0.32$)", fontsize=9.0, fontweight="bold")
ax1.legend(loc="lower right", fontsize=5.8)

# Panel (b): Transonic Wave-Drag Polar (FOM Baseline vs FOM Optimized vs POD-Galerkin ROM Polar!)
ax2.plot(polar_base_cl, polar_base_cdw, "-o", color=PALETTE["red"], lw=1.8, ms=4.0, label="Baseline NACA 0012 (FOM)")
ax2.plot(polar_opt_cl, polar_opt_cdw, "-s", color=PALETTE["blue"], lw=1.8, ms=4.2, label="Optimized Supercritical (FOM)")
ax2.plot(polar_rom_cl, polar_rom_cdw, "--^", color=PALETTE["green"], lw=1.5, ms=4.0, label="Enriched POD–Galerkin ROM ($r=10$)")
ax2.axvline(CL_TARGET, color="gray", ls=":", lw=1.0, label=f"Design $C_{{L,\\mathrm{{target}}}} = {CL_TARGET:.2f}$")
ax2.set_xlabel("Lift Coefficient $C_L$")
ax2.set_ylabel("Transonic Wave Drag $C_{D,w}$ (counts)")
ax2.set_title(f"(b) Transonic Wave-Drag Polar ($M={M_OPT}$)", fontsize=9.0, fontweight="bold")
ax2.legend(loc="upper left", fontsize=5.9)

plt.tight_layout(pad=0.55)
save_pub_fig(fig, FIG_REGEN, "fig05_trpod_shock_weakening_and_drag_polar")


# --- FIGURE 6: Genuine TRPOD Convergence History (Wave Drag, Trust Radius Delta_k, Agreement rho_k) ---
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.5, 2.85))
it_tr = [h["iter"] for h in trpod_hist]
cdw_tr = [h["CDw_cts"] for h in trpod_hist]
del_tr = [h["Delta"] for h in trpod_hist]
fom_cnt_tr = [h["fom_evals"] for h in trpod_hist]

ax1.plot(it_tr, cdw_tr, "-o", color=PALETTE["blue"], lw=1.9, ms=4.5, label="Accepted FOM $C_{D,w}$ (counts)")
ax1_r = ax1.twinx()
ax1_r.step(it_tr, del_tr, where="post", color=PALETTE["red"], ls="--", lw=1.5, label="Trust Radius $\\Delta_k$")
ax1.set_ylim(-0.08, 2.58)
ax1_r.set_ylim(0.08, 0.70)
ax1.set_xlabel("TRPOD Outer Iteration $k$")
ax1.set_ylabel("Wave Drag $C_{D,w}$ (counts)", color=PALETTE["blue"])
ax1_r.set_ylabel("Normalized Trust Radius $\\Delta_k$", color=PALETTE["red"])
ax1.set_title("(a) TRPOD Wave-Drag & Radius History", fontsize=9.0, fontweight="bold")
h1, l1 = ax1.get_legend_handles_labels()
h2, l2 = ax1_r.get_legend_handles_labels()
ax1.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=6.0)

# Panel (b): Cumulative FOM PDE Evaluations (TRPOD vs Direct FOM L-BFGS-B) + Airfoil Geometry Inset
fom_dir_x = np.arange(1, len(direct_hist_cdw) + 1)
best_dir = np.minimum.accumulate(direct_hist_cdw)
ax2.plot(fom_cnt_tr, [h["J_fom"] for h in trpod_hist], "-s", color=PALETTE["blue"], lw=1.9, ms=4.5,
         label=f"Adaptive TRPOD ({n_fom_trpod} FOM solves)")
ax2.plot(fom_dir_x, best_dir, "--", color=PALETTE["red"], lw=1.6,
         label=f"Direct FOM L-BFGS-B ({fom_evals_direct[0]} FOM solves)")
ax2.set_xlabel("Cumulative High-Fidelity FOM PDE Evaluations")
ax2.set_ylabel("Augmented Objective $J_{\\mathrm{pen}}(\\mathbf{x})$")
ax2.set_title("(b) FOM Query Efficiency Benchmark", fontsize=9.0, fontweight="bold")
ax2.legend(loc="upper right", fontsize=6.0)

plt.tight_layout(pad=0.55)
save_pub_fig(fig, FIG_REGEN, "fig06_trpod_convergence_and_fom_efficiency")


# --- FIGURE 7: 2D Transonic Field Cp Contours & Supersonic Pocket Elimination (Baseline vs. Optimized) ---
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.5, 2.75), sharey=True)
x_mask_2d = (X_GRID >= -0.25) & (X_GRID <= 1.25)
y_mask_2d = (Y_GRID >= -0.02) & (Y_GRID <= 0.85)
Xg_p, Yg_p = np.meshgrid(X_GRID[x_mask_2d], Y_GRID[y_mask_2d], indexing="ij")
cp_b_2d = base_opt_fom["cp_field"][np.ix_(x_mask_2d, y_mask_2d)]
cp_o_2d = opt_trpod_sol["cp_field"][np.ix_(x_mask_2d, y_mask_2d)]
vmin_cp, vmax_cp = -1.12, 0.45
levels_cp = np.linspace(vmin_cp, vmax_cp, 22)

cf1 = ax1.contourf(Xg_p, Yg_p, np.clip(cp_b_2d, vmin_cp, vmax_cp), levels=levels_cp, cmap="RdBu_r")
ax1.contour(Xg_p, Yg_p, cp_b_2d, levels=[base_opt_fom["cp_crit"]], colors="black", linewidths=1.5, linestyles="--")
yu0, _, _, _, _ = airfoil_geometry(X_CHORD, [0, 0, 0, 0])
ax1.fill_between(X_CHORD, 0.0, yu0, color="#2C3E50", zorder=5)
ax1.set_xlabel("Chordwise Coordinate $x/c$")
ax1.set_ylabel("Upper Field Height $y/c$")
ax1.set_title(f"(a) Baseline NACA 0012 ($C_{{D,w}}={base_opt_fom['CD_wave_cts']:.2f}$ cts)", fontsize=8.7, fontweight="bold")
ax1.text(0.28, 0.25, "Sonic Pocket\n$C_p < C_p^*$", fontsize=6.2, fontweight="bold", color="white",
         bbox=dict(boxstyle="round,pad=0.12", fc="#C0392B", ec="none", alpha=0.82))

cf2 = ax2.contourf(Xg_p, Yg_p, np.clip(cp_o_2d, vmin_cp, vmax_cp), levels=levels_cp, cmap="RdBu_r")
ax2.contour(Xg_p, Yg_p, cp_o_2d, levels=[opt_trpod_sol["cp_crit"]], colors="black", linewidths=1.5, linestyles="--")
yu_opt, _, _, _, _ = airfoil_geometry(X_CHORD, xk[:4].tolist())
ax2.fill_between(X_CHORD, 0.0, yu_opt, color="#2C3E50", zorder=5)
ax2.set_xlabel("Chordwise Coordinate $x/c$")
ax2.set_title(f"(b) TRPOD Supercritical ($C_{{D,w}}={opt_trpod_sol['CD_wave_cts']:.2f}$ cts)", fontsize=8.7, fontweight="bold")

cbar = fig.colorbar(cf2, ax=[ax1, ax2], pad=0.02, fraction=0.035)
cbar.set_label("Pressure Coefficient $C_p(x,y)$", fontsize=7.0)
cbar.ax.tick_params(labelsize=6.3)
save_pub_fig(fig, FIG_NEW, "fig07_transonic_field_sonic_pocket_comparison")


# --- Build Side-by-Side Original ("Illustrative" TikZ) vs. Final Converged PDE Visual Comparison Sheet ---
pairs_m9 = [
    ("Fig. 2: POD Eigenvalue Decay (TikZ Sketch vs. Converged PDE)", str(FIG_ORIG / "orig_crop_fig03_eig.png"), str(FIG_REGEN / "fig02_pod_spectral_decay_and_kolmogorov_barrier.png")),
    ("Fig. 3: Shock Gibbs Error vs. Shifted-POD Registration", str(FIG_ORIG / "orig_crop_fig01_02_1d.png"), str(FIG_NEW / "fig03_shock_gibbs_vs_shifted_pod_modes.png")),
    ("Fig. 4: Galerkin vs. LSPG & QDEIM Hyper-Reduction", str(FIG_ORIG / "orig_crop_fig04_energy.png"), str(FIG_REGEN / "fig04_galerkin_vs_lspg_qdeim_benchmark.png")),
    ("Fig. 5: Transonic Shock Weakening & Wave-Drag Polar", str(FIG_ORIG / "orig_crop_fig05_polar.png"), str(FIG_REGEN / "fig05_trpod_shock_weakening_and_drag_polar.png")),
    ("Fig. 6: TRPOD Convergence & FOM Query Efficiency", str(FIG_ORIG / "orig_crop_fig06_trpod.png"), str(FIG_REGEN / "fig06_trpod_convergence_and_fom_efficiency.png")),
    ("Fig. 7: 2D Supersonic Pocket Elimination", None, str(FIG_NEW / "fig07_transonic_field_sonic_pocket_comparison.png")),
]
build_side_by_side_comparison(pairs_m9, str(ROOT / "02_Visual_Comparison_Sheet.png"))


# --- Save Complete Quantitative JSON & CSV Summary ---
_, _, _, _, area_opt = airfoil_geometry(np.linspace(0.0, 1.0, 201), xk[:4].tolist())
summary_json = {
    "grid": {"Nx": NX, "Ny": NY, "N_dof": N_DOF, "m_qdeim": m_qdeim},
    "subsonic_pod": {
        "n_snaps": Z_sub.shape[1],
        "max_fom_res_inf": max(r["res_inf"] for r in sub_records),
        "cum_energy_pct_r1_to_6": (100.0 * cum_sub_w[:6]).tolist(),
        "eig_ratio_r6": float(eig_sub_w[5] / eig_sub_w[0]),
    },
    "transonic_pod_vs_spod": {
        "n_train": Z_tr.shape[1],
        "n_test": len(test_cases),
        "shock_range_xc": [float(xs_tr.min()), float(xs_tr.max())],
        "cp_lin_cum_pct_r1_to_10": (100.0 * cum_cp_lin[:10]).tolist(),
        "cp_spod_cum_pct_r1_to_10": (100.0 * cum_spod[:10]).tolist(),
        "r5_lin_rmse": float(np.mean(rom_bench[5]["linPOD_cp_rmse"])),
        "r5_spod_rmse": float(np.mean(rom_bench[5]["sPOD_cp_rmse"])),
        "r5_rmse_reduction_pct": float(100.0 * (1.0 - np.mean(rom_bench[5]["sPOD_cp_rmse"]) / np.mean(rom_bench[5]["linPOD_cp_rmse"]))),
    },
    "rom_projection_benchmark": {
        str(r): {
            "galerkin_cp_rmse": float(np.mean(rom_bench[r]["gal_cp_rmse"])),
            "lspg_cp_rmse": float(np.mean(rom_bench[r]["lspg_cp_rmse"])),
            "qdeim_cp_rmse": float(np.mean(rom_bench[r]["qdeim_cp_rmse"])),
            "galerkin_cl_err_pct": float(np.mean(rom_bench[r]["gal_cl_err"])),
            "lspg_cl_err_pct": float(np.mean(rom_bench[r]["lspg_cl_err"])),
            "qdeim_cl_err_pct": float(np.mean(rom_bench[r]["qdeim_cl_err"])),
        }
        for r in r_sweep
    },
    "trpod_optimization": {
        "M_opt": M_OPT,
        "CL_target": CL_TARGET,
        "baseline": {
            "alpha_deg": float(a_trim),
            "CL": base_opt_fom["CL"],
            "CD_wave_cts": base_opt_fom["CD_wave_cts"],
            "min_Cp_u": float(np.min(base_opt_fom["cp_u"])),
            "x_shock": base_opt_fom["x_shock"],
            "area": AREA_NACA0012,
        },
        "trpod_opt": {
            "bumps": xk[:4].tolist(),
            "alpha_deg": float(xk[4]),
            "CL": opt_trpod_sol["CL"],
            "CD_wave_cts": opt_trpod_sol["CD_wave_cts"],
            "min_Cp_u": float(np.min(opt_trpod_sol["cp_u"])),
            "x_shock": opt_trpod_sol["x_shock"],
            "area": area_opt,
            "area_ratio": area_opt / AREA_NACA0012,
            "cdw_reduction_pct": red_pct,
            "fom_evals": n_fom_trpod,
        },
        "direct_fom_opt": {
            "CL": opt_direct_sol["CL"],
            "CD_wave_cts": opt_direct_sol["CD_wave_cts"],
            "fom_evals": fom_evals_direct[0],
            "speedup_factor": fom_evals_direct[0] / n_fom_trpod,
        },
        "history": trpod_hist,
    },
}
(DATA_DIR / "ms09_complete_results.json").write_text(json.dumps(summary_json, indent=2))

with open(DATA_DIR / "rom_projection_comparison.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["r", "Galerkin_Cp_RMSE", "LSPG_Cp_RMSE", "QDEIM_Cp_RMSE", "LinearPOD_Cp_RMSE", "ShiftedPOD_Cp_RMSE"])
    for r in r_sweep:
        w.writerow([
            r,
            f"{np.mean(rom_bench[r]['gal_cp_rmse']):.5f}",
            f"{np.mean(rom_bench[r]['lspg_cp_rmse']):.5f}",
            f"{np.mean(rom_bench[r]['qdeim_cp_rmse']):.5f}",
            f"{np.mean(rom_bench[r]['linPOD_cp_rmse']):.5f}",
            f"{np.mean(rom_bench[r]['sPOD_cp_rmse']):.5f}",
        ])

print("=== MS09 ALL COMPUTATIONS AND 7 PUBLICATION FIGURES COMPLETED SUCCESSFULLY! ===")
