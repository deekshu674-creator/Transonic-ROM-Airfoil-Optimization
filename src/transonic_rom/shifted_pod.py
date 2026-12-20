"""Shock-aligned Shifted-POD (sPOD) registration and thin-plate-spline RBF parametric surrogate."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.linalg as la
from scipy.interpolate import RBFInterpolator, interp1d

from .grid import DEFAULT_GRID


def warp_chord_to_ref(
    cp_arr: np.ndarray,
    x_s: float,
    x_ref: float,
    x_chord: np.ndarray | None = None,
    kind: str = "cubic",
) -> np.ndarray:
    """
    Map physical surface profile Cp(x) with shock foot at x_s onto reference coordinate xi
    with registered shock foot at x_ref via a piecewise-affine diffeomorphism T:[0,1]->[0,1].
    """
    xc = DEFAULT_GRID.x_chord if x_chord is None else np.asarray(x_chord, dtype=float)
    xi = xc
    x_phys = np.where(
        xi <= x_ref,
        (x_s / max(x_ref, 1e-3)) * xi,
        x_s + ((1.0 - x_s) / max(1.0 - x_ref, 1e-3)) * (xi - x_ref),
    )
    return interp1d(xc, cp_arr, kind=kind, fill_value="extrapolate")(np.clip(x_phys, 0.0, 1.0))


def unwarp_ref_to_chord(
    cp_ref: np.ndarray,
    x_s: float,
    x_ref: float,
    x_chord: np.ndarray | None = None,
    kind: str = "cubic",
) -> np.ndarray:
    """
    Map registered profile Cp_tilde(xi) from reference coordinate xi back onto physical chord x
    with predicted shock foot at x_s via the exact inverse diffeomorphism T^{-1}:[0,1]->[0,1].
    """
    xc = DEFAULT_GRID.x_chord if x_chord is None else np.asarray(x_chord, dtype=float)
    xi_map = np.where(
        xc <= x_s,
        (x_ref / max(x_s, 1e-3)) * xc,
        x_ref + ((1.0 - x_ref) / max(1.0 - x_s, 1e-3)) * (xc - x_s),
    )
    return interp1d(xc, cp_ref, kind=kind, fill_value="extrapolate")(np.clip(xi_map, 0.0, 1.0))


@dataclass
class ShiftedPODSurrogate:
    """Parametric shock-aligned Shifted-POD and baseline Linear-POD Cp surrogates."""

    x_chord: np.ndarray
    x_ref: float
    p_min: np.ndarray
    p_ptp: np.ndarray
    cp_reg_mean: np.ndarray
    u_spod: np.ndarray
    eig_spod: np.ndarray
    cum_spod: np.ndarray
    cp_lin_mean: np.ndarray
    u_lin: np.ndarray
    eig_lin: np.ndarray
    cum_lin: np.ndarray
    rbf_xs: RBFInterpolator
    rbf_spod: RBFInterpolator
    rbf_lin: RBFInterpolator

    def predict_spod(self, mach: float, alpha_deg: float, rank: int) -> tuple[np.ndarray, float]:
        """Predict physical Cp_u(x) and shock location x_s/c at (mach, alpha_deg) using rank modes."""
        pt_norm = (np.array([[mach, alpha_deg]], dtype=float) - self.p_min) / self.p_ptp
        xs_pred = float(self.rbf_xs(pt_norm)[0])
        a_sp = self.rbf_spod(pt_norm)[0, :rank]
        cp_reg = self.cp_reg_mean + self.u_spod[:, :rank] @ a_sp
        cp_phys = unwarp_ref_to_chord(cp_reg, xs_pred, self.x_ref, x_chord=self.x_chord)
        return cp_phys, xs_pred

    def predict_linear_pod(self, mach: float, alpha_deg: float, rank: int) -> np.ndarray:
        """Predict physical Cp_u(x) using standard unregistered Linear POD + RBF at identical rank."""
        pt_norm = (np.array([[mach, alpha_deg]], dtype=float) - self.p_min) / self.p_ptp
        a_lin = self.rbf_lin(pt_norm)[0, :rank]
        return self.cp_lin_mean + self.u_lin[:, :rank] @ a_lin


def fit_shifted_pod_surrogate(
    cp_snapshots: np.ndarray,
    shock_positions: np.ndarray,
    params: np.ndarray,
    x_chord: np.ndarray | None = None,
) -> ShiftedPODSurrogate:
    """
    Fit both shock-aligned Shifted-POD (sPOD) and unregistered Linear-POD RBF models
    from upper-surface Cp snapshots (N_chord, M), shock positions (M,), and parameters (M, d).
    """
    xc = DEFAULT_GRID.x_chord if x_chord is None else np.asarray(x_chord, dtype=float)
    xs_arr = np.asarray(shock_positions, dtype=float)
    p_mat = np.asarray(params, dtype=float)
    x_ref_bar = float(np.mean(xs_arr))

    cp_reg = np.column_stack([
        warp_chord_to_ref(cp_snapshots[:, j], float(xs_arr[j]), x_ref_bar, x_chord=xc)
        for j in range(cp_snapshots.shape[1])
    ])
    cp_reg_mean = np.mean(cp_reg, axis=1)
    u_s, s_s, _ = la.svd(cp_reg - cp_reg_mean[:, None], full_matrices=False)
    eig_spod = (s_s ** 2) / float(cp_reg.shape[1])
    cum_spod = np.cumsum(eig_spod) / np.sum(eig_spod)

    cp_lin_mean = np.mean(cp_snapshots, axis=1)
    u_lin, s_lin, _ = la.svd(cp_snapshots - cp_lin_mean[:, None], full_matrices=False)
    eig_lin = (s_lin ** 2) / float(cp_snapshots.shape[1])
    cum_lin = np.cumsum(eig_lin) / np.sum(eig_lin)

    p_min = p_mat.min(axis=0)
    p_ptp = np.where(np.ptp(p_mat, axis=0) > 0.0, np.ptp(p_mat, axis=0), 1.0)
    p_norm = (p_mat - p_min) / p_ptp

    rbf_xs = RBFInterpolator(p_norm, xs_arr, kernel="thin_plate_spline", smoothing=1e-5)
    a_lin_all = u_lin.T @ (cp_snapshots - cp_lin_mean[:, None])
    a_spod_all = u_s.T @ (cp_reg - cp_reg_mean[:, None])
    rbf_lin = RBFInterpolator(p_norm, a_lin_all.T, kernel="thin_plate_spline", smoothing=1e-6)
    rbf_spod = RBFInterpolator(p_norm, a_spod_all.T, kernel="thin_plate_spline", smoothing=1e-6)

    return ShiftedPODSurrogate(
        x_chord=xc,
        x_ref=x_ref_bar,
        p_min=p_min,
        p_ptp=p_ptp,
        cp_reg_mean=cp_reg_mean,
        u_spod=u_s,
        eig_spod=eig_spod,
        cum_spod=cum_spod,
        cp_lin_mean=cp_lin_mean,
        u_lin=u_lin,
        eig_lin=eig_lin,
        cum_lin=cum_lin,
        rbf_xs=rbf_xs,
        rbf_spod=rbf_spod,
        rbf_lin=rbf_lin,
    )
