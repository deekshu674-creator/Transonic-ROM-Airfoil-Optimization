"""Cell-volume-weighted Method-of-Snapshots Proper Orthogonal Decomposition (W-POD)."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
import scipy.linalg as la

from .grid import DEFAULT_GRID


@dataclass
class WeightedPODModel:
    """Weighted POD spatial basis satisfying Phi^T W Phi = I."""

    mean: np.ndarray
    modes: np.ndarray
    eigenvalues: np.ndarray
    cumulative_energy: np.ndarray
    weights: np.ndarray

    def project(self, state: np.ndarray, rank: int | None = None) -> np.ndarray:
        """Compute W-orthogonal reduced coordinates a = Phi_r^T W (state - mean)."""
        phi_r = self.modes if rank is None else self.modes[:, :rank]
        return phi_r.T @ (self.weights * (state - self.mean))

    def reconstruct(self, coords: np.ndarray) -> np.ndarray:
        """Reconstruct full state z_hat = mean + Phi_r @ coords."""
        r = len(coords)
        return self.mean + self.modes[:, :r] @ coords

    def gram_matrix(self, rank: int | None = None) -> np.ndarray:
        """Return Phi_r^T W Phi_r for verification of W-orthonormality."""
        phi_r = self.modes if rank is None else self.modes[:, :rank]
        return phi_r.T @ (self.weights[:, None] * phi_r)


def build_weighted_pod(
    snapshots: np.ndarray,
    use_weights: bool = True,
    weights: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Build a cell-volume-weighted POD basis via the Method of Snapshots:
        C = (1/M) Y^T W Y,  where Y = snapshots - mean[:, None].

    Returns
    -------
    z_mean : np.ndarray, shape (N,)
    Phi : np.ndarray, shape (N, r_eff) satisfying Phi^T W Phi = I
    eigvals : np.ndarray, shape (M,)
    cum_energy : np.ndarray, shape (M,)
    """
    z_mean = np.mean(snapshots, axis=1)
    centered = snapshots - z_mean[:, None]
    n_dof, n_snaps = centered.shape

    if weights is not None:
        w_vec = np.asarray(weights, dtype=float)
    elif use_weights and n_dof == DEFAULT_GRID.n_dof:
        w_vec = DEFAULT_GRID.w_diag
    else:
        w_vec = np.ones(n_dof, dtype=float) / float(n_dof)

    wy = centered * w_vec[:, None]
    cov = (centered.T @ wy) / float(n_snaps)
    cov = 0.5 * (cov + cov.T)

    eigvals_raw, eigvecs_raw = la.eigh(cov)
    idx = np.argsort(eigvals_raw)[::-1]
    eigvals = np.maximum(eigvals_raw[idx], 1e-18)
    eigvecs = eigvecs_raw[:, idx]

    phi = np.zeros_like(centered)
    valid_cols = 0
    for j in range(n_snaps):
        mode = centered @ eigvecs[:, j]
        # Modified Gram-Schmidt W-reorthogonalization for machine-precision Phi^T W Phi = I
        for k in range(valid_cols):
            proj = float(np.dot(phi[:, k], mode * w_vec))
            mode = mode - proj * phi[:, k]
        nrm_w = math.sqrt(max(float(np.dot(mode, mode * w_vec)), 0.0))
        if nrm_w > 1e-13:
            phi[:, valid_cols] = mode / nrm_w
            valid_cols += 1

    phi = phi[:, :valid_cols]
    cum_energy = np.cumsum(eigvals) / np.sum(eigvals)
    return z_mean, phi, eigvals, cum_energy


def fit_weighted_pod_model(
    snapshots: np.ndarray,
    use_weights: bool = True,
    weights: np.ndarray | None = None,
) -> WeightedPODModel:
    """Return an object-oriented WeightedPODModel wrapper."""
    n_dof = snapshots.shape[0]
    if weights is not None:
        w_vec = np.asarray(weights, dtype=float)
    elif use_weights and n_dof == DEFAULT_GRID.n_dof:
        w_vec = DEFAULT_GRID.w_diag
    else:
        w_vec = np.ones(n_dof, dtype=float) / float(n_dof)
    z_mean, phi, eigvals, cum_energy = build_weighted_pod(snapshots, use_weights=use_weights, weights=w_vec)
    return WeightedPODModel(
        mean=z_mean,
        modes=phi,
        eigenvalues=eigvals,
        cumulative_energy=cum_energy,
        weights=w_vec,
    )
