"""Automated scientific verification suite for transonic_rom."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from transonic_rom import (
    DEFAULT_GRID,
    airfoil_geometry,
    build_qdeim_sensors,
    build_weighted_pod,
    qdeim_interpolate,
    solve_fom,
    unwarp_ref_to_chord,
    warp_chord_to_ref,
)


def test_stretched_grid_and_naca0012_symmetry() -> None:
    g = DEFAULT_GRID
    assert g.n_dof == g.nx * g.ny + 1
    assert np.all(g.w_diag > 0.0)
    assert np.all(np.diff(g.x_grid) > 0.0)
    assert np.all(np.diff(g.y_grid) > 0.0)

    yu, yl, dzu, dzl, area = airfoil_geometry(g.x_chord, bumps=None, thickness=0.12)
    assert np.allclose(yu, -yl, atol=1e-12)
    assert np.allclose(dzu, -dzl, atol=1e-12)
    assert 0.075 < area < 0.090


def test_tsp_fom_zero_lift_and_transonic_shock_convergence() -> None:
    g = DEFAULT_GRID
    sym = solve_fom(0.30, 0.0, grid=g, tol=1e-10)
    assert sym["res_inf"] < 1e-10
    assert abs(sym["CL"]) < 1e-8
    assert sym["CD_wave"] == pytest.approx(0.0, abs=1e-8)

    tr = solve_fom(0.77, 1.25, grid=g, tol=1e-10)
    assert tr["res_inf"] < 1e-10
    assert tr["CL"] > 0.20
    assert tr["CD_wave"] > 0.0
    assert 0.25 < tr["x_shock"] < 0.75


def test_weighted_pod_w_orthonormality_and_energy() -> None:
    g = DEFAULT_GRID
    snaps = []
    z_prev = None
    for a_val in (0.0, 1.0, 2.0, 3.0):
        s = solve_fom(0.40, a_val, z_init=z_prev, grid=g, tol=1e-10)
        z_prev = s["state"]
        snaps.append(s["state"])
    mat = np.column_stack(snaps)
    _, phi, eigs, cum = build_weighted_pod(mat, use_weights=True, weights=g.w_diag)
    gram = phi.T @ (g.w_diag[:, None] * phi)
    assert np.allclose(gram, np.eye(phi.shape[1]), atol=1e-10)
    assert np.all(np.diff(eigs) <= 1e-12)
    assert cum[-1] == pytest.approx(1.0, rel=1e-10)


def test_shifted_pod_registration_round_trip() -> None:
    xc = DEFAULT_GRID.x_chord
    profile = -0.8 * np.tanh((xc - 0.55) / 0.04)
    reg = warp_chord_to_ref(profile, x_s=0.55, x_ref=0.45, x_chord=xc, kind="linear")
    rec = unwarp_ref_to_chord(reg, x_s=0.55, x_ref=0.45, x_chord=xc, kind="linear")
    assert np.linalg.norm(rec - profile) / np.linalg.norm(profile) < 2e-2


def test_qdeim_interpolation_exactness_on_basis() -> None:
    rng = np.random.default_rng(42)
    raw = rng.standard_normal((120, 12))
    u_res, idx = build_qdeim_sensors(raw, n_basis=6, n_sensors=10)
    assert len(idx) == 10
    coeff = np.array([1.2, -0.5, 0.7, 0.3, -1.1, 0.4])
    exact_vec = u_res @ coeff
    interp_vec = qdeim_interpolate(u_res, idx, exact_vec[idx])
    assert np.allclose(interp_vec, exact_vec, atol=1e-10)
