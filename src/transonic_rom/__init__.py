"""Transonic-ROM-Airfoil-Optimization: Nonlinear TSP PDE, sPOD, QDEIM & TRPOD Optimization."""

from .grid import DEFAULT_GRID, HH_PEAKS, TSPGrid, airfoil_geometry, build_stretched_grid
from .hyper_reduction import (
    build_collateral_qdeim_from_pod,
    build_qdeim_sensors,
    qdeim_interpolate,
    solve_intrusive_rom,
)
from .pod import WeightedPODModel, build_weighted_pod, fit_weighted_pod_model
from .shifted_pod import ShiftedPODSurrogate, fit_shifted_pod_surrogate, unwarp_ref_to_chord, warp_chord_to_ref
from .trpod_optimizer import penalized_wave_drag_objective, run_trpod_optimization
from .tsp_solver import GAMMA_GAS, make_tsp_residual, postprocess_state, retrim_alpha, solve_fom

__version__ = "1.0.0"
__author__ = "M Sai Deekshit"

__all__ = [
    "GAMMA_GAS",
    "HH_PEAKS",
    "TSPGrid",
    "DEFAULT_GRID",
    "build_stretched_grid",
    "airfoil_geometry",
    "make_tsp_residual",
    "postprocess_state",
    "solve_fom",
    "retrim_alpha",
    "WeightedPODModel",
    "build_weighted_pod",
    "fit_weighted_pod_model",
    "warp_chord_to_ref",
    "unwarp_ref_to_chord",
    "ShiftedPODSurrogate",
    "fit_shifted_pod_surrogate",
    "build_qdeim_sensors",
    "qdeim_interpolate",
    "build_collateral_qdeim_from_pod",
    "solve_intrusive_rom",
    "penalized_wave_drag_objective",
    "run_trpod_optimization",
]
