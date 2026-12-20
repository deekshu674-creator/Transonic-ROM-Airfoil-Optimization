# Changelog

## [1.0.0] - 2026-12-14

### Added
- Modular `transonic_rom` package (`pyproject.toml`, `transonic-rom` CLI, and reproducible NACA 0012 benchmark).
- Conservative 2D Murman–Cole nonlinear Transonic Small-Perturbation (TSP) PDE solver with wake-slit circulation $\Gamma$, Kutta condition, and sparse CSC Newton–Raphson convergence to $<10^{-10}$.
- Cell-volume quadrature $W$-weighted POD (`pod.py`) and shock-foot-registered Shifted-POD (`shifted_pod.py`).
- Intrusive Galerkin, Gauss–Newton LSPG, and pivoted-QR QDEIM hyper-reduction (`hyper_reduction.py`).
- Adaptive Trust-Region POD (`TRPOD`) Hicks–Henne wave-drag optimizer (`trpod_optimizer.py`).
- Automated `pytest` verification suite (`tests/test_transonic_rom.py`) and academic citation metadata (`CITATION.cff`, `.zenodo.json`, `AUTHORS.md`).
