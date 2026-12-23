# Transonic-ROM-Airfoil-Optimization

**Conservative 2D Murman–Cole Nonlinear TSP PDE, Weighted & Shifted-POD (sPOD), QDEIM Hyper-Reduction, and TRPOD Airfoil Shape Optimization**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](pyproject.toml)
[![ORCID](https://img.shields.io/badge/ORCID-0009--0009--6354--6872-A6CE39.svg)](https://orcid.org/0009-0009-6354-6872)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25559792.svg)](https://doi.org/10.5281/zenodo.25559792)

A modular computational aerodynamics and reduced-order modeling (ROM) suite for shock-bearing transonic flow past NACA 0012-class airfoils. Solves the conservative nonlinear Transonic Small-Perturbation (TSP) PDE with sparse CSC Newton–Raphson convergence ($N_{\text{DOF}} = 4{,}005$), compares cell-volume $W$-weighted POD against shock-registered Shifted-POD, implements Galerkin/LSPG/QDEIM intrusive manifold hyper-reduction, and provides an adaptive Trust-Region POD (`TRPOD`) Hicks–Henne wave-drag optimizer.

---

## Governing Equations

$$\frac{\partial}{\partial x}\!\left[\beta^2 \phi_x - \frac{k_{\text{nl}}}{2}\phi_x^2\right] + \frac{\partial^2 \phi}{\partial y^2} = 0, \qquad \beta^2 = 1 - M_\infty^2, \quad k_{\text{nl}} = (\gamma+1)M_\infty^2$$

Full Murman–Cole switching, wake-slit Kutta closure, $W$-POD, sPOD registration, QDEIM pivoted-QR sensor selection, and TRPOD trust-region details are documented in [`docs/methodology.md`](docs/methodology.md).

---

## Software Architecture

```mermaid
flowchart LR
    A["Stretched Cartesian Grid<br/>(4,005 DOFs, grid.py)"] --> B["Murman-Cole TSP PDE<br/>Sparse Newton (tsp_solver.py)"]
    B --> C["Weighted POD & sPOD<br/>(pod.py / shifted_pod.py)"]
    C --> D["Galerkin / LSPG / QDEIM<br/>(hyper_reduction.py)"]
    D --> E["TRPOD Hicks-Henne<br/>Optimizer (trpod_optimizer.py)"]
```

---

## Installation & Quick Start

```bash
git clone https://github.com/deekshu674-creator/Transonic-ROM-Airfoil-Optimization.git
cd Transonic-ROM-Airfoil-Optimization
pip install -e ".[dev]"

pytest -v
transonic-rom --output-dir results
```

---

## Representative Computational Results

Generated directly by `transonic-rom --output-dir results` ($N_{\text{DOF}} = 4{,}005$, mean FOM solve = `663.2 ms`):
- **Subsonic Weighted POD Rank-1 Energy:** `99.98%`
- **Out-of-Sample Transonic Shock Reconstruction ($r=6$):** Shifted-POD `20.76%` vs. Linear POD `25.51%`
- **Sample Transonic Shock ($M_\infty=0.75, \alpha=1.25^\circ$):** $C_L = 0.2316$, $C_{D,w} = 0.30$ counts, $x_s/c = 0.283$, $\|R\|_\infty = 1.83\times 10^{-11}$
- **Intrusive Galerkin ROM ($r=8$):** `0.285%` $W$-weighted state error in `48.8 ms` (**13.6× speedup**) with **65 QDEIM magic sensors**

![Grid and QDEIM Sensors](results/figures/fig01_grid_qdeim_and_trpod_architecture.png)
![POD Spectral Decay and Kolmogorov Barrier](results/figures/fig02_pod_spectral_decay_and_kolmogorov_barrier.png)
![ROM Accuracy and Wall-Clock Speedup](results/figures/fig03_rom_accuracy_and_speedup.png)

---

## Scientific Verification & Validation

| Level | Status | Summary |
| :--- | :---: | :--- |
| **A. Code Correctness** | Verified | PEP 621 package; `pytest` passes **5/5 tests**. |
| **B. Numerical Verification** | Verified | Sparse Newton $\|R\|_\infty < 10^{-10}$; $\Phi^T W \Phi = I$; exact QDEIM basis interpolation. |
| **C. Physical Verification** | Verified | Zero-lift symmetry; supercritical normal shock capture; sPOD reduces Kolmogorov error barrier. |
| **D. Experimental Validation** | Future Work | Inviscid TSP model; wind-tunnel $C_p$ comparison with viscous coupling planned. |

---

## Limitations

- Steady, inviscid small-perturbation (TSP) formulation; does not model shock-induced boundary-layer separation or buffet unsteadiness.
- Hicks–Henne trust-region optimization operates on small-perturbation slope boundary conditions rather than body-fitted RANS grids.

---

## How to Cite This Software

If you use this software in academic research, engineering analysis, publications or derivative computational studies, please acknowledge the original software and cite the appropriate version.

- **APA Citation:**  
  Deekshit, M. S. (2026). *Transonic-ROM-Airfoil-Optimization: Nonlinear Murman-Cole TSP PDE, Shifted-POD, QDEIM Hyper-Reduction, and TRPOD Airfoil Shape Optimization* (Version 1.0.0) [Computer software]. GitHub. https://github.com/deekshu674-creator/Transonic-ROM-Airfoil-Optimization (ORCID: https://orcid.org/0009-0009-6354-6872)

- **BibTeX:**
```bibtex
@software{Deekshit2026_TransonicROM,
  author  = {Deekshit, M Sai},
  title   = {{Transonic-ROM-Airfoil-Optimization}: Nonlinear {Murman--Cole} {TSP} {PDE}, Shifted-{POD}, {QDEIM} Hyper-Reduction, and {TRPOD} Airfoil Shape Optimization},
  year    = {2026},
  version = {1.0.0},
  url     = {https://github.com/deekshu674-creator/Transonic-ROM-Airfoil-Optimization},
  orcid   = {https://orcid.org/0009-0009-6354-6872},
  license = {MIT}
}
```

## Research Applications and External Acknowledgements

No external research applications have been registered yet. See [`CONTRIBUTING.md`](CONTRIBUTING.md) for optional reporting.

## References

1. Murman, E. M., & Cole, J. D. (1971). *Calculation of plane steady transonic flows.* AIAA Journal, 9(1), 114–121.
2. Drmač, Z., & Gugercin, S. (2016). *A new selection operator for the discrete empirical interpolation method (Q-DEIM).* SIAM J. Sci. Comput., 38(2), A631–A648.
3. Reiss, J., Schulze, P., Sesterhenn, J., & Mehrmann, V. (2018). *The shifted proper orthogonal decomposition.* SIAM J. Sci. Comput., 40(3), A1322–A1344.
