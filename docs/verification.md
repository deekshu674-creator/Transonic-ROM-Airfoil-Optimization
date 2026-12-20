# Verification and Validation Matrix

| Level | Status | Evidence |
| :--- | :---: | :--- |
| **A. Code Correctness** | **Verified** | Installable `transonic_rom` package; `pytest` passes **5/5 tests** (`tests/test_transonic_rom.py`). |
| **B. Numerical Verification** | **Verified** | Sparse Newton–Raphson converges to $\|R\|_\infty < 10^{-10}$ on both subsonic and shock-bearing transonic cases ($M_\infty=0.75, \alpha=1.25^\circ \to \|R\|_\infty = 1.83\times 10^{-11}$); weighted POD satisfies $\Phi^T W \Phi = I$ to $<10^{-10}$; QDEIM sensor interpolation reproduces basis vectors to $<10^{-10}$. |
| **C. Physical Verification** | **Verified** | Symmetric NACA 0012 at $\alpha=0^\circ$ gives exact zero lift ($|C_L|<10^{-8}$) and zero wave drag; transonic supercritical cases produce physical normal shocks ($x_s/c \in (0.25, 0.75)$) and positive wave drag; Shifted-POD reduces shock reconstruction error vs. standard linear POD ($20.76\%$ vs. $25.51\%$ at rank $r=6$). |
| **D. Experimental Validation** | **Not Yet Performed** | Murman–Cole TSP is an inviscid small-perturbation PDE; experimental wind-tunnel $C_p$ comparison (e.g., AGARD/Harris NACA 0012 transonic datasets) with viscous boundary-layer coupling is planned as future work. |
