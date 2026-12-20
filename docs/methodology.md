# Mathematical Formulation & Numerical Methodology

## 1. Conservative Murman–Cole Nonlinear TSP Equation

The steady, inviscid, irrotational transonic perturbation potential $\phi(x, y)$ satisfies the conservative Transonic Small-Perturbation (TSP) PDE:

$$\frac{\partial}{\partial x}\!\left[\beta^2 \phi_x - \frac{k_{\text{nl}}}{2}\phi_x^2\right] + \frac{\partial^2 \phi}{\partial y^2} = 0$$

where $\beta^2 = 1 - M_\infty^2$ and $k_{\text{nl}} = (\gamma + 1) M_\infty^2$.

- **Elliptic/Hyperbolic Flux Switching:** A smooth $\tanh$-blended Murman–Cole upwind switch shifts the streamwise flux derivative across the sonic line ($\phi_x = \beta^2 / k_{\text{nl}}$) to capture crisp Rankine–Hugoniot normal shocks without spurious oscillations.
- **Airfoil & Wake-Slit Boundary Conditions:** Thin-airfoil flow tangency is enforced on the chord slit ($0 \le x \le 1$, $y = 0^\pm$) with Hicks–Henne bump perturbations, and a jump condition $[\phi] = \Gamma$ is carried along the trailing wake ($x > 1$), closing the circulation unknown $\Gamma$ via the trailing-edge Kutta condition.
- **Sparse Newton–Raphson:** The $N_{\text{DOF}} = n_x n_y + 1$ nonlinear residual system is solved using sparse CSC Jacobian assembly (`scipy.sparse.linalg.spsolve`) with backtracking line search to $\|R\|_\infty < 10^{-10}$.

---

## 2. Weighted POD & Shock-Registered Shifted-POD (sPOD)

Given state snapshots $Z \in \mathbb{R}^{N \times M}$ and diagonal cell-volume quadrature weights $W \succ 0$, weighted POD computes orthonormal modes satisfying $\Phi^T W \Phi = I$ by taking the thin SVD of $W^{1/2}(Z - \bar{z})$.

Because moving transonic shocks exhibit slow Kolmogorov $n$-width decay in Euclidean coordinates, Shifted-POD applies piecewise-affine chord registration mapping each snapshot's shock foot $x_s$ onto a common reference coordinate $x_{\text{ref}}$ before SVD compression and thin-plate-spline RBF parameter interpolation.

---

## 3. Intrusive Galerkin, LSPG & QDEIM Hyper-Reduction

Searching in the affine trial subspace $z(a) = \bar{z} + \Phi_r a$:

- **Galerkin Projection:** $\Phi_r^T R(\bar{z} + \Phi_r a) = 0$.
- **Least-Squares Petrov–Galerkin (LSPG):** $\min_a \|R(\bar{z} + \Phi_r a)\|_2^2$, solved via Gauss–Newton iterations.
- **QDEIM Hyper-Reduction:** Column-pivoted QR factorization (`scipy.linalg.qr(..., pivoting=True)`) on residual basis $U_r$ selects $m \ll N_{\text{DOF}}$ sensor indices $P$ to approximate $R \approx U_r (P^T U_r)^+ P^T R$ (Drmač & Gugercin, 2016).

---

## 4. Adaptive Trust-Region POD (TRPOD) Optimization

At outer iteration $k$, Hicks–Henne upper-surface bump amplitudes $b \in \mathbb{R}^4$ and trim angle of attack $\alpha$ are optimized inside a trust region $\|s\| \le \Delta_k$ using the ROM to minimize wave drag $C_{D,w}$ subject to $C_L = C_{L,\text{target}}$ and minimum enclosed airfoil area. Exact FOM evaluations compute the filter ratio $\rho_k$ to accept/reject the step, update $\Delta_k$, and enrich $\Phi_r$ online.
