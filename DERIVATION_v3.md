# Computational Mathematization for Differentiable Programming (v3)

## Mathematical Derivation of the Hybrid Differentiable Molecular Geometry Engine (tdt_engine_v3)

This document provides the formal mathematical derivation of the **v3 Hybrid Physics-Informed Differentiable Framework** utilized in **tdt_engine**. The architecture integrates invariant topological phase-transition operators with standardized empirical force-field approximations (Covalent Radii and UFF potentials) inside a strictly smooth, end-to-end differentiable tensor manifold.

## 1. Fundamental Arithmetic Invariants and Extended Topological Shell Space

We define the read-only invariant background space using the foundational physical and number-theoretic constants normalized to atomic length scales ($\text{\AA}$):

$$
\mathcal{S} = \{ a_0, \omega_1, \alpha \}
$$

Where:
- $a_0 = 0.5291772109 \text{ \AA}$ (Bohr Radius in Angstroms)
- $\omega_1 = 14.1347251417$ (First Non-Trivial Zero of the Riemann Zeta Function, $\zeta(s) = 0$)
- $\alpha = 0.0072973525$ (Baryon Fine-Structure Constant)

To support heavy halogen and pharmaceutical elements (e.g., $\text{Br}, \text{I}$) without discontinuous conditional branching (`if-else`), the continuous phase-transition boundary for atomic shells $N(\nu)$ as a function of atomic number $\nu \in \mathbb{R}^+$ is extended across periods 1 through 6, modulated by the topological permittivity $\delta$:

$$
\delta = \alpha \cdot \omega_1 \approx 0.103147
$$

$$
N(\nu) = 1.0 + \sum_{k \in \{2, 10, 18, 36, 54\}} \left[ \frac{1}{2} + \frac{1}{2}\tanh \left( \frac{\nu - (k + 0.5)}{\delta} \right) \right]
$$

---

## 2. Continuous Topological Core Density and Standardized Covalent Baseline

To eliminate discontinuous piecewise conditional branching (`if-else`) at the hydrogen boundary ($\nu \to 1$), the Riemann localization density $\zeta_{\rho}(\nu)$ is reformulated into a strictly smooth, infinitely differentiable mapping using a continuous soft-floor operator:

$$
\zeta_{\rho}(\nu) = 10^{-5} + \ln\left( 1.0 + \frac{\omega_1 \cdot \mathrm{softplus}(\nu - 1.0)}{2\pi} \right), \qquad \mathrm{softplus}(x) = \ln(1 + e^x)
$$

To prevent unbounded radial expansion in heavy periods ($N(\nu) \ge 3$) while preserving first-principles topological modulation, the effective atomic core radius $a_{\text{C}}(\nu)$ anchors a read-only standardized covalent radius lookup baseline $r_{\text{cov}}(\nu)$ (Pyykkö/Cordero scale) modulated by the continuous shell transition $\Theta_{\text{shell}}$ and zeta compression field:

$$
\Theta_{\text{shell}}(\nu) = \frac{1}{2} + \frac{1}{2}\tanh\left(\frac{N(\nu) - 1.5}{0.1}\right)
$$

$$
a_{\text{C}}(\nu) = r_{\text{cov}}(\nu) \cdot \left[ 1.0 + \alpha \cdot \zeta_{\rho}(\nu) \cdot \Theta_{\text{shell}}(\nu) \right] \cdot \tanh\left(\frac{\omega_1 \nu}{\alpha N(\nu)^2 \pi^2}\right)
$$

Applying Kepler's optimal hypersphere packing invariant in 4-dimensional Euclidean space ($\kappa_4 = \frac{\pi}{\sqrt{18}}$), the normalized topological core density $\rho_{\text{C}}(\nu)$ is bounded cleanly without quartic divergence:

$$
\rho_{\text{C}}(\nu) = \tanh\left[ \left(\frac{a_{\text{C}}(\nu)}{a_0}\right)^2 \cdot \frac{\pi}{\sqrt{18}} \right] \cdot \left(1 + \alpha \cdot \zeta_{\rho}(\nu)\right)
$$

---

* **Branch-Free Read-Only Tensor Buffer Lookup ($\nu \in \{1, \dots, 86\}$):**
To retrieve standardized empirical baselines ( $r_{\text{cov}}(\nu)$ and $\chi_{\text{pauling}}(\nu)$ ) across batched atomic tensors without conditional branching or dictionary lookups, constants are registered as immutable read-only lookup buffers ($\mathbf{T}\_{\text{cov}}, \mathbf{T}\_{\chi} \in \mathbb{R}^{87}$):

$$
r_{\text{cov}}(\nu) = \mathbf{T}_{\text{cov}}[\lfloor \nu \rfloor], \qquad \chi_{\text{pauling}}(\nu) = \mathbf{T}_{\chi}[\lfloor \nu \rfloor]
$$

---


## 3. Closed-Form Hybrid Bond Length Convergence and Metric Tensor Modifier

To eliminate iterative root-finding bottlenecks (200-step gradient loops) and prevent halving artifacts in period-3+ halides ($\nu \ge 17$), the equilibrium bond distance $R_{\text{bond}}$ is reformulated into a single-pass, closed-form algebraic expression combining standardized electronegativity contraction with continuous topological tensors.

For a bonded pair of nuclei $A$ and $B$ with atomic numbers $\nu_A, \nu_B$ and Pauling electronegativities $\chi_A, \chi_B$, the smooth topological asymmetry $\eta_{\text{asym}}$ and smoothed density contrast $\Delta_{\rho}$ are defined without non-differentiable absolute-value cusps ($\epsilon = 10^{-8}$):

$$
\eta_{\text{asym}} = \left( \frac{\nu_A - \nu_B}{\nu_A + \nu_B} \right)^2, \qquad \Delta_{\rho} = \frac{\sqrt{(\rho_A - \rho_B)^2 + \epsilon}}{\rho_A + \rho_B + \epsilon}
$$

The continuous ionic field modifier $\Phi_{\text{ionic}}$ and universal dielectric scaling $\Omega_{\text{universal}}$ regulate charge-transfer contraction smoothly across covalent-to-ionic regimes:

$$
\Phi_{\text{ionic}} = 1.0 - \alpha\sqrt{\omega_1} \cdot \Delta_{\rho} \cdot \tanh(\rho_A\rho_B)
$$

$$
\mathcal{L}_{\text{ionic}} = 1.0 + \alpha \cdot \left( \frac{\omega_1}{\pi} \right), \qquad \Omega_{\text{universal}} = 1.0 + (\mathcal{L}_{\text{ionic}} - 1.0) \cdot \tanh \left( \frac{\Delta_{\rho}}{\alpha} \right)
$$

Replacing the discontinuous $0.5\times$ heavy-element truncation, the metric tensor modifier $\chi_{\mu\nu}$ preserves radial scale integrity across all periods:

$$
\chi_{\mu\nu} = \left[ 1.0 - \alpha \cdot \eta_{\text{asym}} \cdot \omega_1 \cdot \frac{\pi}{2} \right] \cdot \Phi_{\text{ionic}} \cdot \Omega_{\text{universal}}
$$

To account for multiple-bond shortening ($\nu_{\text{bond}} \in [1.0, 3.0]$) and hydride charge-inversion expansion without `if-else` branches, we define the continuous bond-order damper $\mathcal{B}\_\{\text{scale}}$ and soft hydride gate $\mathcal{H}\_\{\text{gate}}$:

$$
\mathcal{B}_{\text{scale}}(\nu_{\text{bond}}) = \frac{1.0}{1.0 + \alpha\omega_1(\nu_{\text{bond}} - 1.0)} \cdot \left[ 1.0 - \left( \frac{\alpha\omega_1}{\pi} \right) \cdot \left( \frac{1}{2} + \frac{1}{2}\tanh\left( \frac{\nu_{\text{bond}} - 1.5}{0.05} \right) \right) \right]
$$

$$
\nu_{\text{min}} = \min(\nu_A, \nu_B), \qquad \nu_{\text{max}} = \max(\nu_A, \nu_B)
$$

$$
\mathcal{H}_{\text{gate}} = \left[ \frac{1}{2} + \frac{1}{2}\tanh\left( \frac{1.5 - \nu_{\text{min}}}{0.05} \right) \right] \cdot \left[ \frac{1}{2} + \frac{1}{2}\tanh\left( \frac{\nu_{\text{max}} - 1.5}{0.05} \right) \right]
$$

$$
\mathcal{H}_{\text{expansion}} = 1.0 + \mathcal{H}_{\text{gate}} \cdot \eta_{\text{asym}} \cdot (1.0 - \tanh(\rho_A\rho_B)) \cdot \left( \frac{\omega_1}{N(\nu_{\text{max}})\pi} \right)
$$

Finally, anchoring the modified core radii $a_{A,\text{mod}}, a_{B,\text{mod}}$ with the standardized Schomaker–Stevenson electronegativity contraction term ($c_{\text{SS}} = 0.08 \text{ \AA}$) yields the direct, closed-form equilibrium bond length $R_{\text{bond}}$ in a single vectorized tensor pass:

$$
a_{A,\text{mod}} = a_{\text{C}}(\nu_A) \cdot \mathcal{B}_{\text{scale}} \cdot \mathcal{H}_{\text{expansion}} \cdot \chi_{\mu\nu}, \qquad a_{B,\text{mod}} = a_{\text{C}}(\nu_B) \cdot \mathcal{B}_{\text{scale}} \cdot \mathcal{H}_{\text{expansion}} \cdot \chi_{\mu\nu}
$$

$$
R_{\text{bond}} = \left( a_{A,\text{mod}} + a_{B,\text{mod}} \right) - c_{\text{SS}} \cdot \sqrt{(\chi_A - \chi_B)^2 + \epsilon} \cdot (1.0 - \mathcal{H}_{\text{gate}})
$$

---
## 4. Closed-Form VSEPR Angular Baseline & 1-3 Non-Bonded Distance Parameterization ($R_{AC,\text{base}}$)

To eliminate iterative 2D knot-energy local minima (which previously caused severe angular collapse in trigonal and bent motifs such as $\text{SO}\_{2}$ and $\text{BF}\_{3}$) while preserving strictly branch-free $C^{\infty}$ differentiability, the angular baseline is reformulated into a single-pass closed-form mapping from continuous Steric Number space onto the 1-3 non-bonded Euclidean distance $R_{AC,\text{base}}$.

### 4.1 Smooth Effective Steric Number & Lone-Pair Compression

For a central atom $\nu_{C}$ bonded to $N_{\text{lig}}$ ligands with total coordination bond-order sum $\Sigma_{\text{bond}} = \sum_{k} \nu_{bk}$, the effective valence electron count $\nu_{\text{val}}$ and smooth lone-pair density $\rho_{\text{LP}}$ are derived via continuous shell gates ($\beta = 50.0$, $\epsilon = 10^{-8}$):

$$
\Theta_{2}(\nu_{C})=\frac{1}{2}+\frac{1}{2}\tanh\left(\frac{N(\nu_{C})-1.5}{0.1}\right),\qquad \Theta_{3}(\nu_{C})=\frac{1}{2}+\frac{1}{2}\tanh\left(\frac{N(\nu_{C})-2.5}{0.1}\right)
$$

$$
\nu_{\text{val}}=\nu_{C}-2.0 \,\Theta_{2}(\nu_{C})-8.0\,\Theta_{3}(\nu_{C})
$$

$$
\bar{\nu}\_{\text{LP}}=\frac{\nu_{\text{val}}-\Sigma_{\text{bond}}}{2.0},\qquad \rho_{\text{LP}}=\mathrm{softplus}_{\beta}(\bar{\nu}_{\text{LP}})=\frac{1}{\beta}\ln\left(1+e^{\beta\bar{\nu}_{\text{LP}}}\right)
$$

Defining the continuous effective Steric Number $\mathcal{S}\_{\text{eff}} = N_{\text{lig}} + \rho_{\text{LP}}$, the smooth VSEPR reference angle $\theta_{\text{VSEPR}}$ transitions continuously across linear ($\pi$), trigonal planar ($2\pi/3$), and tetrahedral ($\theta_{\text{tet}} \approx 109.4712^\circ \times \frac{\pi}{180^\circ}$) regimes with soft transition width $\tau_s = 0.12$:

$$
w_{\text{lin}}=\frac{1}{2}\left[1-\tanh\left(\frac{\mathcal{S}_{\text{eff}}-2.5}{\tau_{s}}\right)\right],\qquad w_{\text{tet}}=\frac{1}{2}\left[1+\tanh\left(\frac{\mathcal{S}_{\text{eff}}-3.5}{\tau_{s}}\right)\right],\qquad w_{\text{trig}}=1.0-w_{\text{lin}}-w_{\text{tet}}
$$

$$
\theta_{\text{VSEPR}}=w_{\text{lin}}\,\pi +w_{\text{trig}}\left(\frac{2\pi}{3}\right)+w_{\text{tet}}\,\theta_{\text{tet}}
$$

Incorporating the standardized lone-pair angular compression modulus $\kappa\_{\text{LP}} = 2.2^\circ \times \frac{\pi}{180^\circ} \approx 0.038397\text{ rad}$ modulated by the 3-body electronegativity asymmetry $\mathcal{A}\_{\text{neg}}$ yields the first-principles target angle $\theta_{\text{base}}$:

$$
\mathcal{A}_{\text{neg}}=\frac{\sqrt{\left(\nu_{C}-0.5(\nu_{S1}+\nu_{S2})\right)^{2}+\epsilon}}{\nu_{C}+0.5(\nu_{S1}+\nu_{S2})},\qquad \theta_{\text{base}}=\theta_{\text{VSEPR}}-\kappa_{\text{LP}}\cdot \rho_{\text{LP}}\cdot \left(1.0+\alpha \omega_{1}\mathcal{A}_{\text{neg}}\right)
$$

### 4.2 Generalized Law-of-Cosines Projection to 1-3 Euclidean Distance ($R_{AC,\text{base}}$)

Rather than optimizing angular coordinates directly near singular boundaries ($\theta \to 0, \pi$), $\theta_{\text{base}}$ is projected into the 1-3 non-bonded Euclidean distance $R_{AC,\text{base}}$ ($\text{Å}$) using the closed-form equilibrium bond lengths $R_{AB}, R_{BC}$ derived in Section 3:

$$
R_{AC,\text{base}}=\sqrt{R_{AB}^{2}+R_{BC}^{2}-2R_{AB}R_{BC}\cos(\theta_{\text{base}})+\epsilon}
$$

This unifies all geometric variables—both bonded ($R_{AB}, R_{BC}$) and non-bonded ($R_{AC,\text{base}}$)—into a single commensurate spatial metric ($\text{Å}$), ensuring that subsequent neural residual calibration operates on small, well-conditioned linear perturbations ( $\Delta R_{AC} \sim \mathcal{O}(10^{-2}\text{ \AA})$ ).

---

## 5. Differentiable Triangle-Inequality Manifold & Riemannian $SO(2)$ Angular Recovery

To guarantee that calibrated 1-3 distances $R_{AC,\text{cal}}$ strictly satisfy Euclidean triangle-inequality bounds without non-differentiable hard clamping (`np.clip` / `torch.clamp` gradient dead-zones), we introduce a smooth logit-sigmoid metric projection followed by exact $SO(2)$ geodesic angle recovery.

### 5.1 Smooth Triangle-Inequality Boundary Projection

For any 3-body motif $A\text{--}B\text{--}C$ with bonded lengths $R_{AB}, R_{BC} > 0$, any physically valid 1-3 distance must lie strictly inside the open interval $(R_{\min}, R_{\max})$:

$$
R_{\min}=\sqrt{(R_{AB}-R_{BC})^{2}+\epsilon_{\text{tri}}},\qquad R_{\max}=R_{AB}+R_{BC},\qquad \Delta R_{\text{span}}=R_{\max}-R_{\min}
$$

Given the normalized baseline position $u_{\text{base}} \in (0, 1)$ stabilized with $\epsilon_u = 10^{-6}$, the neural distance residual $\mathcal{R}_{AC}(\mathbf{v}\_{AC})$ (detailed in Section 6) updates the distance smoothly in logit-sigmoid space:

$$
u_{\text{base}}=\mathrm{clamp}\left(\frac{R_{AC,\text{base}}-R_{\min}}{\Delta R_{\text{span}}+\epsilon},\;\epsilon_{u},\;1.0-\epsilon_{u}\right)
$$

$$
R_{AC,\text{cal}}=R_{\min}+\Delta R_{\text{span}}\cdot \sigma\left(\mathrm{logit}(u_{\text{base}})+\mathcal{R}_{AC}(\mathbf{v}_{AC})\right),\qquad \sigma(z)=\frac{1}{1+e^{-z}}
$$

> **Note:** When $\mathcal{R}\_{AC} \to 0$ at initialization, $R_{AC,\text{cal}} \equiv R_{AC,\text{base}}$ identically, while strictly guaranteeing $R_{\min} < R_{AC,\text{cal}} < R_{\max}$ across arbitrary batched tensors without gradient vanishing.

### 5.2 Batched Riemannian $SO(2)$ Representation & Branch-Free Angle Reconstruction

From the calibrated 3-body edge lengths $(R_{AB}, R_{BC}, R_{AC,\text{cal}})$, the cosine projection $x_{i,1} = \cos\theta_{i,\text{cal}}$ on the unit circle $\mathbb{S}^1 \subset \mathbb{R}^2$ is computed in a single vectorized tensor pass:

$$
x_{i,1}=\frac{R_{AB}^{2}+R_{BC}^{2}-R_{AC,\text{cal}}^{2}}{2R_{AB}R_{BC}+\epsilon},\qquad x_{i,2}=\sqrt{\max(0,\;1.0-x_{i,1}^{2})+\epsilon_{\text{sin}}}
$$

All $B$ angular states in a molecular batch reside natively on the compact product manifold $\mathcal{M}^B = (\mathbb{S}^1)^B$ via:

$$
\mathbf{x}_i = \frac{[x_{i,1},\; x_{i,2}]^{\top}}{\Vert \mathbf{x}_i \Vert_2}
$$

This preserves full compatibility with batched Riemannian tangent-space gradients:

$$
\left(\mathbf{I}_2 - \mathbf{x}_i \mathbf{x}_i^{\top}\right)\nabla_{\mathbf{x}_i}\mathcal{L}
$$

when downstream 3D coordinate relaxation is invoked.

Finally, the calibrated valence angle $\theta_{i,\text{cal}} \in (0, \pi)$ is recovered without piecewise branching ($\epsilon_{\text{acos}} = 10^{-7}$):

$$
\theta_{i,\text{cal}} = \arccos\left( \mathrm{clamp}\left(x_{i,1},\; -1.0 + \epsilon_{\text{acos}},\; 1.0 - \epsilon_{\text{acos}}\right) \right)
$$


---
## 6. Pure Residual Neural Calibration Architecture (`calibrator_nn_v4.py`)

With the closed-form 1-3 non-bonded distance baseline ($R_{AC,\text{base}}$) and standardized covalent baseline ($R_{\text{raw}}$) eliminating severe algebraic divergences across all periods, all hardcoded molecular lookup gates ($G_{\text{tetra}}$, $G_{\text{linear}}$, $\theta_{\text{restoration}}$) are strictly prohibited. The calibration module is refactored into a pure, generalizable Residual Physics Learning layer operating purely in Euclidean length space ($\text{Å}$) to capture subtle many-body electronic and steric deviations across arbitrary polyatomic molecules.

### 6.1 Generalizable Bond Length Residual Flux

Given the permutation-invariant 1-2 bond feature tensor $\mathbf{v}\_{\text{len}} = [\nu_{\text{min}}, \nu_{\text{max}}, \nu_{\text{bond}}, R_{\text{raw}}, \Delta_{\rho}]^{T}$, a lightweight Multi-Layer Perceptron $\mathcal{R}_{\text{len}}$ predicts the continuous residual offset against reference quantum/DFT targets. Network weights are initialized within $\pm 10^{-4}$ to guarantee identity preservation at initialization:

$$
R_{\text{cal}}=R_{\text{raw}}+\mathcal{R}_{\text{len}}(\mathbf{v}_{\text{len}})
$$

### 6.2 Physics-Enriched 1-3 Non-Bonded Distance Residual Field ($\mathcal{R}_{AC}$)

To enable the 3-body distance residual network $\mathcal{R}_{AC}$ to capture subtle electronic repulsion and steric relaxation without angular boundary singularities ($\theta \to 0, \pi$), the input feature vector $\mathbf{v}\_{AC} \in \mathbb{R}^{10}$ integrates atomic invariants, equilibrium 1-2 bond lengths, and the closed-form 1-3 baseline distance derived in Sections 2 and 4:

$$
\mathbf{v}_{AC}=\left[\nu_{C},\;\nu_{S,\min},\;\nu_{S,\max},\;\nu_{b1},\;\nu_{b2},\;\rho_{C},\;\rho_{\text{LP}},\;R_{AB},\;R_{BC},\;R_{AC,\text{base}}\right]^{T}
$$

Rather than predicting raw angles in logit space, the scalar residual $\mathcal{R}\_{AC}(\mathbf{v}_{AC})$ directly modulates the smooth triangle-inequality logit-sigmoid projection defined in Section 5.1:

$$
R_{AC,\text{cal}}=R_{\min}+\Delta R_{\text{span}}\cdot \sigma\left(\mathrm{logit}(u_{\text{base}})+\mathcal{R}_{AC}(\mathbf{v}_{AC})\right),\qquad \sigma(z)=\frac{1}{1+e^{-z}}
$$

> **Note:** Operating in triangle-inequality logit-sigmoid space guarantees $R_{\min} < R_{AC,\text{cal}} < R_{\max}$ strictly without hard clamping discontinuities, while reducing identically to $R_{AC,\text{base}}$ when $\mathcal{R}_{AC} \to 0$.

The calibrated equilibrium valence angle $\theta_{\text{cal}} \in (0, \pi)$ is then recovered deterministically via the branch-free Law-of-Cosines folding derived in Section 5.2.

### 6.3 Length-Unified Multi-Flux Objective and Pseudo-Force Guardrail

By formulating both 1-2 bond calibration ($R_{\text{cal}}$) and 1-3 non-bonded calibration ($R_{AC,\text{cal}}$) natively in Angstroms ($\text{Å}$), all primary spatial loss terms share identical physical units ($\text{Å}^{2}$), augmented by a smooth radian consistency term:

$$
\mathcal{E}_{\text{total, v3}}=\frac{1}{M}\sum_{i=1}^{M}\left(R_{\text{cal}}^{(i)}-R_{\text{ref}}^{(i)}\right)^{2}+\lambda_{AC}\frac{1}{N}\sum_{j=1}^{N}\left(R_{AC,\text{cal}}^{(j)}-R_{AC,\text{ref}}^{(j)}\right)^{2}+\lambda_{\text{rad}}\frac{1}{N}\sum_{j=1}^{N}\left(\theta_{\text{cal}}^{(j)}-\theta_{\text{ref}}^{(j)}\right)^{2}
$$

Where $\lambda_{AC} \approx 1.0$ and $\lambda_{\text{rad}} \approx 0.5$. The resulting analytical pseudo-force field $\mathbf{F}\_{\text{pseudo}} = -\nabla_{\mathbf{X}} \mathcal{E}_{\text{total, v3}}$ provides an ultra-fast, $C^{\infty}$-smooth physical guardrail signal for downstream molecular generative models and screening pipelines.
