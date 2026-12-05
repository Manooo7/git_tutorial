# CLAUDE.md — SHARC-enabled Adaptive pVQD (H₂ → LiH, ideal vs. noisy)

Project-level instructions and the verified record of what this code does, what was checked,
and what is (and is not) valid.  **Read §0 and §9 before changing anything.**  Every number below
was produced by the scripts in this folder (results in `results/*.pkl`, figures in `figures/`).

---------------------------------------------------------------------------------------------------

## 0. Quick start / ground rules

**Environment.**  The global Python on this machine is broken for this project (matplotlib built
against NumPy 1.x while NumPy 2.4 is installed; `pyscf` missing; `qiskit_aer`/`qiskit_ibm_runtime`
incompatible with the global Qiskit).  Use the dedicated venv (outside OneDrive on purpose):

```powershell
& "$env:USERPROFILE\.venvs\sharc_pvqd\Scripts\python.exe" validation\validate_core.py
```

Verified versions: Python 3.11.4, numpy 2.4.6, scipy 1.17.1, matplotlib 3.11.2, pyscf 2.15.1
(Windows wheel), qiskit 2.6.2, qiskit-aer 0.18.4, qiskit-ibm-runtime 0.52.1.
`numpy >= 2.0` is required (`np.bitwise_count`).

**Reproduce everything** (from this folder, with the venv python as `py`):

| command | what | wall time |
|---|---|---|
| `py validation/validate_core.py` | independent checks of the library (§3) | 10 s |
| `py validation/validate_qiskit_backend.py` | Qiskit back-end == library; noisy gradients | 15 s |
| `py run_h2_lih.py exact H2` / `exact LiH` | exact references (+ analytic Rabi for H₂) | s |
| `py run_h2_lih.py ideal H2` / `ideal LiH` | ideal adaptive pVQD, matched settings | < 1 min |
| `py run_h2_lih.py ideal_tight LiH full sharc_c0_0.01` | original (tight) ideal settings | 1.5 min |
| `py run_h2_lih.py ideal_fixed H2` / `ideal_fixed LiH full sharc_c0_0.01` | fixed-ansatz control, ideal | < 1 min |
| `py run_h2_lih.py noisy_fixed H2` | fixed-ansatz pVQD on FakeManilaV2 | 30 s |
| `py run_h2_lih.py noisy_fixed LiH sharc_c0_0.01` | fixed-ansatz pVQD on FakeJakartaV2 | 8 min |
| `py run_h2_lih.py noisy H2 full --steps=10` | adaptive pVQD **as written**, FakeManilaV2 | ~15 min |
| `py run_h2_lih.py noisy LiH sharc_c0_0.01 --steps=10` | adaptive pVQD as written, FakeJakartaV2 | 15 min |
| `py run_h2_lih.py trotter H2` / `trotter LiH` | uncompressed Trotter circuit on the device | 1 / 60+ min |
| `py run_h2_lih.py ablation H2` | which noise channel biases learning | 2 min |
| `py validation/noise_threshold_scan.py` | learned-dynamics error vs gate error | 1 min |
| `py run_h2_lih.py budget` | signal contrast + shot budget (needs noisy runs) | 2 min |
| `py plot_h2_lih.py` | all `figures/fig*H2*`, `figLiH*`, `fig_signal*` | 20 s |

The original LiH-only scripts `run_experiments.py` / `make_plots.py` still work (they use the
library's own depolarising model) and produced the original `fig1…fig6*.png` in the root folder.

**Ground rules for future work**
1. Never trust a single metric.  Energy alone hides frozen dynamics (§6.3-B); fidelity alone hides
   2 mHa energy errors (§4).  Always check E(t), orbital occupations, F(t) **and** the noiseless
   evaluation of the learned θ (`fid_exact_params`, `*_par` keys).
2. Ideal and noisy runs must use the **same** `PVQDConfig` (`MATCHED` in `run_h2_lih.py`) so the
   back-end is the only difference.
3. Exact-probability (density-matrix) simulation has **no shot noise**; never quote it as a hardware
   prediction without the shot budget of §6.3-D.
4. Keep the core algorithm untouched unless a change is in the "required" list of §7.2; put
   experiments behind options (as `initial_ops=`, `backend=` were added).

---------------------------------------------------------------------------------------------------

## 1. Repository map

| file | role |
|---|---|
| [sharc_pvqd.py](sharc_pvqd.py) | library: Pauli algebra, pyscf → own Jordan–Wigner, SHARC partition/refinement, Trotter blocks, ansatz/pool, ideal (state-vector) and noisy (density-matrix, local depolarising + symmetric read-out) back-ends, exact adjoint gradients, Adaptive pVQD driver |
| [qiskit_backend.py](qiskit_backend.py) | **new** — `QiskitNoisyBackend`: same back-end API, every quantity from circuits transpiled to an IBM fake device and run on `AerSimulator(method="density_matrix")` with `NoiseModel.from_backend` + the device's asymmetric read-out matrices |
| [run_h2_lih.py](run_h2_lih.py) | **new** — H₂ → LiH study (exact, ideal, noisy, fixed-ansatz, Trotter baseline, ablation, shot budget) |
| [plot_h2_lih.py](plot_h2_lih.py) | **new** — figures for the study |
| [validation/validate_core.py](validation/validate_core.py) | **new** — independent verification of every building block |
| [validation/validate_qiskit_backend.py](validation/validate_qiskit_backend.py) | **new** — Qiskit back-end ≡ library (noiseless), gradients under FakeManila noise |
| [validation/noise_threshold_scan.py](validation/noise_threshold_scan.py) | **new** — learned-dynamics error vs 2-qubit error rate |
| [driven_sharc.py](driven_sharc.py), [run_driven_h2.py](run_driven_h2.py), [plot_driven_h2.py](plot_driven_h2.py) | **new** — driven H₂ (dipole drive), notebook adaptive-pVQD logic, c₀ = mean abs(c) (§8) |
| `SHARC_Adaptive_pVQD_LiH_driven_noisy_new.ipynb` | user notebook whose adaptive logic §8 ports |
| `run_experiments.py`, `make_plots.py`, `fig1…fig6*.png`, `README.md` | original LiH study (library noise model) |
| `results/`, `figures/`, `logs/` | outputs (pickles, PNGs, run logs) |

Changes made to the original library (all non-algorithmic, backwards compatible):
`run_adaptive_pvqd(..., backend=None, initial_ops=None)` — inject an external back-end / start from
a fixed operator list; it now also records `cx_overlap_phys` (transpiled CX, if the back-end can
report it) and `theta_hist`/`ops_hist` (per-step parameters, for post-analysis).

---------------------------------------------------------------------------------------------------

## 2. The algorithm — step by step, with equations and code H

The code implements **projected Variational Quantum Dynamics (pVQD)** [Barison, Vicentini & Carleo,
Quantum 5, 512 (2021)] with **adaptive (ADAPT-style) operator growth** using TETRIS disjoint-support
layers, plus a Hamiltonian-truncation scheme called **SHARC** that shortens the Trotter step.
It computes **real-time dynamics** |ψ(t)⟩ = e^{−iHt}|ψ₀⟩ of a molecular Hamiltonian after a quench
from a single Slater determinant. Units: Hartree atomic units (t in ħ/E_h = 24.19 as; Δt = 0.2 a.u.
= 4.8 as, t_f = 8 a.u. = 194 as).

### 2.1 Electronic Hamiltonian in an active space — `molecular_qubit_hamiltonian` ([sharc_pvqd.py:92](sharc_pvqd.py:92))

RHF orbitals (pyscf, STO-3G), CASCI active space of `ncas` spatial orbitals and `nelecas` electrons:

$$
\hat H=E_{\rm core}+\sum_{pq}\sum_{\sigma}h^{\rm eff}_{pq}\,a^\dagger_{p\sigma}a_{q\sigma}
+\frac12\sum_{pqrs}\sum_{\sigma\tau}(pq|rs)\,a^\dagger_{p\sigma}a^\dagger_{r\tau}a_{s\tau}a_{q\sigma},
$$

with $h^{\rm eff}$ and $E_{\rm core}=E_{\rm nuc}+E_{\rm frozen\,core}$ from `mc.get_h1eff()` and the
chemist-notation integrals $(pq|rs)$ from `mc.get_h2eff()`. Code: the one-body loop enforces
$\sigma=\sigma'$ (`P%2==Q%2`); the two-body loop enforces spin conservation on each electron and drops
$P=R$ or $Q=S$ (identically zero by $a^2=0$).

### 2.2 Jordan–Wigner mapping — `_jw_ladder` ([sharc_pvqd.py:87](sharc_pvqd.py:87))

Spin orbital $P=2p+\sigma$ (interleaved: α on even, β on odd qubits); qubit 0 is the **left-most**
Pauli character and the **most-significant** bit; $|1\rangle$ = occupied:

$$
a_P^\dagger=\Big(\prod_{Q<P}Z_Q\Big)\frac{X_P-iY_P}{2},\qquad
a_P=\Big(\prod_{Q<P}Z_Q\Big)\frac{X_P+iY_P}{2},\qquad
a_P^\dagger a_P=\frac{1-Z_P}{2}.
$$

Result: $\hat H=\sum_i c_i P_i$, $c_i\in\mathbb R$, $P_i\in\{I,X,Y,Z\}^{\otimes n}$ (asserted Hermitian).

### 2.3 Initial state and observables

$|\Phi_{\rm ref}\rangle=\prod_{q\in{\rm occ}}X_q|0\cdots0\rangle$ (blocks `("x", q, …)`).
Observables ([sharc_pvqd.py:824-835](sharc_pvqd.py:824)): orbital occupation
$\hat n_p=\hat n_{p\alpha}+\hat n_{p\beta}=1-\tfrac12(Z_{2p}+Z_{2p+1})$, particle number
$\hat N=\sum_q(1-Z_q)/2$, energy $\langle\hat H\rangle$ (conserved exactly: $E(t)=E(0)$).

### 2.4 SHARC partition (Step 1) — `sharc_partition` ([sharc_pvqd.py:377](sharc_pvqd.py:377))

$$
\hat H=\underbrace{\sum_{P_i\in\{I,Z\}^n}c_iP_i}_{H_e\ (\text{diagonal})}
+\underbrace{\sum_{P_i\notin\{I,Z\}^n,\,|c_i|\ge c_0}c_iP_i}_{H_{ds}}
+\underbrace{\sum_{P_i\notin\{I,Z\}^n,\,|c_i|<c_0}c_iP_i}_{H_{di}} .
$$

The `min_offdiag_keep` largest off-diagonal terms are always kept in $H_{ds}$ (a purely diagonal
generator cannot move population).

### 2.5 SHARC refinement (Step 2) — `fit_refined_operator` ([sharc_pvqd.py:395](sharc_pvqd.py:395)), `build_propagator` ([sharc_pvqd.py:656](sharc_pvqd.py:656))

$H_{di}$ is replaced by a diagonal operator on the Z-strings already present in $H_e$
($\mathcal K=\{Z_k\}$, so it costs no extra gates):
$H'_d=\sum_{k\in\mathcal K}c'_kZ_k$ with ridge least squares over a cloud of $S=60$ states
$|\varphi_s\rangle=e^{-i\epsilon_sQ_s}\cdots|\psi(\boldsymbol\theta)\rangle$ (random pool rotations,
$|\epsilon|\le0.3$), refitted every $M=5$ steps:

$$
\mathbf c'=(A^{\!\top}\!A+\lambda I)^{-1}A^{\!\top}\mathbf y,\qquad
A_{sk}=\langle\varphi_s|Z_k|\varphi_s\rangle,\quad y_s=\langle\varphi_s|H_{di}|\varphi_s\rangle,\quad\lambda=10^{-6}.
$$

$H_{\rm SHARC}=H_e+H'_d+H_{ds}$.  **Physics caveat (verified):** $H'_d$ is diagonal, so it only adds
phases; it reproduces the *energy* of $H_{di}$ near $\psi(\theta)$ but none of its population
transfer. Refinement therefore does not improve dynamics (LiH, $c_0=0.01$: F = 0.871 refined vs
0.867 dropped, §5).

### 2.6 Propagator (Step 3) — `strang_blocks` ([sharc_pvqd.py:413](sharc_pvqd.py:413))

With $D=H_e+H'_d$ (mutually commuting Z-strings, identity dropped as a global phase) and
$H_{ds}=\sum_jd_jQ_j$:

$$
U(\Delta t)=e^{-iD\Delta t/2}\Big[\prod_{j}e^{-id_jQ_j\Delta t}\Big]e^{-iD\Delta t/2},\qquad
e^{-iD\Delta t/2}=\prod_k e^{-ic_kZ_k\Delta t/2}.
$$

Each $e^{-i a P}$ is compiled as $C^\dagger\,\mathrm{CNOT\text{-}ladder}^\dagger\,R_Z(2a)\,\mathrm{CNOT\text{-}ladder}\,C$
($C$: $H$ for X, $HS^\dagger$ for Y), i.e. $2(w-1)$ CNOTs for weight $w$ (`rotation_cost`).

**Order (verified, §3):** the split is symmetric only between $D$ and $H_{ds}$; the inner product
over non-commuting $Q_j$ is first-order Lie–Trotter. Local error
$\|e^{-iH\Delta t}-U\|=\tfrac{\Delta t^2}{2}\big\|\sum_{j<k}d_jd_k[Q_j,Q_k]\big\|+O(\Delta t^3)$:
**globally first order** whenever the $H_{ds}$ terms do not commute (LiH), second order only when they
do (H₂, whose four double-excitation strings commute). The docstring's "Strang" is therefore
misleading for LiH. A fully symmetric ordering (forward half-steps then reversed half-steps) restores
second order (measured local order 3.0, 22× smaller error for LiH at Δt = 0.2).

### 2.7 Ansatz and operator pool — `Ansatz` ([sharc_pvqd.py:302](sharc_pvqd.py:302)), `operator_pool` ([sharc_pvqd.py:328](sharc_pvqd.py:328))

$$
|\psi(\boldsymbol\theta)\rangle=V(\boldsymbol\theta)|\Phi_{\rm ref}\rangle,\qquad
V(\boldsymbol\theta)=e^{-i\theta_KP_K/2}\cdots e^{-i\theta_1P_1/2}\quad(P_1\text{ acts first}).
$$

Pool: all single-qubit X, Y; all two-qubit Paulis except ZZ; all weight-4 X/Y strings (the
Z-string-free "qubit-excitation" generators of double excitations).  Sizes: 72 (4 qubits),
372 (6 qubits). **The pool is not particle-number or $S_z$ conserving** (§6.3-F).

### 2.8 One pVQD step — cost, gradient, optimiser ([sharc_pvqd.py:690-723](sharc_pvqd.py:690))

$$
\boldsymbol\theta_{n+1}=\boldsymbol\theta_n+\mathrm d\boldsymbol\theta^*,\qquad
\mathrm d\boldsymbol\theta^*=\arg\max_{\mathrm d\boldsymbol\theta}F(\mathrm d\boldsymbol\theta),\qquad
F(\mathrm d\boldsymbol\theta)=\big|\langle\Phi_{\rm ref}|V^\dagger(\boldsymbol\theta_n+\mathrm d\boldsymbol\theta)\,U(\Delta t)\,V(\boldsymbol\theta_n)|\Phi_{\rm ref}\rangle\big|^2 .
$$

On hardware $F$ is the probability of $0\cdots0$ of the circuit
$X_{\rm occ}\,V^\dagger(\boldsymbol\theta_n+\mathrm d\boldsymbol\theta)\,U\,V(\boldsymbol\theta_n)\,X_{\rm occ}|0\cdots0\rangle$
(compute–uncompute; `Backend.fidelity`, `QiskitNoisyBackend.fidelity`).
Step infidelity $I_n=1-F(\mathrm d\boldsymbol\theta^*)$. Warm start: $\mathrm d\boldsymbol\theta^{(0)}_{n}=\mathrm d\boldsymbol\theta^*_{n-1}$.
Optimiser: BFGS (`gtol`) on $1-F$.

Gradient (parameter shift, exact because every generator $P_k/2$ has eigenvalues $\pm\tfrac12$):

$$
\frac{\partial F}{\partial\theta_k}=\tfrac12\Big[F(\theta_k+\tfrac\pi2)-F(\theta_k-\tfrac\pi2)\Big].
$$

It stays **exact under gate noise** as long as the noise channels do not depend on θ (true for IBM
devices: θ enters only through virtual $R_Z$; verified to 1e-11 under FakeManila noise). The
library's noisy branch uses an equivalent forward/adjoint density-matrix sweep (`Backend.sweep`).

### 2.9 Adaptive growth (Step 4) — TETRIS layers ([sharc_pvqd.py:726-797](sharc_pvqd.py:726))

While $I_n>\varepsilon$ and fewer than `max_layers_per_step` layers were added this step:
1. for every pool operator $P$ compute $g_P=|\partial F/\partial\varphi|_{\varphi=0}$ for
   $V\to e^{-i\varphi P/2}V$ ("append": first gate after $U$ in $V^\dagger$) and $V\to Ve^{-i\varphi P/2}$
   ("prepend": right after the reference); keep the position with the larger max gradient;
2. TETRIS: take operators in decreasing $g_P\ (\ge g_{\min})$ with mutually **disjoint supports**;
3. append them with zero angle and re-optimise all parameters;
4. *noisy only:* keep the layer only if the calibrated infidelity (2.10) drops below
   `accept_ratio` × its previous value, otherwise undo and stop growing this step.

### 2.10 Noisy estimators — read-out and the "twin" calibration ([sharc_pvqd.py:710](sharc_pvqd.py:710))

Measured all-zero probability with independent asymmetric read-out
($e^{(q)}_0=P(1|0)$, $e^{(q)}_1=P(0|1)$):

$$
\tilde F(\mathrm d\boldsymbol\theta)=\mathrm{Tr}\!\Big[\tilde\Pi_0\;\mathcal N_{V^\dagger(\boldsymbol\theta+\mathrm d\boldsymbol\theta)}\circ\mathcal N_U\circ\mathcal N_{V(\boldsymbol\theta)}(\rho_{\rm ref})\Big],\qquad
\tilde\Pi_0=\sum_b\prod_q\big[(1-e_0^{(q)})\delta_{b_q0}+e_1^{(q)}\delta_{b_q1}\big]|b\rangle\langle b| .
$$

A measured Pauli expectation becomes $\langle\bigotimes_{q\in S}\big[(e_1-e_0)I+(1-e_0-e_1)P_q\big]\rangle$
(`QiskitNoisyBackend._measured_operator`; the library uses the symmetric case $(1-2p)^{w}$).

Because the raw $\tilde I$ has a noise floor ≫ ε, the code calibrates with a **zero-angle twin**
(same gates, $U\to U(0)=\mathbb 1$, $\mathrm d\boldsymbol\theta=0$, ideal value 1):

$$
F_c=\frac{\tilde F-2^{-n}}{\tilde F_{\rm ref}-2^{-n}},\qquad I_c=1-F_c .
$$

This is exact **iff** the whole circuit acts as a global depolarising channel
$\mathcal N(\rho)=p\rho+(1-p)\mathbb 1/2^n$ with $p$ independent of $\mathrm d\boldsymbol\theta$, because
then $\tilde F=pF+(1-p)2^{-n}$. §6 shows this assumption fails for realistic (local, non-unital) noise.

### 2.11 Energy read-out (Step 5)

$E(t)=\langle H_{\rm SHARC}-H'_d+H_{di}\rangle=\langle H\rangle$ — an identity, so the estimator is the
plain energy; it still requires measuring all groups of $H$ (`record()`).

### 2.12 Error budget of ideal pVQD (derived; used to choose ε)

With the Fubini–Study angle $\Theta(\phi,\psi)=\arccos|\langle\phi|\psi\rangle|$ (a metric, unitarily
invariant), exact state $\chi_n$, Trotter error $\delta_T=\|e^{-iH\Delta t}-U\|$:

$$
\Theta(\psi_{n+1},\chi_{n+1})\le\Theta(\psi_{n+1},U\psi_n)+\Theta(U\psi_n,U\chi_n)+\Theta(U\chi_n,e^{-iH\Delta t}\chi_n)
\;\Rightarrow\;
\Theta_N\le\sum_{n=1}^{N}\arcsin\sqrt{I_n}+N\delta_T,\qquad F_N\ge\cos^2\Theta_N .
$$

Step errors add **in amplitude**, so for a target final infidelity δ one needs
$\varepsilon\lesssim(\sqrt\delta/N)^2$, e.g. $\varepsilon\approx6\times10^{-6}$ for δ = 1 % over 40 steps.
This is why the matched setting ε = 10⁻⁴ gives LiH F = 0.970 while ε = 10⁻⁵ gives 0.999 (§5).

### 2.13 Exact references

$\chi(t)=e^{-iHt}\psi_0$ by full diagonalisation (`exact_evolution`). For H₂ additionally the
analytic two-level (Rabi) solution in span{|1100⟩, |0011⟩} (all other couplings of HF vanish):

$$
H_{2\times2}=\begin{pmatrix}E_{\rm HF}&g\\ g&E_D\end{pmatrix},\quad
P_D(t)=\frac{4g^2}{\Omega^2}\sin^2\frac{\Omega t}{2},\quad\Omega=\sqrt{\Delta^2+4g^2},\quad
\langle\hat n_{\sigma_u^*}\rangle=2P_D(t),
$$

with $E_{\rm HF}=-1.116999$, $E_D=0.474751$, $g=0.180931$ Ha → Ω = 1.6324 Ha, period 3.849 a.u.,
max transfer 4.91 %.

---------------------------------------------------------------------------------------------------

## 3. Independent verification of the implementation (`validation/`)

All checks compare against code paths that do **not** reuse the library (Kronecker products,
`scipy.linalg.expm`, pyscf FCI matrices, finite differences, explicit Kraus maps). All PASS.

| check | result |
|---|---|
| Pauli product table & qubit ordering vs `np.kron` | exact (0.0) |
| JW CAR $\{a_p,a_q^\dagger\}=\delta_{pq}$, $\{a_p,a_q\}=0$, $a^\dagger a=(1-Z)/2$ | exact |
| H₂ qubit H: **full spectrum in every (N_α,N_β) sector** vs pyscf FCI matrices | 4e-16 Ha |
| LiH qubit H: full spectrum, every sector | 1.5e-14 Ha |
| $[H,\hat N]=[H,\hat S_z]=0$, no inter-sector coupling | exact |
| H₂ E₀ = −1.13730604 Ha vs literature (Qiskit-Nature, 0.735 Å) −1.137306 | ✓ |
| LiH E₀ = −7.88107204 = CASCI; full-space FCI −7.88232438 → active-space error **1.25 mHa** | ✓ |
| LiH CAS = MOs 2,3,6 are pure σ (px/py weight 0); 1s core frozen, π pair (MOs 4,5) dropped | ✓ |
| $e^{-iaP}$ on vectors / density matrices, $V(\theta)|\Phi\rangle$ vs `expm` | 1e-16 |
| Trotter local order: H₂ 3.00, **LiH 2.01** (symmetric variant 3.00) | see §2.6 |
| gradients: param-shift vs FD (ideal 2e-11), adjoint sweep vs FD (noisy 1e-10) | ✓ |
| `depolarize_dm` vs explicit Pauli twirl; read-out damping $(1-2p)^w$ | 1e-17 / exact |
| Qiskit back-end, noise off: transpiled circuits ≡ library ($F$, $\rho$, $E$) | 1e-14 |
| Qiskit back-end, FakeManila noise: param-shift vs FD gradient | 8e-12 |

Conclusion: Hamiltonian construction, mapping, circuits, propagator and gradients are **correct**.
The only implementation-level inaccuracy is the "Strang" claim of §2.6.

---------------------------------------------------------------------------------------------------

## 4. H₂ — validation system

STO-3G, R = 0.735 Å, full space (2e, 2o) → **4 qubits, 15 Pauli terms** (11 diagonal, 4 off-diagonal
XXYY-type with |c| = 0.0452, max weight 4). Quench from HF |1100⟩
($\langle H\rangle=-1.116999$, overlap 0.9876 with the ground state). Δt = 0.2 a.u., 40 steps.
**SHARC is trivial for H₂:** every off-diagonal coefficient exceeds any sensible $c_0$, so
$H_{di}=\varnothing$ and SHARC ≡ full H (48 logical CX per step). H₂ validates the pVQD core and the
noise handling, not the truncation.

| run (matched settings) | F(t=8) | min F | max abs(E−E_exact) | max abs(Δ⟨n_σu*⟩) | #θ | CX / overlap circuit |
|---|---|---|---|---|---|---|
| ideal adaptive | 1.0000 | 1.0000 | 2.41 mHa | 0.0058 | 2 | 71 logical |
| ideal fixed-ansatz (ops of the adaptive run) | 1.0000 | 1.0000 | 0.37 mHa | 0.0009 | 2 | 72 logical |
| FakeManila fixed-ansatz | 0.916 | 0.874 | 194.5 mHa raw / 103 mHa RO-mitigated | 0.067 | 2 | **96** transpiled |
| FakeManila adaptive (as written), 10 steps (t=2) | 0.678 (t=2) | 0.678 | 344 mHa raw / 273 mHa RO-mit. | – | **33** | 170 transpiled |
| FakeManila uncompressed Trotter $U^k$ | 0.067 at k = 10 | | | ≈ 0.8 | – | 776 (k=10) … 3094 (k=40) |

Ideal findings
* The adaptive pVQD finds the minimal 2-parameter ansatz (relative amplitude + relative phase of the
  2-level system; selected generators `YYYX`, `YYYY`) and reproduces the analytic Rabi oscillation
  to 1e-3 electrons, with step infidelities ≈ 1e-13. **The ideal algorithm is valid for H₂.**
* The 2.4 mHa energy offset of the adaptive run is **not** Trotter error: at step 1 the 1-parameter
  ansatz reached $I=3.3\times10^{-5}<\varepsilon=10^{-4}$, was accepted, and that error was then
  propagated faithfully. Energy is first-order sensitive to state error ($\delta E\approx2g\sqrt I$)
  while fidelity is second order — use ε well below the target (cf. §2.12). The fixed-ansatz run
  (no step-1 truncation) has 0.37 mHa.

Figure: [figures/figH2_ideal_vs_noisy.png](figures/figH2_ideal_vs_noisy.png).

---------------------------------------------------------------------------------------------------

## 5. LiH — extension

STO-3G, R = 1.6 Å, CAS(2e, 3 σ orbitals = MOs 2, 3, 6) → **6 qubits, 118 Pauli terms** (22 diagonal,
96 off-diagonal, max weight 6). E_HF = −7.861865, E₀ = −7.881072 Ha (= CASCI; FCI −7.882324).
Quench from |σ*²⟩ (qubits 2, 3; ⟨H⟩ = −7.178009, 0.70 Ha above E₀, spread over many excited
eigenstates: largest overlaps 0.39, 0.35, 0.20). Physically consistent: N and S_z conserved, the
active space is the standard frozen-core/no-π LiH model (1.25 mHa below FCI for the ground state;
for a highly excited quench the dropped π² configurations matter more — the CAS is a *model*, not
converged dynamics). The Jordan–Wigner register needs 6 qubits; two Z₂ symmetries (N_α, N_β parity)
would allow tapering to 4 (not done, §7.3).

SHARC partition at Δt = 0.2: $c_0=0.005$: 64 terms kept in $H_{ds}$, 32 in $H_{di}$
($\|H_{di}\|_1=0.081$ Ha), 468 CX/step; $c_0=0.01$: 32 / 64 ($\|H_{di}\|_1=0.325$ Ha), 244 CX/step;
full H: 660 CX/step.

| ideal run | ε | F(t=8) | max abs(ΔE) | max abs(Δ⟨n_σ*⟩) | #θ | mean logical CX (overlap) |
|---|---|---|---|---|---|---|
| full H, adaptive | 1e-4 (matched) | 0.970 | 9.2 mHa | 0.016 | 24 | 773 |
| full H, adaptive | 1e-5 (original) | **0.999** | 3.0 mHa | 0.003 | 31 | 861 |
| SHARC c₀=0.005 | 1e-4 | 0.956 | 2.7 mHa | 0.086 | 20 | 562 |
| SHARC c₀=0.01 | 1e-4 | 0.871 | 11.5 mHa | 0.272 | 16 | 295 |
| SHARC c₀=0.01 | 1e-5 (original) | 0.921 | 11.0 mHa | 0.268 | 27 | 370 |
| SHARC c₀=0.01, no refinement | 1e-4 | 0.867 | 6.2 mHa | 0.266 | 14 | 291 |
| full H, fixed ansatz | 1e-4 | 0.990 | 12.5 mHa | 0.009 | 24 | 868 |
| SHARC c₀=0.01, fixed ansatz | 1e-4 | 0.867 | 7.7 mHa | 0.260 | 16 | 356 |

Ideal findings
* With the full H and a tight ε the ideal adaptive pVQD tracks the exact LiH dynamics
  (F = 0.999 at t = 8): **the ideal algorithm is valid for LiH.** The original study is reproduced
  (0.9990 vs 0.9995, 0.921 vs 0.925 reported).
* SHARC truncation trades accuracy for depth: $c_0=0.01$ halves the CNOTs but the σ* occupation is
  wrong by 0.27 electrons at t = 8. The refinement does not help dynamics (diagonal $H'_d$, §2.5).
* ε controls the result as predicted by §2.12.

Figures: [figures/figLiH_ideal_sharc_variants.png](figures/figLiH_ideal_sharc_variants.png),
[figures/figLiH_sharc_c0_0.01_ideal_vs_noisy.png](figures/figLiH_sharc_c0_0.01_ideal_vs_noisy.png).

---------------------------------------------------------------------------------------------------

## 6. Ideal vs noisy simulation

### 6.1 Noise model choice

* **FakeManilaV2 works with Qiskit 2.6** via `qiskit_ibm_runtime.fake_provider` (V2 fake backends;
  the V1 `qiskit.providers.fake_provider.FakeManila` no longer exists in Qiskit ≥ 1.0).
  5 qubits, linear 0–1–2–3–4, basis {cx, rz, sx, x}; median CX error 1.0e-2 (0.57–1.39 %),
  CX 345 ns, sx 3.5e-4, read-out 2.2 % (qubit 2: 7 % / 12 %), T1 145 µs, T2 54 µs.
* **H₂ → FakeManilaV2**, physical layout [1, 2, 3, 4] (lowest CX error chain; qubit 2's poor read-out
  is unavoidable on any 4-chain).
* **LiH → FakeJakartaV2.** FakeManila has 5 qubits, the JW LiH model needs 6, so FakeManila is
  *not applicable*. Jakarta is a 7-qubit Falcon r5.11H of the same generation with the closest noise
  (CX 0.90 %, read-out 2.5 %, T1 118 µs, T2 34 µs; Lagos was rejected for 17 % median read-out).
  Layout chosen once by SABRE on one Trotter step ([5, 3, 6, 0, 1, 2]) and then frozen, so every
  circuit (incl. the twin) sees identical noise.
* Simulation: `AerSimulator(method="density_matrix")` + `NoiseModel.from_backend` (depolarising +
  thermal relaxation on sx/x/cx; rz noiseless), device read-out matrices applied analytically,
  **exact probabilities (infinite shots)**. Each circuit structure is transpiled once
  (optimization_level 1, fixed layout, SABRE routing) with symbolic angles; zero angles keep their
  CNOTs, as on hardware. Not modelled: idle-time decoherence (no delay scheduling), crosstalk,
  leakage, drift, shot noise (treated analytically in §6.3-D).

### 6.2 Assumptions: ideal vs noisy

| | ideal state-vector | noisy (FakeManila/Jakarta, as implemented) |
|---|---|---|
| state at time $t_n$ | $V(\theta_n)\lvert\Phi\rangle$, pure | $\mathcal N_V(\theta_n)(\rho_{\rm ref})$, re-prepared every step (noise does **not** accumulate through the state) |
| cost | exact $F$ | $\tilde F$ with gate + read-out noise |
| calibration | none | twin $F_c$; exact only for global depolarising noise |
| gradient | parameter shift | parameter shift, exact for θ-independent noise |
| adaptive trigger | $I<\varepsilon$ reachable | requires $I_c<\varepsilon$, i.e. **calibration floor < ε** |
| operator selection | ranking by exact gradients | ranking by noisy gradients (biased, §6.3-F) |
| connectivity | all-to-all | routed (SWAPs): H₂ 76 → 96–108 CX, LiH 280 → 486–600 CX |
| measurements | exact | exact probabilities here; on hardware shot-limited (§6.3-D) |

### 6.3 Findings under noise

**A. Depth is bounded (the point of pVQD).** The uncompressed Trotter circuit on the device is
destroyed within a few steps (H₂: F = 0.067 at k = 10, 776 CX; LiH: F ≈ 0.018 ≈ the 6-qubit mixed
floor at k = 10), whereas pVQD re-prepares a fixed-depth state (H₂: 96 CX). This part of the method
is sound and is the reason to use pVQD at all.

**B. Gate noise biases the learned parameters → dynamics freezes (H₂ and LiH).**
H₂ fixed-ansatz on FakeManila: the learned θ, evaluated noiselessly, has max
⟨n_σu*⟩ = 0.005 versus the exact Rabi amplitude 0.098 — the oscillation is not learned; F stays
≥ 0.87 only because H₂ barely moves (and E stays near E_exact because E(HF) = E_exact —
**energy cannot detect this failure**). LiH fixed-ansatz on Jakarta: learned ⟨n_σ*⟩ stays 1.998
(exact 2 → 1.245); learned-θ fidelity 0.30, noisy-state fidelity 0.11 at t = 8.

*Mechanism (derived + measured).* Expanding each noisy gate as $(1-\epsilon_k)\,\mathrm{id}+\epsilon_k\mathcal E_k$,

$$
\tilde F(\boldsymbol\phi)=P_0\,F(\boldsymbol\phi)+\sum_k\epsilon_kF_k(\boldsymbol\phi)+O(\epsilon^2),
\qquad
\delta\boldsymbol\phi\approx-\big[P_0\nabla^2F\big]^{-1}\sum_k\epsilon_k\nabla F_k(\boldsymbol\phi^*),
$$

where $F_k$ is the overlap with error $\mathcal E_k$ inserted after gate $k$. The error terms break the
$V/V^\dagger$ mirror symmetry and have non-zero gradient at the optimum; the twin divides by a
constant and cannot remove a **φ-dependent** term. Crucially, $\nabla F_k(\boldsymbol\phi^*)$ does
not vanish as Δt → 0 while the true update $\mathrm d\boldsymbol\theta^*=O(\Delta t)$, so the
**relative error grows like $1/\Delta t$**. Measured (H₂, FakeManila, one step from the same θ):
$|\mathrm d\theta^*_{\rm ideal}|$ = 0.018, 0.036, 0.072, 0.143, 0.276 rad for Δt = 0.05 … 0.8, while
$|\mathrm d\theta^*_{\rm noisy}-\mathrm d\theta^*_{\rm ideal}|$ = 0.166, 0.169, 0.174, 0.182, 0.184 rad
— constant. Along the ideal update direction the calibrated noisy cost peaks at s = 0.5–0.9
instead of 1 (local depolarising only: 0.7–0.9).

*Ablation (fixed ansatz, H₂, FakeManila parameters):* read-out only → learned dynamics exact
(I_c ≈ 1e-14); local depolarising gates only (unital!) → max learned ⟨n⟩ 0.016; T1/T2 only → 0.005;
all gate noise → 0.005. **Read-out error is fully handled by the calibration; any gate noise at the
1 % level is not.**

*Required hardware quality (library depolarising model, p₁ = p₂/10):* max error of the learned
⟨n_σu*⟩ = 0.079, 0.062, 0.034, 0.012, 0.0037, 0.0005 for p₂ = 1e-2, 3e-3, 1e-3, 3e-4, 1e-4, 3e-5 —
roughly linear in p₂. Error < 10 % of the signal needs **p₂ ≲ 3×10⁻⁴** (≈ 30× better than
FakeManila); at p₂ ≤ 3×10⁻⁴ the calibrated infidelity also falls below ε, so the adaptive trigger
works again.

*Tested and rejected mitigations:* (i) point-wise twin $V(\theta+\phi)U(0)V^\dagger(\theta+\phi)$
over-corrects (argmax runs to the edge of the scan); (ii) linear ZNE with global folding (λ = 1, 3)
does not move the argmax — at λ = 3 the contrast is already ~85 % gone (outside the linear regime).

Figure: [figures/figH2_noise_bias_diagnostics.png](figures/figH2_noise_bias_diagnostics.png).

**C. The adaptive loop as written runs away under noise.** The calibrated infidelity has a floor
(H₂ fixed ansatz: 1.1e-3; LiH: 4.4e-4) above ε = 10⁻⁴, so the growth branch fires at every step;
each new layer can lower $I_c$ by ≥ 10 % by partly fitting the noise and is accepted. Result:
H₂ adaptive on FakeManila grows 2 → 33 parameters by t = 2 (ideal: 2), F_exact 0.68, E off by 340 mHa;
LiH adaptive on Jakarta 6 → 19 parameters by t = 2, F_exact 0.716 (ideal 0.986). Per-step cost
grows with the ansatz (H₂: > 80 min for steps 11–15 alone), so both noisy adaptive runs were
**truncated to 10 steps (t = 2 a.u.)**; full-length runs are not informative and not affordable.
The calibration can also err the other way: in the LiH adaptive run $I_c$ is clipped to exactly 0 at
several steps, i.e. the calibrated fidelity exceeded 1 — the twin over-estimates the noise there, and
the trigger wrongly reports convergence.

**D. Signal contrast and shot budget (hardware feasibility).** The usable signal is
$c=\tilde F_{\rm ref}-2^{-n}$. With $N_s$ shots,
$\mathrm{Var}(I_c)\approx\tilde F(1-\tilde F)/(N_sc^2)$ (twin variance adds a similar term), so resolving
$\sigma(I_c)=\varepsilon$ needs $N_s=\tilde F(1-\tilde F)/(\varepsilon c)^2$ shots **per cost evaluation**
(gradients need $2K$ of them, BFGS dozens of iterations, 40 steps).
Measured contrast / shots (ε = 10⁻⁴): see `results/signal_budget.pkl` and
[figures/fig_signal_and_shot_budget.png](figures/fig_signal_and_shot_budget.png).
Along the noisy adaptive trajectories: **H₂/FakeManila** contrast 0.25–0.40 (median 0.28, shrinking as the ansatz grows) →
median **2.9×10⁸ shots per cost evaluation**; **LiH c₀=0.01/FakeJakarta** contrast 0.063–0.078 →
median **1.4×10⁹ shots**. (Fixed-ansatz LiH, 600 CX, is worse.) Even relaxing ε to 10⁻² only
divides these by 10⁴, so a hardware run at ε = 10⁻⁴ is out of reach for both molecules.
BFGS with `gtol = 1e-6` on a shot-noise-limited cost is in any case not meaningful; a
stochastic optimiser (SPSA/Adam with shot-noise-aware stopping) would be required.

**E. Prepared-state noise.** Even with correct θ, the reported state is $\mathcal N_V(\theta)$:
raw H₂ energy is 195 mHa off (103 mHa after perfect read-out mitigation), ⟨N⟩ leaks by 0.17–0.20
electrons (both systems). Observables need error mitigation (read-out mitigation, N/S_z
post-selection, ZNE on the *observable*, which is far easier than on the cost).

**F. Noisy operator selection is biased and breaks symmetry.** Under FakeManila noise the gradient
ranking changes (ideal top: `YYYY`/`YYXX`/`YXXY`, noisy top: `XXXY`, a duplicate of the existing
generator). For LiH the noisy adaptive ansatz contains only weight-1/2 Paulis (e.g. `IIIXII`),
none of the weight-4 double-excitation generators the ideal run chooses; single X/Y and most
2-qubit Paulis do not conserve N or S_z (even ideally the learned LiH state leaks ⟨N⟩−2 = 0.016).

---------------------------------------------------------------------------------------------------

## 7. Final assessment

### 7.1 Verdict

| question | answer |
|---|---|
| Is the implementation mathematically/numerically correct? | **Yes** — every component verified independently (§3). Only the "Strang/2nd-order" label is wrong for non-commuting $H_{ds}$ (it is 1st order). |
| Valid for H₂ (ideal)? | **Yes.** Exact Rabi dynamics, F = 1.0000, 2 parameters. |
| Valid for LiH (ideal)? | **Yes**, with full H and ε ≲ 1e-5 (F = 0.999). SHARC with $c_0\ge0.01$ gives qualitatively wrong pair-transfer (Δn ≈ 0.27); $c_0=0.005$ is a reasonable compromise (F = 0.956 at ε = 1e-4). |
| Valid under FakeManila (H₂) / FakeJakarta (LiH) noise? | **No.** Even with exact probabilities (no shot noise): gate noise biases each step by a Δt-independent amount, freezing the learned dynamics; the adaptive loop runs away; LiH circuits (486–600 CX after routing) leave a contrast of only ~3 %. Only the bounded-depth property survives. |
| Which noise model? | FakeManilaV2 for H₂ (compatible with Qiskit 2.6). FakeManila is incompatible with LiH (5 < 6 qubits) → FakeJakartaV2 (same Falcon generation, closest error rates). |
| What hardware would suffice? | 2-qubit error ≲ 3×10⁻⁴ for H₂-sized circuits (§6.3-B), and correspondingly less for LiH's 5–6× deeper circuits; plus shot budgets of §6.3-D. |

### 7.2 Changes **required for correctness** (minimal; none applied to the core algorithm)

1. **Documentation/claim fix:** `strang_blocks` is globally first order when $H_{ds}$ terms do not
   commute. Either rename/document it, or (if second order is wanted) use the symmetric ordering
   validated in `validate_core.py` (`step_error(..., symmetric=True)`).
2. **Choose ε from the error budget,** $\varepsilon\lesssim\delta/N^2$ (§2.12); ε = 1e-4 over 40 steps
   is too loose for 1 % final accuracy.
3. **Noisy adaptive stopping rule is broken by construction:** with a calibration floor > ε the loop
   never stops. A correct noisy variant must (a) estimate the floor (e.g. from a converged step or
   the twin-of-twin) and use $\varepsilon_{\rm eff}=\max(\varepsilon, \text{floor}+k\sigma_{\rm shot})$,
   and (b) cap parameters/CNOTs. Without this the noisy run is not a faithful algorithm.
4. **Noisy pVQD is biased; do not report noisy-learned dynamics as converged** unless the gate error
   is below the §6.3-B threshold or the bias is removed (no tested cheap fix works at 1 % error).
5. **Hardware fit:** LiH (6 JW qubits) cannot run on FakeManila (5 qubits); use a ≥ 6-qubit device
   or tapering.

### 7.3 Optional improvements (help, but are not needed for ideal correctness)

* **Fixed ansatz from classical screening** (operators selected on a simulator, only θ learned on
  hardware): removes noise-driven operator selection and runaway (implemented as `*_fixed` modes),
  but not the parameter bias.
* **Symmetry-adapted pool** (N- and S_z-conserving generators, e.g. qubit-excitation operators) and
  **N/S_z post-selection** of measured observables.
* **Qubit tapering** (H₂ 4 → 1 qubit, LiH 6 → 4) — fewer qubits, much less routing; LiH would then fit
  FakeManila.
* **Larger Δt** improves the signal-to-bias ratio of noisy steps (bias ∝ Δt⁰, update ∝ Δt), at the
  price of Trotter error — make the Trotter step second order first.
* **Read-out mitigation** (verified to remove the read-out effect completely), **Pauli twirling /
  dynamical decoupling** (makes noise closer to the depolarising form the calibration assumes, and
  suppresses idle decoherence which is not modelled here), **PEC** for the cost if the overhead is
  affordable.
* **Shot-noise-aware optimiser** (SPSA/Adam with stopping on the estimated variance) instead of BFGS.
* Hardware-efficient compilation of the weight-4 generators and a noise-aware layout per circuit.

---------------------------------------------------------------------------------------------------

## 8. Driven H₂ with the notebook's adaptive logic and c₀ = mean |c|

Files: [driven_sharc.py](driven_sharc.py) (implementation), [run_driven_h2.py](run_driven_h2.py) (runs),
[plot_driven_h2.py](plot_driven_h2.py) (figures). The adaptive pVQD logic is ported from
`SHARC_Adaptive_pVQD_LiH_driven_noisy_new.ipynb` (in this folder); the library of §2 is unchanged.

### 8.1 What was implemented

**Time-dependent Hamiltonian (dipole drive).**

$$
H(t)=H_{\rm static}-\hat\mu_zE(t),\qquad E(t)=E_0\sin(\omega t),\qquad
\hat\mu_z=-\hat R_z,\quad\hat R_z=\sum_{pq\sigma}z_{pq}\,a^\dagger_{p\sigma}a_{q\sigma}+2\!\sum_{c\in{\rm core}}\!z_{cc},
$$

with $z_{pq}$ the MO dipole integrals (pyscf `int1e_r`), gauge origin at the centre of nuclear charge
(nuclear dipole = 0). For H₂ (block order, $z_{gu}=-0.9278$ bohr, $z_{gg}=z_{uu}=0$):
$\hat R_z=-0.4639\,(X_0X_1+Y_0Y_1+X_2X_3+Y_2Y_3)$ — weight 2, N-conserving. The dipole-allowed
transition from the ground state is X¹Σg⁺ → B¹Σu⁺ at 0.9746 Ha with $|\mu|=1.158$ a.u. (triplets at
0.613 Ha are dark). Settings: **E₀ = 0.1 a.u.** (≈ 3.5×10¹⁴ W cm⁻²), **ω = 0.9746 Ha (resonant)**,
Δt = 0.1 a.u. (notebook), t_f = 8 a.u. (80 steps). The drive pumps up to 0.171 Ha into the molecule and
moves up to 0.218 electrons into σu*. Exact reference: midpoint rule, 200 exact sub-steps
(converged: 200 vs 400 sub-steps differ by 6×10⁻¹³ in infidelity).

**c₀ = mean |c| of the off-diagonal Pauli terms** (`driven_sharc.mean_offdiag_c0`, `sharc_split`):

$$
c_0=\frac1{|\mathcal O|}\sum_{i\in\mathcal O}|c_i|,\qquad \mathcal O=\{i:P_i\notin\{I,Z\}^{\otimes n}\},
\qquad H_{ds}=\{|c_i|\ge c_0\},\ H_{di}=\{|c_i|<c_0\}
$$

(a relative tolerance 10⁻⁹ prevents equal magnitudes being split by rounding). Two readings:
* `sharc_static` — $\mathcal O$ = static off-diagonal terms; the drive is always exact (off-diagonal part
  → $H_{ds}$, diagonal part → $H_e$), the notebook's rule. **For H₂ this is trivial**: the four static
  off-diagonal terms all have |c| = 0.04523 = c₀, so all stay in $H_{ds}$, $H_{di}=\varnothing$,
  $H'_d=0$.
* `sharc_all` — $\mathcal O$ also contains the drive terms with their envelope $|E_0c|$ (literal
  "all non-diagonal terms"). At E₀ = 0.1: c₀ = 0.04581, so the **static double-excitation terms
  (0.04523) go to $H_{di}$** and are replaced by the fitted diagonal $H'_d$, while the drive terms
  (0.0464) stay exact. A time-dependent $H_{di}(t)=H_{di}^{\rm st}+f(t)V_{di}$ would be fitted as
  $H'_d(t)=H'^{\rm st}_d+f(t)V'_d$. Caveat: the split is a threshold artefact that flips with E₀
  (E₀ = 0.05 sends the *drive* to $H_{di}$ instead).

**Notebook adaptive pVQD (ported faithfully, `DrivenAdaptivePVQD`).**
* Local cost on the circuit $V(\theta)^\dagger U(t)^\dagger V(\theta+\mathrm d\theta)$:
  $I=1-\frac1N\sum_k\langle\phi|\,|0\rangle\langle0|_k\,|\phi\rangle$ (parameter-shift exact; checked 4×10⁻¹⁰).
* Adam (α = 0.005, ≤ 200 iterations, stop at max|∇| < 5×10⁻⁵), shift restarted at 0 every step.
* Growth while local F < 0.99999: pool = rx, ry, rz (all qubits), rxx, ryy, rzz (all pairs), Pauli
  strings of the spin-conserving singles and αβ doubles (T+T† and i(T−T†)) — 50 operators for H₂;
  candidates appended at the end, scored by |∂I/∂φ|, greedy disjoint-support layer **without a
  gradient threshold**. Noisy loop: ≤ 2 layers/step and stop if a layer gains < 10⁻³.
* Propagators: full H — 2nd-order Suzuki, 2 reps, H(t_mid); SHARC —
  $e^{-iD\Delta t/2}\,S_2[H_{ds}+V_{ds}f(t_{\rm mid})]\,e^{-iD\Delta t/2}$, $D=H_e+V_{\rm diag}f+H'_d$;
  $H'_d$ on the Z-shadows of $H_{di}$, samples θ + N(0, 0.05²), max(24, 3·n_basis) samples, ridge 10⁻⁸,
  refit every 5 steps (ideal states).
* Energy $E=\langle H_{\rm SHARC}(t)-H'_d+H_{di}(t)\rangle=\langle H(t)\rangle$, biased $\langle H_{\rm SHARC}(t)\rangle$.
* Noise scopes: `ideal`; `noisy_obs` (ideal optimisation, observables measured on FakeManilaV2,
  layout [1,2,3,4]); `noisy_full` (overlap circuits, gradients and pool scoring on FakeManilaV2).
* Validation: block-ordered H has the library spectrum (6×10⁻¹⁷); the noisy local-cost evaluator
  with noise switched off reproduces the ideal one (1.5×10⁻¹⁴).

### 8.2 Results (H₂, E₀ = 0.1, resonant, t ≤ 8 a.u.)

Propagator alone (no variational compression), fidelity with the exact driven state at t = 8:
full H 1.000000 (176 CX/step), `sharc_static` 1.000000 (88 CX/step), `sharc_all` **0.862** (52 CX/step).

| run | F(t=8) | max abs(ΔE) | max abs(Δ⟨n_σu*⟩) | max abs(Δμ_z) | #θ | mean logical CX (overlap) |
|---|---|---|---|---|---|---|
| ideal, full H | 0.9997 | 8.4 mHa | 0.010 | 0.044 | 6 | 214 |
| ideal, `sharc_static` | 0.9997 | 8.6 mHa | 0.010 | 0.044 | 6 | 126 |
| ideal, `sharc_all` | 0.854 | 124.5 mHa | 0.090 | 0.894 | 4 | 66 |
| FakeManila read-out, full H | 0.817 (device) | 239 mHa raw / 158 RO-mitigated | 0.199 | 0.192 | 6 | 214 |
| FakeManila read-out, `sharc_all` | 0.781 (device) | 203 / 163 mHa | 0.163 | 0.723 | 4 | 66 |
| FakeManila noisy loop, full H (30 steps, t ≤ 3) | 0.261 (t=3); learned θ noiseless 0.585 | 606 raw / 587 RO-mit. (θ noiseless 219) | 0.489 (θ noiseless 0.227) | 0.573 | 2 → **65** | 328 (476 at t=3) |
| FakeManila noisy loop, `sharc_all` (30 steps, t ≤ 3) | 0.645 (t=3); learned θ noiseless 0.946 | 291 / 234 (θ noiseless 15) | 0.245 (θ noiseless 0.115) | 0.380 | **94** | 118 (188 at t=3) |

Findings
* **Ideal: valid.** Full-H and `sharc_static` adaptive pVQD follow the driven dynamics (energy
  absorption, induced dipole, σu* pumping) with F = 0.9997 and 6 parameters. `sharc_static` costs
  half the CNOTs at identical accuracy — but only because nothing was truncated. Residual error
  (8 mHa, mostly acquired before t = 1) comes from the notebook's convergence settings: local-cost
  tolerance 10⁻⁵ and Adam gradient tolerance 5×10⁻⁵ (the propagators alone are accurate to 10⁻⁸).
* **`sharc_all` (literal mean over all off-diagonal terms) is not acceptable for H₂**: it removes the
  only static coupling (HF ↔ σu*² double excitation), the diagonal $H'_d$ cannot restore it
  (§2.5), and the dynamics is visibly wrong (F = 0.854, ΔE up to 125 mHa, dipole wrong by 0.9 a.u.).
  The biased ⟨H_SHARC⟩ and the subtractively corrected energy differ by up to 23 mHa. For H₂ a
  mean-|c| threshold is either trivial or harmful; it becomes a graded truncation only for
  Hamiltonians with a spread of off-diagonal magnitudes (LiH, §5).
* **Noise:** even with ideally learned parameters, FakeManila state-preparation + read-out noise
  (overlap circuit 210 CX transpiled) produces energy errors (239 mHa) larger than the whole
  absorbed energy (171 mHa) and σu* errors (0.20) as large as the signal (0.22); read-out mitigation
  removes only a third. With the optimisation loop itself on the device, the local fidelity sits at
  the noise floor (~0.8) far below 0.99999, so every step grows the ansatz by the maximum 2 layers
  (runaway, as in §6.3-C). Both 30-step noisy-loop runs (t ≤ 3 a.u., 1.5 h each) confirm it:
  full H grows to 65 parameters and its learned θ, evaluated noiselessly, *over*-pumps σu*
  (0.29 vs exact 0.12; F_exact 0.26 on the device); `sharc_all` grows to 94 parameters and its learned
  θ is frozen (max ⟨n_σu*⟩ 0.013 vs 0.117) — its higher noiseless F (0.946) only reflects that the
  state barely moves by t = 3. Neither learns the driven dynamics; noise, not SHARC, dominates.

Figures: [figures/figDrivenH2_ideal_methods.png](figures/figDrivenH2_ideal_methods.png),
[figures/figDrivenH2_ideal_vs_noisy.png](figures/figDrivenH2_ideal_vs_noisy.png).

Reproduce: `py run_driven_h2.py exact`, `model`, `ideal`, `noisy_obs`,
`noisy_full sharc_all --steps=30`, `noisy_full full --steps=30`, then `py plot_driven_h2.py`.

---------------------------------------------------------------------------------------------------

## 9. Conventions and gotchas (for anyone editing the code)

* Pauli strings: character *k* acts on qubit *k*; qubit 0 = left-most = MSB of the basis index.
  Qiskit is little-endian with the reversed label order — `qiskit_backend.py` converts explicitly
  (`save_*` instructions take the logical qubits **reversed**).
* $R_P(\theta)=e^{-i\theta P/2}$ for ansatz parameters, but blocks store the *angle* $a$ of $e^{-iaP}$
  (`("rot", P, a)`, `a = θ/2`).
* `Backend` (library) noise parameters are depolarising probabilities λ (ρ → (1−λ)ρ + λ·I/2^k ⊗ Tr_S ρ),
  same convention as `qiskit_aer.noise.depolarizing_error`; average gate infidelity = λ(d−1)/d.
* `QiskitNoisyBackend` caches transpiled templates by circuit *structure*; angles are bound per call.
  Changing transpiler settings or layout changes the noise seen — keep them fixed within a study.
* `results/*.pkl` are pickles of dicts (NumPy arrays + lists); `theta_hist[k]`/`ops_hist[k]` give the
  ansatz at step k, so any state can be re-evaluated later (`post_observables` in `run_h2_lih.py`).
* Long runs: launch from a shell in the background and log to `logs/`; the noisy adaptive branch's
  cost grows with the ansatz, use `--steps=N`.
