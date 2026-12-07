"""
SHARC-enabled Adaptive pVQD for real-time quantum dynamics
==========================================================

Self-contained implementation (numpy / scipy / pyscf only):

  * molecular Hamiltonian  -> Jordan-Wigner qubit Hamiltonian   (own JW, no openfermion)
  * SHARC partition        H = He + Hds + Hdi
  * SHARC refinement       Hdi  ->  H'_d^{(j)} = sum_k c_k^{(j)} Z_k   (Z-strings of He only)
  * Strang-split propagator  U = e^{-i(He+H'd)dt/2} [prod e^{-i c P dt}]_{Hds} e^{-i(He+H'd)dt/2}
  * Adaptive pVQD           infidelity minimisation (parameter shift + Adam / BFGS),
                            gradient-based operator selection, TETRIS disjoint-support layers
  * Energy read-out         E(t) = <H_SHARC - H'd + Hdi> = <H>  (unbiased)
  * Ideal (state-vector) and noisy (density-matrix, gate-level depolarising + read-out
    error) back-ends.

Conventions
-----------
Pauli strings are python strings, qubit 0 is the left-most character and the
most-significant bit of the computational-basis index.  |1> = occupied orbital.
Parametrised gates are  R_P(theta) = exp(-i theta P / 2).
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np
from scipy.optimize import minimize

# =============================================================================
# 1.  Pauli algebra
# =============================================================================
_PMUL = {
    ("I", "I"): (1, "I"), ("I", "X"): (1, "X"), ("I", "Y"): (1, "Y"), ("I", "Z"): (1, "Z"),
    ("X", "I"): (1, "X"), ("X", "X"): (1, "I"), ("X", "Y"): (1j, "Z"), ("X", "Z"): (-1j, "Y"),
    ("Y", "I"): (1, "Y"), ("Y", "X"): (-1j, "Z"), ("Y", "Y"): (1, "I"), ("Y", "Z"): (1j, "X"),
    ("Z", "I"): (1, "Z"), ("Z", "X"): (1j, "Y"), ("Z", "Y"): (-1j, "X"), ("Z", "Z"): (1, "I"),
}


def pstr_mul(a: str, b: str):
    ph, out = 1, []
    for x, y in zip(a, b):
        f, c = _PMUL[(x, y)]
        ph *= f
        out.append(c)
    return ph, "".join(out)


def psum_mul(A: dict, B: dict) -> dict:
    out = {}
    for pa, ca in A.items():
        for pb, cb in B.items():
            ph, p = pstr_mul(pa, pb)
            out[p] = out.get(p, 0) + ph * ca * cb
    return out


def psum_add(A: dict, B: dict, scale=1.0) -> dict:
    out = dict(A)
    for p, c in B.items():
        out[p] = out.get(p, 0) + scale * c
    return out


def psum_clean(A: dict, tol=1e-10) -> dict:
    return {p: c for p, c in A.items() if abs(c) > tol}


def is_diagonal(p: str) -> bool:
    return all(ch in "IZ" for ch in p)


def weight(p: str) -> int:
    return sum(ch != "I" for ch in p)


def support(p: str):
    return tuple(i for i, ch in enumerate(p) if ch != "I")


# =============================================================================
# 2.  Molecular Hamiltonian (pyscf) + Jordan-Wigner
# =============================================================================
def _jw_ladder(p: int, n: int, dagger: bool) -> dict:
    zs, rest = "Z" * p, "I" * (n - p - 1)
    return {zs + "X" + rest: 0.5, zs + "Y" + rest: (-0.5j if dagger else 0.5j)}


def molecular_qubit_hamiltonian(atom: str, basis="sto-3g", cas_orbs=None, nelecas=2,
                                charge=0, spin=0):
    """Active-space molecular Hamiltonian -> JW qubit Hamiltonian {pauli: real coeff}.

    Spin orbitals are interleaved: qubit 2p = orbital p (alpha), 2p+1 = orbital p (beta).
    Returns (H, info) with info['e_casci'] for validation.
    """
    from pyscf import gto, scf, mcscf, ao2mo

    mol = gto.M(atom=atom, basis=basis, charge=charge, spin=spin, verbose=0)
    mf = scf.RHF(mol).run()
    ncas = len(cas_orbs)
    mc = mcscf.CASCI(mf, ncas, nelecas)
    mo = mc.sort_mo(cas_orbs)               # 1-based orbital indices
    e_cas = mc.kernel(mo)[0]
    h1, ecore = mc.get_h1eff()
    eri = ao2mo.restore(1, mc.get_h2eff(), ncas)   # chemist (pq|rs)

    n = 2 * ncas
    ad = [_jw_ladder(P, n, True) for P in range(n)]
    a = [_jw_ladder(P, n, False) for P in range(n)]
    H = {"I" * n: ecore}
    # one-body
    for P, Q in itertools.product(range(n), repeat=2):
        if P % 2 != Q % 2:
            continue
        hpq = h1[P // 2, Q // 2]
        if abs(hpq) > 1e-12:
            H = psum_add(H, psum_mul(ad[P], a[Q]), hpq)
    # two-body: 1/2 sum (pq|rs) a+_P a+_R a_S a_Q
    for P, Q, R, S in itertools.product(range(n), repeat=4):
        if P % 2 != Q % 2 or R % 2 != S % 2 or P == R or Q == S:
            continue
        g = eri[P // 2, Q // 2, R // 2, S // 2]
        if abs(g) < 1e-12:
            continue
        term = psum_mul(psum_mul(ad[P], ad[R]), psum_mul(a[S], a[Q]))
        H = psum_add(H, term, 0.5 * g)
    H = psum_clean(H, 1e-10)
    assert max(abs(np.imag(c)) for c in H.values()) < 1e-10, "Hamiltonian not Hermitian"
    H = {p: float(np.real(c)) for p, c in H.items()}
    return H, dict(e_casci=e_cas, n_qubits=n, ncas=ncas, nelecas=nelecas)


# =============================================================================
# 3.  Fast Pauli action on state vectors / density matrices
# =============================================================================
@lru_cache(maxsize=None)
def pauli_data(p: str):
    """P|b> = phase[b] |b ^ x>.  Returns (perm, phase) with perm[c] = c ^ x."""
    n = len(p)
    x = z = 0
    ny = 0
    for k, ch in enumerate(p):
        bit = 1 << (n - 1 - k)
        if ch in "XY":
            x |= bit
        if ch in "ZY":
            z |= bit
        ny += ch == "Y"
    idx = np.arange(2 ** n)
    par = (np.bitwise_count(idx & z) & 1).astype(np.int64)
    phase = (1j ** ny) * (1 - 2 * par).astype(complex)
    return idx ^ x, phase


def pauli_matrix(p: str):
    perm, phase = pauli_data(p)
    d = len(perm)
    M = np.zeros((d, d), complex)
    M[perm, np.arange(d)] = phase
    return M


def psum_matrix(H: dict, n: int):
    M = np.zeros((2 ** n, 2 ** n), complex)
    for p, c in H.items():
        M += c * pauli_matrix(p)
    return M


def apply_pauli_sv(p, psi):
    perm, phase = pauli_data(p)
    return (phase * psi)[perm]


def rot_sv(p, angle, psi):
    """exp(-i angle P) psi"""
    return np.cos(angle) * psi - 1j * np.sin(angle) * apply_pauli_sv(p, psi)


def rot_dm(p, angle, rho):
    """exp(-i a P) rho exp(+i a P)"""
    perm, phase = pauli_data(p)
    c, s = np.cos(angle), np.sin(angle)
    Prho = (phase[:, None] * rho)[perm, :]
    rhoP = rho[:, perm] * phase[None, :]
    PrhoP = Prho[:, perm] * phase[None, :]
    return c * c * rho + s * s * PrhoP + 1j * s * c * (rhoP - Prho)


@lru_cache(maxsize=None)
def _depol_data(n: int, qubits: tuple):
    idx = np.arange(2 ** n)
    smask = 0
    for q in qubits:
        smask |= 1 << (n - 1 - q)
    perms = []
    for bits in itertools.product([0, 1], repeat=len(qubits)):
        y = 0
        for b, q in zip(bits, qubits):
            if b:
                y |= 1 << (n - 1 - q)
        perms.append(idx ^ y)
    mask = (((idx[:, None] ^ idx[None, :]) & smask) == 0).astype(float)
    return perms, mask


def depolarize_dm(rho, n, qubits, lam):
    """rho -> (1-lam) rho + lam * (I/2^k (x) Tr_S rho)   on qubit set S."""
    if lam <= 0:
        return rho
    perms, mask = _depol_data(n, tuple(sorted(qubits)))
    mixed = sum(rho[pm][:, pm] for pm in perms) / len(perms)
    return (1 - lam) * rho + lam * mask * mixed


# =============================================================================
# 4.  Circuits as lists of blocks + gate-level noise bookkeeping
# =============================================================================
@dataclass
class NoiseModel:
    p1: float = 1e-4      # depolarising prob. per single-qubit gate
    p2: float = 1e-3      # depolarising prob. per CNOT
    p_ro: float = 1e-2    # symmetric read-out bit-flip prob.


def rotation_cost(p: str):
    """Native decomposition of exp(-i a P): basis change, CNOT ladder, RZ, un-compute."""
    sup = support(p)
    w = len(sup)
    n_cx = 2 * max(w - 1, 0)
    n_1q = 2 * sum(p[q] in "XY" for q in sup) + (1 if w else 0)
    return n_cx, n_1q


def block_channels(block, noise: NoiseModel):
    """List of (qubits, lambda) depolarising channels attached to a block."""
    kind = block[0]
    if kind == "x":
        return [((block[1],), noise.p1)]
    p = block[1]
    sup = support(p)
    ch = {}
    for q in sup:                                   # single-qubit gates
        m = 2 * (p[q] in "XY") + (q == sup[-1])
        if m:
            ch[(q,)] = 1 - (1 - noise.p1) ** m
    for a, b in zip(sup[:-1], sup[1:]):             # CNOT ladder, each pair used twice
        ch[(a, b)] = 1 - (1 - noise.p2) ** 2
    return list(ch.items())


def circuit_counts(blocks):
    cx = oq = 0
    for b in blocks:
        if b[0] == "x":
            oq += 1
        else:
            c, o = rotation_cost(b[1])
            cx += c
            oq += o
    return cx, oq


def run_sv(blocks, psi):
    for b in blocks:
        if b[0] == "x":
            psi = apply_pauli_sv(b[2], psi)
        else:
            psi = rot_sv(b[1], b[2], psi)
    return psi


def run_dm(blocks, rho, n, noise: NoiseModel | None):
    for b in blocks:
        if b[0] == "x":
            perm, phase = pauli_data(b[2])
            rho = (phase[:, None] * rho)[perm, :][:, perm] * phase[None, :]
        else:
            rho = rot_dm(b[1], b[2], rho)
        if noise is not None:
            for qs, lam in block_channels(b, noise):
                rho = depolarize_dm(rho, n, qs, lam)
    return rho


def survival_probability(blocks, noise: NoiseModel, n: int):
    """Global-depolarising estimate of the coherent fraction of a circuit."""
    p = 1.0
    for b in blocks:
        for _, lam in block_channels(b, noise):
            p *= (1 - lam)
    return p * (1 - noise.p_ro) ** n


# =============================================================================
# 5.  Ansatz
# =============================================================================
@dataclass
class Ansatz:
    n: int
    occupied: tuple                         # qubits flipped to |1> (reference determinant)
    ops: list = field(default_factory=list)  # Pauli generators, R_P(theta)=exp(-i theta P/2)

    def blocks(self, theta):
        out = [("x", q, "I" * q + "X" + "I" * (self.n - q - 1)) for q in self.occupied]
        out += [("rot", p, 0.5 * t) for p, t in zip(self.ops, theta)]
        return out

    def inverse_blocks(self, theta):
        out = [("rot", p, -0.5 * t) for p, t in zip(reversed(self.ops), reversed(theta))]
        out += [("x", q, "I" * q + "X" + "I" * (self.n - q - 1)) for q in reversed(self.occupied)]
        return out

    def state(self, theta):
        psi = np.zeros(2 ** self.n, complex)
        psi[0] = 1
        return run_sv(self.blocks(theta), psi)

    def rho(self, theta, noise):
        rho = np.zeros((2 ** self.n, 2 ** self.n), complex)
        rho[0, 0] = 1
        return run_dm(self.blocks(theta), rho, self.n, noise)


def operator_pool(n, weight4=True):
    """Operator pool for Adaptive pVQD.

    * all 1-qubit X, Y and all 2-qubit Paulis (except ZZ)  - generic pool of Adaptive pVQD
    * (CORRECTION for fermionic problems) all weight-4 X/Y strings on every 4-qubit
      subset, i.e. the Z-string-free "qubit-excitation" generators of double excitations.
      Without them the 1-2 qubit pool cannot follow pair-transfer dynamics: the
      selection gradients vanish (~1e-7) and the adaptive loop stalls.
    """
    pool = []
    for q in range(n):
        for a in ("X", "Y"):
            s = ["I"] * n
            s[q] = a
            pool.append("".join(s))
    for q1, q2 in itertools.combinations(range(n), 2):
        for a, b in itertools.product("XYZ", repeat=2):
            if a == "Z" and b == "Z":
                continue            # diagonal: zero gradient on states reached from a determinant
            s = ["I"] * n
            s[q1], s[q2] = a, b
            pool.append("".join(s))
    if weight4:
        for qs in itertools.combinations(range(n), 4):
            for letters in itertools.product("XY", repeat=4):
                s = ["I"] * n
                for q, a in zip(qs, letters):
                    s[q] = a
                pool.append("".join(s))
    return pool


# =============================================================================
# 6.  SHARC partitioning, refinement and propagators
# =============================================================================
@dataclass
class SharcPartition:
    He: dict
    Hds: dict
    Hdi: dict
    c0: float

    @property
    def Hes_Hei(self):
        Hes = {p: c for p, c in self.He.items() if abs(c) >= self.c0}
        Hei = {p: c for p, c in self.He.items() if abs(c) < self.c0}
        return Hes, Hei


def sharc_partition(H: dict, c0: float, min_offdiag_keep: int = 1) -> SharcPartition:
    """Step 1.  CORRECTION: H_ds may never be empty for dynamics (a purely diagonal
    generator cannot move population).  The `min_offdiag_keep` largest off-diagonal
    terms are always retained in H_ds."""
    He = {p: c for p, c in H.items() if is_diagonal(p)}
    Hd = {p: c for p, c in H.items() if not is_diagonal(p)}
    Hds = {p: c for p, c in Hd.items() if abs(c) >= c0}
    if len(Hds) < min_offdiag_keep:
        top = sorted(Hd, key=lambda p: -abs(Hd[p]))[:min_offdiag_keep]
        Hds = {p: Hd[p] for p in top}
    Hdi = {p: c for p, c in Hd.items() if p not in Hds}
    return SharcPartition(He, Hds, Hdi, c0)


def expval_sv(H: dict, psi):
    return float(np.real(sum(c * np.vdot(psi, apply_pauli_sv(p, psi)) for p, c in H.items())))


def fit_refined_operator(Hdi: dict, zbasis: list, sample_states, ridge=1e-6, expval=None):
    """Step 2.  Least-squares fit of c_k such that
          <phi_s| sum_k c_k Z_k |phi_s>  ~  <phi_s| H_di |phi_s>   for all sampled phi_s.

    CORRECTION: the single-state condition in the write-up is one equation for K
    unknowns (under-determined).  We impose it on a cloud of S >= K states in the
    neighbourhood of psi(theta) and solve the ridge-regularised normal equations.
    `zbasis` is restricted to the Z-strings already present in H_e, so the refined
    operator merges into H_e and costs ZERO extra gates."""
    expval = expval or expval_sv
    A = np.array([[expval({z: 1.0}, s) for z in zbasis] for s in sample_states])
    y = np.array([expval(Hdi, s) for s in sample_states])
    K = A.shape[1]
    c = np.linalg.solve(A.T @ A + ridge * np.eye(K), A.T @ y)
    resid = np.sqrt(np.mean((A @ c - y) ** 2))
    return {z: float(ci) for z, ci in zip(zbasis, c)}, resid, float(np.sqrt(np.mean(y ** 2)))


def strang_blocks(diag: dict, offdiag: dict, dt: float):
    """Step 3.  e^{-i D dt/2} * prod_k e^{-i c_k P_k dt} * e^{-i D dt/2}
    (identity term dropped: global phase).  CORRECTION: e^{-i H_ds dt} is itself a
    product formula since the H_ds terms do not commute."""
    dblocks = [("rot", p, c * dt / 2) for p, c in diag.items() if weight(p) > 0]
    oblocks = [("rot", p, c * dt) for p, c in sorted(offdiag.items(), key=lambda t: t[0])]
    return dblocks + oblocks + dblocks


# =============================================================================
# 7.  Back-ends (ideal vs noisy) for the pVQD primitives
# =============================================================================
class Backend:
    def __init__(self, n, H, noise: NoiseModel | None = None):
        self.n, self.noise = n, noise
        self.ideal = noise is None
        d = 2 ** n
        # read-out:  P(measure 0..0) weights, and Pauli damping (1-2p)^w for energies
        if not self.ideal:
            ones = np.bitwise_count(np.arange(d)).astype(np.int64)
            self.w_ro = (1 - noise.p_ro) ** (n - ones) * noise.p_ro ** ones
        self._H_cache = {}

    # -- states -------------------------------------------------------------------------
    def prepare(self, ansatz: Ansatz, theta, extra_blocks=()):
        if self.ideal:
            return run_sv(list(extra_blocks), ansatz.state(theta))
        return run_dm(list(extra_blocks), ansatz.rho(theta, self.noise), self.n, self.noise)

    # -- measured expectation of a Pauli sum (read-out error included) ------------------
    def expval(self, H: dict, state):
        if self.ideal:
            return expval_sv(H, state)
        key = tuple(sorted(H.items()))
        M = self._H_cache.get(key)
        if M is None:
            M = sum(c * (1 - 2 * self.noise.p_ro) ** weight(p) * pauli_matrix(p)
                    for p, c in H.items())
            if len(self._H_cache) < 64:
                self._H_cache[key] = M
        return float(np.real(np.trace(M @ state)))

    # -- overlap (fidelity) circuit ------------------------------------------------------
    def target(self, ansatz, theta, U_blocks):
        """U V(theta)|0>  (vector)  or  N_U N_V(theta) |0><0|  (density matrix)."""
        if self.ideal:
            return run_sv(U_blocks, ansatz.state(theta))
        return run_dm(U_blocks, ansatz.rho(theta, self.noise), self.n, self.noise)

    def fidelity(self, ansatz, theta_new, tgt):
        """|<psi(theta_new)| U |psi(theta)>|^2  (ideal)  or  P(0..0) after V^dag(theta_new)."""
        if self.ideal:
            return float(abs(np.vdot(ansatz.state(theta_new), tgt)) ** 2)
        rho = run_dm(ansatz.inverse_blocks(theta_new), tgt, self.n, self.noise)
        return float(np.real(np.dot(self.w_ro, np.diag(rho))))


    # -- exact gradients by a forward / adjoint (Heisenberg) sweep ----------------------
    def _apply_x(self, b, R):
        perm, phase = pauli_data(b[2])
        return (phase[:, None] * R)[perm, :][:, perm] * phase[None, :]

    def sweep(self, ansatz, x, tgt):
        """F(x) = Tr[Pi0 N_{V^dag(x)}(tgt)], its exact gradient, and the operators
        needed for candidate screening.  Gradients equal the parameter-shift values
        (checked in tests) at O(#params) instead of O(#params^2) cost."""
        n, noise = self.n, self.noise
        blocks = ansatz.inverse_blocks(x)
        K = len(ansatz.ops)                    # blocks[0:K] rotations, blocks[K:] X gates
        rho = tgt
        pre, chans = [], []
        for b in blocks:                       # forward pass
            rho = self._apply_x(b, rho) if b[0] == "x" else rot_dm(b[1], b[2], rho)
            pre.append(rho)
            ch = block_channels(b, noise) if noise is not None else []
            chans.append(ch)
            for qs, lam in ch:
                rho = depolarize_dm(rho, n, qs, lam)
        d = 2 ** n
        if self.ideal:
            Pi0 = np.zeros((d, d), complex)
            Pi0[0, 0] = 1.0
        else:
            Pi0 = np.diag(self.w_ro).astype(complex)
        F = float(np.real(np.sum(np.diag(Pi0) * np.diag(rho))))
        grad = np.zeros(K)
        M = Pi0
        M_X = None
        for j in range(len(blocks) - 1, -1, -1):   # adjoint pass
            if j == K - 1:
                M_X = M                        # measurement operator seen just before X gates
            b = blocks[j]
            A = M
            for qs, lam in chans[j]:
                A = depolarize_dm(A, n, qs, lam)   # depolarising channels are self-adjoint
            if b[0] == "x":
                M = self._apply_x(b, A)
            else:
                perm, phase = pauli_data(b[1])
                r = pre[j]
                comm = (phase[:, None] * r)[perm, :] - r[:, perm] * phase[None, :]
                grad[K - 1 - j] = float(np.real(0.5j * np.sum(A * comm.T)))
                M = rot_dm(b[1], -b[2], A)
        if K == 0:
            M_X, rho_rot = M, tgt
        else:
            rho_rot = pre[K - 1]
            for qs, lam in chans[K - 1]:
                rho_rot = depolarize_dm(rho_rot, n, qs, lam)
        return F, grad, dict(M0=M, M_X=M_X, rho_rot=rho_rot)

    def candidate_grads(self, pool, tgt, ops):
        """|dF/dphi| at phi = 0 for every pool operator, appended or prepended
        (noise of the new zero-angle gate included)."""
        out = {}
        for pos, Mop, rho in (("append", ops["M0"], tgt), ("prepend", ops["M_X"], ops["rho_rot"])):
            g = []
            for P in pool:
                A = Mop
                if self.noise is not None:
                    for qs, lam in block_channels(("rot", P, 0.0), self.noise):
                        A = depolarize_dm(A, self.n, qs, lam)
                perm, phase = pauli_data(P)
                comm = (phase[:, None] * rho)[perm, :] - rho[:, perm] * phase[None, :]
                g.append(abs(float(np.real(0.5j * np.sum(A * comm.T)))))
            out[pos] = g
        return out


# =============================================================================
# 8.  Optimisers (parameter-shift gradients)
# =============================================================================
def param_shift_grad(cost, x):
    g = np.zeros_like(x)
    for k in range(len(x)):
        e = np.zeros_like(x)
        e[k] = np.pi / 2
        g[k] = 0.5 * (cost(x + e) - cost(x - e))
    return g


def adam(vg, x0, lr=0.01, maxiter=300, gtol=1e-5, b1=0.9, b2=0.999, eps=1e-8):
    """Adam on a value-and-gradient oracle vg(x) -> (f, g)."""
    x, m, v = x0.copy(), np.zeros_like(x0), np.zeros_like(x0)
    nev = 0
    for it in range(1, maxiter + 1):
        f, g = vg(x)
        nev += 1
        if np.linalg.norm(g) < gtol:
            break
        m = b1 * m + (1 - b1) * g
        v = b2 * v + (1 - b2) * g * g
        x = x - lr * (m / (1 - b1 ** it)) / (np.sqrt(v / (1 - b2 ** it)) + eps)
    return x, vg(x)[0], nev + 1


def bfgs(vg, x0, maxiter=300, gtol=1e-8):
    nev = [0]

    def f(x):
        nev[0] += 1
        return vg(x)

    r = minimize(f, x0, jac=True, method="BFGS", options=dict(maxiter=maxiter, gtol=gtol))
    return r.x, float(r.fun), nev[0]


# =============================================================================
# 9.  SHARC-enabled Adaptive pVQD driver
# =============================================================================
@dataclass
class PVQDConfig:
    dt: float = 0.1
    n_steps: int = 40
    use_sharc: bool = True
    refine: bool = True            # fit H'_d (else H_di is simply dropped)
    c0: float = 0.02
    recal_every: int = 5           # M
    n_fit_samples: int = 60
    fit_eps: float = 0.3           # size of the random rotations generating the fit cloud
    eps_infid: float = 1e-4        # adaptive threshold epsilon
    grad_min: float = 1e-4         # minimal |dF/dphi| for a pool operator to be added
    max_layers_per_step: int = 3
    accept_ratio: float = 0.7      # noisy: keep a new layer only if I_cal drops below 0.7x
    optimizer: str = "bfgs"        # "adam" or "bfgs"
    gtol: float = 1e-8             # optimiser gradient tolerance
    adam_lr: float = 0.01
    seed: int = 7


def run_adaptive_pvqd(H: dict, n: int, occupied, cfg: PVQDConfig,
                      noise: NoiseModel | None = None, exact_states=None,
                      observables: dict | None = None, verbose=True, backend=None,
                      initial_ops=None):
    """`backend` (optional): any object with the noisy Backend API (prepare, expval, target,
    fidelity, sweep, candidate_grads), e.g. qiskit_backend.QiskitNoisyBackend.  Default:
    the built-in state-vector (noise=None) or density-matrix back-end."""
    rng = np.random.default_rng(cfg.seed)
    be = backend if backend is not None else Backend(n, H, noise)
    pool = operator_pool(n)
    ansatz = Ansatz(n, tuple(occupied), list(initial_ops or []))   # fixed-ansatz pVQD if given
    theta = np.zeros(len(ansatz.ops))
    observables = observables or {}

    part = sharc_partition(H, cfg.c0)
    zbasis = [p for p in part.He if weight(p) > 0]
    He_const = part.He.get("I" * n, 0.0)
    Hd_full = {p: c for p, c in H.items() if not is_diagonal(p)}

    rec = {k: [] for k in ["t", "E", "E_sharc", "fid_exact", "fid_exact_params", "infid",
                           "infid_resc", "n_params", "cx_overlap", "cx_trotter",
                           "fit_resid", "Hdi_scale", "nfev", "cx_overlap_phys"]}
    for k in observables:
        rec["obs_" + k] = []
    hist = dict(theta=[], ops=[])            # per-step learned parameters (post-analysis)
    Hp = {}

    def record(t, inf, inf_r, cx_ov, cx_tr, nfev):
        st = be.prepare(ansatz, theta)
        rec["t"].append(t)
        rec["E"].append(be.expval(H, st))                       # Step 5: <H_SHARC - H'd + Hdi> = <H>
        rec["E_sharc"].append(be.expval(Hsharc_all, st) if cfg.use_sharc else np.nan)
        psi_par = ansatz.state(theta)
        if exact_states is not None:
            ex = exact_states[len(rec["t"]) - 1]
            rec["fid_exact_params"].append(abs(np.vdot(ex, psi_par)) ** 2)
            rec["fid_exact"].append(float(np.real(np.vdot(ex, st @ ex))) if not be.ideal
                                    else rec["fid_exact_params"][-1])
        for k, O in observables.items():
            rec["obs_" + k].append(be.expval(O, st))
        rec["infid"].append(inf)
        rec["infid_resc"].append(inf_r)
        rec["n_params"].append(len(theta))
        rec["cx_overlap"].append(cx_ov)
        rec["cx_trotter"].append(cx_tr)
        rec["nfev"].append(nfev)
        rec["fit_resid"].append(Hp.get("resid", np.nan))
        rec["Hdi_scale"].append(Hp.get("scale", np.nan))
        rec["cx_overlap_phys"].append(be.overlap_cost(ansatz, U)[0]
                                      if hasattr(be, "overlap_cost") else np.nan)
        hist["theta"].append(np.array(theta, float))
        hist["ops"].append(list(ansatz.ops))

    def build_propagator():
        """(Re)build the Trotter step; for SHARC also re-fit H'_d around psi(theta)."""
        nonlocal Hsharc_all
        if not cfg.use_sharc:
            Hsharc_all = H
            return strang_blocks({p: c for p, c in H.items() if is_diagonal(p)}, Hd_full, cfg.dt)
        Hrefined = {}
        if cfg.refine and part.Hdi:
            samples = [be.prepare(ansatz, theta)]
            for _ in range(cfg.n_fit_samples - 1):
                k = rng.integers(1, 4)
                extra = [("rot", pool[i], rng.uniform(-cfg.fit_eps, cfg.fit_eps))
                         for i in rng.choice(len(pool), size=k, replace=False)]
                samples.append(be.prepare(ansatz, theta, extra))
            Hrefined, resid, scale = fit_refined_operator(part.Hdi, zbasis, samples,
                                                          expval=be.expval)
            Hp.update(resid=resid, scale=scale)
        diag = dict(part.He)
        for p, c in Hrefined.items():
            diag[p] = diag.get(p, 0.0) + c
        Hsharc_all = psum_add(diag, part.Hds)
        Hp["Hrefined"] = Hrefined
        return strang_blocks(diag, part.Hds, cfg.dt)

    Hsharc_all = H
    U = build_propagator()
    cx_tr = circuit_counts(U)[0]
    record(0.0, 0.0, 0.0, 0, cx_tr, 0)
    dtheta_prev = np.zeros(len(theta))

    for step in range(1, cfg.n_steps + 1):
        if cfg.use_sharc and step > 1 and (step - 1) % cfg.recal_every == 0:
            U = build_propagator()
        cx_tr = circuit_counts(U)[0]
        tgt = be.target(ansatz, theta, U)

        def cost(dth):
            return 1.0 - be.fidelity(ansatz, theta + dth, tgt)

        def value_grad(dth):
            """1 - F and its gradient.  Ideal: parameter-shift on the state vector.
            Noisy: forward/adjoint density-matrix sweep (same numbers as parameter shift)."""
            if be.ideal:
                return cost(dth), param_shift_grad(cost, dth)
            F, g, _ = be.sweep(ansatz, theta + dth, tgt)
            return 1.0 - F, -g

        def optimize(x0):
            if len(x0) == 0:
                return x0, cost(x0), 1
            if cfg.optimizer == "adam":
                return adam(value_grad, x0, lr=cfg.adam_lr, gtol=cfg.gtol)
            return bfgs(value_grad, x0, gtol=cfg.gtol)

        def rescaled(inf):
            """Noise-calibrated infidelity (CORRECTION: the raw noisy infidelity has a floor
            ~ 1 - p_survival >> eps, so the adaptive test `I > eps` would always fire).
            A zero-angle twin of the overlap circuit (same gates, same noise, ideal F = 1)
            calibrates the floor:  F_c = (F - 2^-n) / (F_ref - 2^-n)."""
            if be.ideal:
                return inf
            U0 = [(b[0], b[1], 0.0) for b in U]
            f_ref = be.fidelity(ansatz, theta, be.target(ansatz, theta, U0))
            fl = 2.0 ** -n
            Fc = ((1 - inf) - fl) / (f_ref - fl)
            return float(np.clip(1 - Fc, 0, 1))

        dth, inf, nfev = optimize(dtheta_prev.copy())
        layers = 0
        n_rejected = 0
        # ---- Step 4: adaptive growth (TETRIS disjoint-support layer) -------------------
        while rescaled(inf) > cfg.eps_infid and layers < cfg.max_layers_per_step:
            # gradient of F w.r.t. a zero-angle candidate gate, either prepended right after
            # the reference state ("Eq. 6" position) or appended at the end; both are exact
            # parameter-shift derivatives.  Appending alone stalls (gradients ~1e-7 by symmetry)
            if be.ideal:
                best = None
                for pos in ("prepend", "append"):
                    grads = []
                    for P in pool:
                        if pos == "append":
                            a_tmp = Ansatz(n, ansatz.occupied, ansatz.ops + [P])
                            x = np.append(theta + dth, 0.0)
                            k = len(x) - 1
                        else:
                            a_tmp = Ansatz(n, ansatz.occupied, [P] + ansatz.ops)
                            x = np.insert(theta + dth, 0, 0.0)
                            k = 0
                        xp, xm = x.copy(), x.copy()
                        xp[k] += np.pi / 2
                        xm[k] -= np.pi / 2
                        grads.append(abs(0.5 * (be.fidelity(a_tmp, xp, tgt)
                                                - be.fidelity(a_tmp, xm, tgt))))
                    nfev += 2 * len(pool)
                    if best is None or max(grads) > max(best[1]):
                        best = (pos, grads)
            else:
                _, _, sw = be.sweep(ansatz, theta + dth, tgt)
                cg = be.candidate_grads(pool, tgt, sw)
                nfev += 4 * len(pool)
                best = max(cg.items(), key=lambda kv: max(kv[1]))
            pos, grads = best
            order = np.argsort(grads)[::-1]
            used, new_ops = set(), []
            for i in order:                                  # TETRIS: disjoint supports
                if grads[i] < cfg.grad_min:
                    break
                sup = set(support(pool[i]))
                if used & sup:
                    continue
                used |= sup
                new_ops.append(pool[i])
            if verbose > 1:
                print(f"    step {step} layer {layers}: I={inf:.2e} max|g|={max(grads):.2e} "
                      f"{pos} {new_ops}")
            if not new_ops:
                break
            m = len(new_ops)
            saved = (list(ansatz.ops), theta.copy(), dth.copy(), tgt, inf)
            inf_before = rescaled(inf)
            if pos == "append":
                ansatz.ops += new_ops
                theta = np.append(theta, np.zeros(m))
                dth = np.append(dth, np.zeros(m))
            else:
                ansatz.ops = new_ops + ansatz.ops
                theta = np.concatenate([np.zeros(m), theta])
                dth = np.concatenate([np.zeros(m), dth])
            if not be.ideal:      # new (zero-angle) gates are still noisy on hardware
                tgt = be.target(ansatz, theta, U)
            dth, inf, nf = optimize(dth)
            nfev += nf
            layers += 1
            # CORRECTION (noisy hardware): every new layer also adds gate noise.  Keep it only
            # if the noise-calibrated infidelity really drops; otherwise undo and stop growing.
            if verbose > 1 and not be.ideal:
                print(f"      I_cal before={inf_before:.2e} after={rescaled(inf):.2e}")
            if not be.ideal and rescaled(inf) > cfg.accept_ratio * inf_before:
                ansatz.ops, theta, dth, tgt, inf = saved
                n_rejected += 1
                break

        theta = theta + dth
        dtheta_prev = dth
        ov_blocks = ansatz.blocks(theta) + U + ansatz.inverse_blocks(theta)
        record(step * cfg.dt, inf, rescaled(inf), circuit_counts(ov_blocks)[0], cx_tr, nfev)
        if verbose and (step % 5 == 0 or step == 1):
            print(f"  step {step:3d}  t={step*cfg.dt:5.2f}  I={inf:.2e}  "
                  f"I_resc={rec['infid_resc'][-1]:.2e}  E={rec['E'][-1]:.6f}  "
                  f"F_ex={rec['fid_exact'][-1] if rec['fid_exact'] else np.nan:.4f}  "
                  f"#par={len(theta)}  CX(U)={cx_tr}", flush=True)
    out = {k: np.array(v) for k, v in rec.items()}
    out["theta_hist"], out["ops_hist"] = hist["theta"], hist["ops"]
    out["ops"] = list(ansatz.ops)
    out["theta"] = theta
    return out


# =============================================================================
# 10. Exact / model-level references
# =============================================================================
def exact_evolution(H: dict, n: int, psi0, times):
    M = psum_matrix(H, n)
    w, V = np.linalg.eigh(M)
    c = V.conj().T @ psi0
    return [V @ (np.exp(-1j * w * t) * c) for t in times]


def number_operator(n):
    N = {}
    for q in range(n):
        s = "I" * q + "Z" + "I" * (n - q - 1)
        N["I" * n] = N.get("I" * n, 0) + 0.5
        N[s] = -0.5
    return N


def occupation_operator(n, q):
    return {"I" * n: 0.5, "I" * q + "Z" + "I" * (n - q - 1): -0.5}
