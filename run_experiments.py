"""
Experiments for SHARC-enabled Adaptive pVQD.

System : LiH, R = 1.6 A, STO-3G, CAS(2e, 3 sigma orbitals) -> 6 qubits, 118 Pauli terms.
Quench : start from the doubly-excited determinant |sigma*^2> (qubits 2,3 occupied),
         which is far from an eigenstate -> strong pair-transfer dynamics.

    python run_experiments.py model     # truncation / refinement / noise study (no VQA)
    python run_experiments.py ideal     # Adaptive pVQD, state-vector
    python run_experiments.py noisy     # Adaptive pVQD, density matrix + gate noise
"""
import pickle
import sys
import time
from pathlib import Path

import numpy as np

from sharc_pvqd import (Ansatz, NoiseModel, PVQDConfig, circuit_counts, exact_evolution,
                        expval_sv, fit_refined_operator, is_diagonal, molecular_qubit_hamiltonian,
                        number_operator, occupation_operator, operator_pool, psum_add, run_dm,
                        run_sv, run_adaptive_pvqd, sharc_partition, strang_blocks, weight)

OUT = Path("results")
OUT.mkdir(exist_ok=True)

# ----------------------------------------------------------------------------- system
ATOM = "Li 0 0 0; H 0 0 1.6"
H, INFO = molecular_qubit_hamiltonian(ATOM, cas_orbs=[2, 3, 6], nelecas=2)
N = INFO["n_qubits"]
OCC = (2, 3)
DT, NSTEPS = 0.2, 40
TIMES = np.arange(NSTEPS + 1) * DT
PSI0 = np.zeros(2 ** N, complex)
PSI0[sum(1 << (N - 1 - q) for q in OCC)] = 1
EXACT = exact_evolution(H, N, PSI0, TIMES)
OBS = {f"n_orb{p}": psum_add(occupation_operator(N, 2 * p), occupation_operator(N, 2 * p + 1))
       for p in range(N // 2)}
OBS["N"] = number_operator(N)
C0_MAIN = (0.005, 0.01)


def exact_observables():
    out = {"t": TIMES, "E": np.array([expval_sv(H, s) for s in EXACT])}
    for k, O in OBS.items():
        out["obs_" + k] = np.array([expval_sv(O, s) for s in EXACT])
    return out


# ----------------------------------------------------------------------------- model level
def model_trajectory(c0, refine, noise=None, M=5, S=60, eps=0.3, seed=1, full=False):
    """Propagate with the (SHARC) Trotter circuit itself, no variational compression.
    Isolates the Hamiltonian-truncation error from the pVQD optimisation error."""
    rng = np.random.default_rng(seed)
    pool = operator_pool(N)
    part = sharc_partition(H, c0)
    zb = [p for p in part.He if weight(p) > 0]
    ideal = noise is None
    st = PSI0.copy() if ideal else np.outer(PSI0, PSI0.conj())
    F, E, Es, Etr = [1.0], [expval_sv(H, PSI0)], [], []
    ev = (lambda O, s: expval_sv(O, s)) if ideal else (
        lambda O, s: float(np.real(np.trace(sum(c * _pm(p) for p, c in O.items()) @ s))))
    for k in range(NSTEPS):
        if k % M == 0:
            if full:
                diag = {p: c for p, c in H.items() if is_diagonal(p)}
                off = {p: c for p, c in H.items() if not is_diagonal(p)}
                Hr = {}
            else:
                diag, off, Hr = dict(part.He), part.Hds, {}
                if refine and part.Hdi:
                    base = st if ideal else None
                    psi_fit = base if ideal else _dominant(st)
                    samp = [psi_fit] + [run_sv([("rot", pool[i], rng.uniform(-eps, eps))
                                                for i in rng.choice(len(pool), rng.integers(1, 4),
                                                                    replace=False)], psi_fit)
                                        for _ in range(S - 1)]
                    Hr, _, _ = fit_refined_operator(part.Hdi, zb, samp)
                    for p, c in Hr.items():
                        diag[p] = diag.get(p, 0.0) + c
            U = strang_blocks(diag, off, DT)
            Hsh = psum_add(diag, off)
            Htr = psum_add(dict(part.He), part.Hds)
        st = run_sv(U, st) if ideal else run_dm(U, st, N, noise)
        ex = EXACT[k + 1]
        F.append(abs(np.vdot(ex, st)) ** 2 if ideal else float(np.real(ex.conj() @ st @ ex)))
        E.append(ev(H, st))
        Es.append(ev(Hsh, st))
        Etr.append(ev(Htr, st))
    return dict(cx=circuit_counts(U)[0], F=np.array(F), E=np.array(E),
                E_sharc=np.array(Es), E_trunc=np.array(Etr))


_PM = {}


def _pm(p):
    from sharc_pvqd import pauli_matrix
    if p not in _PM:
        _PM[p] = pauli_matrix(p)
    return _PM[p]


def _dominant(rho):
    w, v = np.linalg.eigh(rho)
    return v[:, -1]


def one_step_error(c0, noise, full=False, refine=True, M=5, seed=1):
    """Mean single-step error 1 - <psi_ex(t+dt)| N_U(|psi_ex(t)><psi_ex(t)|) |psi_ex(t+dt)>.
    This is exactly the quantity a pVQD step has to absorb (truncation + gate noise),
    because pVQD restarts from a shallow ansatz state at every step."""
    rng = np.random.default_rng(seed)
    pool = operator_pool(N)
    part = sharc_partition(H, c0)
    zb = [p for p in part.He if weight(p) > 0]
    errs = []
    for k in range(NSTEPS):
        if k % M == 0:
            if full:
                diag = {p: c for p, c in H.items() if is_diagonal(p)}
                off = {p: c for p, c in H.items() if not is_diagonal(p)}
            else:
                diag, off = dict(part.He), part.Hds
                if refine and part.Hdi:
                    samp = [EXACT[k]] + [run_sv([("rot", pool[i], rng.uniform(-0.3, 0.3))
                                                 for i in rng.choice(len(pool), rng.integers(1, 4),
                                                                     replace=False)], EXACT[k])
                                         for _ in range(59)]
                    Hr, _, _ = fit_refined_operator(part.Hdi, zb, samp)
                    for p, c in Hr.items():
                        diag[p] = diag.get(p, 0.0) + c
            U = strang_blocks(diag, off, DT)
        rho = run_dm(U, np.outer(EXACT[k], EXACT[k].conj()), N, noise)
        ex = EXACT[k + 1]
        errs.append(1 - float(np.real(ex.conj() @ rho @ ex)))
    return float(np.mean(errs)), circuit_counts(U)[0]


def run_model():
    c0s = [0.0, 0.002, 0.003, 0.004, 0.005, 0.006, 0.008, 0.009, 0.01, 0.011, 0.0125, 0.0135,
           0.016, 0.02]
    res = {"c0": c0s, "full": model_trajectory(0.0, False, full=True)}
    for refine in (False, True):
        res[f"ideal_ref{int(refine)}"] = [model_trajectory(c, refine) for c in c0s]
        print("model ideal refine", refine, [round(r["F"][-1], 4) for r in res[f"ideal_ref{int(refine)}"]],
              flush=True)
    res["one_step"] = {}
    for p2 in (0.0, 1e-4, 5e-4, 1e-3):
        nm = NoiseModel(p1=p2 / 10, p2=p2, p_ro=0.0) if p2 > 0 else None
        res["one_step"][p2] = dict(sharc=[one_step_error(c, nm) for c in c0s],
                                   full=one_step_error(0.0, nm, full=True))
        print("one-step", p2, [f"{e:.1e}" for e, _ in res["one_step"][p2]["sharc"]],
              "full %.1e" % res["one_step"][p2]["full"][0], flush=True)
    for p2 in (2e-4, 1e-3):
        nm = NoiseModel(p1=p2 / 10, p2=p2, p_ro=0.0)
        res[f"noisy_p2_{p2}"] = [model_trajectory(c, True, noise=nm) for c in c0s]
        res[f"noisy_full_p2_{p2}"] = model_trajectory(0.0, False, noise=nm, full=True)
        print("model noisy p2", p2, [round(r["F"][-1], 4) for r in res[f"noisy_p2_{p2}"]],
              "full", round(res[f"noisy_full_p2_{p2}"]["F"][-1], 4), flush=True)
    pickle.dump(res, open(OUT / "model.pkl", "wb"))


# ----------------------------------------------------------------------------- pVQD
def run_pvqd(label, cfg, noise):
    t0 = time.time()
    print(f"=== {label} ===", flush=True)
    r = run_adaptive_pvqd(H, N, OCC, cfg, noise=noise, exact_states=EXACT, observables=OBS)
    r["wall"] = time.time() - t0
    r["cfg"] = cfg.__dict__
    pickle.dump(r, open(OUT / f"{label}.pkl", "wb"))
    print(f"    done in {r['wall']:.0f}s  F_final={r['fid_exact'][-1]:.4f}", flush=True)


def main():
    which = sys.argv[1] if len(sys.argv) > 1 else "ideal"
    pickle.dump(dict(exact=exact_observables(), H=H, info=INFO, occ=OCC, dt=DT,
                     c0_main=C0_MAIN), open(OUT / "system.pkl", "wb"))
    if which == "model":
        run_model()
    elif which == "ideal":
        base = dict(dt=DT, n_steps=NSTEPS, eps_infid=1e-5, gtol=1e-8)
        run_pvqd("ideal_full", PVQDConfig(use_sharc=False, **base), None)
        for c0 in C0_MAIN:
            run_pvqd(f"ideal_sharc_c0_{c0}", PVQDConfig(use_sharc=True, c0=c0, **base), None)
        run_pvqd("ideal_sharc_c0_0.01_norefine",
                 PVQDConfig(use_sharc=True, c0=0.01, refine=False, **base), None)
    elif which in ("noisy", "lownoise"):
        # p_2q = 1e-3: typical current hardware;  p_2q = 1e-4: near-term target
        noise = (NoiseModel(p1=1e-4, p2=1e-3, p_ro=1e-2) if which == "noisy"
                 else NoiseModel(p1=1e-5, p2=1e-4, p_ro=5e-3))
        base = dict(dt=DT, n_steps=NSTEPS, eps_infid=1e-4, gtol=1e-6, max_layers_per_step=2,
                    accept_ratio=0.9)
        labels = sys.argv[2:] or ["full", *map(str, C0_MAIN)]
        for lab in labels:
            if lab == "full":
                run_pvqd(f"{which}_full", PVQDConfig(use_sharc=False, **base), noise)
            else:
                run_pvqd(f"{which}_sharc_c0_{lab}",
                         PVQDConfig(use_sharc=True, c0=float(lab), **base), noise)

if __name__ == "__main__":
    main()
