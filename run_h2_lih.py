"""
H2 -> LiH validation study of SHARC-enabled Adaptive pVQD: ideal vs Qiskit fake-device noise.

    python run_h2_lih.py exact   H2|LiH            # exact references (+ analytic Rabi for H2)
    python run_h2_lih.py ideal   H2|LiH [labels]   # state-vector pVQD
    python run_h2_lih.py noisy   H2|LiH [labels]   # Aer density-matrix pVQD, fake-device noise
    python run_h2_lih.py trotter H2|LiH            # Trotter circuit WITHOUT compression on the device

Systems (all STO-3G, Jordan-Wigner, interleaved spin orbitals, dt = 0.2 a.u., 40 steps, t_f = 8 a.u.):
  H2  : R = 0.735 A, full space (2e, 2o) -> 4 qubits; quench from HF |1100>; device FakeManilaV2
        (5 q, linear), physical layout [1, 2, 3, 4].
  LiH : R = 1.6 A, CAS(2e, 3 sigma orbitals = MOs 2,3,6) -> 6 qubits; quench from |sigma*^2>
        (qubits 2,3); device FakeJakartaV2 (7 q, Falcon r5.11H) because FakeManila has only 5 qubits.

Ideal and noisy pVQD use the SAME PVQDConfig ("matched"), so the only difference is the back-end.
"ideal_tight" reproduces the original ideal settings (eps = 1e-5, gtol = 1e-8, 3 layers/step).
Results -> results/<SYS>_<mode>_<label>.pkl
"""
import pickle
import sys
import time
from pathlib import Path

import numpy as np

import sharc_pvqd as sp

OUT = Path(__file__).resolve().parent / "results"
OUT.mkdir(exist_ok=True)
DT, NSTEPS = 0.2, 40
TIMES = np.arange(NSTEPS + 1) * DT

SYSTEMS = {
    "H2": dict(atom="H 0 0 0; H 0 0 0.735", cas=[1, 2], nel=2, occ=(0, 1),
               device="FakeManilaV2", layout=[1, 2, 3, 4],
               orb_names=[r"$\sigma_g$", r"$\sigma_u^*$"]),
    "LiH": dict(atom="Li 0 0 0; H 0 0 1.6", cas=[2, 3, 6], nel=2, occ=(2, 3),
                device="FakeJakartaV2", layout=None,
                orb_names=[r"$\sigma$ (bond)", r"$\sigma^*$", r"$\sigma'$"]),
}
MATCHED = dict(dt=DT, n_steps=NSTEPS, eps_infid=1e-4, gtol=1e-6, max_layers_per_step=2,
               accept_ratio=0.9)
TIGHT = dict(dt=DT, n_steps=NSTEPS, eps_infid=1e-5, gtol=1e-8)
LABELS = {"H2": {"full": dict(use_sharc=False)},
          "LiH": {"full": dict(use_sharc=False),
                  "sharc_c0_0.005": dict(use_sharc=True, c0=0.005),
                  "sharc_c0_0.01": dict(use_sharc=True, c0=0.01),
                  "sharc_c0_0.01_norefine": dict(use_sharc=True, c0=0.01, refine=False)}}


def system(name):
    s = SYSTEMS[name]
    H, info = sp.molecular_qubit_hamiltonian(s["atom"], cas_orbs=s["cas"], nelecas=s["nel"])
    n = info["n_qubits"]
    psi0 = np.zeros(2 ** n, complex)
    psi0[sum(1 << (n - 1 - q) for q in s["occ"])] = 1
    obs = {f"n_orb{p}": sp.psum_add(sp.occupation_operator(n, 2 * p),
                                    sp.occupation_operator(n, 2 * p + 1)) for p in range(n // 2)}
    obs["N"] = sp.number_operator(n)
    return H, info, n, psi0, obs


def device_backend(name, n, H):
    from qiskit_ibm_runtime import fake_provider
    from qiskit_backend import QiskitNoisyBackend
    s = SYSTEMS[name]
    dev = getattr(fake_provider, s["device"])()
    probe = sp.strang_blocks({p: c for p, c in H.items() if sp.is_diagonal(p)},
                             {p: c for p, c in H.items() if not sp.is_diagonal(p)}, DT)
    return QiskitNoisyBackend(n, dev, initial_layout=s["layout"], layout_probe_blocks=probe)


def run_exact(name):
    H, info, n, psi0, obs = system(name)
    ex = sp.exact_evolution(H, n, psi0, TIMES)
    out = dict(t=TIMES, E=np.array([sp.expval_sv(H, s) for s in ex]), H=H, info=info,
               states=np.array(ex), sys=SYSTEMS[name])
    for k, O in obs.items():
        out["obs_" + k] = np.array([sp.expval_sv(O, s) for s in ex])
    M = sp.psum_matrix(H, n)
    out["spectrum"] = np.linalg.eigvalsh(M)
    w, V = np.linalg.eigh(M)
    out["overlaps_psi0"] = np.abs(V.conj().T @ psi0) ** 2
    out["eigvals"] = w
    if name == "H2":     # analytic two-level (Rabi) reference in span{|1100>, |0011>}
        i1, i2 = int("1100", 2), int("0011", 2)
        d, g = np.real(M[i2, i2] - M[i1, i1]), np.real(M[i1, i2])
        Om = np.hypot(d, 2 * g)
        out["rabi"] = dict(delta=d, g=g, Omega=Om, period=2 * np.pi / Om,
                           P_D=(2 * g / Om) ** 2 * np.sin(Om * TIMES / 2) ** 2)
    pickle.dump(out, open(OUT / f"{name}_exact.pkl", "wb"))
    print(name, "exact written; E0 =", w[0], " <psi0|H|psi0> =", out["E"][0])


def post_observables(r, n, H, obs, occ, be=None):
    """Noiseless observables of the learned parameters, and (noisy runs) read-out-mitigated
    observables of the noisy prepared state, from the stored per-step parameters."""
    r["E_par"], r["E_romit"] = [], []
    for k in obs:
        r[f"obs_{k}_par"], r[f"obs_{k}_romit"] = [], []
    for th, ops in zip(r["theta_hist"], r["ops_hist"]):
        A = sp.Ansatz(n, occ, list(ops))
        psi = A.state(th)
        r["E_par"].append(sp.expval_sv(H, psi))
        for k, O in obs.items():
            r[f"obs_{k}_par"].append(sp.expval_sv(O, psi))
        if be is not None:
            rho = be.prepare(A, th).rho
            r["E_romit"].append(float(np.real(np.trace(sp.psum_matrix(H, n) @ rho))))
            for k, O in obs.items():
                r[f"obs_{k}_romit"].append(float(np.real(np.trace(sp.psum_matrix(O, n) @ rho))))
    for k in list(r):
        if k.endswith("_par") or k.endswith("_romit"):
            r[k] = np.array(r[k])


def run_pvqd(name, mode, labels):
    H, info, n, psi0, obs = system(name)
    ex = pickle.load(open(OUT / f"{name}_exact.pkl", "rb"))["states"]
    occ = SYSTEMS[name]["occ"]
    steps = [int(a.split("=")[1]) for a in labels if a.startswith("--steps=")]
    labels = [a for a in labels if not a.startswith("--")]
    for lab in labels or list(LABELS[name]):
        base = dict(TIGHT if mode == "ideal_tight" else MATCHED)
        if steps:
            base["n_steps"] = steps[0]           # truncated run (cost), documented in CLAUDE.md
        init_ops = None
        if mode.endswith("_fixed"):
            # fixed-ansatz pVQD: operator list = final list selected by the IDEAL matched run,
            # only the parameters are learned on the given back-end (no adaptive growth)
            init_ops = pickle.load(open(OUT / f"{name}_ideal_{lab}.pkl", "rb"))["ops"]
            base["max_layers_per_step"] = 0
        cfg = sp.PVQDConfig(**base, **LABELS[name][lab])
        be = device_backend(name, n, H) if mode.startswith("noisy") else None
        t0 = time.time()
        print(f"=== {name} {mode} {lab} ===", flush=True)
        r = sp.run_adaptive_pvqd(H, n, occ, cfg, exact_states=ex[:cfg.n_steps + 1],
                                 observables=obs, backend=be, initial_ops=init_ops)
        r["wall"] = time.time() - t0
        r["cfg"] = cfg.__dict__
        if be is not None:
            r["device"], r["layout"] = SYSTEMS[name]["device"], be.initial_layout
            r["n_circuits"], r["n_transpiles"] = be.n_circuits, be.n_transpiles
        post_observables(r, n, H, obs, occ, be)
        pickle.dump(r, open(OUT / f"{name}_{mode}_{lab}.pkl", "wb"))
        print(f"    done in {r['wall']:.0f}s  F_final={r['fid_exact'][-1]:.4f}  "
              f"#par={r['n_params'][-1]}", flush=True)


def run_trotter(name):
    """Plain (uncompressed) Trotter circuit U^k|psi0> on the ideal simulator and on the device:
    circuit depth grows linearly in k, unlike the fixed-depth pVQD state circuit."""
    H, info, n, psi0, obs = system(name)
    ex = pickle.load(open(OUT / f"{name}_exact.pkl", "rb"))["states"]
    be = device_backend(name, n, H)
    variants = {"full": ({p: c for p, c in H.items() if sp.is_diagonal(p)},
                         {p: c for p, c in H.items() if not sp.is_diagonal(p)})}
    if name == "LiH":
        part = sp.sharc_partition(H, 0.01)
        variants["sharc_c0_0.01_norefine"] = (dict(part.He), part.Hds)
    out = {}
    A0 = sp.Ansatz(n, SYSTEMS[name]["occ"], [])
    for lab, (D, O) in variants.items():
        U = sp.strang_blocks(D, O, DT)
        rec = {k: [] for k in ["F_ideal", "F_noisy", "E_ideal", "E_noisy", "cx_phys", "cx_log"]}
        for k in obs:
            rec["obs_" + k + "_ideal"], rec["obs_" + k + "_noisy"] = [], []
        psi = psi0.copy()
        for k in range(NSTEPS + 1):
            if k > 0:
                psi = sp.run_sv(U, psi)
            st = be.prepare(A0, np.zeros(0), U * k)
            t = be._state_template(A0.occupied, [], [b[1] for b in U * k])
            rec["cx_phys"].append(t.cx)
            rec["cx_log"].append(sp.circuit_counts(U)[0] * k)
            rec["F_ideal"].append(abs(np.vdot(ex[k], psi)) ** 2)
            rec["F_noisy"].append(float(np.real(np.vdot(ex[k], st.rho @ ex[k]))))
            rec["E_ideal"].append(sp.expval_sv(H, psi))
            rec["E_noisy"].append(be.expval(H, st))
            for kk, Op in obs.items():
                rec["obs_" + kk + "_ideal"].append(sp.expval_sv(Op, psi))
                rec["obs_" + kk + "_noisy"].append(be.expval(Op, st))
            if k % 10 == 0:
                print(f"  trotter {name} {lab} k={k} cx={t.cx} F_noisy={rec['F_noisy'][-1]:.4f}",
                      flush=True)
        out[lab] = {k: np.array(v) for k, v in rec.items()}
    pickle.dump(out, open(OUT / f"{name}_trotter.pkl", "wb"))


def run_budget(eps=1e-4):
    """Signal contrast c = F_ref - 2^-n of the zero-angle twin overlap circuit along the learned
    noisy trajectory, and shots needed so that the calibrated infidelity
    I_c = 1 - (F - 2^-n)/c has standard deviation eps:  N = F(1-F) / (eps c)^2."""
    out = {}
    for name, lab in (("H2", "full"), ("LiH", "sharc_c0_0.01"), ("LiH", "full")):
        r = load_res(f"{name}_noisy_{lab}")
        if r is None:
            continue
        H, info, n, psi0, obs = system(name)
        be = device_backend(name, n, H)
        cfg = sp.PVQDConfig(**r["cfg"])
        if cfg.use_sharc:
            part = sp.sharc_partition(H, cfg.c0)
            U0 = sp.strang_blocks(dict(part.He), part.Hds, 0.0)
        else:
            U0 = sp.strang_blocks({p: c for p, c in H.items() if sp.is_diagonal(p)},
                                  {p: c for p, c in H.items() if not sp.is_diagonal(p)}, 0.0)
        c, F = [], []
        for th, ops in zip(r["theta_hist"][1:], r["ops_hist"][1:]):
            A = sp.Ansatz(n, SYSTEMS[name]["occ"], list(ops))
            c.append(be.fidelity(A, th, be.target(A, th, U0)) - 2.0 ** -n)
        F = 1 - r["infid"][1:]
        c = np.array(c)
        out[f"{name}_{lab}" if name == "LiH" else name] = dict(
            t=r["t"][1:], contrast=c, F=F, shots=F * (1 - F) / (eps * c) ** 2,
            label=f"{name} {lab} on {SYSTEMS[name]['device']}")
        print(name, lab, "contrast min/median", c.min(), np.median(c),
              "shots median %.2e" % np.median(F * (1 - F) / (eps * c) ** 2), flush=True)
    pickle.dump(out, open(OUT / "signal_budget.pkl", "wb"))


ABLATIONS = {   # which part of the FakeManila noise biases the learned parameters?
    "readout_only": dict(gate_noise=False, readout=True),
    "gates_noRO": dict(readout=False),
    "depol_only": dict(readout=False, noise_kwargs=dict(thermal_relaxation=False)),
    "thermal_only": dict(readout=False, noise_kwargs=dict(gate_error=False)),
}


def run_ablation(name="H2", lab="full"):
    from qiskit_ibm_runtime import fake_provider
    from qiskit_backend import QiskitNoisyBackend
    H, info, n, psi0, obs = system(name)
    ex = pickle.load(open(OUT / f"{name}_exact.pkl", "rb"))["states"]
    init_ops = pickle.load(open(OUT / f"{name}_ideal_{lab}.pkl", "rb"))["ops"]
    s = SYSTEMS[name]
    for key, kw in ABLATIONS.items():
        be = QiskitNoisyBackend(n, getattr(fake_provider, s["device"])(), initial_layout=s["layout"], **kw)
        cfg = sp.PVQDConfig(**dict(MATCHED, max_layers_per_step=0), **LABELS[name][lab])
        print(f"=== {name} ablation {key} ===", flush=True)
        r = sp.run_adaptive_pvqd(H, n, s["occ"], cfg, exact_states=ex, observables=obs,
                                 backend=be, initial_ops=init_ops, verbose=False)
        r["cfg"], r["device"], r["layout"], r["ablation"] = cfg.__dict__, s["device"], be.initial_layout, kw
        post_observables(r, n, H, obs, s["occ"], be)
        pickle.dump(r, open(OUT / f"{name}_ablation_{key}.pkl", "wb"))
        print(f"    F_final={r['fid_exact'][-1]:.4f} F(learned theta)min={r['fid_exact_params'].min():.4f} "
              f"max n_orb1(learned theta)={r['obs_n_orb1_par'].max():.4f} "
              f"median I_cal={np.median(r['infid_resc'][1:]):.1e}", flush=True)


def load_res(name):
    p = OUT / f"{name}.pkl"
    return pickle.load(open(p, "rb")) if p.exists() else None


if __name__ == "__main__":
    if sys.argv[1] == "ablation":
        run_ablation(*sys.argv[2:])
        sys.exit()
    if sys.argv[1] == "budget":
        run_budget()
        sys.exit()
    mode, name = sys.argv[1], sys.argv[2]
    labels = sys.argv[3:]
    if mode == "exact":
        run_exact(name)
    elif mode in ("ideal", "ideal_tight", "noisy", "ideal_fixed", "noisy_fixed"):
        run_pvqd(name, mode, labels)
    elif mode == "trotter":
        run_trotter(name)
