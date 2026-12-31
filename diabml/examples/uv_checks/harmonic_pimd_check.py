"""PIMD on the harmonic approximation of the restrained S0 surface: must reproduce the Wigner (0 K) spreads.
If it does, the extra PIMD width on the real surface is anharmonicity."""
import sys, numpy as np, torch
from diabml.workflow import ch2oo as W
from diabml.workflow.uv_dyn import _photo_surface
from diabml.dynamics import photo as P
from diabml.dynamics.rpmd import RingPolymer
run = W.Run(sys.argv[1]); ps, _ = _photo_surface(run); R0 = ps.minimize()
# Cartesian Hessian of S0 (model + restraints) by finite differences of forces
n = 15; h = 1e-3; H = np.zeros((n, n))
for i in range(n):
    d = np.zeros(n); d[i] = h
    Fp = ps.energies_forces_batch((R0.ravel() + d).reshape(1, 5, 3), 0)[1][0].ravel()
    Fm = ps.energies_forces_batch((R0.ravel() - d).reshape(1, 5, 3), 0)[1][0].ravel()
    H[:, i] = -(Fp - Fm) / (2 * h)
H = 0.5 * (H + H.T)
# pin the six rigid-body directions (a Cartesian quadratic form lets the molecule rotate for free, and a
# linearised rotation stretches every bond); internal-coordinate spreads are unaffected
m3 = np.repeat(ps.m, 3); sq = np.sqrt(m3); Rc = R0 - (ps.m[:, None] * R0).sum(0) / ps.m.sum()
B = []
for a in range(3):
    t = np.zeros((5, 3)); t[:, a] = 1; B.append((t.ravel() * sq))
    r = np.zeros((5, 3)); e = np.zeros(3); e[a] = 1; r[:] = np.cross(e, Rc); B.append(r.ravel() * sq)
Q, _ = np.linalg.qr(np.array(B).T)
Hm = H / np.outer(sq, sq) + 50.0 * Q @ Q.T
H = Hm * np.outer(sq, sq)
def harm(X):
    D = X.reshape(len(X), -1) - R0.ravel()
    return 0.5 * np.einsum('bi,ij,bj->b', D, H, D), (-D @ H).reshape(X.shape)
rng = np.random.default_rng(3)
for nb in (32, 64):
    rp = RingPolymer(ps.m, nb, 150.0, harm)
    q, p = rp.initial(R0, 8, rng)
    q, p = rp.run(q, p, 1000, 0.25, gamma0=0.01, lam=1.0, rng=rng)
    E, F = rp.forces(q); out = []
    for i in range(4000):
        q, p, E, F = rp.step(q, p, F, 0.25, 0.01, 1.0, rng)
        if (i + 1) % 20 == 0: out.append(q.reshape(-1, 5, 3).copy())
    Pp = np.concatenate(out); X, _, _ = ps.batch(Pp[rng.choice(len(Pp), 20000, replace=False)])
    print('harmonic PIMD P', nb, 'sd', np.round(X.std(0), 4), 'mean', np.round(X.mean(0), 3))
e = P.wigner_ensemble(ps, R0, 20000, rng, modes='all', temperature=150.0)
X, _, _ = ps.batch(e['positions']); print('Wigner all 150 K sd', np.round(X.std(0), 4), 'mean', np.round(X.mean(0), 3))
