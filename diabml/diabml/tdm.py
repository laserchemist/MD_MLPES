"""Diabatic transition-dipole model: the test of a diabatic matrix's eigenvectors.

Code family: Fjell (diabatic network fit); see docs/code_names.md.

A framed CDNN gives, at every geometry R, a diabatic matrix H(R) whose eigenvectors U(R) say how much of each chemical
structure (CH2O + O(1D) a/b/c, CH2O(T1) + O(3P), CH2O+ + O-) is in each adiabatic state. If those eigenvectors are
physically right, the dipole operator should be simple in the same diabatic basis: a small, smooth matrix of vectors
mu^d_ij(R), from which every adiabatic transition moment follows by the same rotation that gives the energies,

    mu^a_kl(R) = sum_ij U_ik(R) U_jl(R) mu^d_ij(R)               (k, l adiabatic; i, j diabatic)

`DiabaticTDM` learns mu^d(R) with U(R) frozen from an energy model; the energy model never sees a dipole. Held-out
ab initio transition moments then test the eigenvectors: wrong eigenvectors force mu^d to be rough to compensate,
so the diabatic fit loses to a direct fit of the adiabatic moments (`AdiabaticTDM`, the control) and learns more
slowly with data. The learning curve of the two (`learning_curve`) is the headline comparison.

Signs. Ab initio moments carry an arbitrary sign per state (CI phase) and the eigenvectors an arbitrary sign per
column (eigh), so mu^a_kl is known only up to sign for k != l. The loss is sign-free:

    L_kl = |p|^2 + |m|^2 - 2 |p . m|        (= min over s = +-1 of |p - s m|^2)

for the off-diagonal pairs, and the plain squared error for the diagonal (permanent) dipoles, which are sign-free.
Nothing has to be phase-tracked between geometries.

Units: dipoles in atomic units (e * bohr) inside; reports in Debye. Coordinates: the energy model's internal
coordinates (r_OO, a_COO, r_CO, ...), standardised with the training set's mean and spread. Components: the
molecular-frame x and y (the plane of a planar CH2OO); z is zero by symmetry for A' states and is not modelled.

    from diabml.tdm import eigenvectors, fit_tdm
    U = eigenvectors(energy_model, X)                            # (N, 5, 5), columns = adiabatic states, ascending
    model, info = fit_tdm('diabatic', X, U, MU, names)           # MU (N, 4, 4, 2) ab initio, a.u.
    model.adiabatic(X, U)                                        # (N, 4, 4, 2) predicted
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

DEBYE = 2.541746                     # Debye per atomic unit of dipole
NCOMP = 2                            # in-plane components x, y


def eigenvectors(energy_model, X, member=0):
    """(N, n, n) eigenvectors of an energy model's diabatic matrix, columns in ascending eigenvalue order.
    For an EnsembleModel, member selects whose matrix (members may use different but equivalent rotations of the
    three O(1D) structures, so their matrices must not be averaged)."""
    m = energy_model.members[member] if hasattr(energy_model, 'members') else energy_model
    with torch.no_grad():
        M = m.matrix(np.atleast_2d(np.asarray(X, float)))
        M = M.detach().numpy() if isinstance(M, torch.Tensor) else np.asarray(M)
    _, V = np.linalg.eigh(M)
    return V


def _pairs(n):
    return np.triu_indices(n)                                 # diagonal included


def _mlp(n_in, hidden, n_out, seed):
    torch.manual_seed(seed)
    layers, d = [], n_in
    for h in hidden:
        layers += [torch.nn.Linear(d, h, dtype=torch.float64), torch.nn.GELU()]
        d = h
    layers += [torch.nn.Linear(d, n_out, dtype=torch.float64)]
    return torch.nn.Sequential(*layers)


CONST_STD = 1e-6                 # coordinate spread below which the moments ignore a coordinate


class _TDMBase(torch.nn.Module):
    kind = ''

    def __init__(self, names, n_out_states, hidden=(64, 64), mean=None, std=None, seed=0, n_basis=None):
        super().__init__()
        self.names, self.hidden, self.seed = list(names), tuple(hidden), int(seed)
        self.n_states = int(n_out_states)                     # adiabatic states predicted
        self.n_basis = int(n_basis or n_out_states)           # states of the matrix the network outputs
        iu = _pairs(self.n_basis)
        self.register_buffer('iu0', torch.as_tensor(iu[0]))
        self.register_buffer('iu1', torch.as_tensor(iu[1]))
        self.net = _mlp(len(names), hidden, len(iu[0]) * NCOMP, seed)
        self.register_buffer('mean', torch.as_tensor(np.zeros(len(names)) if mean is None else mean,
                                                     dtype=torch.float64))
        self.register_buffer('std', torch.as_tensor(np.ones(len(names)) if std is None else std, dtype=torch.float64))
        self.meta = {}

    def basis_matrix(self, X):
        """(N, n_basis, n_basis, 2) symmetric matrix of dipole vectors in the network's own basis (a.u.), torch."""
        X = torch.as_tensor(np.asarray(X, float)) if not isinstance(X, torch.Tensor) else X
        # a coordinate that is constant in the training data (e.g. r_CH / a_HCO of 3-D data lifted to 5-D) carries no
        # information: its input is held at 0, so the moments do not depend on it (Condon in that coordinate; the
        # diabatic kind still follows it through the energy model's eigenvectors). Models saved with std = 1e-12 for
        # such a column (before this guard) were trained with that input at 0, so they load unchanged.
        z = torch.where(self.std > CONST_STD, (X - self.mean) / self.std, torch.zeros_like(X))
        out = self.net(z).reshape(len(X), -1, NCOMP)
        M = torch.zeros(len(X), self.n_basis, self.n_basis, NCOMP, dtype=torch.float64)
        M[:, self.iu0, self.iu1] = out
        M[:, self.iu1, self.iu0] = out
        return M

    def adiabatic_t(self, X, U=None):
        raise NotImplementedError

    def adiabatic(self, X, U=None):
        """(N, n_states, n_states, 2) predicted adiabatic dipole matrix (a.u.), numpy."""
        with torch.no_grad():
            return self.adiabatic_t(X, U).numpy()

    # ---------------------------------------------------------------- io
    def spec(self):
        return {'format': 'diabml-tdm', 'kind': self.kind, 'names': self.names, 'hidden': list(self.hidden),
                'n_states': self.n_states, 'n_basis': self.n_basis, 'seed': self.seed, 'meta': self.meta}

    def save(self, path):
        path = Path(path)
        torch.save({'spec': self.spec(), 'state_dict': self.state_dict()}, path)
        path.with_suffix('.json').write_text(json.dumps(self.spec(), indent=1, default=float))
        return path


class DiabaticTDM(_TDMBase):
    """mu^d(R): a symmetric n_diabats x n_diabats matrix of in-plane vectors; adiabatic moments by rotation with
    the frozen eigenvectors U of an energy model (pass U to adiabatic())."""
    kind = 'diabatic'

    def adiabatic_t(self, X, U=None):
        if U is None:
            raise ValueError('DiabaticTDM needs the eigenvectors U of the energy model at X')
        U = torch.as_tensor(np.asarray(U, float))[:, :, :self.n_states]
        return torch.einsum('nik,nijc,njl->nklc', U, self.basis_matrix(X), U)


class AdiabaticTDM(_TDMBase):
    """Control: the adiabatic dipole matrix fitted directly (no eigenvectors). U is ignored."""
    kind = 'adiabatic'

    def adiabatic_t(self, X, U=None):
        return self.basis_matrix(X)


def load_tdm(path):
    d = torch.load(path, weights_only=True)
    s = d['spec']
    cls = {'diabatic': DiabaticTDM, 'adiabatic': AdiabaticTDM}[s['kind']]
    m = cls(s['names'], s['n_states'], tuple(s['hidden']), seed=s.get('seed', 0), n_basis=s['n_basis'])
    m.load_state_dict(d['state_dict'])
    m.meta = s.get('meta', {})
    m.eval()
    return m


# -------------------------------------------------------------------------------------------- loss and metrics
def sign_free_loss(P, M, W=None, diag_weight=0.1):
    """Mean sign-free squared error between predicted P and reference M, both (N, n, n, 2) torch.
    W: optional (N, n, n) weights (0 drops a pair, e.g. near-degenerate states). Diagonal pairs (permanent dipoles)
    are weighted diag_weight; they are sign-free, so they get the plain squared error."""
    n = P.shape[1]
    iu = torch.triu_indices(n, n, 1)
    p, m = P[:, iu[0], iu[1]], M[:, iu[0], iu[1]]
    off = (p ** 2).sum(-1) + (m ** 2).sum(-1) - 2 * torch.abs((p * m).sum(-1))
    d = torch.arange(n)
    dia = ((P[:, d, d] - M[:, d, d]) ** 2).sum(-1)
    if W is not None:
        off = off * W[:, iu[0], iu[1]]
        dia = dia * W[:, d, d]
        nrm_off = W[:, iu[0], iu[1]].sum().clamp_min(1.0)
        nrm_dia = W[:, d, d].sum().clamp_min(1.0)
    else:
        nrm_off, nrm_dia = off.numel(), dia.numel()
    return off.sum() / nrm_off + diag_weight * dia.sum() / nrm_dia


def pair_errors(P, M, W=None, min_debye=0.1):
    """Per adiabatic pair (k < l): RMSE of |mu_kl| (Debye), median angle error between the lines of the predicted
    and reference vectors (degrees; sign-free; only where |mu_ref| > min_debye) and the number of points.
    P, M: (N, n, n, 2) numpy in a.u. Returns {'k-l': {...}}."""
    n = P.shape[1]
    out = {}
    for k in range(n):
        for l in range(k + 1, n):
            p, m = P[:, k, l] * DEBYE, M[:, k, l] * DEBYE
            ok = np.isfinite(m).all(1) if W is None else (W[:, k, l] > 0) & np.isfinite(m).all(1)
            if not ok.any():
                continue
            pm, mm = np.linalg.norm(p[ok], axis=1), np.linalg.norm(m[ok], axis=1)
            big = mm > min_debye
            cos = np.abs(np.sum(p[ok][big] * m[ok][big], 1)) / (pm[big] * mm[big] + 1e-30)
            ang = np.degrees(np.arccos(np.clip(cos, 0, 1)))
            out[f'{k}-{l}'] = {'mag_rmse_debye': float(np.sqrt(np.mean((pm - mm) ** 2))),
                               'mag_ref_mean_debye': float(np.mean(mm)),
                               'angle_median_deg': float(np.median(ang)) if big.any() else None,
                               'n': int(ok.sum()), 'n_angle': int(big.sum())}
    return out


def pair_weights(E, n_states, min_gap_eV=0.136):
    """(N, n, n) weights: 1 where both states of a pair are at least min_gap_eV from every other computed state
    (their individual moments are well defined), else 0. Diagonal entries follow the state's own gaps.
    E: (N, >= n_states) adiabatic energies (eV), ascending."""
    E = np.asarray(E, float)[:, :n_states]
    N = len(E)
    gap = np.full((N, n_states), np.inf)
    for k in range(n_states):
        d = np.abs(E - E[:, [k]])
        d[:, k] = np.inf
        gap[:, k] = d.min(1)
    ok = gap >= min_gap_eV
    return (ok[:, :, None] & ok[:, None, :]).astype(float)


# ---------------------------------------------------------------------------------------------------- training
def fit_tdm(kind, X, U, MU, names, W=None, hidden=(64, 64), epochs=4000, lr=3e-3, val_frac=0.1, seed=0,
            diag_weight=0.1, n_states=None, log=None):
    """Fit one DiabaticTDM (kind = 'diabatic', needs U) or AdiabaticTDM (kind = 'adiabatic', the control).

    X (N, d) coordinates; U (N, nb, nb) eigenvectors of the energy model (None for the control); MU (N, n, n, 2)
    ab initio dipole matrix in a.u. (NaN where missing: those points are dropped); W (N, n, n) pair weights.
    Adam with a cosine schedule; the epoch with the lowest validation loss is kept. Returns (model, info)."""
    X = np.asarray(X, float)
    MU = np.asarray(MU, float)
    n = int(n_states or MU.shape[1])
    MU = MU[:, :n, :n, :NCOMP]
    good = np.isfinite(MU).all((1, 2, 3))
    X, MU = X[good], MU[good]
    U = None if U is None else np.asarray(U, float)[good]
    W = None if W is None else np.asarray(W, float)[good][:, :n, :n]
    nb = U.shape[1] if (kind == 'diabatic') else n
    cls = DiabaticTDM if kind == 'diabatic' else AdiabaticTDM
    model = cls(names, n, hidden, mean=X.mean(0), std=X.std(0) + 1e-12, seed=seed, n_basis=nb)
    p = np.random.default_rng(seed).permutation(len(X))
    nv = max(1, int(val_frac * len(X)))
    va, tr = p[:nv], p[nv:]
    Xt, Mt = torch.tensor(X), torch.tensor(MU)
    Ut = None if U is None else torch.tensor(U)
    Wt = None if W is None else torch.tensor(W)

    def loss(idx):
        P = model.adiabatic_t(Xt[idx], None if Ut is None else Ut[idx])
        return sign_free_loss(P, Mt[idx], None if Wt is None else Wt[idx], diag_weight)

    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    best = (np.inf, None, -1)
    for ep in range(epochs):
        opt.zero_grad()
        lt = loss(tr)
        lt.backward()
        opt.step()
        sch.step()
        if ep % 25 == 0 or ep == epochs - 1:
            with torch.no_grad():
                lv = float(loss(va))
            if lv < best[0]:
                best = (lv, {k: t.clone() for k, t in model.state_dict().items()}, ep)
    model.load_state_dict(best[1])
    model.eval()
    info = {'kind': kind, 'n_train': int(len(tr)), 'n_val': int(len(va)), 'best_epoch': int(best[2]),
            'val_loss_debye2': float(best[0] * DEBYE ** 2)}
    if log:
        log(f'  {kind} TDM (seed {seed}): {len(tr)} train / {len(va)} val, best epoch {best[2]}, '
            f'val loss {info["val_loss_debye2"]:.4f} D^2')
    return model, info


def learning_curve(X, U, MU, names, W, test_idx, fractions, seeds=(0,), log=None, **fit_kw):
    """Held-out errors of the diabatic model and the adiabatic control against the number of training points.
    test_idx is fixed; training sets are nested random subsets of the rest. Returns a list of rows
    {'kind', 'n_train', 'seed', 'errors': pair_errors(...)}."""
    N = len(X)
    rest = np.setdiff1d(np.arange(N), test_idx)
    rows = []
    for s in seeds:
        perm = np.random.default_rng(100 + s).permutation(rest)
        for f in fractions:
            tr = perm[:max(8, int(f * len(rest)))]
            for kind in ('diabatic', 'adiabatic'):
                m, _ = fit_tdm(kind, X[tr], None if kind == 'adiabatic' else U[tr], MU[tr], names,
                               None if W is None else W[tr], seed=s, log=None, **fit_kw)
                P = m.adiabatic(X[test_idx], None if kind == 'adiabatic' else U[test_idx])
                err = pair_errors(P, MU[test_idx][:, :P.shape[1], :P.shape[1], :NCOMP],
                                  None if W is None else W[test_idx][:, :P.shape[1], :P.shape[1]])
                rows.append({'kind': kind, 'n_train': int(len(tr)), 'seed': int(s), 'errors': err})
                if log:
                    e01 = err.get('0-1', {}).get('mag_rmse_debye')
                    log(f'  learning curve: {kind:9s} n_train {len(tr):5d} seed {s}: |mu_01| RMSE '
                        f'{e01 if e01 is None else round(e01, 3)} D')
    return rows


def angle_to_bond(mu_xy, bond_xy):
    """Angle (degrees, 0-90, sign-free) between in-plane vectors mu (N, 2) and bond directions (N, 2)."""
    mu_xy, bond_xy = np.atleast_2d(mu_xy), np.atleast_2d(bond_xy)
    c = np.abs(np.sum(mu_xy * bond_xy, 1)) / (np.linalg.norm(mu_xy, axis=1) * np.linalg.norm(bond_xy, axis=1) + 1e-30)
    return np.degrees(np.arccos(np.clip(c, 0, 1)))
