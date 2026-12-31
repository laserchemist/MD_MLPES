"""Compare the coupling-fit model's S1 (and S0..S3) with the SC-NEVPT2 points of runs/24_spec:
gradient at the Franck-Condon point and binned residuals along r_OO."""
import sys, json
import numpy as np, torch
from diabml.workflow import ch2oo as W
from diabml.workflow.uv import _model, _member
run = W.Run(sys.argv[1]); ref = W.load_refs(run)
model = _member(_model(run), 0)
X = np.asarray(ref.coords, float); E = np.asarray(ref.energies, float)
names = list(ref.coord_names); print(names)
z = np.load(run.p('data', 'uv_ensemble.npz'))
fc = z['coords'].mean(0)                         # ensemble mean = FC point in model coordinates
def eig(Xq):
    Xt = torch.tensor(np.atleast_2d(Xq), dtype=torch.float64)
    return torch.linalg.eigvalsh(model.matrix_t(Xt))[:, :4].detach().numpy()
Em = eig(X); ok = np.all(np.isfinite(E), 1)
res = Em[ok] - E[ok]; off = np.median(res[:, 0]); print('median S0 offset model-ref', off)
Xt = torch.tensor(fc[None], dtype=torch.float64, requires_grad=True)
ev = torch.linalg.eigvalsh(model.matrix_t(Xt))[0]
gm = np.array([torch.autograd.grad(ev[k], Xt, retain_graph=True)[0].numpy()[0] for k in range(4)])
# reference gradient: weighted local quadratic fit around FC
sc = np.array([0.05, 3.0, 0.03])                 # A, deg, A
d = (X - fc) / sc; w = np.exp(-0.5 * (d ** 2).sum(1)) * ok
print('effective ref points in FC window', w.sum() ** 2 / (w ** 2).sum())
def quad(D):
    n = D.shape[1]; cols = [np.ones(len(D))] + [D[:, i] for i in range(n)] + [D[:, i] * D[:, j] for i in range(n) for j in range(i, n)]
    return np.stack(cols, 1)
A = quad(X - fc); sw = np.sqrt(w)
out = {'coords': names, 'fc': fc.tolist(), 'states': {}}
for k in range(4):
    cr = np.linalg.lstsq(A[ok] * sw[ok, None], E[ok, k] * sw[ok], rcond=None)[0]
    cm = np.linalg.lstsq(A[ok] * sw[ok, None], Em[ok, k] * sw[ok], rcond=None)[0]
    out['states'][f'S{k}'] = {'grad_model_autograd': gm[k].tolist(), 'grad_model_localfit': cm[1:4].tolist(),
                              'grad_ref_localfit': cr[1:4].tolist(),
                              'E_fc_model_minus_ref': float(cm[0] - cr[0])}
    print(f'S{k} dE/d({",".join(names)}): model {np.round(gm[k], 3)}  model-fit {np.round(cm[1:4], 3)}  NEVPT2-fit {np.round(cr[1:4], 3)}')
# residual of S1 along r_OO for points near the FC values of the other coordinates
i = names.index('r_OO')
near = ok & (np.abs(X[:, 1] - fc[1]) < 6) & (np.abs(X[:, 2] - fc[2]) < 0.05)
edges = np.arange(1.2, 3.01, 0.1); rows = []
for a, b in zip(edges[:-1], edges[1:]):
    m = near & (X[:, i] >= a) & (X[:, i] < b)
    if m.sum():
        r = Em[m] - E[m]
        rows.append([0.5 * (a + b), int(m.sum())] + list(np.round(r.mean(0), 3)) + list(np.round(E[m, 1].mean() - E[m, 0].mean(), 3)[None]))
print('r_OO bin, n, mean(model-ref) S0..S3 eV, ref S1-S0 mean')
for r_ in rows: print(r_)
out['r_OO_bins'] = rows
# 1-D cut on the model and the S1 energy drop FC -> r_OO 2.2 at fixed other coords
cut = np.array([fc]).repeat(31, 0); cut[:, i] = np.linspace(fc[i], fc[i] + 1.2, 31)
Ec = eig(cut); out['model_cut'] = {'r_OO': cut[:, i].tolist(), 'E': Ec.tolist()}
print('model S1 along r_OO (others at FC):', np.round(Ec[::5, 1] - Ec[0, 0], 3))
json.dump(out, open(run.p('results', 's1_slope_compare.json'), 'w'), indent=1)
