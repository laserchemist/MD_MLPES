import sys, numpy as np, torch
from diabml.workflow import ch2oo as W
from diabml.workflow.uv import _model, _member
run = W.Run(sys.argv[1]); ref = W.load_refs(run); model = _member(_model(run), 0)
X = np.asarray(ref.coords, float); E = np.asarray(ref.energies, float)
x0 = np.array([1.364, 114.74, 1.275])
def e0(Xq):
    return torch.linalg.eigvalsh(model.matrix_t(torch.tensor(np.atleast_2d(Xq), dtype=torch.float64)))[:, 0].detach().numpy()
E00 = e0(x0)[0]
near = (np.abs(X[:, 0] - x0[0]) < 0.04) & (np.abs(X[:, 2] - x0[2]) < 0.03) & np.isfinite(E[:, 0])
print('ref points near the a_COO cut:', near.sum())
for i in np.argsort(X[near, 1]):
    x = X[near][i]; print(f'a_COO {x[1]:6.1f}  r_OO {x[0]:.3f} r_CO {x[2]:.3f}  NEVPT2 {E[near][i,0]-E00:7.3f}  model {e0(x)[0]-E00:7.3f}')
a = np.linspace(100, 135, 15); c = np.tile(x0, (15, 1)); c[:, 1] = a
V = e0(c) - E00
print('model 1-D a_COO cut (eV):', ' '.join(f'{ai:.0f}:{v:.3f}' for ai, v in zip(a, V)))
# effective cubic: fit V = k2 d^2 + k3 d^3 in degrees
d = a - x0[1]; k = np.linalg.lstsq(np.c_[d**2, d**3, d**4], V, rcond=None)[0]; print('k2,k3,k4 per deg^n', k)
