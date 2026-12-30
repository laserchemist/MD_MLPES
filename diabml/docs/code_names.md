# Names of the in-house codes

The in-house CH2OO codes are grouped into five families with short Norwegian names, following the existing
*Bakken* ("the hill"). Adopted 2026-12-30. The names are for talks and papers. Python modules, stage names and run
commands are unchanged, so every `python -m diabml.workflow.ch2oo <stage> RUN` and `run_closeout.sh` phase works as before.

| Name | Meaning | What it does | Modules (stages) |
|---|---|---|---|
| **Kilde** | source | Reference points: chooses new geometries (committee disagreement, grids, trajectory frames), runs and audits the ORCA jobs (SA-CASSCF/NEVPT2, QD-NEVPT2, MRCI+Q, twist curvatures) and the PySCF ones (finite-field dipoles) | `workflow/active.py`, `explore.py`, `orca_compute.py`, `audit.py`, `repair.py`, `fill.py`, `uv_twist.py`; `refs/` |
| **Fjell** | mountain | Fits the diabatic matrix (CDNN / framed networks, PyTorch) and the transition dipoles through its eigenvectors | `models.py`, `tdm.py`, `refset.py`, `workflow/uv.py` (stages `train`, `tdm`, `tdm_fit`) |
| **Lys** | light | UV band from a Wigner ensemble, fewest-switches surface hopping, recoil energy, beta and energy partition | `dynamics/photo.py`, `workflow/uv_dyn.py` (stages `uv_spectrum`, `uv_fssh`) |
| **Bølge** | wave | 3-D quantum wavepacket on the same diabatic matrix, a check on the classical recoil | `dynamics/wavepacket3d.py`, `workflow/uv_wavepacket.py` (stage `uv_wavepacket`) |
| **Bakken** | the hill | Ground-state molecular dynamics for the IR spectrum | `dynamics/ir.py`, `dynamics/rpmd.py`; the legacy KRR/MACE engine `modules/bakken.py` outside diabml |

Each listed module's docstring names its family ("Code family: ...").
