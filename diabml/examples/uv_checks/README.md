# UV checks (CH2OO, runs/24_spec)

Run from `diabml/` with the run directory as the only argument, e.g.
`python examples/uv_checks/s1_slope_vs_nevpt2.py runs/24_spec`.

- `s1_slope_vs_nevpt2.py`: gradients of S0..S3 at the Franck-Condon point (model autograd, and local quadratic
  fits of model and SC-NEVPT2 energies over the same weighted points), binned model-minus-NEVPT2 residuals along
  r_OO, and a model cut along r_OO. Writes results/s1_slope_compare.json.
- `harmonic_pimd_check.py`: PIMD on the harmonic approximation of the restrained S0 surface (rigid-body modes
  pinned). It must reproduce the Wigner spreads; if it does, the extra PIMD width on the real surface comes from
  anharmonicity.
- `s0_bend_cut.py`: S0 along a_COO near the minimum, NEVPT2 points next to the model.
