# AP-PCSF / APB-BGN2 numerical code

Repository: https://github.com/Hy1006cd/AP-PCSF-BGN2

Clone with:

```bash
git clone https://github.com/Hy1006cd/AP-PCSF-BGN2.git
```

This directory contains the solver and experiment drivers used for

> A second-order, area-exact BGN scheme for the area-preserving power-law
> curve shortening flow

The code reproduces the numerical study in Section 5 of the manuscript and
the implementation checks in Appendix C.

## Layout

```text
code/
  geometry.py, shapes.py, metrics.py, solver.py
      Discrete operators, initial curves, error metrics, time marching.
  schemes/
      APB-BGN2 (bgn2_sp), L-BGN2 (bgn2_l), naive BGN2, JST reference,
      BE-AGA baseline, Sherman--Morrison assembly.
  experiments/
      e1_temporal.py ... e8_regression.py
      common.py, diagnostics.py, make_figures.py, make_tables.py.
  tests/
      Twelve standalone checks (area identity, Jacobian, energy,
      startup/regularization area, n=1 regression, smoke convergence).
results/
  raw/          Selected NPZ data used by the paper figures.
  processed/    Summary JSON/CSV files and plain-text table summaries.
  tables/       Generated LaTeX tables.
data/archive/   Long-time pentagon/triangle NPZ data for Figures 4-6.
figure_scripts/make_paper_figures.py
      Regenerates the six manuscript figures (fig1 ... fig6).
```

## Environment

The results in the manuscript were obtained with

```text
AMD Ryzen 7 5700X, 8 cores/16 threads, 3.4 GHz, 32 GB RAM
Windows 11 Enterprise 23H2, build 22631.5624
Python 3.13.12
NumPy 2.4.4
SciPy 1.17.1
Matplotlib 3.10.8
Pandas 3.0.5
```

No explicit BLAS/OpenMP thread limit was set; runs used a single process.
Install the Python packages with

```bash
python -m pip install -r requirements.txt
```

## Running the experiments

Run from the root of this code directory (the folder containing `code/`,
`results/`, and `figure_scripts/`):

```bash
# Full suite (E8, E3, E1, E2, E4, E7, E6, E5)
python -I code/run_all_experiments.py

# Coarse smoke mode: accelerates E1/E2 only; E3-E8 still use their full sizes
python -I code/run_all_experiments.py --quick

# Selected experiments
python -I code/run_all_experiments.py --only E8
python -I code/run_all_experiments.py --only E1,E3
```

The full suite can take a long time, because the paper uses N = 2048 for the
long-time and convergence tests. `--quick` is intended for a fast smoke run,
not for reproducing the published tables.

`E8` runs all twelve unit tests and the n=1 regression, and writes
`results/logs/tests.txt`. Individual tests can also be run directly:

```bash
python -I code/tests/test_area_identity.py
python -I code/tests/test_jacobian.py
python -I code/tests/test_energy_identity.py
python -I code/tests/test_n1_regression.py
```

## Regenerating tables and figures

```bash
# Tables from the included results/processed summaries
python -I code/experiments/make_tables.py

# Six manuscript figures from the included raw data
python -I figure_scripts/make_paper_figures.py
```

The figure script writes `results/figures_paper/fig1_area_energy.pdf` and
`.png`, and similarly for Figures 2-6. It uses only the selected NPZ files in
`results/raw/` and `data/archive/`.

## Additional targeted checks

The `experiments/v13_c*.py` scripts are targeted checks (JST baseline,
N-scaling, curvature diagnostic, non-convex data, T=1 convergence, and the
regularization path). The `v13` prefix is a historical file-name label; it
is retained so that the recorded result files remain traceable. The main
E1-E8 drivers reproduce the tables and figures.

## Data provenance

- `results/raw/` contains the twelve NPZ runs needed for Figures 1-6
  (ellipse area/energy, temporal/spatial convergence, long-time ellipse).
- `data/archive/` contains the six pentagon/triangle long-time NPZ runs
  needed for Figures 4, 5 and 6.
- `results/processed/` contains the summary JSON/CSV files from the complete
  experiment suite. The full raw data set is not included to keep the
  submission archive small; it can be regenerated with
  `code/run_all_experiments.py`.

## Processed table index

`results/processed/tableN.txt` are experiment-level summaries, not
manuscript table numbers: table3 = E1, table4 = E2, table5 = E3,
table6 = E4/E7, table7 = E5, table8 = E7b. The manuscript table sources
are in `04_LaTeX_Source/tables/`.

## Long-time status semantics

In `results/processed/e5_longtime.csv`, `status=fail` for the `*_APB_off`
ellipse rows means that the 0.1% equilibrium-radius criterion was not met;
it does not indicate a Newton failure. The manuscript's Table 5 uses these
plain APB runs (zero regularization calls). The `*_APB_thr2` rows are the
regularized variant and are not the manuscript table.

`results/processed/e2_stability_scan.json` records the 18-configuration
stability scan (12 ok, 6 fail); the regularization-path check is in
`results/processed/v13_c7_reg.json` (fitted order 0.32). Both are discussed
in Appendix D of the supplement.

## Notes

- Unknowns are stored in the block order x, y, kappa. Use
  `np.column_stack([d[:N], d[N:2N]])` when unpacking a displacement; do not
  use `reshape(N, 2)`.
- The SP-BGN2 Newton iteration uses the residual 2-norm for the line search
  and the infinity norm only as a stopping criterion.
- The non-convex flower tests and the regularization path are part of the
  numerical study; failures are recorded rather than silently replaced by a
  different scheme.

## License

MIT License. See `LICENSE` for the full text.
