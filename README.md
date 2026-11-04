# Prediction ceilings and validation design for ML prediction of mechanical properties in material extrusion

Supporting data and code for the manuscript

> **Prediction ceilings and validation design in machine learning prediction of mechanical properties
> in polymer material extrusion 3D printing**
> Fatih Gül, Recep Tayyip Erdoğan University (revised version, November 2026)

## Revision R1 (November 2026) — read this first

The analysis for the revised manuscript is in [`R1/`](R1/). It supersedes the original analysis kept below
and in `code/` and `data/` for the record.

**Correction.** In the original analysis the ten defect-free PLA specimens of Dataset B were treated as ten
separate conditions with one specimen each. They are nominally identical and are now one condition with ten
replicates, so Dataset B has **13 conditions**, not 22. In the original condition-wise design these replicates
could fall on both sides of a split. The inner hyperparameter search was also not grouped, and the original
leakage tests paired folds of different designs. All three were corrected.

**Revised design.** Nested cross-validation with the inner split grouped like the outer one; ten repetitions of
five folds (one three-fold split for the orientation design of Dataset A); random, condition-wise and coarser grouping (build orientation / interruption interval); pooled
out-of-fold R² and RMSE; a nested-selected learner; corrected resampled t tests (Nadeau & Bengio, 2003);
paired cluster-bootstrap intervals for the gap between ceiling and attained R²; RMSE floor; learning curve;
two-way ANOVA of the defect descriptors.

**Revised headline.** Dataset A (PETG): ceiling 0.942, RMSE floor 1.78 MPa; condition-wise R² 0.51–0.57; random
folds raise tree ensembles to 0.89 (inflation 0.36–0.39, p < 0.001, corrected test), ridge +0.08 (p = 0.35).
Dataset B (PLA): ceilings 0.19–0.55; condition-wise models reach at most 0.36 for strength and almost zero for
toughness and strain. **The original statement that the models had reached the Dataset B ceilings does not
hold and has been withdrawn.**

**Reproduce** (Python 3.13; numpy 2.5.2, pandas 3.0.5, scikit-learn 1.9.0, xgboost 3.4.1, lightgbm 4.7.0,
shap 0.52.0, statsmodels 0.15.0):

```
python R1/code/run_r1_analysis.py     # ~12 min on 14 cores -> R1/results/
python R1/code/r1_side_numbers.py     # -> R1/results/side_numbers.json
python R1/code/make_tables_r1.py      # -> R1/tables/
python R1/code/make_figures_r1.py     # -> R1/figures/
```

`R1/results/oof_predictions.csv.gz` holds the out-of-fold prediction of every specimen, learner, design and
repetition.

---

## Original submission (superseded, kept for the record)

# Predictability limits of ML for defect-driven property loss in extrusion additive manufacturing

Supporting data and code for the manuscript

> **How much of the mechanical scatter in material extrusion is predictable?
> Replicate-based ceiling analysis of two open datasets**
> Fatih Gül, Recep Tayyip Erdoğan University

## What this is

Two independent open datasets with replicates are analysed with one pipeline:

- **Dataset A — PETG, process parameters.** 327 tensile tests, 109 conditions x 3 replicates,
  12 descriptors. Saedan & Tachajapong, Zenodo, https://doi.org/10.5281/zenodo.21930215 (CC BY 4.0)
- **Dataset B — PLA, embedded internal defects.** 93 specimens, 22 conditions, ASTM D638.
  AbouelNour et al., Mendeley Data, https://doi.org/10.17632/phchsd6g87.1 (CC BY 4.0)

**Headline result.** On Dataset A the noise ceiling is 0.94, but condition-wise cross-validation
reaches only 0.59. Random-fold validation raises tree ensembles from 0.48-0.53 to 0.89-0.90
(inflation up to 0.40, significant over paired folds) while ridge regression gains 0.04.
On Dataset B the ceilings are 0.14-0.52 and the models are already at them: the measurement is
the limit, not the model.


Replicate variance in an openly licensed dataset of 109 ASTM D638 tensile specimens is used to
estimate a **noise ceiling**: the largest coefficient of determination any model with condition-level
inputs could reach. Four regressors are then evaluated against that ceiling under two
cross-validation designs, compared with paired tests, and interpreted with fold-wise SHAP.

Headline numbers (condition-wise cross-validation, fold means):

| Response | Best model | R² | Noise ceiling (95% CI) | Replicate CV |
|---|---|---|---|---|
| Tensile strength | XGBoost | 0.392 | 0.521 [0.469, 0.702] | 9.9% |
| Toughness | Ridge | 0.296 | 0.273 [0.197, 0.558] | 35.4% |
| Elastic modulus | Ridge | 0.070 | 0.247 [0.185, 0.513] | 11.1% |
| Strain at UTS | XGBoost | 0.149 | 0.137 [0.112, 0.437] | 17.4% |

Toughness and strain sit at the ceiling, tensile strength below it, and elastic modulus far below a
ceiling that the measurement would permit — so the binding constraint is measurement scatter for some
responses and descriptor weakness for others.

## Source data (not redistributed here)

AbouelNour, Y., Rakauskas, N., Naquila, G., & Gupta, N. *Tensile Testing of Additive Manufactured
ASTM Specimens with Embedded Defects.* Mendeley Data. https://doi.org/10.17632/phchsd6g87.1 (CC BY 4.0)
Data descriptor: https://doi.org/10.1038/s41597-024-03369-y

Download the eleven `.xlsx` files from that record to reproduce the extraction step.

> **Note on the source description.** The data descriptor states the extrusion interruption sequence
> twice, once as 20, 20, 8, 5, 4, 3 and once as 20, 10, 8, 5, 4, 3. The second, internally consistent
> sequence is used here, since it is monotonic in the reported defect counts.

## Contents

```
code/run_analysis_final.py   bootstrap ceiling, nested CV (random + condition-wise),
                             paired t and Wilcoxon tests, fold-wise SHAP, figures
code/make_all_figures.py     figures 1, 3, 4, 6, 7 as vector PDF
code/make_fig_workflow.py    figure 2 (workflow schematic)
code/make_fig_parity.py      figure 5 (out-of-fold parity)
data/specimen_level_dataset.csv   109 specimens: descriptors + four derived responses
data/noise_ceiling.csv            ceiling, bootstrap interval, replicate CV
data/per_fold_metrics.csv         every fold, model, response, validation design
data/model_comparison.csv         paired comparisons
data/shap_stability.csv           fold-wise attribution and rank stability
data/reproducibility.json         seed, fold counts, grids, per-fold selected values, versions
```

## Reproducing

```bash
python -m venv .venv && . .venv/bin/activate
pip install scikit-learn xgboost lightgbm shap scipy pandas matplotlib openpyxl
python code/run_analysis_final.py --data data/specimen_level_dataset.csv
```

Seed 42, five outer folds, three inner folds, selection by mean absolute error, 2000 bootstrap
resamples. All reported values regenerate exactly.

## Licence

Code: MIT (see `LICENSE`). Derived data files: CC BY 4.0, consistent with the source dataset.
