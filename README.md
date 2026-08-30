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
