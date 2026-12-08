#!/usr/bin/env python3
"""Replicate-based bounds for any model whose inputs are shared by all replicates of a condition.

Given replicate measurements y and the condition each belongs to, this computes

    ceiling    = 1 - var_within / var_total   (largest attainable coefficient of determination)
    rmse_floor = sqrt(var_within)             (smallest attainable root mean squared error)

where var_total is the sample variance over all specimens and var_within is the mean of the
per-condition replicate variances (conditions with a single specimen do not contribute to it).
Confidence intervals come from a cluster bootstrap that resamples whole conditions with
replacement; a condition drawn twice enters as two separate clusters.

The bounds apply only to models with condition-level inputs. A model that also receives
specimen-level information (in-process signals, measured dimensions of the individual part)
can explain part of the replicate scatter and is not bounded by them.

Usage as a library:
    from replicate_bounds import replicate_bounds
    res = replicate_bounds(df["UTS"], df["condition"])

Usage from the command line:
    python replicate_bounds.py my_data.csv --response UTS --group condition

Dependencies: numpy, pandas. License: MIT.
"""
import argparse
import numpy as np
import pandas as pd


def _variances(y, g):
    df = pd.DataFrame({"y": y, "c": g})
    gb = df.groupby("c").y
    var_total = df.y.var(ddof=1)
    var_within = gb.var(ddof=1).dropna().mean()
    var_between = gb.mean().var(ddof=1)
    return var_total, var_within, var_between


def _cluster_resample(g, rng):
    conds = np.unique(g)
    pos = {c: np.flatnonzero(g == c) for c in conds}
    draw = rng.integers(0, len(conds), len(conds))
    rows = np.concatenate([pos[conds[i]] for i in draw])
    lab = np.concatenate([[j] * len(pos[conds[i]]) for j, i in enumerate(draw)])
    return rows, lab


def replicate_bounds(y, groups, n_boot=2000, ci=0.95, seed=42):
    """Noise ceiling on R^2 and floor on RMSE from replicate data, with cluster-bootstrap intervals.

    Parameters
    ----------
    y : array-like of float
        Measured response, one value per specimen. Missing values are dropped.
    groups : array-like
        Condition identifier of each specimen (any hashable labels).
    n_boot : int
        Number of cluster-bootstrap resamples (0 to skip the intervals).
    ci : float
        Coverage of the percentile intervals.
    seed : int or numpy.random.Generator
        Seed, or a generator to draw from (pass a shared generator to reproduce a sequence).

    Returns
    -------
    dict with n, n_conditions, var_total, var_within, var_between, ceiling, ceiling_ci,
    rmse_floor, rmse_floor_ci, mean_replicate_cv_pct and boot_share_ceiling_le0
    (share of resamples with a ceiling at or below zero).
    """
    y = np.asarray(y, dtype=float)
    g = np.asarray(groups)
    keep = ~np.isnan(y)
    y, g = y[keep], g[keep]
    counts = pd.Series(g).value_counts()
    if (counts >= 2).sum() < 2:
        raise ValueError("need at least two conditions with two or more replicates each")

    var_total, var_within, var_between = _variances(y, g)
    out = dict(n=len(y), n_conditions=int(len(counts)),
               var_total=var_total, var_within=var_within, var_between=var_between,
               ceiling=1 - var_within / var_total, rmse_floor=float(np.sqrt(var_within)))
    cv = pd.DataFrame({"y": y, "c": g}).groupby("c").y.agg(lambda v: 100 * v.std(ddof=1) / v.mean())
    out["mean_replicate_cv_pct"] = float(cv.mean())

    if n_boot:
        rng = seed if isinstance(seed, np.random.Generator) else np.random.default_rng(seed)
        ceil_b, floor_b = np.empty(n_boot), np.empty(n_boot)
        for b in range(n_boot):
            rows, lab = _cluster_resample(g, rng)
            t, w, _ = _variances(y[rows], lab)
            ceil_b[b], floor_b[b] = 1 - w / t, np.sqrt(w)
        lo, hi = 100 * (1 - ci) / 2, 100 * (1 + ci) / 2
        out["ceiling_ci"] = (float(np.percentile(ceil_b, lo)), float(np.percentile(ceil_b, hi)))
        out["rmse_floor_ci"] = (float(np.percentile(floor_b, lo)), float(np.percentile(floor_b, hi)))
        out["boot_share_ceiling_le0"] = float(np.mean(ceil_b <= 0))
    return out


def main():
    ap = argparse.ArgumentParser(description="Replicate-based R^2 ceiling and RMSE floor")
    ap.add_argument("csv", help="table with one row per specimen")
    ap.add_argument("--response", required=True, help="column with the measured response")
    ap.add_argument("--group", required=True, help="column identifying the condition")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    df = pd.read_csv(a.csv)
    r = replicate_bounds(df[a.response], df[a.group], n_boot=a.n_boot, seed=a.seed)
    print(f"specimens {r['n']}, conditions {r['n_conditions']}, "
          f"mean replicate CV {r['mean_replicate_cv_pct']:.1f} %")
    line = f"R^2 ceiling {r['ceiling']:.3f}"
    if "ceiling_ci" in r:
        line += f"  95% CI [{r['ceiling_ci'][0]:.3f}, {r['ceiling_ci'][1]:.3f}]"
    print(line)
    line = f"RMSE floor  {r['rmse_floor']:.4g}"
    if "rmse_floor_ci" in r:
        line += f"  95% CI [{r['rmse_floor_ci'][0]:.4g}, {r['rmse_floor_ci'][1]:.4g}]"
    print(line + "  (units of the response)")


if __name__ == "__main__":
    main()
