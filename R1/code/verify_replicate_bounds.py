#!/usr/bin/env python3
"""Check that the standalone replicate_bounds() reproduces the published ceilings, floors and intervals
(R1/results/noise_ceiling.csv) exactly, by drawing from one generator in the order used by the analysis
(seed 42; Dataset A strength, then Dataset B strength, strain, modulus, toughness)."""
import sys, os, importlib.util, numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
from replicate_bounds import replicate_bounds
spec = importlib.util.spec_from_file_location("ra", os.path.join(HERE, "run_r1_analysis.py"))
ra = importlib.util.module_from_spec(spec); spec.loader.exec_module(ra)
ref = pd.read_csv(os.path.join(ra.OUT, "noise_ceiling.csv"))
rng = np.random.default_rng(42); bad = 0
for ds in [ra.load_petg(), ra.load_pla()]:
    for t, y in ds["targets"].items():
        r = replicate_bounds(y, ds["cond"], n_boot=2000, seed=rng)
        e = ref[(ref.dataset == ds["tag"]) & (ref.target == t)].iloc[0]
        ok = all(abs(a - b) < 1e-12 for a, b in [(r["ceiling"], e.ceiling), (r["ceiling_ci"][0], e.ci_low),
                 (r["ceiling_ci"][1], e.ci_high), (r["rmse_floor"], e.sd_within)])
        bad += not ok
        print(f"{ds['tag']}/{t}: ceiling {r['ceiling']:.3f} [{r['ceiling_ci'][0]:.3f}, {r['ceiling_ci'][1]:.3f}], "
              f"RMSE floor {r['rmse_floor']:.4g} -> {'identical' if ok else 'DIFFERENT'}")
sys.exit(bad)
