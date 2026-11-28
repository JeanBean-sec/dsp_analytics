"""Synthetic demo data (a Protein A-like elution) so the dashboard works with no files."""
from __future__ import annotations

import numpy as np
import pandas as pd


def make_demo(seed: int = 0):
    rng = np.random.default_rng(seed)
    v = np.arange(0, 200.0, 0.1)
    flow_through = 900 * np.exp(-((v - 14) / 9) ** 2)               # unbound material
    sigma = np.where(v < 118, 4.0, 7.5)                              # tailing elution peak
    elution = 1500 * np.exp(-((v - 118) / sigma) ** 2 / 2)
    uv = 8 + flow_through + elution + rng.normal(0, 3, v.size)
    cond = 14 + 1.2 * np.clip(v - 90, 0, None) / 10 + rng.normal(0, 0.05, v.size)
    ph = 7.4 - 3.9 / (1 + np.exp(-(v - 112) / 2.0)) + rng.normal(0, 0.01, v.size)
    chrom = pd.DataFrame({"volume_mL": v, "uv_mAU": uv, "cond_mS_cm": cond, "ph": ph})

    starts = np.arange(100.0, 160.0, 2.0)
    mid = starts + 1.0
    agg = 0.6 + 9.0 / (1 + np.exp(-(mid - 134) / 4.0)) + rng.normal(0, 0.15, mid.size)
    hcp = 250 + 2500 * np.exp(-(mid - 100) / 5) + 60 * np.clip(mid - 130, 0, None) + rng.normal(0, 20, mid.size)
    fracs = pd.DataFrame({
        "fraction_id": [f"A{i + 1:02d}" for i in range(starts.size)],
        "start_mL": starts, "end_mL": starts + 2.0,
        "agg_pct": np.clip(agg, 0.2, None).round(2), "hcp_ng_mg": np.clip(hcp, 50, None).round(0),
    })
    return chrom, fracs


if __name__ == "__main__":
    import sys
    out = sys.argv[1] if len(sys.argv) > 1 else "sample_data"
    c, f = make_demo()
    c.to_csv(f"{out}/chromatogram.csv", index=False)
    f.to_csv(f"{out}/fractions.csv", index=False)
    print("wrote", out)
