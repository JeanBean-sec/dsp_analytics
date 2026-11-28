"""Peak detection, chromatogram-to-fraction join, and pooling optimisation."""
from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from scipy.signal import find_peaks, peak_widths

_trapz = getattr(np, "trapezoid", None) or np.trapz


# --------------------------------------------------------------------- peaks
def baseline_level(uv: np.ndarray, pct: float = 2.0) -> float:
    """Simple baseline: a low percentile of the trace (robust to peaks)."""
    return float(np.percentile(uv, pct))


def detect_peaks(chrom: pd.DataFrame, min_prominence_frac: float = 0.05) -> pd.DataFrame:
    v = chrom["volume_mL"].to_numpy(float)
    uv = chrom["uv_mAU"].to_numpy(float) - baseline_level(chrom["uv_mAU"].to_numpy(float))
    if len(v) < 5 or uv.max() <= 0:
        return pd.DataFrame()
    idx, _ = find_peaks(uv, prominence=min_prominence_frac * uv.max())
    if len(idx) == 0:
        return pd.DataFrame()
    dv = float(np.median(np.diff(v)))
    half = peak_widths(uv, idx, rel_height=0.5)
    base = peak_widths(uv, idx, rel_height=0.95)
    tenth = peak_widths(uv, idx, rel_height=0.9)
    rows = []
    for k, i in enumerate(idx):
        grid = np.arange(len(v))
        s, e = int(np.floor(base[2][k])), int(np.ceil(base[3][k]))
        s, e = max(s, 0), min(e, len(v) - 1)
        left, right = v[i] - np.interp(tenth[2][k], grid, v), np.interp(tenth[3][k], grid, v) - v[i]
        rows.append({
            "peak": k + 1, "apex_mL": v[i], "height_mAU": uv[i],
            "fwhm_mL": half[0][k] * dv, "start_mL": v[s], "end_mL": v[e],
            "area_mAU_mL": float(_trapz(np.clip(uv[s:e + 1], 0, None), v[s:e + 1])),
            "asymmetry": right / left if left > 0 else np.nan,   # >1 = tailing
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------- join
def fraction_table(chrom: pd.DataFrame, fracs: pd.DataFrame, extinction: float = 1.4,
                   path_cm: float = 0.2, qc_tol: float = 0.15) -> pd.DataFrame:
    """Join the UV trace to the offline fraction table.

    mass_uv_mg = integral of ((A280 - baseline) / (extinction * path)) dV
    extinction in mL/(mg*cm) (about 1.4 for a mAb), path in cm.
    If the table has conc_mg_ml, offline mass (conc x volume) is preferred and the
    UV estimate is kept as a cross-check.
    """
    v = chrom["volume_mL"].to_numpy(float)
    uv = chrom["uv_mAU"].to_numpy(float)
    uv_corr = uv - baseline_level(uv)
    conc = uv_corr / 1000.0 / (extinction * path_cm)             # mg/mL
    cond = chrom["cond_mS_cm"].to_numpy(float) if "cond_mS_cm" in chrom else None
    ph = chrom["ph"].to_numpy(float) if "ph" in chrom else None

    rows = []
    prev_end = None
    for _, f in fracs.iterrows():
        a, b = float(f["start_mL"]), float(f["end_mL"])
        a_c, b_c = max(a, v.min()), min(b, v.max())
        vol = b - a
        if b_c <= a_c:
            xs = np.array([a_c, a_c]); cs = np.zeros(2); us = np.zeros(2)
            cov = 0.0
        else:
            inner = (v > a_c) & (v < b_c)
            xs = np.r_[a_c, v[inner], b_c]
            cs = np.interp(xs, v, conc)
            us = np.interp(xs, v, uv_corr)
            cov = (b_c - a_c) / vol if vol > 0 else 0.0
        mass_uv = float(_trapz(np.clip(cs, 0, None), xs)) if len(xs) > 1 else 0.0
        row = {
            "fraction_id": f["fraction_id"], "start_mL": a, "end_mL": b, "volume_mL": vol,
            "coverage": cov, "uv_max_mAU": float(us.max()), "mass_uv_mg": mass_uv,
        }
        if cond is not None:
            row["mean_cond_mS_cm"] = float(np.interp(xs, v, cond).mean())
        if ph is not None:
            row["mean_ph"] = float(np.interp(xs, v, ph).mean())

        flags = []
        if cov < 0.95:
            flags.append("low_chromatogram_coverage")
        if prev_end is not None:
            if a < prev_end - 0.05:
                flags.append("overlaps_previous")
            elif a > prev_end + 0.05:
                flags.append("gap_before")
        prev_end = b

        offline = f.get("conc_mg_ml", np.nan)
        if pd.notna(offline):
            mass_off = float(offline) * vol
            row["mass_offline_mg"] = mass_off
            row["mass_mg"], row["mass_source"] = mass_off, "offline"
            if mass_off > 0 and abs(mass_uv - mass_off) / mass_off > qc_tol:
                flags.append(f"uv_vs_offline_mass>{qc_tol:.0%}")
        else:
            row["mass_mg"], row["mass_source"] = mass_uv, "uv"

        for c in ("agg_pct", "monomer_pct", "hcp_ng_mg", "conc_mg_ml"):
            if c in f.index:
                row[c] = f[c]
        if pd.isna(row.get("agg_pct", np.nan)):
            flags.append("missing_agg_pct")
        row["qc_flags"] = ";".join(flags)
        rows.append(row)

    df = pd.DataFrame(rows)
    if "agg_pct" in df:
        df["agg_mass_mg"] = df["mass_mg"] * df["agg_pct"] / 100.0
        df["monomer_mass_mg"] = df["mass_mg"] - df["agg_mass_mg"]
    if "hcp_ng_mg" in df:
        df["hcp_ug"] = df["hcp_ng_mg"] * df["mass_mg"] / 1000.0
    df["cum_mass_mg"] = df["mass_mg"].cumsum()
    return df


def map_peaks_to_fractions(peaks: pd.DataFrame, chrom: pd.DataFrame, ft: pd.DataFrame) -> pd.DataFrame:
    """Share of each detected peak's area that falls in each fraction."""
    v = chrom["volume_mL"].to_numpy(float)
    uv = chrom["uv_mAU"].to_numpy(float) - baseline_level(chrom["uv_mAU"].to_numpy(float))
    rows = []
    for _, p in peaks.iterrows():
        m = (v >= p["start_mL"]) & (v <= p["end_mL"])
        total = _trapz(np.clip(uv[m], 0, None), v[m]) if m.sum() > 1 else 0.0
        for _, f in ft.iterrows():
            a, b = max(f["start_mL"], p["start_mL"]), min(f["end_mL"], p["end_mL"])
            if b <= a or total <= 0:
                continue
            mm = (v >= a) & (v <= b)
            part = _trapz(np.clip(uv[mm], 0, None), v[mm]) if mm.sum() > 1 else 0.0
            rows.append({"peak": int(p["peak"]), "fraction_id": f["fraction_id"], "pct_of_peak_area": 100 * part / total})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------- pooling
def pool_windows(ft: pd.DataFrame, load_mg: Optional[float] = None) -> pd.DataFrame:
    """Every contiguous run of fractions as a candidate pool.

    Fractions with missing agg_pct or mass act as barriers (they cannot be assessed).
    yield = pool mass / load_mg, or / total assessable eluted mass if load_mg is None.
    """
    d = ft.reset_index(drop=True)
    ok = d["mass_mg"].notna() & d["agg_pct"].notna() if "agg_pct" in d else pd.Series(False, index=d.index)
    ref = load_mg if load_mg else float(d.loc[ok, "mass_mg"].sum())
    has_hcp = "hcp_ug" in d
    rows = []
    n = len(d)
    for i in range(n):
        if not ok[i]:
            continue
        mass = agg = hcp = vol = 0.0
        for j in range(i, n):
            if not ok[j]:
                break
            mass += d.at[j, "mass_mg"]; agg += d.at[j, "agg_mass_mg"]; vol += d.at[j, "volume_mL"]
            if has_hcp:
                hcp += d.at[j, "hcp_ug"] if pd.notna(d.at[j, "hcp_ug"]) else np.nan
            if mass <= 0:
                continue
            rows.append({
                "first": d.at[i, "fraction_id"], "last": d.at[j, "fraction_id"],
                "start_mL": d.at[i, "start_mL"], "end_mL": d.at[j, "end_mL"], "n_fractions": j - i + 1,
                "volume_mL": vol, "mass_mg": mass, "yield": mass / ref if ref > 0 else np.nan,
                "agg_pct": 100 * agg / mass,
                "hcp_ng_mg": 1000 * hcp / mass if has_hcp else np.nan,
                "conc_mg_ml": mass / vol if vol > 0 else np.nan,
            })
    return pd.DataFrame(rows)


def recommend_pool(windows: pd.DataFrame, max_agg_pct: float,
                   max_hcp_ng_mg: Optional[float] = None) -> Optional[pd.Series]:
    """Highest-yield window satisfying the limits (ties: lower aggregate)."""
    if windows.empty:
        return None
    ok = windows["agg_pct"] <= max_agg_pct
    if max_hcp_ng_mg is not None and windows["hcp_ng_mg"].notna().any():
        ok &= windows["hcp_ng_mg"] <= max_hcp_ng_mg
    c = windows[ok]
    if c.empty:
        return None
    return c.sort_values(["yield", "agg_pct"], ascending=[False, True]).iloc[0]


def pareto_frontier(windows: pd.DataFrame) -> pd.DataFrame:
    """Non-dominated windows: no other window has both higher yield and lower aggregate."""
    if windows.empty:
        return windows
    w = windows.sort_values(["agg_pct", "yield"], ascending=[True, False])
    best, keep = -np.inf, []
    for idx, r in w.iterrows():
        if r["yield"] > best + 1e-12:
            keep.append(idx); best = r["yield"]
    return windows.loc[keep].sort_values("agg_pct")
