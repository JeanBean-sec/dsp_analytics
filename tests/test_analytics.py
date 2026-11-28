import io
import numpy as np
import pandas as pd
import pytest

from dsp_analytics import (load_chromatogram, load_fractions, detect_peaks, fraction_table,
                           pool_windows, recommend_pool, pareto_frontier, make_demo, validate)


def gaussian_chrom(area_mAU_mL=1000.0, mu=50.0, sigma=3.0, base=5.0):
    v = np.arange(0, 100, 0.05)
    a = area_mAU_mL / (sigma * np.sqrt(2 * np.pi))
    return pd.DataFrame({"volume_mL": v, "uv_mAU": base + a * np.exp(-((v - mu) / sigma) ** 2 / 2)})


def test_integrated_mass_matches_analytic_gaussian():
    chrom = gaussian_chrom(area_mAU_mL=1000.0)
    fr = pd.DataFrame({"fraction_id": ["F1"], "start_mL": [30.0], "end_mL": [70.0]})
    ft = fraction_table(chrom, fr, extinction=1.4, path_cm=0.2)
    expected = 1000.0 / 1000.0 / (1.4 * 0.2)          # mg
    assert ft.mass_mg.iloc[0] == pytest.approx(expected, rel=0.03)  # baseline is estimated, small error ok


def test_fraction_masses_sum_to_whole_window():
    chrom = gaussian_chrom()
    edges = np.arange(30, 72, 2.0)
    frs = pd.DataFrame({"fraction_id": [f"F{i}" for i in range(len(edges) - 1)],
                        "start_mL": edges[:-1], "end_mL": edges[1:]})
    ft = fraction_table(chrom, frs)
    whole = fraction_table(chrom, pd.DataFrame({"fraction_id": ["W"], "start_mL": [30.0], "end_mL": [70.0]}))
    assert ft.mass_mg.sum() == pytest.approx(whole.mass_mg.iloc[0], rel=1e-3)


def test_offline_conc_preferred_and_mismatch_flagged():
    chrom = gaussian_chrom()
    fr = pd.DataFrame({"fraction_id": ["F1"], "start_mL": [40.0], "end_mL": [60.0], "conc_mg_ml": [0.01]})
    ft = fraction_table(chrom, fr)
    assert ft.mass_source.iloc[0] == "offline"
    assert "uv_vs_offline" in ft.qc_flags.iloc[0]


def test_qc_flags_coverage_gap_overlap_missing():
    chrom = gaussian_chrom()
    fr = pd.DataFrame({"fraction_id": ["a", "b", "c"], "start_mL": [40.0, 44.0, 49.0],
                       "end_mL": [42.0, 46.0, 120.0]})
    ft = fraction_table(chrom, fr)
    assert "gap_before" in ft.qc_flags.iloc[1]
    assert "gap_before" in ft.qc_flags.iloc[2]
    assert "low_chromatogram_coverage" in ft.qc_flags.iloc[2]
    assert all("missing_agg_pct" in s for s in ft.qc_flags)


def test_peak_detection_finds_apex():
    p = detect_peaks(gaussian_chrom(mu=50.0))
    assert len(p) == 1 and p.apex_mL.iloc[0] == pytest.approx(50.0, abs=0.1)
    assert p.fwhm_mL.iloc[0] == pytest.approx(2.355 * 3.0, rel=0.05)
    assert p.asymmetry.iloc[0] == pytest.approx(1.0, abs=0.1)


def _ft(masses, aggs, hcps=None):
    n = len(masses)
    d = pd.DataFrame({"fraction_id": [f"F{i}" for i in range(n)], "start_mL": np.arange(n) * 2.0,
                      "end_mL": np.arange(n) * 2.0 + 2.0, "volume_mL": 2.0, "mass_mg": masses, "agg_pct": aggs})
    d["agg_mass_mg"] = d.mass_mg * d.agg_pct / 100
    if hcps is not None:
        d["hcp_ng_mg"] = hcps
        d["hcp_ug"] = d.hcp_ng_mg * d.mass_mg / 1000
    return d


def test_pool_window_math():
    w = pool_windows(_ft([10, 30, 10], [4.0, 1.0, 4.0]))
    full = w[(w["first"] == "F0") & (w["last"] == "F2")].iloc[0]
    assert full.mass_mg == 50 and full["yield"] == pytest.approx(1.0)
    assert full.agg_pct == pytest.approx((0.4 + 0.3 + 0.4) / 50 * 100)


def test_recommend_picks_core_fractions_under_limit():
    w = pool_windows(_ft([10, 30, 10], [4.0, 1.0, 4.0]))
    best = recommend_pool(w, max_agg_pct=1.5)
    assert (best["first"], best["last"]) == ("F1", "F1") or best["agg_pct"] <= 1.5
    assert best["agg_pct"] <= 1.5
    # looser limit gives equal or higher yield
    assert recommend_pool(w, 5.0)["yield"] >= best["yield"]
    assert recommend_pool(w, 0.1) is None


def test_hcp_limit_changes_recommendation():
    ft = _ft([10, 30, 10], [1.0, 1.0, 1.0], hcps=[900, 100, 900])
    w = pool_windows(ft)
    assert recommend_pool(w, 5.0, max_hcp_ng_mg=200)["n_fractions"] == 1


def test_missing_data_acts_as_barrier_and_load_changes_yield():
    ft = _ft([10, 30, 10], [1.0, np.nan, 1.0])
    w = pool_windows(ft, load_mg=100.0)
    assert (w.n_fractions == 1).all() and w["yield"].max() == pytest.approx(0.1)


def test_pareto_has_no_dominated_points():
    w = pool_windows(_ft([5, 20, 40, 20, 5, 2], [6, 3, 1, 1.5, 4, 9]))
    fr = pareto_frontier(w)
    for _, r in fr.iterrows():
        dom = w[(w.agg_pct <= r.agg_pct) & (w["yield"] > r["yield"] + 1e-9)]
        assert dom.empty


def test_loaders_aliases_and_errors(tmp_path):
    c = tmp_path / "c.csv"; c.write_text("Volume,UV,Cond,pH\n0,1,10,7\n1,2,10,7\n2,3,10,7\n")
    f = tmp_path / "f.csv"; f.write_text("Fraction,From,To,HMW%\nA,0,1,1.5\nB,1,2,2.5\n")
    chrom, fr = load_chromatogram(c), load_fractions(f)
    assert list(chrom.columns) == ["volume_mL", "uv_mAU", "cond_mS_cm", "ph"]
    assert list(fr.columns) == ["fraction_id", "start_mL", "end_mL", "agg_pct"]
    bad = tmp_path / "bad.csv"; bad.write_text("x,y\n1,2\n")
    with pytest.raises(ValueError):
        load_chromatogram(bad)
    with pytest.raises(ValueError):
        load_fractions(bad)


def test_unicorn_style_paired_columns(tmp_path):
    v = np.arange(0, 10, 0.5)
    lines = ["UV 1_280,,Cond,", "ml,mAU,ml,mS/cm"]
    for i, x in enumerate(v):
        lines.append(f"{x},{100 + i},{x},{15 + 0.1 * i}")
    p = tmp_path / "u.csv"; p.write_text("\n".join(lines))
    c = load_chromatogram(p)
    assert list(c.columns) == ["volume_mL", "uv_mAU", "cond_mS_cm"] and len(c) == len(v)
    assert c.uv_mAU.iloc[3] == 103


def test_utf16_tab_file(tmp_path):
    p = tmp_path / "t.txt"
    p.write_bytes("volume_mL\tuv_mAU\n0\t1\n1\t2\n2\t3\n".encode("utf-16"))
    assert len(load_chromatogram(p)) == 3


def test_demo_end_to_end_is_consistent():
    chrom, fracs = make_demo()
    assert validate(chrom, fracs) == []
    ft = fraction_table(chrom, fracs)
    w = pool_windows(ft)
    tight, loose = recommend_pool(w, 1.0), recommend_pool(w, 3.0)
    assert tight["agg_pct"] <= 1.0 and loose["yield"] >= tight["yield"]
