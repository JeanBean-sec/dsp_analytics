# Chromatogram + fraction analytics (dsp_analytics)

Streamlit dashboard that joins a chromatography UV trace to offline fraction analytics (SEC-HPLC aggregate %, HCP, concentration),
estimates product mass per fraction, flags data-quality problems, and finds the pooling window with the best yield
that still meets your aggregate / HCP limits.

```bash
pip install -r requirements.txt
streamlit run app.py          # starts with synthetic demo data
python -m pytest -q           # 16 tests
```

## Input formats
Chromatogram CSV (long format): `volume_mL, uv_mAU` plus optional `cond_mS_cm, ph, pct_B`.
Common aliases (`ml`, `UV`, `Cond`, `HMW%` ...) are recognised. A Unicorn-style paired-column export
(row 1 curve names, row 2 units, (ml, value) pairs) is also parsed. Tab/comma, UTF-8/UTF-16 are auto-detected.
NOTE: the Unicorn parser is tested only on a synthetic file; check it against a real export.

Fraction CSV: `fraction_id, start_mL, end_mL` plus optional `agg_pct, monomer_pct, hcp_ng_mg, conc_mg_ml`.
`agg_pct` is required for the pooling tab. If `conc_mg_ml` is present, offline mass is used and UV mass is the cross-check.

## What it computes
- Mass per fraction: integral of (A280 - baseline) / (extinction x path) over the fraction volume (defaults 1.4 mL/mg/cm, 0.2 cm).
- Peaks: apex, FWHM, area, asymmetry (scipy.signal).
- QC flags: low chromatogram coverage, gaps/overlaps between fractions, UV-vs-offline mass mismatch (>15%), missing aggregate.
- Pooling: every contiguous window of fractions; mass-weighted aggregate/HCP; best yield under limits; yield vs aggregate trade-off line.
  Fractions with missing data act as barriers. Yield is relative to eluted mass unless you enter the loaded mass.

## Known simplifications
Baseline = 2nd percentile of the UV trace (no drift correction). A280 mass assumes one extinction coefficient and no
impurity contribution to UV. No UV delay-volume correction between the detector and the fraction collector: if your
fraction positions are not already corrected, shift them before upload. Aggregate % is treated as weight-percent of mass.
