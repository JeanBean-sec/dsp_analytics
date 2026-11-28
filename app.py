"""Chromatogram + fraction analytics dashboard.   Run:  streamlit run app.py"""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from dsp_analytics import (detect_peaks, fraction_table, load_chromatogram, load_fractions,
                           make_demo, map_peaks_to_fractions, pareto_frontier, pool_windows,
                           recommend_pool, validate)

st.set_page_config(page_title="Chromatogram + fraction analytics", layout="wide")
st.title("Chromatogram + fraction analytics")
st.caption("Joins the UV trace to offline fraction analytics, estimates mass per fraction, "
           "and finds the pooling window with the best yield that still meets your limits.")

# ------------------------------------------------------------------ inputs
with st.sidebar:
    st.header("Data")
    c_file = st.file_uploader("Chromatogram (CSV or Unicorn-style export)", type=["csv", "txt", "tsv"])
    f_file = st.file_uploader("Fraction table (CSV)", type=["csv", "txt", "tsv"])
    st.header("UV to mass")
    eps = st.number_input("Extinction coefficient (mL/(mg*cm))", 0.1, 5.0, 1.4, 0.05)
    path = st.number_input("UV cell path length (cm)", 0.01, 2.0, 0.2, 0.01)
    st.header("Pooling limits")
    max_agg = st.number_input("Max aggregate in pool (%)", 0.1, 50.0, 1.0, 0.1)
    use_hcp = st.checkbox("Also limit HCP", value=False)
    max_hcp = st.number_input("Max HCP in pool (ng/mg)", 1.0, 1e6, 500.0, 10.0) if use_hcp else None
    load = st.number_input("Total product loaded (mg, 0 = use eluted mass)", 0.0, 1e9, 0.0, 10.0)

try:
    if c_file is not None and f_file is not None:
        chrom, fracs = load_chromatogram(c_file), load_fractions(f_file)
        st.sidebar.success("Using uploaded files")
    else:
        chrom, fracs = make_demo()
        st.info("No files uploaded: showing synthetic demo data (a Protein A-like elution). "
                "Upload a chromatogram and a fraction table in the sidebar to use your own.")
except ValueError as e:
    st.error(f"Could not read the files: {e}")
    st.stop()

for msg in validate(chrom, fracs):
    st.warning(msg)

ft = fraction_table(chrom, fracs, extinction=eps, path_cm=path)
peaks = detect_peaks(chrom)
windows = pool_windows(ft, load_mg=load or None) if "agg_pct" in ft else pd.DataFrame()
best = recommend_pool(windows, max_agg, max_hcp) if len(windows) else None


def trace_figure(pool=None):
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(go.Scatter(x=chrom.volume_mL, y=chrom.uv_mAU, name="UV (mAU)", line=dict(width=1.5)), secondary_y=False)
    for col, nm in (("cond_mS_cm", "Conductivity (mS/cm)"), ("ph", "pH")):
        if col in chrom:
            fig.add_trace(go.Scatter(x=chrom.volume_mL, y=chrom[col], name=nm, line=dict(width=1, dash="dot")), secondary_y=True)
    for _, r in ft.iterrows():
        fig.add_vrect(x0=r.start_mL, x1=r.end_mL, line_width=0.3, fillcolor="rgba(120,120,120,0.07)")
    if pool is not None:
        fig.add_vrect(x0=pool["start_mL"], x1=pool["end_mL"], fillcolor="rgba(0,160,100,0.18)", line_width=0,
                      annotation_text="recommended pool", annotation_position="top left")
    fig.update_xaxes(title_text="Volume (mL)")
    fig.update_yaxes(title_text="UV (mAU)", secondary_y=False)
    fig.update_layout(height=430, margin=dict(l=10, r=10, t=30, b=10), legend=dict(orientation="h", y=1.12))
    return fig


tab1, tab2, tab3, tab4 = st.tabs(["Chromatogram", "Fractions", "Pooling optimiser", "Export"])

with tab1:
    st.plotly_chart(trace_figure(), width="stretch", key="trace_main")
    st.subheader("Detected peaks")
    if peaks.empty:
        st.write("No peaks detected.")
    else:
        st.dataframe(peaks.round(2), width="stretch", hide_index=True)
        st.caption("Asymmetry = right half-width / left half-width at 10% height (above 1 means tailing).")

with tab2:
    flagged = ft[ft.qc_flags != ""]
    c1, c2, c3 = st.columns(3)
    c1.metric("Fractions", len(ft))
    c2.metric("Total eluted mass (mg)", f"{ft.mass_mg.sum():.1f}")
    c3.metric("Fractions with QC flags", len(flagged))
    fig = go.Figure()
    fig.add_bar(x=ft.fraction_id, y=ft.mass_mg, name="Mass (mg)")
    if "agg_pct" in ft:
        fig2 = make_subplots(specs=[[{"secondary_y": True}]])
        fig2.add_bar(x=ft.fraction_id, y=ft.mass_mg, name="Mass (mg)", secondary_y=False)
        fig2.add_trace(go.Scatter(x=ft.fraction_id, y=ft.agg_pct, name="Aggregate (%)", mode="lines+markers"), secondary_y=True)
        if "hcp_ng_mg" in ft:
            fig2.add_trace(go.Scatter(x=ft.fraction_id, y=ft.hcp_ng_mg, name="HCP (ng/mg)", mode="lines+markers", visible="legendonly"), secondary_y=True)
        fig2.update_layout(height=380, margin=dict(l=10, r=10, t=30, b=10), legend=dict(orientation="h", y=1.12))
        st.plotly_chart(fig2, width="stretch", key="fraction_chart")
    else:
        st.plotly_chart(fig, width="stretch", key="fraction_bar")
    st.dataframe(ft.round(3), width="stretch", hide_index=True)
    if len(flagged):
        st.warning("QC flags found: " + ", ".join(sorted({f for s in flagged.qc_flags for f in s.split(";") if f})))

with tab3:
    if windows.empty:
        st.warning("Pooling needs an `agg_pct` column in the fraction table (for example SEC-HPLC HMW %).")
    else:
        if best is None:
            st.error("No contiguous pool meets the limits. Relax the aggregate/HCP limit or check the data.")
        else:
            m = st.columns(5)
            m[0].metric("Pool", f"{best['first']} to {best['last']}")
            m[1].metric("Yield", f"{best['yield']:.1%}")
            m[2].metric("Aggregate", f"{best['agg_pct']:.2f}%")
            m[3].metric("Volume (mL)", f"{best['volume_mL']:.0f}")
            m[4].metric("Conc (mg/mL)", f"{best['conc_mg_ml']:.2f}")
            if pd.notna(best["hcp_ng_mg"]):
                st.caption(f"HCP in pool: {best['hcp_ng_mg']:.0f} ng/mg")
        st.plotly_chart(trace_figure(best), width="stretch", key="trace_pool")
        fr = pareto_frontier(windows)
        sc = go.Figure()
        sc.add_trace(go.Scatter(x=windows.agg_pct, y=windows["yield"] * 100, mode="markers", name="all windows",
                                marker=dict(size=4, opacity=0.25)))
        sc.add_trace(go.Scatter(x=fr.agg_pct, y=fr["yield"] * 100, mode="lines+markers", name="best trade-off"))
        sc.add_vline(x=max_agg, line_dash="dash", annotation_text="limit")
        sc.update_layout(height=360, xaxis_title="Aggregate in pool (%)", yaxis_title="Yield (%)",
                         margin=dict(l=10, r=10, t=30, b=10))
        st.plotly_chart(sc, width="stretch", key="frontier")
        st.caption("Each dot is one possible contiguous pool. The line is the best yield achievable at each aggregate level.")
        st.dataframe(fr.round(3), width="stretch", hide_index=True)

with tab4:
    st.download_button("Download fraction table (CSV)", ft.to_csv(index=False), "fraction_table.csv", "text/csv")
    if not peaks.empty:
        st.download_button("Download peaks (CSV)", peaks.to_csv(index=False), "peaks.csv", "text/csv")
    if len(windows):
        st.download_button("Download all pool windows (CSV)", windows.to_csv(index=False), "pool_windows.csv", "text/csv")
    if best is not None:
        rep = (f"Pool {best['first']} to {best['last']} ({best['start_mL']:.1f}-{best['end_mL']:.1f} mL)\n"
               f"Yield {best['yield']:.1%}; aggregate {best['agg_pct']:.2f}%; volume {best['volume_mL']:.0f} mL; "
               f"concentration {best['conc_mg_ml']:.2f} mg/mL\nLimits: aggregate <= {max_agg}%"
               + (f", HCP <= {max_hcp} ng/mg" if max_hcp else "") + "\n")
        st.download_button("Download pooling summary (TXT)", rep, "pool_summary.txt", "text/plain")
