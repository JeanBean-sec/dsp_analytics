"""Read chromatogram and fraction-analytics files into normalised DataFrames.

Chromatogram columns out : volume_mL, uv_mAU, [cond_mS_cm], [ph], [pct_B]
Fraction columns out     : fraction_id, start_mL, end_mL, [agg_pct], [monomer_pct],
                           [hcp_ng_mg], [conc_mg_ml]
"""
from __future__ import annotations

import io
import os
from typing import List, Tuple

import numpy as np
import pandas as pd

CHROM_ALIASES = {
    "volume_mL": ["volume_ml", "ml", "volume", "vol", "vol_ml", "elution volume"],
    "uv_mAU": ["uv_mau", "uv280_mau", "uv", "uv280", "a280_mau", "uv 1_280", "uv1_280"],
    "cond_mS_cm": ["cond_ms_cm", "conductivity", "cond", "conductivity_ms_cm"],
    "ph": ["ph"],
    "pct_B": ["pct_b", "%b", "conc b", "b_pct", "gradient"],
}
FRAC_ALIASES = {
    "fraction_id": ["fraction_id", "fraction", "frac", "id", "fraction_number"],
    "start_mL": ["start_ml", "start", "from_ml", "from"],
    "end_mL": ["end_ml", "end", "to_ml", "to"],
    "agg_pct": ["agg_pct", "hmw_pct", "aggregate_pct", "aggregate", "hmw", "hmw%", "agg%"],
    "monomer_pct": ["monomer_pct", "monomer", "monomer%"],
    "hcp_ng_mg": ["hcp_ng_mg", "hcp", "hcp_ppm"],
    "conc_mg_ml": ["conc_mg_ml", "conc", "concentration", "a280_conc_mg_ml"],
}


def _read_bytes(src) -> bytes:
    if isinstance(src, (str, os.PathLike)):
        with open(src, "rb") as f:
            return f.read()
    if hasattr(src, "getvalue"):
        return src.getvalue()
    if hasattr(src, "read"):
        data = src.read()
        return data if isinstance(data, bytes) else data.encode()
    raise TypeError(f"cannot read {type(src)}")


def _read_text(src) -> str:
    raw = _read_bytes(src)
    for enc in ("utf-8-sig", "utf-16", "latin-1"):
        try:
            return raw.decode(enc)
        except (UnicodeDecodeError, UnicodeError):
            continue
    raise ValueError("could not decode file")


def _table(text: str, header) -> pd.DataFrame:
    return pd.read_csv(io.StringIO(text), sep=None, engine="python", header=header)


def _rename(df: pd.DataFrame, aliases: dict) -> pd.DataFrame:
    lookup = {a: canon for canon, al in aliases.items() for a in al}
    mapping = {}
    for c in df.columns:
        key = str(c).strip().lower().replace(" ", "_") if str(c).strip().lower() not in lookup else str(c).strip().lower()
        if key in lookup:
            mapping[c] = lookup[key]
        elif str(c).strip().lower() in lookup:
            mapping[c] = lookup[str(c).strip().lower()]
    return df.rename(columns=mapping)


def _looks_unicorn(raw: pd.DataFrame) -> bool:
    if raw.shape[0] < 3 or raw.shape[1] < 2:
        return False
    names = " ".join(str(x).lower() for x in raw.iloc[0].tolist())
    units = [str(x).strip().lower() for x in raw.iloc[1].tolist()]
    return "ml" in units and ("uv" in names or "cond" in names)


def _parse_unicorn(raw: pd.DataFrame) -> pd.DataFrame:
    """Paired-column export: row 0 = curve names, row 1 = units, then (ml, value) pairs."""
    names = raw.iloc[0].tolist()
    data = raw.iloc[2:].apply(pd.to_numeric, errors="coerce")
    curves = {}
    for k in range(0, raw.shape[1] - 1, 2):
        label = str(names[k]) if str(names[k]).lower() != "nan" else str(names[k + 1])
        pair = data.iloc[:, [k, k + 1]].dropna()
        if len(pair):
            curves[label.strip()] = (pair.iloc[:, 0].to_numpy(float), pair.iloc[:, 1].to_numpy(float))

    def pick(*keys):
        for lab in curves:
            if any(key in lab.lower() for key in keys):
                return lab
        return None

    uv = pick("280") or pick("uv")
    if uv is None:
        raise ValueError(f"no UV curve found among {list(curves)}")
    x = curves[uv][0]
    out = pd.DataFrame({"volume_mL": x, "uv_mAU": curves[uv][1]})
    for col, keys in (("cond_mS_cm", ("cond",)), ("ph", ("ph",)), ("pct_B", ("conc b", "%b"))):
        lab = pick(*keys)
        if lab is not None:
            cx, cy = curves[lab]
            out[col] = np.interp(x, cx, cy)
    return out


def load_chromatogram(src) -> pd.DataFrame:
    text = _read_text(src)
    raw = _table(text, header=None)
    if _looks_unicorn(raw):
        df = _parse_unicorn(raw)
    else:
        df = _rename(_table(text, header=0), CHROM_ALIASES)
        missing = [c for c in ("volume_mL", "uv_mAU") if c not in df.columns]
        if missing:
            raise ValueError(f"chromatogram file is missing {missing}; found columns {list(df.columns)}")
        df = df[[c for c in CHROM_ALIASES if c in df.columns]]
    df = df.apply(pd.to_numeric, errors="coerce").dropna(subset=["volume_mL", "uv_mAU"])
    return df.sort_values("volume_mL").drop_duplicates("volume_mL").reset_index(drop=True)


def load_fractions(src) -> pd.DataFrame:
    df = _rename(_table(_read_text(src), header=0), FRAC_ALIASES)
    missing = [c for c in ("start_mL", "end_mL") if c not in df.columns]
    if missing:
        raise ValueError(f"fraction file is missing {missing}; found columns {list(df.columns)}")
    if "fraction_id" not in df.columns:
        df.insert(0, "fraction_id", [f"F{i + 1}" for i in range(len(df))])
    df["fraction_id"] = df["fraction_id"].astype(str)
    for c in df.columns:
        if c != "fraction_id":
            df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=["start_mL", "end_mL"])
    return df.sort_values("start_mL").reset_index(drop=True)


def validate(chrom: pd.DataFrame, fracs: pd.DataFrame) -> List[str]:
    """Human-readable problems worth showing the user before they trust results."""
    w = []
    if (fracs["end_mL"] <= fracs["start_mL"]).any():
        w.append("Some fractions have end <= start.")
    if chrom["volume_mL"].diff().dropna().max() > 5 * chrom["volume_mL"].diff().dropna().median():
        w.append("Chromatogram has large gaps in sampling; integration may be inaccurate.")
    out = fracs[(fracs["start_mL"] < chrom["volume_mL"].min()) | (fracs["end_mL"] > chrom["volume_mL"].max())]
    if len(out):
        w.append(f"{len(out)} fraction(s) extend beyond the chromatogram volume range.")
    return w
