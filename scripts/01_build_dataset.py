"""Clean the Zhang et al. (ESSD 2026) incubation database into analysis tables.

Outputs (results/):
  clean_long.parquet   one row per (soil, temperature, day) with harmonised covariates
  series.parquet       one row per soil x temperature series
  soils.parquet        one row per soil (Reference_ID x Soil_ID)
No target is imputed; covariates are left missing for the models to handle.
"""
import re
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"
OUT.mkdir(exist_ok=True)

df = pd.read_csv(ROOT / "data.csv", encoding="latin-1", low_memory=False)
df = df.rename(columns={"Unnamed: 0": "row_id", "Measure.day": "day",
                        "Samling_year": "Sampling_year", "CO2_Methond": "CO2_method"})
log = {"raw_rows": len(df)}

# ---- identifiers -----------------------------------------------------------
df["soil_uid"] = df["Reference_ID"].astype(str) + "_" + df["Soil_ID"].astype(str)
df["series_uid"] = (df["soil_uid"] + "_" + df["Exp_ID"].astype(str) + "_"
                    + df["Incu_temp"].round(2).astype(str))

# ---- categorical harmonisation --------------------------------------------
df["C_input"] = df["C_input"].astype(str).str.strip()
df["amended"] = (~df["C_input"].str.upper().eq("NONE")).astype(int)
m = df["CO2_method"].str.strip().str.lower()
df["CO2_method"] = np.where(m.str.contains("chromatograph"), "GC",
                            np.where(m.str.contains("irga"), "IRGA", "Alkali"))


def pretreat(s):
    if pd.isna(s):
        return np.nan
    s = s.lower()
    if "intact" in s or "core" in s:
        return "Intact"
    if "oven" in s or "air-dried" in s or "air dried" in s:
        return "Dried"
    if "frozen" in s or "freeze" in s:
        return "Frozen"
    if "cold" in s or "refrigerator" in s:
        return "Cold"
    return "Fresh"


df["pretreat"] = df["Pre_treatment"].map(pretreat)
df["sieve_mm"] = pd.to_numeric(df["Sieve"], errors="coerce")
df["pre_incub_d"] = pd.to_numeric(df["Pre_incubation"], errors="coerce")

NUM = re.compile(r"\d+\.?\d*")
RANGE = re.compile(r"(\d+\.?\d*)[_\-](\d+\.?\d*)")


def soil_mass(s):
    if pd.isna(s):
        return np.nan
    nums = NUM.findall(str(s))
    return float(np.mean([float(x) for x in nums])) if nums else np.nan


def depth(s):
    """(top, bottom) in cm when the label is numeric a_b; otherwise NaN."""
    if pd.isna(s):
        return (np.nan, np.nan)
    s = str(s).strip()
    mm = RANGE.fullmatch(s)
    if mm:
        return (float(mm.group(1)), float(mm.group(2)))
    if s.lower() in ("top", "a", "o", "surface"):
        return (0.0, np.nan)
    return (np.nan, np.nan)


df["soil_mass_g"] = df["Soil_mass"].map(soil_mass)
d = df["Soil_depth"].map(depth)
df["depth_top"] = [x[0] for x in d]
df["depth_bot"] = [x[1] for x in d]
df["depth_mid"] = (df["depth_top"] + df["depth_bot"]) / 2
df["topsoil"] = np.where(df["depth_top"].isna(), np.nan, (df["depth_top"] < 20).astype(float))
df["SD_rate_soil"] = pd.to_numeric(df["SD_rate_soil"], errors="coerce")

# ---- units -------------------------------------------------------------------
# Rate_SOC [g C kg-1 SOC d-1 = mg C g-1 SOC d-1]; Cumu_SOC [mg C g-1 SOC]; SOC [%].
# Cumu_SOC / 10 = percent of the initial SOC that has been mineralised.
df["frac_pct"] = df["Cumu_SOC"] / 10.0
log["rows_missing_cumu"] = int(df["Cumu_SOC"].isna().sum())
log["rows_missing_rate"] = int(df["Rate_SOC"].isna().sum())

# ---- quality flags on the cumulative curve ---------------------------------
df = df.sort_values(["series_uid", "day"]).reset_index(drop=True)
g = df.groupby("series_uid")
df["cum_prev"] = g["Cumu_SOC"].shift(1)
df["nonmono"] = df["Cumu_SOC"] < df["cum_prev"] * 0.999
log["nonmonotone_rows"] = int(df["nonmono"].sum())
bad_series = set(df.loc[df["nonmono"], "series_uid"])
log["series_with_nonmonotone"] = len(bad_series)
log["rows_frac_gt_100pct"] = int((df["frac_pct"] > 100).sum())

df.to_parquet(OUT / "clean_long.parquet", index=False)

# ---- series table ----------------------------------------------------------
soil_cols = ["Reference_ID", "Soil_ID", "Profile_ID", "soil_uid", "Latitude", "Longitude", "Elevation",
             "MAT", "MAP", "Eco_type", "SOC", "BD", "pH", "Clay", "Silt", "Sand", "TN", "CN",
             "depth_top", "depth_bot", "depth_mid", "topsoil", "Publication_year"]
exp_cols = ["amended", "C_input", "Input_amount", "CO2_method", "pretreat", "sieve_mm", "pre_incub_d",
            "soil_mass_g", "FC", "n", "Incu_duration"]
agg = {c: (c, "first") for c in soil_cols + exp_cols}
ser = df.groupby("series_uid").agg(
    **agg,
    Exp_ID=("Exp_ID", "first"), Incu_temp=("Incu_temp", "first"),
    n_obs=("day", "size"), n_cum=("Cumu_SOC", "count"), first_day=("day", "min"), last_day=("day", "max"),
    cum_last=("Cumu_SOC", "max"), rate_first=("Rate_SOC", "first"), rate_mean=("Rate_SOC", "mean"),
).reset_index()
ser["nonmono"] = ser["series_uid"].isin(bad_series)
ser.to_parquet(OUT / "series.parquet", index=False)

soils = ser.groupby("soil_uid").agg(
    **{c: (c, "first") for c in soil_cols if c != "soil_uid"},
    n_temp=("Incu_temp", "nunique"), n_series=("series_uid", "size"),
    tmin=("Incu_temp", "min"), tmax=("Incu_temp", "max"),
    max_day=("last_day", "max"), amended_any=("amended", "max")).reset_index()
soils.to_parquet(OUT / "soils.parquet", index=False)

log.update(dict(
    rows=len(df), series=len(ser), soils=len(soils), studies=int(df.Reference_ID.nunique()),
    series_ge3pts=int((ser.n_cum >= 3).sum()), series_ge5pts=int((ser.n_cum >= 5).sum()),
    unamended_series=int((ser.amended == 0).sum()),
    last_day_quantiles=ser.last_day.quantile([.1, .25, .5, .75, .9]).round(1).to_dict(),
    frac_last_pct_quantiles=(ser.cum_last / 10).quantile([.1, .25, .5, .75, .9]).round(3).to_dict()))
print(json.dumps(log, indent=1))
(OUT / "clean_log.json").write_text(json.dumps(log, indent=1))

# ---- how often is "time to lose q% of SOC" censored? -----------------------
print("\nShare of unamended series reaching q% of SOC lost before the incubation ends:")
u = ser[(ser.amended == 0) & ser.cum_last.notna()]
for q in [0.1, 0.2, 0.5, 1, 2, 3, 5, 10]:
    reach = (u.cum_last / 10 >= q)
    print(f"  q={q:>4}%  reached={reach.mean():.3f}  n_event={int(reach.sum())}  censored={int(len(u) - reach.sum())}")

print("\nBy incubation-temperature class:")
u = u.assign(tc=pd.cut(u.Incu_temp, [-11, 5, 15, 25, 35, 61]))
tab = u.groupby("tc", observed=True).apply(lambda x: pd.Series({
    "n": len(x), "reach1": (x.cum_last / 10 >= 1).mean(), "reach2": (x.cum_last / 10 >= 2).mean(),
    "reach5": (x.cum_last / 10 >= 5).mean(), "med_dur": x.last_day.median()}), include_groups=False)
print(tab.round(3))
print("\nmissing % in soil table")
print((soils.isna().mean() * 100).round(1).to_string())
print(soils.Eco_type.value_counts().to_string())
