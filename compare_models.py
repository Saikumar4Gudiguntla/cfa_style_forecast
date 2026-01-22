import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error

WW_PATH = Path("data/ww.csv")
HOSP_PATH = Path("data/hosp.csv")

STATE_TO_ABBR = {
    "Alabama":"AL","Alaska":"AK","Arizona":"AZ","Arkansas":"AR","California":"CA","Colorado":"CO",
    "Connecticut":"CT","Delaware":"DE","District of Columbia":"DC","Florida":"FL","Georgia":"GA",
    "Hawaii":"HI","Idaho":"ID","Illinois":"IL","Indiana":"IN","Iowa":"IA","Kansas":"KS","Kentucky":"KY",
    "Louisiana":"LA","Maine":"ME","Maryland":"MD","Massachusetts":"MA","Michigan":"MI","Minnesota":"MN",
    "Mississippi":"MS","Missouri":"MO","Montana":"MT","Nebraska":"NE","Nevada":"NV","New Hampshire":"NH",
    "New Jersey":"NJ","New York":"NY","North Carolina":"NC","North Dakota":"ND","Ohio":"OH","Oklahoma":"OK",
    "Oregon":"OR","Pennsylvania":"PA","Rhode Island":"RI","South Carolina":"SC","South Dakota":"SD",
    "Tennessee":"TN","Texas":"TX","Utah":"UT","Vermont":"VT","Virginia":"VA","Washington":"WA",
    "West Virginia":"WV","Wisconsin":"WI","Wyoming":"WY"
}

def prep():
    ww = pd.read_csv(WW_PATH, low_memory=False)
    ww = ww[["wwtp_jurisdiction", "date_end", "percentile"]].rename(
        columns={"wwtp_jurisdiction":"state_name","date_end":"date","percentile":"ww_signal"}
    )
    ww["state"] = ww["state_name"].astype(str).str.strip().map(STATE_TO_ABBR)
    ww["date"] = pd.to_datetime(ww["date"], errors="coerce")
    ww["ww_signal"] = pd.to_numeric(ww["ww_signal"], errors="coerce")
    ww = ww.dropna(subset=["state","date","ww_signal"])
    ww["week"] = ww["date"].dt.to_period("W").dt.start_time
    ww = ww.groupby(["state","week"], as_index=False)["ww_signal"].mean()

    h = pd.read_csv(HOSP_PATH, low_memory=False)
    adm_col = "previous_day_admission_adult_covid_confirmed"
    h = h[["state","date",adm_col]].rename(columns={adm_col:"hosp_adm"})
    h["date"] = pd.to_datetime(h["date"], errors="coerce")
    h["hosp_adm"] = pd.to_numeric(h["hosp_adm"], errors="coerce")
    h = h.dropna(subset=["state","date","hosp_adm"])
    h["week"] = h["date"].dt.to_period("W").dt.start_time
    h = h.groupby(["state","week"], as_index=False)["hosp_adm"].sum()

    df = pd.merge(h, ww, on=["state","week"], how="inner").sort_values(["state","week"])
    df["y_next"] = df.groupby("state")["hosp_adm"].shift(-1)
    df["adm_lag1"] = df.groupby("state")["hosp_adm"].shift(1)
    df["adm_lag2"] = df.groupby("state")["hosp_adm"].shift(2)
    df = df.dropna(subset=["y_next","adm_lag1","adm_lag2"])
    df["rank"] = df.groupby("state")["week"].rank(pct=True)
    train = df["rank"] <= 0.8
    test = df["rank"] > 0.8
    return df, train, test

df, train, test = prep()

def eval_model(feature_cols, label):
    X = df[feature_cols].values
    y = df["y_next"].values
    m = Ridge(alpha=1.0)
    m.fit(X[train], y[train])
    pred = m.predict(X[test])
    mae = mean_absolute_error(y[test], pred)
    print(f"{label} MAE: {mae:.2f}")
    return mae

mae_baseline = eval_model(["hosp_adm","adm_lag1","adm_lag2"], "Baseline (no wastewater)")
mae_plus = eval_model(["ww_signal","hosp_adm","adm_lag1","adm_lag2"], "With wastewater")

impr = (mae_baseline - mae_plus) / mae_baseline * 100
print(f"Improvement: {impr:.2f}%")

