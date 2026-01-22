import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error

WW_PATH = Path("data/ww.csv")
HOSP_PATH = Path("data/hosp.csv")
OUT_DIR = Path("outputs")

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

def main():
    OUT_DIR.mkdir(exist_ok=True)

    print("Loading wastewater...")
    ww = pd.read_csv(WW_PATH, low_memory=False)

    # Use your known columns
    ww = ww[["wwtp_jurisdiction", "date_end", "percentile"]].rename(
        columns={"wwtp_jurisdiction": "state_name", "date_end": "date", "percentile": "ww_signal"}
    )
    ww["state_name"] = ww["state_name"].astype(str).str.strip()
    ww["state"] = ww["state_name"].map(STATE_TO_ABBR)
    ww["date"] = pd.to_datetime(ww["date"], errors="coerce")
    ww["ww_signal"] = pd.to_numeric(ww["ww_signal"], errors="coerce")
    ww = ww.dropna(subset=["state", "date", "ww_signal"])

    ww["week"] = ww["date"].dt.to_period("W").dt.start_time
    ww_weekly = ww.groupby(["state", "week"], as_index=False)["ww_signal"].mean()
    print(f"Wastewater weekly rows: {len(ww_weekly)}")

    print("Loading hospital data...")
    h = pd.read_csv(HOSP_PATH, low_memory=False)

    adm_col = "previous_day_admission_adult_covid_confirmed"
    h = h[["state", "date", adm_col]].rename(columns={adm_col: "hosp_adm"})
    h["state"] = h["state"].astype(str).str.strip()
    h["date"] = pd.to_datetime(h["date"], errors="coerce")
    h["hosp_adm"] = pd.to_numeric(h["hosp_adm"], errors="coerce")
    h = h.dropna(subset=["state", "date", "hosp_adm"])

    h["week"] = h["date"].dt.to_period("W").dt.start_time
    h_weekly = h.groupby(["state", "week"], as_index=False)["hosp_adm"].sum()
    print(f"Hospital weekly rows: {len(h_weekly)}")

    print("Joining datasets...")
    df = pd.merge(h_weekly, ww_weekly, on=["state", "week"], how="inner").sort_values(["state", "week"])
    print(f"Joined rows: {len(df)}")

    if df.empty:
        raise SystemExit("Join produced 0 rows. (State mapping or date overlap issue)")

    # Forecast next week
    df["y_next"] = df.groupby("state")["hosp_adm"].shift(-1)
    df["adm_lag1"] = df.groupby("state")["hosp_adm"].shift(1)
    df["adm_lag2"] = df.groupby("state")["hosp_adm"].shift(2)
    df = df.dropna(subset=["y_next", "adm_lag1", "adm_lag2"])
    print(f"Rows after lags: {len(df)}")

    if len(df) < 10:
        raise SystemExit("Not enough rows after lagging to train a model.")

    features = ["ww_signal", "hosp_adm", "adm_lag1", "adm_lag2"]
    X = df[features].values
    y = df["y_next"].values

    # Time split per state (80/20)
    df["rank"] = df.groupby("state")["week"].rank(pct=True)
    train = df["rank"] <= 0.8
    test = df["rank"] > 0.8

    if train.sum() == 0 or test.sum() == 0:
        raise SystemExit("Train/test split produced 0 rows.")

    model = Ridge(alpha=1.0)
    model.fit(X[train], y[train])

    pred = model.predict(X[test])
    mae = mean_absolute_error(y[test], pred)

    out = df.loc[test, ["state", "week"]].copy()
    out["actual_next_week_adm"] = y[test]
    out["predicted_next_week_adm"] = pred
    out["error"] = out["predicted_next_week_adm"] - out["actual_next_week_adm"]

    out.to_csv(OUT_DIR / "forecast_results.csv", index=False)

    summary = "\n".join([
        "CFA-style Forecast: Wastewater percentile -> Next-week hospital admissions",
        f"Joined rows: {len(df)}",
        f"Test rows: {len(out)}",
        f"MAE: {mae:.2f}",
        "Outputs:",
        " - outputs/forecast_results.csv",
        " - outputs/summary.txt"
    ])
    (OUT_DIR / "summary.txt").write_text(summary, encoding="utf-8")

    print(summary)

if __name__ == "__main__":
    main()
