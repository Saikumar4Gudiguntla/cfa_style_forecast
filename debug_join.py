import pandas as pd
import numpy as np

ww = pd.read_csv("data/ww.csv", low_memory=False)
h  = pd.read_csv("data/hosp.csv", low_memory=False)

print("\n--- Wastewater columns (first 30) ---")
print(list(ww.columns)[:30])

print("\n--- Hospital columns (first 30) ---")
print(list(h.columns)[:30])

# Try to find likely state/date columns quickly
ww_state_candidates = [c for c in ww.columns if "state" in c.lower() or "jurisdiction" in c.lower()]
ww_date_candidates  = [c for c in ww.columns if "date" in c.lower() or "week" in c.lower()]
print("\nWW state-like columns:", ww_state_candidates[:10])
print("WW date-like columns:", ww_date_candidates[:10])

h_state_candidates = [c for c in h.columns if c.lower() == "state" or "state" in c.lower()]
h_week_candidates  = [c for c in h.columns if "week" in c.lower() or "date" in c.lower()]
h_adm_candidates   = [c for c in h.columns if "admission" in c.lower()]
print("\nHOSP state-like columns:", h_state_candidates[:10])
print("HOSP week/date-like columns:", h_week_candidates[:10])
print("HOSP admission-like columns:", h_adm_candidates[:10])

# Print unique samples to see matching format
# Try to pick the most likely columns if present
ww_state = ww_state_candidates[0] if ww_state_candidates else None
ww_date  = ww_date_candidates[0] if ww_date_candidates else None
h_state  = "state" if "state" in h.columns else (h_state_candidates[0] if h_state_candidates else None)
h_week   = "collection_week" if "collection_week" in h.columns else (h_week_candidates[0] if h_week_candidates else None)

print("\nPicked columns (rough guess):")
print("WW state:", ww_state)
print("WW date :", ww_date)
print("H  state:", h_state)
print("H  week :", h_week)

if ww_state and ww_date:
    ww2 = ww[[ww_state, ww_date]].copy()
    ww2.columns = ["state", "date"]
    ww2["state"] = ww2["state"].astype(str).str.strip()
    ww2["date"] = pd.to_datetime(ww2["date"], errors="coerce")
    ww2 = ww2.dropna(subset=["date"])
    print("\nWW example states:", ww2["state"].dropna().unique()[:15])
    print("WW date range:", ww2["date"].min(), "to", ww2["date"].max())

if h_state and h_week:
    h2 = h[[h_state, h_week]].copy()
    h2.columns = ["state", "week"]
    h2["state"] = h2["state"].astype(str).str.strip()
    h2["week"] = pd.to_datetime(h2["week"], errors="coerce")
    h2 = h2.dropna(subset=["week"])
    print("\nHOSP example states:", h2["state"].dropna().unique()[:15])
    print("HOSP week range:", h2["week"].min(), "to", h2["week"].max())

print("\nDONE. Paste this output back to me.")

