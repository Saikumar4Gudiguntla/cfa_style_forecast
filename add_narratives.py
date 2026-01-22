import pandas as pd

# Load the 3-level alerts file (created earlier)
df = pd.read_csv("outputs/forecast_results_with_alerts_3levels.csv")

# Ensure numeric columns are numeric
for c in ["predicted_next_week_adm", "p75", "p90"]:
    df[c] = pd.to_numeric(df[c], errors="coerce")

def narrative(row):
    state = row["state"]
    week = row["week"]
    pred = row["predicted_next_week_adm"]
    p75 = row["p75"]
    p90 = row["p90"]
    level = row["alert_level"]

    if pd.isna(pred) or pd.isna(p75) or pd.isna(p90):
        return "Insufficient data to generate a narrative."

    if level == "HIGH":
        return (f"HIGH alert: Predicted next-week admissions ({pred:.1f}) are at/above the state's 90th percentile "
                f"threshold ({p90:.1f}), indicating elevated hospital burden risk.")
    if level == "WATCH":
        return (f"WATCH: Predicted next-week admissions ({pred:.1f}) are between the 75th percentile ({p75:.1f}) and "
                f"90th percentile ({p90:.1f}) thresholds; monitor for rising trends.")
    return (f"NORMAL: Predicted next-week admissions ({pred:.1f}) are below the state's 75th percentile threshold "
            f"({p75:.1f}); no elevated burden signal detected.")

df["risk_narrative"] = df.apply(narrative, axis=1)

# Save
df.to_csv("outputs/forecast_results_with_narratives.csv", index=False)

print("Saved: outputs/forecast_results_with_narratives.csv")
print(df[["state", "week", "predicted_next_week_adm", "alert_level", "risk_narrative"]].head(5).to_string(index=False))
