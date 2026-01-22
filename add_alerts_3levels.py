import pandas as pd

# Load forecast results
df = pd.read_csv("outputs/forecast_results.csv")

# Ensure numeric
df["predicted_next_week_adm"] = pd.to_numeric(df["predicted_next_week_adm"], errors="coerce")
df = df.dropna(subset=["state", "predicted_next_week_adm"])

# Compute per-state thresholds
q = (
    df.groupby("state")["predicted_next_week_adm"]
      .quantile([0.75, 0.90])
      .unstack()
      .reset_index()
      .rename(columns={0.75: "p75", 0.90: "p90"})
)

out = df.merge(q, on="state", how="left")

def label(row):
    x = row["predicted_next_week_adm"]
    if x >= row["p90"]:
        return "HIGH"
    elif x >= row["p75"]:
        return "WATCH"
    else:
        return "NORMAL"

out["alert_level"] = out.apply(label, axis=1)

# Save
out.to_csv("outputs/forecast_results_with_alerts_3levels.csv", index=False)

# Quick summaries
print("Saved: outputs/forecast_results_with_alerts_3levels.csv")
print("\nAlert level counts:")
print(out["alert_level"].value_counts())

# Show top 10 predicted values (sanity check)
top = out.sort_values("predicted_next_week_adm", ascending=False).head(10)
print("\nTop 10 predictions:")
print(top[["state", "week", "predicted_next_week_adm", "p75", "p90", "alert_level"]].to_string(index=False))

