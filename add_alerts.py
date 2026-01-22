import pandas as pd

# Load your forecast results
df = pd.read_csv("outputs/forecast_results.csv")

# Safety: ensure numeric
df["predicted_next_week_adm"] = pd.to_numeric(df["predicted_next_week_adm"], errors="coerce")
df = df.dropna(subset=["state", "predicted_next_week_adm"])

# Compute per-state threshold = median + 1*std (based on predicted values)
stats = (
    df.groupby("state")["predicted_next_week_adm"]
      .agg(median="median", std="std")
      .reset_index()
)

stats["threshold"] = stats["median"] + stats["std"].fillna(0)

# Merge thresholds back and create alert
out = df.merge(stats[["state", "median", "std", "threshold"]], on="state", how="left")
out["alert"] = out.apply(
    lambda r: "HIGH" if r["predicted_next_week_adm"] > r["threshold"] else "NORMAL",
    axis=1
)

# Save
out.to_csv("outputs/forecast_results_with_alerts.csv", index=False)

# Quick summary
print("Saved: outputs/forecast_results_with_alerts.csv")
print(out["alert"].value_counts())

