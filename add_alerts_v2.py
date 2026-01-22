import pandas as pd

# Load forecast results
df = pd.read_csv("outputs/forecast_results.csv")

# Ensure numeric
df["predicted_next_week_adm"] = pd.to_numeric(df["predicted_next_week_adm"], errors="coerce")
df = df.dropna(subset=["state", "predicted_next_week_adm"])

# ---- Alert Method 1: median + 1*std ----
stats_std = (
    df.groupby("state")["predicted_next_week_adm"]
      .agg(median="median", std="std")
      .reset_index()
)
stats_std["std"] = stats_std["std"].fillna(0)
stats_std["threshold_std"] = stats_std["median"] + stats_std["std"]

# ---- Alert Method 2: Top 10% (>= P90) ----
p90 = (
    df.groupby("state")["predicted_next_week_adm"]
      .quantile(0.90)
      .reset_index()
      .rename(columns={"predicted_next_week_adm": "threshold_p90"})
)

# Merge thresholds back
out = df.merge(stats_std[["state", "median", "std", "threshold_std"]], on="state", how="left")
out = out.merge(p90, on="state", how="left")

# Create alert flags
out["alert_std"] = out.apply(
    lambda r: "HIGH" if r["predicted_next_week_adm"] > r["threshold_std"] else "NORMAL",
    axis=1
)
out["alert_p90"] = out.apply(
    lambda r: "HIGH" if r["predicted_next_week_adm"] >= r["threshold_p90"] else "NORMAL",
    axis=1
)

# Save output
out.to_csv("outputs/forecast_results_with_alerts_v2.csv", index=False)

# Quick summaries
print("Saved: outputs/forecast_results_with_alerts_v2.csv")
print("\nAlert counts (std rule):")
print(out["alert_std"].value_counts())
print("\nAlert counts (p90 rule):")
print(out["alert_p90"].value_counts())

# Show top 10 HIGH alerts by largest predicted value (for quick sanity check)
high = out[out["alert_p90"] == "HIGH"].sort_values("predicted_next_week_adm", ascending=False).head(10)
print("\nTop 10 P90 alerts by predicted admissions:")
print(high[["state", "week", "predicted_next_week_adm", "threshold_p90"]].to_string(index=False))

