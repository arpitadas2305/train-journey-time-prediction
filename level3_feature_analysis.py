"""LEVEL 3 - Feature analysis with visuals (Tasks 3.1 to 3.4)"""
import matplotlib
matplotlib.use("Agg")           # saves images without needing a screen
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from journey_helpers import load_features, load_raw, PLOT_DIR, OUT_DIR

data = load_features()
sns.set_theme(style="whitegrid")

# ---- Task 3.1 : distance vs duration
plt.figure(figsize=(8, 5))
sns.regplot(data=data, x="Total_Distance_km", y="Duration_Minutes",
            scatter_kws={"s": 8, "alpha": 0.35, "color": "#2a6f97"},
            line_kws={"color": "#d62828"})
plt.title("Longer routes take more time")
plt.xlabel("Total distance (km)")
plt.ylabel("Journey duration (minutes)")
plt.tight_layout()
plt.savefig(PLOT_DIR / "task3_1_distance_vs_duration.png", dpi=150)
plt.close()

# ---- Task 3.2 : stops vs duration
plt.figure(figsize=(8, 5))
sns.scatterplot(data=data, x="Total_Stops", y="Duration_Minutes",
                hue="Total_Distance_km", palette="viridis", s=14, alpha=0.6)
plt.title("Stops vs duration (colour = distance)")
plt.xlabel("Number of stops")
plt.ylabel("Journey duration (minutes)")
plt.tight_layout()
plt.savefig(PLOT_DIR / "task3_2_stops_vs_duration.png", dpi=150)
plt.close()

# average duration for each stops-bucket
data["Stops_Group"] = pd.cut(data["Total_Stops"], bins=[0, 5, 10, 20, 40, 200],
                             labels=["2-5", "6-10", "11-20", "21-40", "41+"])
avg = data.groupby("Stops_Group", observed=True)["Duration_Minutes"].mean()
plt.figure(figsize=(7, 4.5))
avg.plot(kind="bar", color="#52b788")
plt.title("Average duration by number of stops")
plt.ylabel("Average minutes")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig(PLOT_DIR / "task3_2b_avg_duration_by_stops.png", dpi=150)
plt.close()

# ---- Task 3.3 : correlation heat-map
numeric_cols = ["Total_Distance_km", "Total_Stops", "Departure_Hour",
                "Km_Per_Stop", "Duration_Minutes"]
corr = data[numeric_cols].corr()
print("Correlation with duration:\n", corr["Duration_Minutes"].drop("Duration_Minutes").round(3).to_string())
plt.figure(figsize=(7, 5.5))
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0)
plt.title("Correlation between features and duration")
plt.tight_layout()
plt.savefig(PLOT_DIR / "task3_3_correlation_heatmap.png", dpi=150)
plt.close()

# ---- Task 3.4 : pivot table - number of stops per train
raw = load_raw()
pivot = pd.pivot_table(raw, index="Train_No", values="SN",
                       aggfunc="count").rename(columns={"SN": "Number_Of_Stops"})
pivot = pivot.sort_values("Number_Of_Stops", ascending=False)
pivot.to_csv(OUT_DIR / "task3_4_stops_pivot.csv")
print("\nPivot: stops per train (top 10)")
print(pivot.head(10).to_string())

# second pivot: how many trains fall in each stop-group
group_pivot = pd.pivot_table(data, index="Stops_Group", values="Train_No",
                             aggfunc="count", observed=True).rename(columns={"Train_No": "Trains"})
print("\nPivot: trains per stop group")
print(group_pivot.to_string())
print("\nPlots saved in the 'plots' folder.")
