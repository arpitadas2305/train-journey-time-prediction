"""LEVEL 1 - Understanding the data (Tasks 1.1 to 1.4)"""
import pandas as pd
from journey_helpers import load_raw, OUT_DIR

df = load_raw()

# ---- Task 1.1 : size of the dataset
print("=== Task 1.1: Records and columns ===")
print("Total records :", df.shape[0])
print("Total columns :", df.shape[1])
print("Column names  :", list(df.columns))
print("Unique trains :", df["Train_No"].nunique())
print("Unique stations (codes):", df["Station_Code"].nunique())

# ---- Task 1.2 : train-wise start / end station table
ordered = df.sort_values(["Train_No", "SN"])
by_train = ordered.groupby("Train_No")
start_end = pd.DataFrame(
    {
        "Starting_Station": by_train["Station_Name"].first(),
        "Ending_Station": by_train["Station_Name"].last(),
    }
).reset_index()
start_end.to_csv(OUT_DIR / "task1_2_start_end_stations.csv", index=False)
print("\n=== Task 1.2: Start and end station per train (first 10) ===")
print(start_end.head(10).to_string(index=False))
print("Full table saved to outputs/task1_2_start_end_stations.csv")

# ---- Task 1.3 : basic statistics
trip_summary = by_train.agg(
    Total_Distance=("Distance", lambda s: s.max() - s.min()),
    Total_Stops=("SN", "count"),
)
print("\n=== Task 1.3: Statistics per train ===")
print(trip_summary.describe().round(2))
print("\nStatistics on raw 'Distance' column (every row):")
print(df["Distance"].describe().round(2))

# ---- Task 1.4 : data quality
print("\n=== Task 1.4: Data quality checks ===")
print("Missing values per column:\n", df.isna().sum().to_string())
print("\nFully duplicated rows        :", df.duplicated().sum())
print("Duplicate (Train_No, SN) pairs:", df.duplicated(["Train_No", "SN"]).sum())

fmt = r"^\d{2}:\d{2}:\d{2}$"
print("Badly formatted arrival times :", (~df["Arrival_time"].astype(str).str.match(fmt)).sum())
print("Badly formatted departure time:", (~df["Departure_Time"].astype(str).str.match(fmt)).sum())
print("Negative distances            :", (df["Distance"] < 0).sum())

# stop numbers that skip (e.g. 1,2,3,5,6) or do not start at 1
def has_gap(series):
    return list(series) != list(range(1, len(series) + 1))

gappy = ordered.groupby("Train_No")["SN"].apply(has_gap)
print("Trains whose stop numbers (SN) have gaps / start late:", int(gappy.sum()), list(gappy[gappy].index))

# distance should never go down along the route
down = ordered.groupby("Train_No")["Distance"].apply(lambda s: not s.is_monotonic_increasing)
print("Trains where distance decreases:", int(down.sum()))

placeholder_arr = (df["Arrival_time"] == "00:00:00").sum()
placeholder_dep = (df["Departure_Time"] == "00:00:00").sum()
print(f"\n'00:00:00' appears {placeholder_arr} times in arrival and {placeholder_dep} in departure.")
print("Note: at a train's first stop (arrival) and last stop (departure) it is often a "
      "placeholder, not a real midnight. We handle this in Level 2.")
