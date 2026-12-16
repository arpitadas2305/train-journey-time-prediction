"""LEVEL 2 - Cleaning and feature creation (Tasks 2.1 to 2.4)"""
import pandas as pd
from journey_helpers import (
    load_raw, hhmmss_to_minutes, build_train_level_table, FEATURE_CSV, OUT_DIR,
)

raw = load_raw()
print("Rows before cleaning:", len(raw))

# ---- Task 2.1 : missing values + duplicates
clean = raw.copy()
before = len(clean)
clean = clean.dropna(subset=["Train_No", "SN", "Arrival_time", "Departure_Time", "Distance", "Station_Name"])
print("Rows dropped for missing values :", before - len(clean))

before = len(clean)
clean = clean.drop_duplicates()
clean = clean.drop_duplicates(subset=["Train_No", "SN"], keep="first")
print("Duplicate rows removed          :", before - len(clean))

# tidy text columns
clean["Station_Name"] = clean["Station_Name"].str.strip()
clean["Station_Code"] = clean["Station_Code"].str.strip()
clean = clean.sort_values(["Train_No", "SN"]).reset_index(drop=True)

# a train needs at least 2 stops to have a journey
stop_count = clean.groupby("Train_No")["SN"].transform("count")
clean = clean[stop_count >= 2]
print("Rows after cleaning             :", len(clean))
clean.to_csv(OUT_DIR / "cleaned_timetable.csv", index=False)

# ---- Task 2.2 : times -> numbers
clean = clean.copy()
clean["Arrival_Min"] = clean["Arrival_time"].map(hhmmss_to_minutes)
clean["Departure_Min"] = clean["Departure_Time"].map(hhmmss_to_minutes)
print("\nTask 2.2 sample (time text -> minutes since midnight):")
print(clean[["Train_No", "Arrival_time", "Arrival_Min", "Departure_Time", "Departure_Min"]].head(5).to_string(index=False))

# ---- Task 2.3 and 2.4 : target + features, one row per train
table = build_train_level_table(clean)

# remove rows that are clearly impossible
impossible = (table["Duration_Minutes"] <= 0) | (table["Total_Distance_km"] <= 0)
print("\nTrains with impossible duration/distance removed:", int(impossible.sum()))
table = table[~impossible].reset_index(drop=True)

table.to_csv(FEATURE_CSV, index=False)
print("\nTask 2.3 / 2.4 - model-ready table (first 8 trains):")
print(table.drop(columns=["Departure_Minutes"]).head(8).to_string(index=False))
print("\nSaved:", FEATURE_CSV, "| trains:", len(table))
print("\nDuration (minutes) summary:\n", table["Duration_Minutes"].describe().round(1).to_string())
