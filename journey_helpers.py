"""
Shared helper functions used by every level script.
Keeps the level files short and readable.
"""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
RAW_CSV = ROOT / "data" / "Dataset1.csv"
FEATURE_CSV = ROOT / "outputs" / "train_features.csv"
PLOT_DIR = ROOT / "plots"
OUT_DIR = ROOT / "outputs"

for _folder in (PLOT_DIR, OUT_DIR):
    _folder.mkdir(exist_ok=True)

MIN_PER_DAY = 24 * 60


def load_raw():
    """Read the original timetable file exactly as given."""
    return pd.read_csv(RAW_CSV)


def hhmmss_to_minutes(text):
    """'13:45:00' -> 825 (minutes since midnight)."""
    hh, mm, _ = str(text).split(":")
    return int(hh) * 60 + int(mm)


def unwrap_clock(minute_list):
    """
    Timetable only has clock times, no dates. A train that leaves at 22:00
    and arrives at 06:00 would look like a negative trip. Whenever the clock
    value goes *backwards* we know midnight was crossed, so we add 24 hours
    from that point on.
    """
    shift = 0
    previous = minute_list[0]
    fixed = [previous]
    for value in minute_list[1:]:
        if value < previous:
            shift += MIN_PER_DAY
        fixed.append(value + shift)
        previous = value
    return fixed


def journey_minutes(one_train):
    """
    Total running time of a single train (rows already sorted by stop order).
    Start = departure from first stop, end = arrival at last stop.
    The first stop's arrival and last stop's departure are not used because
    they are placeholders (00:00:00) in many rows.
    """
    arr = one_train["Arrival_time"].map(hhmmss_to_minutes).tolist()
    dep = one_train["Departure_Time"].map(hhmmss_to_minutes).tolist()
    sequence = [dep[0]]
    for k in range(1, len(arr) - 1):
        sequence.extend([arr[k], dep[k]])
    sequence.append(arr[-1])
    unwrapped = unwrap_clock(sequence)
    return unwrapped[-1] - unwrapped[0]


def build_train_level_table(clean_df):
    """One row per train: target (duration) plus input features."""
    rows = []
    ordered = clean_df.sort_values(["Train_No", "SN"])
    for train_no, part in ordered.groupby("Train_No", sort=True):
        first, last = part.iloc[0], part.iloc[-1]
        start_min = hhmmss_to_minutes(first["Departure_Time"])
        km = int(last["Distance"] - first["Distance"])  # span, so partial routes work too
        stops = len(part)
        rows.append(
            {
                "Train_No": train_no,
                "Start_Station": first["Station_Name"],
                "End_Station": last["Station_Name"],
                "Total_Distance_km": km,
                "Total_Stops": stops,
                "Departure_Hour": start_min // 60,
                "Departure_Minutes": start_min,
                "Km_Per_Stop": round(km / max(stops - 1, 1), 3),
                "Duration_Minutes": journey_minutes(part),
            }
        )
    return pd.DataFrame(rows)


def load_features():
    """Read the table produced by level2 (runs level2 logic if file is missing)."""
    if not FEATURE_CSV.exists():
        raise FileNotFoundError("Run level2_clean_and_features.py first.")
    return pd.read_csv(FEATURE_CSV)
