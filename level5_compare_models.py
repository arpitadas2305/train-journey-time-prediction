"""LEVEL 5 - Model comparison (Tasks 5.1 to 5.4)"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import joblib
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from journey_helpers import load_features, PLOT_DIR, OUT_DIR

data = load_features()
target = "Duration_Minutes"

simple_inputs = ["Total_Distance_km"]
rich_inputs = ["Total_Distance_km", "Total_Stops", "Departure_Hour"]

# same split for both models so the comparison is fair
train_part, test_part = train_test_split(data, test_size=0.2, random_state=7)


def fit_and_score(columns):
    m = LinearRegression().fit(train_part[columns], train_part[target])
    p = m.predict(test_part[columns])
    scores = {
        "MAE": mean_absolute_error(test_part[target], p),
        "RMSE": float(np.sqrt(mean_squared_error(test_part[target], p))),
        "R2": r2_score(test_part[target], p),
    }
    return m, p, scores


# ---- Task 5.1 / 5.2
basic_model, basic_pred, basic_scores = fit_and_score(simple_inputs)
rich_model, rich_pred, rich_scores = fit_and_score(rich_inputs)

# ---- Task 5.3 : compare
print(f"{'Model':28s}{'MAE':>10s}{'RMSE':>10s}{'R2':>8s}")
for label, sc in [("Basic (distance only)", basic_scores), ("Improved (3 features)", rich_scores)]:
    print(f"{label:28s}{sc['MAE']:10.2f}{sc['RMSE']:10.2f}{sc['R2']:8.4f}")

fig, axes = plt.subplots(1, 3, figsize=(16, 5))
for ax, pred, title in [(axes[0], basic_pred, "Basic model"), (axes[1], rich_pred, "Improved model")]:
    ax.scatter(test_part[target], pred, s=6, alpha=0.35, color="#264653")
    top = test_part[target].max()
    ax.plot([0, top], [0, top], "r--")
    ax.set_title(title)
    ax.set_xlabel("Actual (min)")
    ax.set_ylabel("Predicted (min)")
names = ["MAE", "RMSE"]
pos = np.arange(len(names))
axes[2].bar(pos - 0.2, [basic_scores[n] for n in names], 0.4, label="Basic", color="#e9c46a")
axes[2].bar(pos + 0.2, [rich_scores[n] for n in names], 0.4, label="Improved", color="#2a9d8f")
axes[2].set_xticks(pos)
axes[2].set_xticklabels(names)
axes[2].set_title("Error comparison (lower is better)")
axes[2].legend()
plt.tight_layout()
plt.savefig(PLOT_DIR / "task5_3_model_comparison.png", dpi=150)
plt.close()

# ---- Task 5.4 : pick winner and save it for the app
winner_is_rich = rich_scores["RMSE"] < basic_scores["RMSE"]
winner_name = "Improved (distance + stops + departure hour)" if winner_is_rich else "Basic (distance only)"
winner_model = rich_model if winner_is_rich else basic_model
winner_cols = rich_inputs if winner_is_rich else simple_inputs
print("\nSelected model:", winner_name)

joblib.dump({"model": winner_model, "columns": winner_cols, "name": winner_name,
             "mae": (rich_scores if winner_is_rich else basic_scores)["MAE"]},
            OUT_DIR / "best_model.joblib")
print("Saved outputs/best_model.joblib (used by the Level 6 app)")
