"""LEVEL 4 - Model training and evaluation (Tasks 4.1 to 4.4)"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import train_test_split
from journey_helpers import load_features, PLOT_DIR

data = load_features()
inputs = ["Total_Distance_km", "Total_Stops", "Departure_Hour"]
target = "Duration_Minutes"

# ---- Task 4.1 : split
X_train, X_test, y_train, y_test = train_test_split(
    data[inputs], data[target], test_size=0.2, random_state=7)
print(f"Training trains: {len(X_train)} | Testing trains: {len(X_test)}")

# ---- Task 4.2 : train
model = LinearRegression()
model.fit(X_train, y_train)
print("\nLearned coefficients (minutes added per unit):")
for name, weight in zip(inputs, model.coef_):
    print(f"  {name:20s} {weight:8.3f}")
print(f"  intercept            {model.intercept_:8.3f}")

# ---- Task 4.3 : metrics
pred = model.predict(X_test)
mae = mean_absolute_error(y_test, pred)
rmse = np.sqrt(mean_squared_error(y_test, pred))
print(f"\nMAE  : {mae:.2f} minutes")
print(f"RMSE : {rmse:.2f} minutes")
print(f"R^2  : {model.score(X_test, y_test):.4f}")

# ---- Task 4.4 : actual vs predicted
plt.figure(figsize=(6.5, 6))
plt.scatter(y_test, pred, s=8, alpha=0.4, color="#1d3557")
top = max(y_test.max(), pred.max())
plt.plot([0, top], [0, top], color="#e63946", linestyle="--", label="Perfect prediction")
plt.xlabel("Actual duration (min)")
plt.ylabel("Predicted duration (min)")
plt.title("Linear Regression: actual vs predicted")
plt.legend()
plt.tight_layout()
plt.savefig(PLOT_DIR / "task4_4_actual_vs_predicted.png", dpi=150)
plt.close()
print("Plot saved: plots/task4_4_actual_vs_predicted.png")
