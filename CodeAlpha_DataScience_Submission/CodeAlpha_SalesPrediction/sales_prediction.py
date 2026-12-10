from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import train_test_split


def main():
    project_dir = Path(__file__).resolve().parent
    channels = ["TV", "Radio", "Newspaper"]

    # Load the spending and sales columns, excluding the CSV row number.
    advertising = pd.read_csv(project_dir / "data" / "advertising.csv", usecols=channels + ["Sales"])
    advertising = advertising.dropna()
    X_train, X_test, y_train, y_test = train_test_split(
        advertising[channels], advertising["Sales"], test_size=0.2, random_state=42
    )
    model = LinearRegression().fit(X_train, y_train)

    # Evaluate sales predictions against a training-average baseline.
    prediction = model.predict(X_test)
    baseline = DummyRegressor(strategy="mean").fit(X_train, y_train)
    baseline_prediction = baseline.predict(X_test)
    print(f"Train: {len(y_train)} | Test: {len(y_test)}")
    print(f"Linear regression MAE: {mean_absolute_error(y_test, prediction):.3f} thousand units")
    print(f"Linear regression RMSE: {root_mean_squared_error(y_test, prediction):.3f} thousand units")
    print(f"Linear regression R²: {r2_score(y_test, prediction):.3f}")
    print(f"Baseline mean MAE: {mean_absolute_error(y_test, baseline_prediction):.3f} thousand units")

    # Change one channel's budget at a time to illustrate the model estimates.
    sample = pd.DataFrame([[150, 20, 25]], columns=channels)
    initial = model.predict(sample)[0]
    print(f"Example budget (TV 150, radio 20, newspaper 25): {initial:.3f} thousand units")
    for channel, coefficient in zip(channels, model.coef_):
        updated = sample.copy()
        updated[channel] = updated[channel] + 10
        change = model.predict(updated)[0] - initial
        print(f"{channel}: coefficient {coefficient:+.4f} | $10,000 change: {change:+.3f} thousand units")

    figure, axis = plt.subplots(figsize=(7, 6), layout="constrained")
    lower = min(y_test.min(), prediction.min()) - 1
    upper = max(y_test.max(), prediction.max()) + 1
    axis.scatter(y_test, prediction, color="#125878", alpha=0.75)
    axis.plot([lower, upper], [lower, upper], color="0.35", linestyle="--", label="Perfect prediction")
    axis.set(
        title="Advertising sales on the test set",
        xlabel="Actual sales (thousand units)",
        ylabel="Predicted sales (thousand units)",
        xlim=(lower, upper),
        ylim=(lower, upper),
        aspect="equal",
    )
    axis.legend()
    axis.grid(alpha=0.2)
    figure.savefig(project_dir / "sales_predictions.png", dpi=150)
    plt.close(figure)


if __name__ == "__main__":
    main()
