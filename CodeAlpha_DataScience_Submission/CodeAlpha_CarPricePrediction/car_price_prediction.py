from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder


def main():
    project_dir = Path(__file__).resolve().parent
    cars = pd.read_csv(project_dir / "data" / "car_data.csv")
    original_count = len(cars)

    # Identify passenger cars by model name and derive their make and age.
    models_by_make = {
        "Maruti Suzuki": [
            "800", "alto 800", "alto k10", "baleno", "ciaz", "dzire", "ertiga",
            "ignis", "omni", "ritz", "s cross", "swift", "sx4", "vitara brezza", "wagon r",
        ],
        "Toyota": [
            "camry", "corolla", "corolla altis", "etios cross", "etios g",
            "etios gd", "etios liva", "fortuner", "innova", "land cruiser",
        ],
        "Hyundai": ["creta", "elantra", "eon", "grand i10", "i10", "i20", "verna", "xcent"],
        "Honda": ["amaze", "brio", "city", "jazz"],
    }
    make_by_model = {
        model_name: make
        for make, model_names in models_by_make.items()
        for model_name in model_names
    }
    cars["Make"] = cars["Car_Name"].str.strip().str.lower().map(make_by_model)
    two_wheeler_count = cars["Make"].isna().sum()
    cars = cars.dropna(subset=["Make"]).drop_duplicates().copy()
    reference_year = 2020
    cars["Vehicle_Age"] = reference_year - cars["Year"]
    numeric = ["Vehicle_Age", "Present_Price", "Driven_kms", "Owner"]
    categorical = ["Make", "Fuel_Type", "Selling_type", "Transmission"]
    feature_names = numeric + categorical
    cars = cars.dropna(subset=feature_names + ["Selling_Price"])

    X_train, X_test, y_train, y_test = train_test_split(
        cars[feature_names], cars["Selling_Price"], test_size=0.2, random_state=42
    )

    # Encode categories and train the model using the training split.
    preprocessing = ColumnTransformer(
        [
            ("numeric", "passthrough", numeric),
            ("categorical", OneHotEncoder(handle_unknown="ignore"), categorical),
        ]
    )
    model = make_pipeline(
        preprocessing, RandomForestRegressor(n_estimators=200, random_state=42)
    )
    model.fit(X_train, y_train)

    # Compare held-out errors against a constant median-price prediction.
    prediction = model.predict(X_test)
    baseline = DummyRegressor(strategy="median").fit(X_train, y_train)
    baseline_prediction = baseline.predict(X_test)
    print(f"Excluded two-wheelers: {two_wheeler_count}")
    print(f"Clean passenger car rows: {len(cars)} of {original_count} | Train: {len(y_train)} | Test: {len(y_test)}")
    print(f"Random forest MAE: {mean_absolute_error(y_test, prediction):.3f} lakh INR")
    print(f"Random forest RMSE: {root_mean_squared_error(y_test, prediction):.3f} lakh INR")
    print(f"Random forest R²: {r2_score(y_test, prediction):.3f}")
    print(f"Baseline median MAE: {mean_absolute_error(y_test, baseline_prediction):.3f} lakh INR")

    test_results = pd.DataFrame({"Actual": y_test, "Predicted": prediction})
    error = (test_results["Actual"] - test_results["Predicted"]).abs()
    worst = test_results.loc[error.idxmax()]
    print(f"Largest test miss: {worst['Actual']:.2f} actual vs. {worst['Predicted']:.2f} predicted")

    figure, axis = plt.subplots(figsize=(7, 6), layout="constrained")
    maximum = max(y_test.max(), prediction.max())
    axis.scatter(y_test, prediction, color="#125878", alpha=0.75)
    axis.plot([0, maximum], [0, maximum], color="0.35", linestyle="--", label="Perfect prediction")
    axis.set(
        title="Used-car selling prices on the test set",
        xlabel="Actual price (lakh INR)",
        ylabel="Predicted price (lakh INR)",
        xlim=(0, maximum * 1.05),
        ylim=(0, maximum * 1.05),
        aspect="equal",
    )
    axis.legend()
    axis.grid(alpha=0.2)
    figure.savefig(project_dir / "car_price_predictions.png", dpi=150)
    plt.close(figure)

    sample = pd.DataFrame(
        [[reference_year - 2015, 6.5, 40000, 0, "Maruti Suzuki", "Petrol", "Dealer", "Manual"]],
        columns=feature_names,
    )
    print(f"Example 2015 Maruti Suzuki petrol car: {model.predict(sample)[0]:.2f} lakh INR")


if __name__ == "__main__":
    main()
