from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def main():
    # Load the four flower measurements and the species labels.
    project_dir = Path(__file__).resolve().parent
    iris = pd.read_csv(project_dir / "data" / "iris.csv")
    measurements = ["SepalLengthCm", "SepalWidthCm", "PetalLengthCm", "PetalWidthCm"]
    features = iris[measurements].to_numpy()
    species = iris["Species"].str.removeprefix("Iris-")
    species_names = sorted(species.unique())
    print(f"Dataset: {len(features)} flowers")
    print(f"Measurements: {', '.join(measurements)}")
    print(f"Species: {', '.join(species_names)}")

    # Keep 20% of each species for testing.
    X_train, X_test, y_train, y_test = train_test_split(
        features, species, test_size=0.2, random_state=42, stratify=species
    )

    # Learn the scaling and model parameters from the training data.
    model = make_pipeline(StandardScaler(), LogisticRegression())
    model.fit(X_train, y_train)

    # Evaluate the model on flowers held out from training.
    y_pred = model.predict(X_test)
    print(f"Training flowers: {len(X_train)} | Test flowers: {len(X_test)}")
    print(f"Test accuracy: {accuracy_score(y_test, y_pred):.2%}")
    print(classification_report(y_test, y_pred, target_names=species_names))

    display = ConfusionMatrixDisplay.from_predictions(
        y_test,
        y_pred,
        display_labels=species_names,
        cmap="Blues",
        colorbar=False,
    )
    display.ax_.set_title("Iris species on the test set")
    chart_path = project_dir / "confusion_matrix.png"
    display.figure_.savefig(chart_path, dpi=150, bbox_inches="tight")
    plt.close(display.figure_)
    print(f"Confusion matrix saved to {chart_path.name}")

    # Predict one flower from its four measurements in centimeters.
    sample = [[5.2, 3.5, 1.4, 0.2]]
    predicted_species = model.predict(sample)[0]
    print(f"Prediction for {sample[0]} cm: {predicted_species}")


if __name__ == "__main__":
    main()
