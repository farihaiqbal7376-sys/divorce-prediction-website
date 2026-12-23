"""Local prediction for models exported by the supplied Colab notebook."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.exceptions import InconsistentVersionWarning


@dataclass
class SavedClassifier:
    pipeline: object
    features: list[str]
    labels: dict[int, str]
    name: str

    def validated_inputs(self, records: pd.DataFrame) -> pd.DataFrame:
        if records.empty:
            raise ValueError("The response table is empty.")
        missing = [name for name in self.features if name not in records.columns]
        if missing:
            raise ValueError("Missing question columns: " + ", ".join(missing))
        if records.columns.duplicated().any():
            raise ValueError("The response table has duplicate column names.")
        inputs = records.loc[:, self.features].apply(pd.to_numeric, errors="coerce")
        if not np.isin(inputs.to_numpy(), [0, 1, 2, 3, 4]).all():
            raise ValueError("Fill all 54 questions with numeric values from 0 to 4.")
        return inputs

    def predict(self, records: pd.DataFrame) -> pd.DataFrame:
        inputs = self.validated_inputs(records)
        predicted = np.asarray(self.pipeline.predict(inputs)).astype(int)
        if not np.isin(predicted, [0, 1]).all():
            raise ValueError("The model returned labels other than 0 and 1.")
        output = records.copy()
        output["predicted_class"] = predicted
        output["predicted_label"] = [self.labels[int(label)] for label in predicted]
        return output


def load_model(path: str | Path) -> SavedClassifier:
    """Load the user's own trained model, preserving feature order and preprocessing."""
    with warnings.catch_warnings():
        warnings.simplefilter("error", InconsistentVersionWarning)
        try:
            payload = joblib.load(Path(path))
        except InconsistentVersionWarning as exc:
            raise ValueError(
                "scikit-learn version mismatch. Run the bundled setup.bat, then run.bat."
            ) from exc
    if not isinstance(payload, dict) or not {"pipeline", "feature_columns"}.issubset(payload):
        raise ValueError("Use the divorce_model.joblib exported by the supplied Colab code.")

    saved_versions = dict(payload.get("versions", {}))
    if payload.get("sklearn_version"):
        saved_versions.setdefault("scikit-learn", payload["sklearn_version"])
    for package in ("scikit-learn", "numpy", "scipy", "pandas", "joblib", "threadpoolctl"):
        expected = saved_versions.get(package)
        if expected and version(package) != expected:
            raise ValueError(
                f"{package} version mismatch: model needs {expected}; installed {version(package)}. "
                "Run the bundled setup.bat, then run.bat."
            )

    features = list(payload["feature_columns"])
    if len(features) != 54 or set(features) != {f"Q{i}" for i in range(1, 55)}:
        raise ValueError("Expected the 54 input features Q1 through Q54.")
    labels = {int(key): str(value) for key, value in payload.get(
        "label_mapping", {0: "Married / no divorce", 1: "Divorced"}
    ).items()}
    if set(labels) != {0, 1}:
        raise ValueError("Expected labels 0 and 1.")
    return SavedClassifier(payload["pipeline"], features, labels,
                           str(payload.get("model_name", "Saved classifier")))


def read_responses(path: str | Path) -> pd.DataFrame:
    records = pd.read_csv(path, sep=None, engine="python", encoding="utf-8-sig")
    records.columns = records.columns.str.strip()
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the saved divorce-status classifier offline.")
    parser.add_argument("--model", default="divorce_model.joblib")
    parser.add_argument("--csv", required=True, help="CSV with Q1 through Q54 columns")
    parser.add_argument("--output", default="predictions.csv")
    args = parser.parse_args()
    try:
        classifier = load_model(args.model)
        results = classifier.predict(read_responses(args.csv))
        results.to_csv(args.output, index=False)
    except Exception as exc:
        parser.exit(1, f"Error: {exc}\n")
    print(results[["predicted_class", "predicted_label"]].to_string(index=False))
    print(f"Saved {len(results)} predictions to {Path(args.output).resolve()}")


if __name__ == "__main__":
    main()
