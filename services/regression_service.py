from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT_DIR = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT_DIR / "artifacts" / "linear_regression.joblib"
FEATURES = ["hours_studied", "attendance", "assignments_completed", "previous_score"]

_model_cache = None


def _train_default_model() -> Pipeline:
    rng = np.random.default_rng(42)
    n_samples = 500
    hours = rng.uniform(0, 20, n_samples)
    attendance = rng.uniform(50, 100, n_samples)
    assignments = rng.integers(0, 11, n_samples)
    previous = rng.uniform(0, 10, n_samples)
    noise = rng.normal(0, 0.55, n_samples)
    exam = np.clip(
        0.12 * hours + 0.025 * attendance + 0.18 * assignments + 0.42 * previous - 2 + noise,
        0, 10
    )
    df = pd.DataFrame({
        "hours_studied": hours,
        "attendance": attendance,
        "assignments_completed": assignments,
        "previous_score": previous,
    })
    model = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("regressor", LinearRegression()),
    ])
    model.fit(df[FEATURES], exam)
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "feature_names": FEATURES}, MODEL_PATH, compress=3)
    return model


def get_model() -> Pipeline:
    global _model_cache
    if _model_cache is not None:
        return _model_cache
    if MODEL_PATH.exists():
        artifact = joblib.load(MODEL_PATH)
        _model_cache = artifact["model"]
    else:
        _model_cache = _train_default_model()
    return _model_cache


def predict_score(
    hours_studied: float,
    attendance: float,
    assignments_completed: int,
    previous_score: float,
) -> float:
    model = get_model()
    frame = pd.DataFrame(
        [[hours_studied, attendance, assignments_completed, previous_score]],
        columns=FEATURES,
    )
    raw = float(model.predict(frame)[0])
    return round(float(np.clip(raw, 0, 10)), 2)
