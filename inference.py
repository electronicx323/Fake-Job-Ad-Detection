import json
import re
from pathlib import Path

import joblib
import numpy as np
from scipy.special import expit

ROOT = Path(__file__).resolve().parent


def normalize_text(title, description):
    return re.sub(r"\s+", " ", title + " " + description).strip().lower()


class JobGuard:
    def __init__(self, model_dir=ROOT / "models"):
        model_dir = Path(model_dir)
        self.config = json.loads((model_dir / "config.json").read_text())
        self.vectorizer = joblib.load(model_dir / "tfidf_vectorizer.joblib")
        self.baseline = joblib.load(model_dir / "logistic_regression.joblib")
        with np.load(model_dir / "mlp_weights.npz", allow_pickle=False) as archive:
            self.weights = {name: archive[name] for name in archive.files}

    def score_matrix(self, features):
        baseline_scores = self.baseline.predict_proba(features)[:, 1]
        w = self.weights
        hidden = np.maximum(features @ w["0.weight"].T + w["0.bias"], 0)
        hidden = np.maximum(hidden @ w["3.weight"].T + w["3.bias"], 0)
        mlp_scores = expit(hidden @ w["6.weight"].T + w["6.bias"]).ravel()
        return baseline_scores, mlp_scores

    def predict(self, title, description):
        text = normalize_text(title, description)
        if not text:
            raise ValueError("Please enter a job advertisement.")
        features = self.vectorizer.transform([text])
        if features.nnz == 0:
            raise ValueError("No recognized vocabulary was found. Please enter a more detailed English-language advertisement.")
        baseline, mlp = self.score_matrix(features)
        baseline_score, mlp_score = float(baseline[0]), float(mlp[0])
        return {
            "baseline_score": baseline_score,
            "mlp_score": mlp_score,
            "baseline_flag": baseline_score >= self.config["baseline_threshold"],
            "mlp_flag": mlp_score >= self.config["mlp_threshold"],
            "recognized_features": int(features.nnz)
        }
