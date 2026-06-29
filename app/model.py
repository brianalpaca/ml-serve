import csv
import pickle
import numpy as np
from pathlib import Path
from datetime import datetime, UTC
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score, StratifiedKFold

_HERE = Path(__file__).parent.parent
MODEL_PATH = _HERE / "model.pkl"
DATA_PATH = _HERE / "data" / "training_data.csv"


class JobDescClassifier:
    def __init__(self):
        self._pipeline: Pipeline | None = None
        self._classes: list[str] = []
        self._cv_score: float | None = None
        self._version: str = "unloaded"
        self._trained_at: str | None = None

    def is_loaded(self) -> bool:
        return self._pipeline is not None

    def version(self) -> str:
        return self._version

    def classes(self) -> list[str]:
        return self._classes

    def cv_accuracy(self) -> float | None:
        return self._cv_score

    def trained_at(self) -> str | None:
        return self._trained_at

    def train(self) -> int:
        texts, labels = [], []
        with open(DATA_PATH, newline="") as f:
            for row in csv.DictReader(f):
                texts.append(row["text"].strip())
                labels.append(row["label"].strip())

        pipeline = Pipeline([
            ("tfidf", TfidfVectorizer(
                ngram_range=(1, 2),
                max_features=8000,
                sublinear_tf=True,
                min_df=1,
                strip_accents="unicode",
            )),
            ("clf", LogisticRegression(
                max_iter=1000,
                C=1.5,
                solver="lbfgs",
                class_weight="balanced",
            )),
        ])
        pipeline.fit(texts, labels)

        n_splits = min(5, len(set(labels)))
        cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
        scores = cross_val_score(pipeline, texts, labels, cv=cv, scoring="accuracy")

        self._pipeline = pipeline
        self._classes = list(pipeline.classes_)
        self._cv_score = float(np.mean(scores))
        now = datetime.now(UTC)
        self._trained_at = now.strftime("%Y-%m-%dT%H:%M:%SZ")
        build_tag = now.strftime("%Y%m%d-%H%M%S")
        # increment major counter if pickle already exists
        build_num = 1
        if MODEL_PATH.exists():
            try:
                with open(MODEL_PATH, "rb") as f:
                    prev = pickle.load(f)
                build_num = prev.get("build_num", 0) + 1
            except Exception:
                pass
        self._version = f"v1.{build_num}-{build_tag}"

        with open(MODEL_PATH, "wb") as f:
            pickle.dump({
                "pipeline": self._pipeline,
                "classes": self._classes,
                "cv_score": self._cv_score,
                "version": self._version,
                "trained_at": self._trained_at,
                "build_num": build_num,
            }, f)

        return len(texts)

    def load(self) -> bool:
        if not MODEL_PATH.exists():
            self.train()
            return True
        with open(MODEL_PATH, "rb") as f:
            data = pickle.load(f)
        self._pipeline = data["pipeline"]
        self._classes = data["classes"]
        self._cv_score = data.get("cv_score")
        self._version = data.get("version", "v1.0")
        self._trained_at = data.get("trained_at")
        return True

    def predict(self, text: str) -> dict:
        if not self.is_loaded():
            raise RuntimeError("Model not loaded")
        probs = self._pipeline.predict_proba([text])[0]
        label_idx = int(np.argmax(probs))
        label = self._classes[label_idx]
        confidence = float(probs[label_idx])
        return {
            "label": label,
            "confidence": round(confidence, 4),
            "scores": {cls: round(float(p), 4) for cls, p in zip(self._classes, probs)},
            "cv_accuracy": self._cv_score,
            "model_version": self._version,
        }
