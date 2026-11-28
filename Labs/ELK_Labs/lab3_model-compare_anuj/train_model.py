"""
Lab 3 (ELK) - Anuj's variant.

Changes from the base lab:
  1. Dataset: sklearn breast-cancer (binary classification, 569 x 30), bundled, no download.
  2. Model:   compares 3 models (scaled logistic regression, random forest,
              histogram gradient boosting) with 5-fold stratified CV, picks the best
              by mean F1, then scores it once on a held-out test set.
  3. Logging: structured JSON lines (one JSON object per line) instead of plain text,
              so metrics reach Elasticsearch as numeric fields Kibana can chart.
  4. Monitoring: simulates serving the chosen model on 11 batches with growing
              input noise, logging batch accuracy and mean confidence (drift demo).
"""

import itertools
import json
import logging
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from sklearn.base import clone
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SEED = 42
LOG_PATH = Path(__file__).resolve().parent / "logs" / "training.jsonl"
RUN_ID = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:6]

MODELS = {
    "logreg": make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000)),
    "random_forest": RandomForestClassifier(n_estimators=300, random_state=SEED, n_jobs=-1),
    "hist_gbm": HistGradientBoostingClassifier(random_state=SEED),
}


class JsonFormatter(logging.Formatter):
    """Formats each log record as one JSON object on one line."""

    def __init__(self):
        super().__init__()
        self._seq = itertools.count()  # per-run counter -> stable document ids in Elasticsearch

    def format(self, record):
        ts = datetime.fromtimestamp(record.created, timezone.utc)
        doc = {
            "ts": ts.isoformat(timespec="milliseconds").replace("+00:00", "Z"),
            "level": record.levelname,
            "run_id": RUN_ID,
            "seq": next(self._seq),
            "message": record.getMessage(),
        }
        doc.update(getattr(record, "fields", {}))
        return json.dumps(doc)


def get_logger():
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("lab3")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    file_handler = logging.FileHandler(LOG_PATH)  # appends; each run is told apart by run_id
    file_handler.setFormatter(JsonFormatter())
    logger.addHandler(file_handler)

    console = logging.StreamHandler()
    console.setFormatter(logging.Formatter("%(levelname)-7s %(message)s"))
    logger.addHandler(console)
    return logger


def log(logger, msg, level=logging.INFO, **fields):
    # Avoid top-level field names "event", "log", "host": Logstash's ECS mode uses them as objects.
    logger.log(level, msg, extra={"fields": fields})


def score(y_true, proba, threshold=0.5):
    pred = (proba >= threshold).astype(int)
    return {
        "accuracy": round(float(accuracy_score(y_true, pred)), 4),
        "f1": round(float(f1_score(y_true, pred)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, proba)), 4),
    }


def main():
    logger = get_logger()

    X, y = load_breast_cancer(return_X_y=True)
    X_dev, X_test, y_dev, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=SEED
    )
    log(logger, "run started", stage="run_start", dataset="breast_cancer",
        n_samples=int(len(y)), n_features=int(X.shape[1]),
        n_dev=int(len(y_dev)), n_test=int(len(y_test)))

    # 1) Model comparison with 5-fold stratified CV on the dev split
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    cv_f1 = {}
    for name, prototype in MODELS.items():
        f1s = []
        for fold, (tr, va) in enumerate(cv.split(X_dev, y_dev)):
            model = clone(prototype)
            t0 = time.perf_counter()
            model.fit(X_dev[tr], y_dev[tr])
            train_ms = (time.perf_counter() - t0) * 1000
            m = score(y_dev[va], model.predict_proba(X_dev[va])[:, 1])
            f1s.append(m["f1"])
            log(logger, f"{name} fold {fold}: f1={m['f1']}", stage="cv_fold",
                model=name, fold=fold, train_time_ms=round(train_ms, 2), **m)
        cv_f1[name] = (float(np.mean(f1s)), float(np.std(f1s)))
        log(logger, f"{name} CV done: f1={cv_f1[name][0]:.4f} +/- {cv_f1[name][1]:.4f}",
            stage="cv_summary", model=name,
            f1_mean=round(cv_f1[name][0], 4), f1_std=round(cv_f1[name][1], 4))

    best = max(cv_f1, key=lambda k: cv_f1[k][0])
    log(logger, f"selected {best}", stage="model_selected", model=best,
        f1_mean=round(cv_f1[best][0], 4))

    # 2) Refit the winner on all dev data, score once on the untouched test split
    final = clone(MODELS[best]).fit(X_dev, y_dev)
    test = score(y_test, final.predict_proba(X_test)[:, 1])
    log(logger, f"test f1={test['f1']}", stage="test_eval", model=best, **test)
    if test["f1"] < 0.90:
        log(logger, "test F1 below 0.90 target", logging.WARNING, stage="test_eval", model=best)

    # 3) Serving simulation: same test rows, increasing Gaussian noise (scaled per feature)
    rng = np.random.default_rng(SEED)
    feature_std = X_dev.std(axis=0)
    for batch, noise in enumerate(np.linspace(0.0, 2.0, 11)):
        X_noisy = X_test + rng.normal(0.0, 1.0, X_test.shape) * feature_std * noise
        proba = final.predict_proba(X_noisy)[:, 1]
        m = score(y_test, proba)
        confidence = float(np.maximum(proba, 1 - proba).mean())
        level = logging.WARNING if m["accuracy"] < 0.85 else logging.INFO
        log(logger, f"batch {batch} (noise={noise:.1f}): acc={m['accuracy']}", level,
            stage="serving_batch", model=best, batch=batch,
            noise_level=round(float(noise), 2), mean_confidence=round(confidence, 4), **m)

    log(logger, "run finished", stage="run_end", model=best)


if __name__ == "__main__":
    main()
