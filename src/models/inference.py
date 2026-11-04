"""Model bundle loading and single-flow inference (used by the Ryu app and tests).

The bundle couples three artefacts that must never drift apart:
  * the fitted Random Forest (joblib)
  * the ordered feature list / feature contract (feature_spec.json)
  * the decision threshold chosen on the validation split (metadata.json)
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import joblib
import numpy as np
import pandas as pd

from src.config import load_config, resolve_path
from src.features import (
    FEATURE_ORDER,
    FlowPrimitives,
    build_feature_vector,
    validate_feature_frame,
    validate_feature_vector,
)


@dataclass(frozen=True)
class Prediction:
    label: int          # 0 = normal, 1 = attack
    proba: float        # P(attack)
    threshold: float
    latency_ms: float
    features: dict[str, float]


class ModelBundle:
    """Thread-agnostic, side-effect-free inference wrapper."""

    def __init__(self, model: Any, threshold: float, feature_order: list[str],
                 metadata: dict[str, Any] | None = None):
        if list(feature_order) != FEATURE_ORDER:
            raise ValueError(
                f"Feature order mismatch: bundle={feature_order} code={FEATURE_ORDER}"
            )
        self.model = model
        self.threshold = float(threshold)
        self.feature_order = list(feature_order)
        self.metadata = metadata or {}

    # ------------------------------------------------------------------ #
    @classmethod
    def load(
        cls,
        model_path: str | Path | None = None,
        metadata_path: str | Path | None = None,
        spec_path: str | Path | None = None,
    ) -> "ModelBundle":
        """Load the coupled artefacts; missing/corrupt companions raise.

        The threshold and feature order MUST come from the artefacts written at
        training time — silently falling back to 0.5 / code defaults would
        change the validated operating point without any signal.
        """
        cfg = load_config("model")
        model_path = resolve_path(model_path or cfg["artifacts"]["model"])
        metadata_path = resolve_path(metadata_path or cfg["artifacts"]["metadata"])
        spec_path = resolve_path(spec_path or cfg["artifacts"]["feature_spec"])
        if not model_path.exists():
            raise FileNotFoundError(
                f"{model_path} not found — run `python -m src.models.train` first"
            )
        for companion in (metadata_path, spec_path):
            if not companion.exists():
                raise FileNotFoundError(
                    f"{companion} not found — the model bundle is incomplete; "
                    "run `python -m src.models.train` to regenerate all artefacts"
                )
        try:
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            spec = json.loads(spec_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ValueError(f"Corrupt model artefact JSON: {exc}") from exc

        order = spec.get("feature_order") or metadata.get("feature_order")
        if not order:
            raise ValueError(
                f"{spec_path} has no feature_order — cannot establish the feature contract"
            )
        threshold = float(metadata.get("threshold", {}).get("value", np.nan))
        if not np.isfinite(threshold):
            raise ValueError(
                f"{metadata_path} has no finite threshold.value — "
                "cannot establish the operating point"
            )
        model = joblib.load(model_path)
        # Single-flow inference parallelises across trees (the controller's
        # hot path); batch scoring is unaffected.
        if hasattr(model, "n_jobs"):
            model.n_jobs = -1
        return cls(model, threshold, list(order), metadata)

    # ------------------------------------------------------------------ #
    def predict_proba_values(self, values: list[float]) -> float:
        """Single-row score.

        Runs with ``n_jobs=1``: on the single-row path, joblib's parallel
        dispatch costs far more than the trees themselves (measured 3× slower
        at n_jobs=-1), while the batched paths (``predict_frame`` / the
        engine's micro-batch) keep ``n_jobs=-1`` for throughput.
        """
        model = self.model
        previous_jobs = getattr(model, "n_jobs", None)
        if previous_jobs not in (None, 1):
            model.n_jobs = 1
        try:
            proba = model.predict_proba([values])[0]
        finally:
            if previous_jobs not in (None, 1):
                model.n_jobs = previous_jobs
        classes = list(getattr(model, "classes_", [0, 1]))
        if 1 not in classes:
            raise ValueError(f"Model classes {classes} do not include attack class 1")
        return float(proba[classes.index(1)])

    def predict_vector(self, vec: Mapping[str, float]) -> Prediction:
        values = validate_feature_vector(vec)
        t0 = time.perf_counter()
        proba = self.predict_proba_values(values)
        latency = (time.perf_counter() - t0) * 1000.0
        return Prediction(
            label=int(proba >= self.threshold),
            proba=proba,
            threshold=self.threshold,
            latency_ms=latency,
            features={k: float(vec[k]) for k in self.feature_order},
        )

    def predict_primitives(self, primitives: FlowPrimitives) -> Prediction:
        return self.predict_vector(build_feature_vector(primitives))

    def predict_frame(self, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """Batch inference (evaluation path). Returns (labels, probabilities)."""
        Xv = validate_feature_frame(X).to_numpy()   # model is fitted on arrays
        proba = self.model.predict_proba(Xv)[:, 1]
        return (proba >= self.threshold).astype(int), proba
