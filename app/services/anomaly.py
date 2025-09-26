from __future__ import annotations
import math
from dataclasses import dataclass
from typing import List, Tuple

import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

@dataclass
class PredictResult:
    value: float
    score: float
    is_anomaly: bool

class AnomalyService:
    @staticmethod
    def train_iforest(values: List[float], contamination: float) -> Pipeline:
        X = np.array(values, dtype=float).reshape(-1, 1)
        pipe = Pipeline([
            ("scaler", StandardScaler()),
            ("iforest", IsolationForest(
                contamination=contamination,
                n_estimators=200,
                random_state=42,
                n_jobs=-1,
            )),
        ])
        pipe.fit(X)
        return pipe

    @staticmethod
    def predict_iforest(pipe: Pipeline, values: List[float]) -> List[PredictResult]:
        X = np.array(values, dtype=float).reshape(-1, 1)
        scores = pipe["iforest"].decision_function(pipe["scaler"].transform(X))  # меньше = более аномально
        labels = pipe.predict(X)  # -1 аномалия
        return [
            PredictResult(value=v, score=float(s), is_anomaly=bool(lbl == -1))
            for v, s, lbl in zip(values, scores, labels)
        ]

    @staticmethod
    def predict_zscore(values: List[float], threshold: float = 3.0) -> List[PredictResult]:
        arr = np.array(values, dtype=float)
        mu = float(arr.mean())
        sigma = float(arr.std(ddof=1)) if arr.size > 1 else 0.0
        if sigma == 0.0:
            return [PredictResult(value=float(v), score=0.0, is_anomaly=False) for v in arr]
        z = (arr - mu) / sigma
        return [
            PredictResult(value=float(v), score=float(abs(zz)), is_anomaly=bool(abs(zz) > threshold))
            for v, zz in zip(arr, z)
        ]

    @staticmethod
    def psi(baseline: List[float], current: List[float], bins: int = 10) -> Tuple[float, List[Tuple[float, float, float, float, float]]]:
        """Возвращает (total_psi, buckets) где buckets: [(left, right, base_share, curr_share, psi_bucket), ...]"""
        b = np.array(baseline, dtype=float)
        c = np.array(current, dtype=float)

        qs = np.linspace(0, 1, bins + 1)
        edges = np.unique(np.quantile(b, qs))
        if edges.size < 2:
            return 0.0, [(float(b.min()), float(b.max()), 1.0, 1.0, 0.0)]

        edges[0] = min(edges[0], c.min())
        edges[-1] = max(edges[-1], c.max())

        base_hist, _ = np.histogram(b, bins=edges)
        curr_hist, _ = np.histogram(c, bins=edges)
        base_share = base_hist / max(base_hist.sum(), 1)
        curr_share = curr_hist / max(curr_hist.sum(), 1)

        eps = 1e-6
        base_share = np.maximum(base_share, eps)
        curr_share = np.maximum(curr_share, eps)

        psi_vals = (curr_share - base_share) * np.log(curr_share / base_share)
        total = float(np.sum(psi_vals))

        buckets = []
        for i in range(len(edges) - 1):
            buckets.append((
                float(edges[i]), float(edges[i + 1]),
                float(base_share[i]), float(curr_share[i]),
                float(psi_vals[i])
            ))
        return total, buckets

    @staticmethod
    def ks(baseline: List[float], current: List[float]) -> Tuple[float, float]:
        """KS D-stat и критическое значение на 5% уровне (без scipy)."""
        b = np.sort(np.array(baseline, dtype=float))
        c = np.sort(np.array(current, dtype=float))
        nb, nc = b.size, c.size

        all_vals = np.concatenate([b, c])
        all_vals.sort()

        def ecdf(x, arr):
            return np.searchsorted(arr, x, side='right') / arr.size

        d = 0.0
        for x in all_vals:
            fb = ecdf(x, b)
            fc = ecdf(x, c)
            d = max(d, abs(fb - fc))

        critical = 1.36 * math.sqrt((nb + nc) / (nb * nc))
        return float(d), float(critical)

    @staticmethod
    def stats(values: List[float]):
        arr = np.array(values, dtype=float)
        q25, q50, q75 = np.quantile(arr, [0.25, 0.5, 0.75])
        return {
            "n": int(arr.size),
            "mean": float(arr.mean()),
            "std": float(arr.std(ddof=1)) if arr.size > 1 else 0.0,
            "min": float(arr.min()),
            "p25": float(q25),
            "median": float(q50),
            "p75": float(q75),
            "max": float(arr.max()),
        }
