"""Joint v19/v20 inference and one-to-one rotated-box consensus.

Consensus scores are ranking heuristics, not calibrated probabilities. Model
agreement must never override a failed point-cloud/geometry verification.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Sequence

import numpy as np
from scipy.optimize import linear_sum_assignment

from bordereye.geometry import polygon_area, polygon_iou


@dataclass(frozen=True)
class BevEnsembleConfig:
    match_iou: float = 0.30
    max_center_distance: float = 1.50
    preferred_geometry: str = "v20"
    mask_threshold: float = 0.50

    def validate(self) -> None:
        if not np.isfinite(self.match_iou) or not 0 < self.match_iou <= 1:
            raise ValueError("match_iou must be in (0,1]")
        if not np.isfinite(self.max_center_distance) or self.max_center_distance <= 0:
            raise ValueError("max_center_distance must be positive and finite")
        if self.preferred_geometry not in {"v19", "v20"}:
            raise ValueError("preferred_geometry must be v19 or v20")
        if not np.isfinite(self.mask_threshold) or not 0 <= self.mask_threshold <= 1:
            raise ValueError("mask_threshold must be in [0,1]")


def _validate(detections: Sequence[Mapping[str, Any]]) -> list[np.ndarray]:
    polygons = []
    for detection in detections:
        verts = np.asarray(detection["verts"], dtype=np.float64)
        score = float(detection["score"])
        center = np.array([detection["cx"], detection["cy"]], dtype=float)
        if verts.shape != (4, 2) or not np.isfinite(verts).all() or polygon_area(verts) <= 0:
            raise ValueError("detections must have finite, nondegenerate four-vertex OBBs")
        if not np.isfinite(center).all() or not np.isfinite(score) or not 0 <= score <= 1:
            raise ValueError("centers must be finite and model scores must be in [0,1]")
        polygons.append(verts)
    return polygons


def fuse_bev_detections(
    v19: Sequence[Mapping[str, Any]],
    v20: Sequence[Mapping[str, Any]],
    config: BevEnsembleConfig | None = None,
) -> list[dict[str, Any]]:
    """Fuse verified model lists without dropping unmatched candidates.

    Match equal classes at rotated IoU >= 0.30 and center distance <= 1.50 m.
    Assignment maximizes pair count first, then total IoU, and uses each OBB
    once. Strong boxes keep the preferred model geometry (v20 by default),
    avoiding distortions from averaging nearby boxes or periodic angles.

    Strong score = 0.5 + 0.5 * mean(source scores); weak score = 0.5 * score.
    These ranking ranges express model votes, not statistical probabilities.
    Original scores/IDs are retained for independent review and calibration.
    """
    cfg = config or BevEnsembleConfig()
    cfg.validate()
    a, b = _validate(v19), _validate(v20)
    n, m = len(a), len(b)
    matched = {}
    overlaps = np.zeros((n, m), dtype=float)
    if n and m:
        eligible = np.zeros((n, m), dtype=bool)
        for i, left in enumerate(v19):
            for j, right in enumerate(v20):
                if left.get("class_id", 0) != right.get("class_id", 0):
                    continue
                distance = np.hypot(left["cx"] - right["cx"], left["cy"] - right["cy"])
                if distance > cfg.max_center_distance:
                    continue
                overlaps[i, j] = polygon_iou(a[i], b[j])
                eligible[i, j] = overlaps[i, j] >= cfg.match_iou
        # Dummy rows/columns let every unmatched detection remain unmatched.
        # A pair-count bonus dominates any possible aggregate IoU change.
        utility = np.zeros((n + m, n + m), dtype=float)
        utility[:n, :m] = np.where(eligible, n + m + 1 + overlaps, -1e6)
        rows, cols = linear_sum_assignment(-utility)
        matched = {int(i): int(j) for i, j in zip(rows, cols)
                   if i < n and j < m and eligible[i, j]}
    used20 = set(matched.values())
    fused = []

    def emit(left, right, i, j):
        both = left is not None and right is not None
        model = cfg.preferred_geometry if both else ("v19" if left is not None else "v20")
        original = left if model == "v19" else right
        result = deepcopy(dict(original))
        scores = {name: float(value["score"]) for name, value in (("v19", left), ("v20", right))
                  if value is not None}
        ids = {name: value.get("original_id", value.get("id", index + 1))
               for name, value, index in (("v19", left, i), ("v20", right, j)) if value is not None}
        score = float(np.mean(list(scores.values())))
        result.update(score=(0.5 + 0.5 * score if both else 0.5 * score),
                      confidence_tier="strong" if both else "weak", model_support=2 if both else 1,
                      source_scores=scores, source_ids=ids, geometry_model=model,
                      match_iou=float(overlaps[i, j]) if both else None,
                      score_kind="uncalibrated_consensus_rank")
        fused.append(result)

    for i, left in enumerate(v19):
        j = matched.get(i)
        emit(left, v20[j] if j is not None else None, i, j)
    for j, right in enumerate(v20):
        if j not in used20:
            emit(None, right, None, j)
    fused.sort(key=lambda d: (-d["model_support"], -d["score"], d["cx"], d["cy"]))
    for index, detection in enumerate(fused, 1):
        detection["ensemble_id"] = index
    return fused


@dataclass(frozen=True)
class BevEnsemblePrediction:
    detections: list[dict[str, Any]]
    heatmap: np.ndarray
    segmentation: np.ndarray
    segmentation_support: np.ndarray
    source_predictions: dict[str, Any]


class BevEnsemblePredictor:
    """Run v19 and v20 together, each with its own checkpoint normalization.

    Supply raw canonical channels, in the shared checkpoint channel order.
    A detection_filter(model_name, detection) can apply observed-point review
    before consensus. Source predictions are preserved even when rejected.
    """

    def __init__(self, v19_weights="v19", v20_weights="v20", *, device="auto",
                 config: BevEnsembleConfig | None = None):
        from .predict import BevPredictor

        self.config = config or BevEnsembleConfig()
        self.config.validate()
        self.predictors = {"v19": BevPredictor(v19_weights, device=device),
                           "v20": BevPredictor(v20_weights, device=device)}
        first, second = self.predictors.values()
        if first.channel_names != second.channel_names or first.channel_count != second.channel_count:
            raise ValueError("ensemble checkpoints require the same ordered channel schema")
        if first.cell != second.cell or first.cell is None:
            raise ValueError("ensemble checkpoints require the same recorded cell size")
        self.channel_names, self.cell = first.channel_names, first.cell

    def predict(self, channels: np.ndarray, *,
                detection_filter: Callable[[str, Mapping[str, Any]], bool] | None = None,
                **options) -> BevEnsemblePrediction:
        if options.pop("normalized", False):
            raise ValueError("ensemble inference requires raw channels for each model's normalization")
        predictions = {name: predictor.predict(channels, **options)
                       for name, predictor in self.predictors.items()}
        left, right = predictions.values()
        if left.segmentation.shape != right.segmentation.shape or left.heatmap.shape != right.heatmap.shape:
            raise ValueError("ensemble model output grids must match")
        verified = {}
        for name, prediction in predictions.items():
            verified[name] = [dict(d, original_id=i) for i, d in enumerate(prediction.detections, 1)
                              if detection_filter is None or detection_filter(name, d)]
        detections = fuse_bev_detections(verified["v19"], verified["v20"], self.config)
        support = ((left.segmentation >= self.config.mask_threshold).astype(np.uint8) +
                   (right.segmentation >= self.config.mask_threshold).astype(np.uint8))
        return BevEnsemblePrediction(detections, (left.heatmap + right.heatmap) * 0.5,
                                     (left.segmentation + right.segmentation) * 0.5,
                                     support, predictions)
