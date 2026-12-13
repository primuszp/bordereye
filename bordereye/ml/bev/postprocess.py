"""Auditable geometry and observed-cloud checks for BEV vehicle candidates.

Limits are detection tolerances, not an assessment of legal roadworthiness.
Use all non-ground returns when supplying HAG; clipping at vehicle height
would hide the vegetation that this verification is intended to detect.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping

import numpy as np

from bordereye.candidates import VehicleGeometryLimits
from bordereye.geometry import oriented_bounding_box_2d


@dataclass(frozen=True)
class VehiclePostprocessConfig:
    limits: VehicleGeometryLimits = field(default_factory=lambda: VehicleGeometryLimits(
        min_length=1.8, max_length=24.5, min_width=1.0, max_width=3.0,
        min_height=0.65, max_height=4.4, min_points=30,
    ))
    minimum_seg_support: float = 0.12
    maximum_high_fraction: float = 0.50
    minimum_low_coverage: float = 0.20
    minimum_canopy_low_coverage: float = 0.35
    minimum_sparse_seg_support: float = 0.25
    minimum_unresolved_canopy_support: float = 0.50
    minimum_canopy_aspect: float = 1.50
    evidence_cell: float = 0.20
    minimum_low_points: int = 30

    def validate(self) -> None:
        self.limits.validate()
        if any(not 0 <= value <= 1 for value in (
            self.minimum_seg_support, self.maximum_high_fraction,
            self.minimum_low_coverage, self.minimum_canopy_low_coverage,
            self.minimum_sparse_seg_support, self.minimum_unresolved_canopy_support,
        )):
            raise ValueError('support and fraction thresholds must be in [0,1]')
        if self.minimum_low_points <= 0:
            raise ValueError('minimum_low_points must be positive')
        if not np.isfinite(self.evidence_cell) or self.evidence_cell <= 0:
            raise ValueError('evidence_cell must be positive and finite')
        if not np.isfinite(self.minimum_canopy_aspect) or self.minimum_canopy_aspect < 1:
            raise ValueError('minimum_canopy_aspect must be finite and at least one')


@dataclass(frozen=True)
class VehicleCandidateReview:
    accepted: bool
    reasons: tuple[str, ...]
    measurements: dict[str, float | int | None]


def review_vehicle_detection(
    detection: Mapping[str, Any],
    points: np.ndarray,
    hag: np.ndarray,
    config: VehiclePostprocessConfig | None = None,
) -> VehicleCandidateReview:
    """Review one OBB using independently selected XYZ and terrain-relative Z.

    XYZ/HAG must contain *only* the points inside the candidate OBB. A roof
    height is HAG, not max(Z)-min(Z): aerial scans may see only the roof.
    Measured XY spans are diagnostic, because partial returns underestimate
    the true dimensions. High canopy above a supported low object is retained
    and flagged, rather than automatically deleting an occluded vehicle.
    """
    cfg = config or VehiclePostprocessConfig()
    cfg.validate()
    xyz = np.asarray(points, dtype=np.float64)
    heights = np.asarray(hag, dtype=np.float64)
    if xyz.ndim != 2 or xyz.shape[1] != 3 or heights.shape != (len(xyz),):
        raise ValueError('points must be Nx3 and hag must have N values')
    finite = np.isfinite(xyz).all(axis=1) & np.isfinite(heights)
    xyz, heights = xyz[finite], heights[finite]
    off = heights >= 0.25
    xyz, heights = xyz[off], heights[off]
    lim = cfg.limits
    reasons = []
    dims = np.array([detection.get('L', np.nan), detection.get('W', np.nan),
                     detection.get('height', np.nan)], dtype=float)
    if not np.isfinite(dims).all():
        reasons.append('nonfinite_model_dimensions')
    else:
        length, width = max(dims[:2]), min(dims[:2])
        for name, value, lo, hi in [('length', length, lim.min_length, lim.max_length),
                                    ('width', width, lim.min_width, lim.max_width),
                                    ('height', dims[2], lim.min_height, lim.max_height)]:
            if not lo <= value <= hi:
                reasons.append('model_'+name+'_outside_limits')
    support = float(detection.get('seg_obb_support', np.nan))
    if not np.isfinite(support) or not 0 <= support <= 1:
        reasons.append('missing_or_invalid_segmentation_support')
    elif support < cfg.minimum_seg_support:
        reasons.append('weak_segmentation_support')
    measurements: dict[str, float | int | None] = {'off_ground_points':len(heights),
        'low_points':0, 'hag_p05':None, 'hag_p50':None, 'hag_p95':None,
        'fraction_above_height_limit':None, 'observed_low_length':None,
        'observed_low_width':None, 'low_hag_p95':None, 'low_coverage':0.0}
    if len(heights) < lim.min_points:
        reasons.append('insufficient_observed_points')
    if len(heights):
        q=np.percentile(heights,[5,50,95])
        high_fraction=float(np.mean(heights > lim.max_height))
        low=(heights >= lim.min_height) & (heights <= lim.max_height)
        low_count=int(low.sum())
        measurements.update(hag_p05=float(q[0]),hag_p50=float(q[1]),hag_p95=float(q[2]),
                            fraction_above_height_limit=high_fraction,low_points=low_count)
        if low_count < cfg.minimum_low_points:
            reasons.append('insufficient_vehicle_height_points')
        if low_count >= 3:
            obb=oriented_bounding_box_2d(xyz[low,:2])
            coords=np.floor((xyz[low,:2]-xyz[low,:2].min(axis=0))/cfg.evidence_cell)
            footprint_cells=len(np.unique(coords,axis=0))
            model_area=float(dims[0]*dims[1])
            coverage=min(1.0,footprint_cells*cfg.evidence_cell**2/model_area) if model_area > 0 else 0.0
            measurements.update(observed_low_length=float(obb.length),observed_low_width=float(obb.width),
                                low_hag_p95=float(np.percentile(heights[low],95)),low_coverage=float(coverage))
            if coverage < cfg.minimum_low_coverage and support < cfg.minimum_sparse_seg_support:
                reasons.append('sparse_low_footprint_without_strong_segmentation')
            # A real car can have a weak model score under foliage. Preserve
            # its coherent low footprint rather than rejecting all high q95s.
            weak_low_shape=(coverage < cfg.minimum_canopy_low_coverage or
                            obb.length < lim.min_length or obb.width < lim.min_width or
                            obb.length / max(obb.width,1e-9) < cfg.minimum_canopy_aspect)
            if high_fraction > cfg.maximum_high_fraction and weak_low_shape and support < cfg.minimum_unresolved_canopy_support:
                reasons.append('dominant_high_structure_without_coherent_low_object')
    return VehicleCandidateReview(not reasons,tuple(reasons),measurements)
