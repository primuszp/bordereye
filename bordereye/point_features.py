"""Fast, source-independent point-cloud object features."""
from __future__ import annotations

import numpy as np

from .geometry import hull_area_2d, oriented_bounding_box_2d

BASE_FEATURE_NAMES = (
    "n_points", "L_xy", "W_xy", "H", "horiz_area", "horiz_rect", "horiz_elong",
    "vert_area", "vert_rect", "vert_elong", "point_density", "intensity_mean",
    "intensity_std", "pca_ratio_maj_mid", "pca_ratio_mid_min", "pca_explained_variance",
)
DERIVED_FEATURE_NAMES = (
    "volume", "footprint", "ratio_LH", "ratio_WH", "ratio_LW", "compactness",
    "intensity_cv", "rect_diff", "elong_diff",
)
ALL_FEATURE_NAMES = BASE_FEATURE_NAMES + DERIVED_FEATURE_NAMES
STAGE1_FEATURES = ("horiz_area", "horiz_rect", "horiz_elong", "H", "vert_area")


def compute_derived_features(base: dict[str, float]) -> dict[str, float]:
    """Compute the legacy OmniEye ratios from base geometric features."""
    length, width, height = base["L_xy"], base["W_xy"], base["H"]
    footprint = length * width
    volume = footprint * height
    intensity_mean = base.get("intensity_mean", 0.0)
    return {
        "volume": volume,
        "footprint": footprint,
        "ratio_LH": length / height if height > 0 else np.nan,
        "ratio_WH": width / height if height > 0 else np.nan,
        "ratio_LW": length / width if width > 0 else np.nan,
        "compactness": base["n_points"] / volume if volume > 0 else np.nan,
        "intensity_cv": base.get("intensity_std", 0.0) / intensity_mean if intensity_mean > 0 else np.nan,
        "rect_diff": base["horiz_rect"] - base["vert_rect"],
        "elong_diff": base["horiz_elong"] - base["vert_elong"],
    }


def extract_point_features(
    points: np.ndarray,
    intensity: np.ndarray | None = None,
) -> dict[str, float]:
    """Return all 25 geometric/statistical features in one call.

    The function is vectorised and independent of dataset adapters.  Height is
    relative within the object, so absolute map elevation does not affect the
    result.  ``intensity`` is optional; absent intensity produces zeros.
    """
    pts = np.asarray(points, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] < 3 or len(pts) < 3:
        raise ValueError("points must contain at least three Nx3+ rows")
    xyz = pts[:, :3]
    if not np.isfinite(xyz).all():
        raise ValueError("points contain non-finite XYZ values")

    obb = oriented_bounding_box_2d(xyz[:, :2])
    angle = np.deg2rad(obb.rotation_deg)
    along = (xyz[:, 0] - obb.center[0]) * np.cos(angle) + (xyz[:, 1] - obb.center[1]) * np.sin(angle)
    vertical = np.column_stack((along, xyz[:, 2]))
    vertical_obb = oriented_bounding_box_2d(vertical)

    horizontal_hull_area = hull_area_2d(xyz[:, :2])
    vertical_hull_area = hull_area_2d(vertical)
    height = float(np.ptp(xyz[:, 2]))
    footprint = max(obb.area, 1e-12)
    volume = max(footprint * max(height, 1e-12), 1e-12)

    centered = xyz - xyz.mean(axis=0)
    eigenvalues = np.linalg.eigvalsh(centered.T @ centered / max(len(xyz) - 1, 1))[::-1]
    eigenvalues = np.maximum(eigenvalues, 0.0)
    major, middle, minor = eigenvalues
    total_variance = float(eigenvalues.sum())

    if intensity is None:
        intensity_mean = intensity_std = 0.0
    else:
        values = np.asarray(intensity, dtype=np.float64)
        if values.shape != (len(xyz),):
            raise ValueError("intensity must have one value per point")
        intensity_mean, intensity_std = float(values.mean()), float(values.std())

    base = {
        "n_points": float(len(xyz)), "L_xy": obb.length, "W_xy": obb.width, "H": height,
        "horiz_area": horizontal_hull_area,
        "horiz_rect": horizontal_hull_area / footprint,
        "horiz_elong": obb.width / obb.length if obb.length > 0 else 0.0,
        "vert_area": vertical_hull_area,
        "vert_rect": vertical_hull_area / max(vertical_obb.area, 1e-12),
        "vert_elong": vertical_obb.width / vertical_obb.length if vertical_obb.length > 0 else 0.0,
        "point_density": len(xyz) / volume,
        "intensity_mean": intensity_mean, "intensity_std": intensity_std,
        "pca_ratio_maj_mid": major / middle if middle > 0 else np.nan,
        "pca_ratio_mid_min": middle / minor if minor > 0 else np.nan,
        "pca_explained_variance": major / total_variance if total_variance > 0 else np.nan,
    }
    return {**base, **compute_derived_features(base)}
