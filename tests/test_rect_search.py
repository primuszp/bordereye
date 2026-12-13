from __future__ import annotations

import numpy as np

from bordereye.geometry import polygon_iou
from bordereye.rect_search import (
    RectDetection,
    RectSearchConfig,
    _grow,
    _refine_rectangles_from_raw_points,
    _resolve_overlaps_by_repartition,
    nms_rectangles,
    search_points,
)


def test_grow_accounts_for_axis_aligned_cell_footprint() -> None:
    cfg = RectSearchConfig(cell_size=0.25, refine_pct=100.0)
    xy = np.array([[0.125, 0.125], [0.375, 0.125], [0.125, 0.375], [0.375, 0.375]])
    _, _, length, width, _ = _grow(0.25, 0.25, 0.0, xy, cfg)
    assert np.isclose(length, 0.5)
    assert np.isclose(width, 0.5)


def test_grow_accounts_for_rotated_cell_projection() -> None:
    cfg = RectSearchConfig(cell_size=0.25, refine_pct=100.0)
    theta = np.deg2rad(45.0)
    xy = np.array([[0.0, 0.0]])
    _, _, length, width, _ = _grow(0.0, 0.0, theta, xy, cfg)
    expected = cfg.cell_size * np.sqrt(2.0)
    assert np.isclose(length, expected)
    assert np.isclose(width, expected)


def test_grow_handles_asymmetric_returns_without_shrinking() -> None:
    cfg = RectSearchConfig(cell_size=.25, refine_pct=98)
    xy = np.column_stack((np.linspace(-2.0, 2.0, 100), np.zeros(100)))
    cx, _, length, _, _ = _grow(0.8, 0.0, 0.0, xy, cfg)
    assert abs(cx) < .1
    assert length > 4.0


def test_raw_point_refine_recovers_geometry_independent_of_cell_size() -> None:
    rng = np.random.default_rng(5)
    xyz = np.column_stack((rng.uniform(-2.2, 2.2, 1000), rng.uniform(-.95, .95, 1000),
                           np.ones(1000)))
    d = RectDetection((0, 0), 4, 1.6, 0, 1, 1, 0, 1, 10, 10, 1, 1, 0,
                      np.array([[-2,-.8],[2,-.8],[2,.8],[-2,.8]], float))
    a = _refine_rectangles_from_raw_points(xyz, [d], RectSearchConfig(cell_size=.2))[0]
    b = _refine_rectangles_from_raw_points(xyz, [d], RectSearchConfig(cell_size=.5))[0]
    assert np.isclose(a.length, b.length)
    assert np.isclose(a.width, b.width)
    assert a.length > d.length and a.width > d.width


def test_physical_nms_removes_strong_overlap() -> None:
    a = RectDetection((0,0),4,2,0,1,1,0,1,10,10,1,1,0,
                      np.array([[-2,-1],[2,-1],[2,1],[-2,1]],float))
    b = RectDetection((.5,0),4,2,0,.8,1,0,1,10,10,1,1,0,
                      np.array([[-1.5,-1],[2.5,-1],[2.5,1],[-1.5,1]],float))
    assert polygon_iou(a.vertices, b.vertices) > .25
    assert len(nms_rectangles([a,b], .25)) == 1


def test_low_rectangularity_blob_can_split_into_two_boxes() -> None:
    """Two vehicles touching at an angle form a non-rectangular merged blob.

    The split function must recognise that two car-sized OBBs explain the
    point cloud better than a single merged detection and return two detections.
    The raw split quality (before the MDL model-cost penalty) must win over the
    merged quality — the penalty should not be counted twice.
    """
    rng = np.random.default_rng(1)
    # Car 1: along X, roughly [-4.5, 0.5] x [-0.9, 0.9]
    c1 = np.column_stack((rng.uniform(-4.5, 0.5, 200), rng.uniform(-0.9, 0.9, 200), np.ones(200)))
    # Car 2: at ~145 degrees — touching car 1 at its right end
    angle = np.deg2rad(float(rng.uniform(60, 150)))
    c2_l = rng.uniform(-2.0, 2.0, 200)
    c2_w = rng.uniform(-0.85, 0.85, 200)
    c2 = np.column_stack((
        c2_l * np.cos(angle) - c2_w * np.sin(angle) + 0.5,
        c2_l * np.sin(angle) + c2_w * np.cos(angle),
        np.ones(200),
    ))
    pts = np.vstack((c1, c2))
    dets = search_points(pts)
    assert len(dets) == 2, (
        f"Expected 2 vehicle detections for two touching cars, got {len(dets)}: "
        + ", ".join(f"L={d.length:.2f} W={d.width:.2f}" for d in dets)
    )


def test_overlap_repartition_reduces_iou() -> None:
    rng=np.random.default_rng(7)
    p1=np.column_stack((rng.uniform(-2,2,200),rng.uniform(-.8,.8,200),np.ones(200)))
    p2=np.column_stack((rng.uniform(1.0,5,200),rng.uniform(-.2,1.4,200),np.ones(200)))
    xyz=np.vstack((p1,p2))
    a=RectDetection((0,0),4,2,0,1,1,0,1,10,200,1,1,0,np.array([[-2,-1],[2,-1],[2,1],[-2,1]],float))
    b=RectDetection((1.5,.4),4,2,0,1,1,0,1,10,200,1,1,0,np.array([[-.5,-.6],[3.5,-.6],[3.5,1.4],[-.5,1.4]],float))
    before=polygon_iou(a.vertices,b.vertices)
    out=_resolve_overlaps_by_repartition(xyz,[a,b],RectSearchConfig(max_wid=4))
    assert polygon_iou(out[0].vertices,out[1].vertices) < before
