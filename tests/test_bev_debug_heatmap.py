import torch

from bordereye.ml.bev.training.reporting import _debug_heatmap
from bordereye.ml.bev.core.consistency import decode_topk_boxes


def test_multiclass_debug_peaks_match_decoder():
    logits = torch.full((1, 3, 9, 9), -20.)
    logits[0, 0, 1, 1] = 1.
    logits[0, 2, 6, 6] = 3.
    logits[0, 2, 6, 5] = 2.  # adjacent shoulder must not consume another box
    merged, peaks = _debug_heatmap(logits)
    assert merged[0, 0, 6, 6] == 3
    assert peaks[0, 0, 6, 5] == -80
    reg = torch.zeros((1, 8, 9, 9))
    cx, cy, *_, score = decode_topk_boxes(peaks, reg, .1, 1, topk=2)
    ids = torch.sigmoid(peaks).flatten(1).topk(2, dim=1).indices
    torch.testing.assert_close(cx, (ids % 9).float())
    torch.testing.assert_close(cy, (ids // 9).float())
    assert (score > .08).sum() == 2


def test_single_class_debug_remains_supported():
    logits = torch.randn(1, 1, 8, 8)
    merged, peaks = _debug_heatmap(logits)
    torch.testing.assert_close(merged, logits)
    assert peaks.shape == logits.shape
