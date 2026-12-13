import numpy as np
import pytest
from bordereye.ml.bev.benchmark.label_audit import read_raw_labels


def test_raw_labels_preserve_official_axes(tmp_path):
    path = tmp_path / '000001.txt'
    path.write_text('Tent 1 2 3 1 2 4 0.5\n')
    boxes, labels = read_raw_labels(path)
    np.testing.assert_array_equal(boxes, [[1, 2, 3, 1, 2, 4, .5]])
    assert len(labels) == 1


def test_unknown_class_not_silently_dropped(tmp_path):
    path = tmp_path / '000001.txt'
    path.write_text('Unknown 1 2 3 1 2 4 0.5\n')
    with pytest.raises(ValueError):
        read_raw_labels(path)
