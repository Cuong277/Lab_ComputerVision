import numpy as np
import pytest

from lab.lab_1.src.processing import geometry

IMG = np.arange(100 * 200 * 3, dtype=np.uint8).reshape(100, 200, 3)


def test_resize():
    assert geometry.resize_keep_ratio(IMG, 50).shape == (25, 50, 3)
    assert geometry.resize_by_scale(IMG, 2).shape == (200, 400, 3)
    assert geometry.resize_fixed(IMG, (40, 30)).shape == (30, 40, 3)


def test_rotate_flip():
    assert geometry.rotate(IMG, 90).shape == (200, 100, 3)
    assert np.array_equal(geometry.flip(geometry.flip(IMG)), IMG)


def test_invalid():
    with pytest.raises(ValueError):
        geometry.resize_by_scale(IMG, 0)
    with pytest.raises(ValueError):
        geometry.flip(IMG, "diagonal")
