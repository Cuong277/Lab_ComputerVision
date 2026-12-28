import numpy as np
import pytest

from lab.lab_1.src.processing import drawing


@pytest.mark.parametrize("fn", [
    lambda c: drawing.draw_line(c, (0, 0), (90, 50)),
    lambda c: drawing.draw_circle(c, (50, 30), 20),
    lambda c: drawing.draw_rectangle(c, (5, 5), (60, 40)),
    lambda c: drawing.annotate(c, text="Hi"),
])
def test_does_not_mutate_input(fn):
    canvas = np.zeros((60, 100, 3), np.uint8)
    out = fn(canvas)
    assert not canvas.any()
    assert out.any() and out.shape == canvas.shape
