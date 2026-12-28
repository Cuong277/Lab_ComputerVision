import numpy as np
import pytest

from lab.lab_1.src.processing import pixels


@pytest.fixture
def img():
    return pixels.create_sample_image(64, 48)


def test_bgr_rgb_roundtrip(img):
    assert np.array_equal(pixels.bgr_to_rgb(img)[..., 0], img[..., 2])
    assert np.array_equal(pixels.rgb_to_bgr(pixels.bgr_to_rgb(img)), img)


def test_color_spaces(img):
    assert pixels.to_gray(img).shape == (48, 64)
    assert pixels.to_hsv(img).shape == img.shape
    assert pixels.to_lab(img).shape == img.shape


@pytest.mark.parametrize("name", ["a.png", "a.bmp", "ảnh có dấu.png"])
def test_write_read_lossless(img, tmp_path, name):
    path = pixels.write_image(tmp_path / name, img)
    assert np.array_equal(pixels.read_image(path), img)


def test_read_errors(tmp_path):
    with pytest.raises(FileNotFoundError):
        pixels.read_image(tmp_path / "missing.png")
    bad = tmp_path / "bad.png"
    bad.write_bytes(b"")
    with pytest.raises(ValueError):
        pixels.read_image(bad)


def test_stats_crop_pad(img):
    assert set(pixels.channel_stats(img)) == {"B", "G", "R"}
    assert pixels.crop(img, 0, 0, 10, 20).shape == (20, 10, 3)
    assert pixels.pad(img, 5).shape == (58, 74, 3)
    with pytest.raises(ValueError):
        pixels.crop(img, 0, 0, 100, 10)
