"""Resize, xoay, lật."""
import cv2
import numpy as np


def _interp(scale: float) -> int:
    return cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR


def resize_by_scale(img: np.ndarray, scale: float) -> np.ndarray:
    if scale <= 0:
        raise ValueError("scale phải > 0")
    h, w = img.shape[:2]
    size = (max(1, round(w * scale)), max(1, round(h * scale)))
    return cv2.resize(img, size, interpolation=_interp(scale))


def resize_keep_ratio(img: np.ndarray, max_side: int) -> np.ndarray:
    """Đưa cạnh dài về max_side, không làm méo ảnh."""
    if max_side <= 0:
        raise ValueError("max_side phải > 0")
    return resize_by_scale(img, max_side / max(img.shape[:2]))


def resize_fixed(img: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """Resize về đúng (rộng, cao); có thể làm méo ảnh."""
    scale = size[0] / img.shape[1]
    return cv2.resize(img, size, interpolation=_interp(scale))


def rotate(img: np.ndarray, angle: float) -> np.ndarray:
    """Xoay ngược chiều kim đồng hồ (độ), nới khung để không mất góc."""
    h, w = img.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    cos, sin = abs(m[0, 0]), abs(m[0, 1])
    nw, nh = int(round(h * sin + w * cos)), int(round(h * cos + w * sin))
    m[0, 2] += (nw - w) / 2
    m[1, 2] += (nh - h) / 2
    return cv2.warpAffine(img, m, (nw, nh))


def flip(img: np.ndarray, direction: str = "horizontal") -> np.ndarray:
    codes = {"horizontal": 1, "vertical": 0, "both": -1}
    if direction not in codes:
        raise ValueError(f"direction phải thuộc {list(codes)}")
    return cv2.flip(img, codes[direction])
