"""Đọc/ghi ảnh, chuyển không gian màu, thống kê, crop và pad."""
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


def read_image(path: str | Path) -> np.ndarray:
    """Đọc ảnh BGR. Hỗ trợ đường dẫn có dấu trên Windows."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Không tìm thấy ảnh: {path}")
    data = np.fromfile(path, dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
    if img is None:
        raise ValueError(f"Không giải mã được ảnh: {path}")
    return img


def write_image(path: str | Path, img: np.ndarray) -> Path:
    """Ghi ảnh, định dạng theo đuôi file (.png, .jpg, .bmp, .webp...)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(path.suffix, img)
    if not ok:
        raise ValueError(f"Không mã hóa được ảnh: {path}")
    buf.tofile(path)
    return path


def bgr_to_rgb(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def rgb_to_bgr(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img, cv2.COLOR_RGB2BGR)


def to_gray(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def to_hsv(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img, cv2.COLOR_BGR2HSV)


def to_lab(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img, cv2.COLOR_BGR2LAB)


def to_pil(img: np.ndarray) -> Image.Image:
    """Ảnh OpenCV (BGR hoặc xám) -> ảnh Pillow."""
    return Image.fromarray(img if img.ndim == 2 else bgr_to_rgb(img))


def channel_stats(img: np.ndarray) -> dict[str, dict[str, float]]:
    """min / max / mean / std của từng kênh."""
    names = ["gray"] if img.ndim == 2 else ["B", "G", "R"]
    planes = [img] if img.ndim == 2 else list(cv2.split(img))
    return {
        n: {"min": float(c.min()), "max": float(c.max()),
            "mean": float(c.mean()), "std": float(c.std())}
        for n, c in zip(names, planes)
    }


def crop(img: np.ndarray, x1: int, y1: int, x2: int, y2: int) -> np.ndarray:
    """Cắt vùng [x1, x2) x [y1, y2). Trả về bản sao."""
    h, w = img.shape[:2]
    if not (0 <= x1 < x2 <= w and 0 <= y1 < y2 <= h):
        raise ValueError(f"Vùng cắt không hợp lệ cho ảnh {w}x{h}: {(x1, y1, x2, y2)}")
    return img[y1:y2, x1:x2].copy()


def pad(img: np.ndarray, size: int, color: tuple[int, int, int] = (0, 0, 0)) -> np.ndarray:
    """Thêm viền đều 4 phía."""
    if size < 0:
        raise ValueError("size phải >= 0")
    return cv2.copyMakeBorder(img, size, size, size, size,
                              cv2.BORDER_CONSTANT, value=color)


def create_sample_image(width: int = 640, height: int = 480) -> np.ndarray:
    """Ảnh mẫu tổng hợp để chạy thử khi chưa có ảnh thật."""
    x = np.tile(np.linspace(0, 255, width), (height, 1))
    y = np.tile(np.linspace(0, 255, height)[:, None], (1, width))
    img = np.dstack([x, y, 255 - x]).astype(np.uint8)
    cv2.circle(img, (width // 3, height // 2), height // 5, (0, 220, 255), -1)
    cv2.rectangle(img, (width * 3 // 5, height // 3),
                  (width * 4 // 5, height * 2 // 3), (60, 180, 60), -1)
    return img
