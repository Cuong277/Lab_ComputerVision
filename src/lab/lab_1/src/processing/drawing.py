"""Vẽ hình và chèn chữ. Mọi hàm đều trả về bản sao."""
import cv2
import numpy as np

Point = tuple[int, int]
Color = tuple[int, int, int]  # BGR


def draw_line(canvas: np.ndarray, pt1: Point, pt2: Point,
              color: Color = (0, 0, 255), thickness: int = 2) -> np.ndarray:
    return cv2.line(canvas.copy(), pt1, pt2, color, thickness, cv2.LINE_AA)


def draw_circle(canvas: np.ndarray, center: Point, radius: int,
                color: Color = (0, 255, 0), thickness: int = 2) -> np.ndarray:
    return cv2.circle(canvas.copy(), center, radius, color, thickness, cv2.LINE_AA)


def draw_rectangle(canvas: np.ndarray, pt1: Point, pt2: Point,
                   color: Color = (255, 0, 0), thickness: int = 2) -> np.ndarray:
    return cv2.rectangle(canvas.copy(), pt1, pt2, color, thickness, cv2.LINE_AA)


def annotate(canvas: np.ndarray, text: str, org: Point = (10, 30),
             font_scale: float = 0.8, color: Color = (255, 255, 255),
             outline: Color = (0, 0, 0), thickness: int = 2) -> np.ndarray:
    """Chèn chữ có viền (chỉ ASCII). org là góc trái dưới của chữ."""
    out = canvas.copy()
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(out, text, org, font, font_scale, outline, thickness + 3, cv2.LINE_AA)
    cv2.putText(out, text, org, font, font_scale, color, thickness, cv2.LINE_AA)
    return out
