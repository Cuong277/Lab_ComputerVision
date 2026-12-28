"""Xuất trang HTML độc lập (ảnh nhúng base64) so sánh trước/sau."""
import base64
import html
from pathlib import Path

import cv2
import numpy as np


def _data_uri(img: np.ndarray) -> str:
    ok, buf = cv2.imencode(".png", img)
    if not ok:
        raise ValueError("Không mã hóa được ảnh")
    return "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


def _figure(title: str, img: np.ndarray) -> str:
    t = html.escape(title)
    return f'<figure><img src="{_data_uri(img)}" alt="{t}"><figcaption>{t}</figcaption></figure>'


def render(path: str | Path, before: np.ndarray,
           results: list[tuple[str, np.ndarray]], title: str = "Lab 1") -> Path:
    rows = "".join(
        f"<section>{_figure('Trước', before)}{_figure(name, img)}</section>"
        for name, img in results
    )
    page = (
        '<!doctype html><html lang="vi"><meta charset="utf-8">'
        f"<title>{html.escape(title)}</title>"
        "<style>body{font-family:sans-serif;max-width:960px;margin:auto;padding:16px}"
        "section{display:grid;grid-template-columns:1fr 1fr;gap:12px}"
        "img{max-width:100%}figure{margin:8px 0}</style>"
        f"<h1>{html.escape(title)}</h1>{rows}</html>"
    )
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(page, encoding="utf-8")
    return path
