"""Lưu kết quả vào thư mục của từng lần chạy."""
import json
from datetime import datetime
from pathlib import Path

import numpy as np

from .processing.pixels import write_image


def create_run_dir(output_root: str | Path) -> Path:
    run_dir = Path(output_root) / f"run_{datetime.now():%Y%m%d_%H%M%S_%f}"
    run_dir.mkdir(parents=True, exist_ok=False)
    return run_dir


def save_images(run_dir: Path, images: dict[str, np.ndarray]) -> list[Path]:
    """Khóa là tên file; thiếu đuôi thì lưu .png."""
    return [
        write_image(run_dir / (name if Path(name).suffix else f"{name}.png"), img)
        for name, img in images.items()
    ]


def save_report(run_dir: Path, report: dict) -> Path:
    path = run_dir / "report.json"
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return path
