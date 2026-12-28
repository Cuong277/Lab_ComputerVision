"""Đường dẫn của Lab 1."""
import os
from pathlib import Path

_HERE = Path(__file__).resolve()
LAB_DIR = _HERE.parents[1]  # .../src/lab/lab_1
ROOT = _HERE.parents[4]     # .../TOTAL_LAB&PRACTICE_COMPUTER_VISION

INPUT_FILE = ROOT / ".data" / "lab" / "lab1" / "computer_vision_image.png"
NOTEBOOK_FILE = LAB_DIR / "notebook" / "notebook_lab1.ipynb"
# Biến môi trường rỗng cũng dùng mặc định (tránh ghi nhầm vào thư mục hiện tại)
OUTPUT_ROOT = Path(os.environ.get("LAB1_OUTPUT_ROOT") or LAB_DIR / "output")
