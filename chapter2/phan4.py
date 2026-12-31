"""
Chương 2 - Xử lý ảnh và Thị giác máy tính
Phần Người 4 (branch: person-4):
  - II.3: Làm sắc nét (Sharpening) bằng các kernel thích hợp
  - III.2: Tự thiết kế kernel (Custom Kernels) tạo các hiệu ứng khác nhau

Cách chạy:
  python chapter2/phan4.py
  python chapter2/phan4.py anh.jpg
  python chapter2/phan4.py --image duong_dan_anh.jpg --no-show

Thư viện sử dụng: OpenCV, NumPy, Matplotlib (không dùng TensorFlow/Keras)
"""

import argparse
from pathlib import Path
from typing import Optional, Union

import cv2
import matplotlib.pyplot as plt
import numpy as np

# Thư mục chapter2/ chứa file phan4.py
BASE_DIR = Path(__file__).resolve().parent
DEFAULT_OUTPUT_DIR = BASE_DIR / "outputs_phan4"


def resolve_image_path(cli_path: Optional[Union[str, Path]] = None) -> Path:
    """Ưu tiên ảnh truyền qua tham số; nếu không có thì tự dò ảnh gốc chung trong repo."""
    if cli_path is not None and str(cli_path).strip() != "":
        return Path(cli_path)

    candidates = [
        BASE_DIR / "anh.jpg",                      # Kiểu mặc định của phan5.py (chapter2/anh.jpg)
        BASE_DIR.parent / "anh.jpg",               # Vị trí thực tế trên nhánh person-1 (gốc repo)
        BASE_DIR.parent / "images" / "sample.jpg", # Đường dẫn tạm trong phan3.py
        BASE_DIR / "input.jpg",
    ]
    for path in candidates:
        if path.exists():
            return path
    return BASE_DIR.parent / "anh.jpg"


def imread_unicode(path: Union[str, Path]) -> np.ndarray:
    """Đọc ảnh BGR bằng OpenCV an toàn với đường dẫn/tên file tiếng Việt."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Không tìm thấy ảnh '{path}'. "
            "Hãy chép ảnh gốc chung vào repo hoặc truyền đường dẫn ảnh khi chạy."
        )
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Không thể giải mã '{path}' thành ảnh hợp lệ.")
    return img


def imwrite_unicode(path: Union[str, Path], img: np.ndarray) -> None:
    """Lưu ảnh bằng OpenCV an toàn với đường dẫn/tên file tiếng Việt."""
    path = Path(path)
    ext = path.suffix or ".png"
    ok, buf = cv2.imencode(ext, img)
    if not ok:
        raise ValueError(f"Không thể mã hóa ảnh sang định dạng '{ext}'.")
    buf.tofile(str(path))


def apply_kernel(
    img: np.ndarray,
    kernel: np.ndarray,
    delta: float = 0.0,
    use_abs: bool = False,
    grayscale: bool = False,
) -> np.ndarray:
    """
    Áp dụng kernel lên ảnh bằng cv2.filter2D (tính ở float32 rồi cắt về [0, 255]).
    Lưu ý: cv2.filter2D thực hiện tương quan chéo (không lật kernel), nên giữ nguyên hướng thiết kế.
    """
    src = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if (grayscale and img.ndim == 3) else img
    result = cv2.filter2D(src, cv2.CV_32F, kernel.astype(np.float32), delta=float(delta))
    if use_abs:
        result = np.abs(result)
    return np.clip(result, 0, 255).astype(np.uint8)


# ==============================================================================
# II.3: LÀM SẮC NÉT (SHARPENING)
# ==============================================================================
def get_sharpen_kernels() -> dict:
    """Các kernel làm sắc nét chuẩn (tổng hệ số = 1 để giữ độ sáng trung bình)."""
    return {
        "4_neighbor": {
            "title": "Sharpen 4-láng giềng\n(tổng = 1)",
            "kernel": np.array(
                [
                    [0, -1, 0],
                    [-1, 5, -1],
                    [0, -1, 0],
                ],
                dtype=np.float32,
            ),
        },
        "8_neighbor": {
            "title": "Sharpen 8-láng giềng\n(tổng = 1, mạnh hơn)",
            "kernel": np.array(
                [
                    [-1, -1, -1],
                    [-1, 9, -1],
                    [-1, -1, -1],
                ],
                dtype=np.float32,
            ),
        },
        "high_boost_3x3": {
            "title": "High-Boost 3x3 (2I - G)\n(tổng = 1, ít nhiễu hơn)",
            "kernel": (
                np.array(
                    [
                        [-1, -2, -1],
                        [-2, 28, -2],
                        [-1, -2, -1],
                    ],
                    dtype=np.float32,
                )
                / 16.0
            ),
        },
    }


def unsharp_mask(
    img: np.ndarray,
    ksize: int = 5,
    sigma: float = 1.0,
    amount: float = 1.5,
) -> np.ndarray:
    """Làm sắc nét bằng Unsharp Masking: I_out = I + amount * (I - GaussianBlur(I))."""
    if ksize < 3 or ksize % 2 == 0:
        raise ValueError("ksize phải là số lẻ >= 3.")
    blurred = cv2.GaussianBlur(img, (ksize, ksize), sigma)
    result = cv2.addWeighted(
        img.astype(np.float32),
        1.0 + amount,
        blurred.astype(np.float32),
        -amount,
        0.0,
    )
    return np.clip(result, 0, 255).astype(np.uint8)


# ==============================================================================
# III.2: TỰ THIẾT KẾ KERNEL (CUSTOM KERNELS)
# ==============================================================================
def create_motion_blur_kernel(size: int = 9, direction: str = "horizontal") -> np.ndarray:
    """Tạo kernel làm mờ chuyển động theo hướng ngang, dọc hoặc chéo."""
    if size < 3 or size % 2 == 0:
        raise ValueError("size phải là số lẻ >= 3.")
    kernel = np.zeros((size, size), dtype=np.float32)
    if direction == "horizontal":
        kernel[size // 2, :] = 1.0 / size
    elif direction == "vertical":
        kernel[:, size // 2] = 1.0 / size
    elif direction == "diagonal":
        kernel = np.eye(size, dtype=np.float32) / size
    else:
        raise ValueError("direction chỉ nhận 'horizontal', 'vertical', hoặc 'diagonal'.")
    return kernel


def create_ghost_kernel(shift: int = 15, main_weight: float = 0.6) -> np.ndarray:
    """Tạo kernel hiệu ứng bóng ma (chồng ảnh dịch ngang)."""
    if shift < 1 or not (0.0 <= main_weight <= 1.0):
        raise ValueError("shift phải >= 1 và main_weight nằm trong [0, 1].")
    kernel = np.zeros((1, 2 * shift + 1), dtype=np.float32)
    kernel[0, shift] = main_weight
    kernel[0, 2 * shift] = 1.0 - main_weight
    return kernel


def get_custom_kernels() -> list:
    """Danh sách 7 kernel tự thiết kế với các hiệu ứng khác nhau."""
    return [
        {
            "id": "emboss_3d",
            "title": "Emboss 3D (Chạm nổi)\n(tổng = 0, delta = 128)",
            "kernel": np.array(
                [
                    [-2, -1, 0],
                    [-1, 0, 1],
                    [0, 1, 2],
                ],
                dtype=np.float32,
            ),
            "delta": 128.0,
            "use_abs": False,
            "grayscale": True,
        },
        {
            "id": "motion_blur_h",
            "title": "Motion Blur ngang 9x9\n(tổng = 1)",
            "kernel": create_motion_blur_kernel(9, "horizontal"),
            "delta": 0.0,
            "use_abs": False,
            "grayscale": False,
        },
        {
            "id": "motion_blur_diag",
            "title": "Motion Blur chéo 9x9\n(tổng = 1)",
            "kernel": create_motion_blur_kernel(9, "diagonal"),
            "delta": 0.0,
            "use_abs": False,
            "grayscale": False,
        },
        {
            "id": "diamond_blur_5x5",
            "title": "Làm mờ hình thoi 5x5\n(tổng = 1, chia 13)",
            "kernel": (
                np.array(
                    [
                        [0, 0, 1, 0, 0],
                        [0, 1, 1, 1, 0],
                        [1, 1, 1, 1, 1],
                        [0, 1, 1, 1, 0],
                        [0, 0, 1, 0, 0],
                    ],
                    dtype=np.float32,
                )
                / 13.0
            ),
            "delta": 0.0,
            "use_abs": False,
            "grayscale": False,
        },
        {
            "id": "edge_diag_45",
            "title": "Nét chéo 45°\n(tổng = 0, lấy |kết quả|)",
            "kernel": np.array(
                [
                    [-1, -1, 2],
                    [-1, 2, -1],
                    [2, -1, -1],
                ],
                dtype=np.float32,
            ),
            "delta": 0.0,
            "use_abs": True,
            "grayscale": True,
        },
        {
            "id": "ghost_horizontal",
            "title": "Bóng ma ngang (shift=15)\n(0.6 gốc + 0.4 dịch)",
            "kernel": create_ghost_kernel(shift=15, main_weight=0.6),
            "delta": 0.0,
            "use_abs": False,
            "grayscale": False,
        },
        {
            "id": "bright_sharpen",
            "title": "Sắc nét + Tăng sáng\n(tổng = 1.2 > 1)",
            "kernel": np.array(
                [
                    [0, -1, 0],
                    [-1, 5.2, -1],
                    [0, -1, 0],
                ],
                dtype=np.float32,
            ),
            "delta": 0.0,
            "use_abs": False,
            "grayscale": False,
        },
    ]


# ==============================================================================
# HIỂN THỊ & CHẠY TOÀN BỘ PHẦN 4
# ==============================================================================
def save_comparison_grid(
    panels: list,
    title: str,
    save_path: Union[str, Path],
    cols: int = 3,
    show: bool = True,
) -> None:
    """Vẽ và lưu lưới so sánh các ảnh kết quả."""
    rows = int(np.ceil(len(panels) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4.8 * cols, 4.2 * rows))
    axes_flat = np.atleast_1d(axes).ravel()

    for ax, (image, panel_title) in zip(axes_flat, panels):
        if image.ndim == 2:
            ax.imshow(image, cmap="gray", vmin=0, vmax=255)
        else:
            ax.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        ax.set_title(panel_title, fontsize=10)
        ax.axis("off")

    for ax in axes_flat[len(panels):]:
        ax.axis("off")

    fig.suptitle(title, fontsize=14, fontweight="bold")
    plt.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(str(save_path), dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)


def run_person4(
    image_path: Optional[Union[str, Path]] = None,
    output_dir: Union[str, Path] = DEFAULT_OUTPUT_DIR,
    show: bool = True,
) -> dict:
    """Thực thi trọn vẹn mục II.3 và III.2, lưu ảnh kết quả và trả về dict ảnh."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    resolved_path = resolve_image_path(image_path)
    img_bgr = imread_unicode(resolved_path)
    h, w, c = img_bgr.shape
    print(f"Ảnh đầu vào: {resolved_path} | Kích thước: {w}x{h} | Số kênh: {c}\n")

    # ----- II.3: Làm sắc nét -----
    print("=== II.3: LÀM SẮC NÉT ===")
    sharpen_results = {}
    sharpen_panels = [(img_bgr, "Ảnh gốc")]

    for idx, (key, cfg) in enumerate(get_sharpen_kernels().items(), start=1):
        out = apply_kernel(img_bgr, cfg["kernel"])
        sharpen_results[key] = out
        sharpen_panels.append((out, cfg["title"]))
        out_path = out_dir / f"ii3_{idx:02d}_{key}.png"
        imwrite_unicode(out_path, out)
        print(
            f"  [{key}] shape={cfg['kernel'].shape} | "
            f"sum={cfg['kernel'].sum():.2f} -> {out_path}"
        )

    unsharp = unsharp_mask(img_bgr, ksize=5, sigma=1.0, amount=1.5)
    sharpen_results["unsharp_mask"] = unsharp
    sharpen_panels.append((unsharp, "Unsharp Mask (Gaussian)\n(ksize=5, sigma=1.0, k=1.5)"))
    unsharp_path = out_dir / "ii3_04_unsharp_mask.png"
    imwrite_unicode(unsharp_path, unsharp)
    print(f"  [unsharp_mask] -> {unsharp_path}")

    diff_gray = cv2.cvtColor(cv2.absdiff(sharpen_results["8_neighbor"], img_bgr), cv2.COLOR_BGR2GRAY)
    diff_vis = np.clip(diff_gray.astype(np.float32) * 3.0, 0, 255).astype(np.uint8)
    sharpen_panels.append((diff_vis, "Vùng cạnh tăng cường\n|Sharpen 8 - Gốc| x3"))
    imwrite_unicode