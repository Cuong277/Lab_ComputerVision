"""Chương 2 - So sánh các loại lọc và lọc phi tuyến (median, bilateral).

Đặt file này cùng thư mục với phan3.py, phan4.py, phan5.py.
Chạy: python phan6.py [duong_dan_anh]   (kết quả nằm trong ket_qua_phan6/)
"""
import sys
import time
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np

# Dùng lại hàm lọc của các thành viên khác
from phan3 import mean_filter
from phan4 import (apply_kernel, get_sharpen_kernels, imread_unicode,
                   imwrite_unicode, resolve_image_path, save_comparison_grid)
from phan5 import loc_gaussian, prewitt, sobel

THU_MUC = Path(__file__).resolve().parent / "ket_qua_phan6"


def loc_median(anh, ksize=5):
    """Phi tuyến: thay điểm ảnh bằng trung vị của cửa sổ ksize x ksize."""
    return cv2.medianBlur(anh, ksize)


def loc_bilateral(anh, d=9, sigma_color=75, sigma_space=75):
    """Phi tuyến: trọng số phụ thuộc cả khoảng cách lẫn độ chênh màu."""
    return cv2.bilateralFilter(anh, d, sigma_color, sigma_space)


BO_LOC = {
    "Trung bình 5x5": lambda a: mean_filter(a, 5),
    "Gaussian 5x5": lambda a: loc_gaussian(a, 5),
    "Median 5x5": lambda a: loc_median(a, 5),
    "Bilateral (9, 75, 75)": loc_bilateral,
}


def nhieu_gauss(anh, sigma=20, seed=0):
    rng = np.random.default_rng(seed)
    return np.clip(anh + rng.normal(0, sigma, anh.shape), 0, 255).astype(np.uint8)


def nhieu_muoi_tieu(anh, ti_le=0.05, seed=0):
    rng = np.random.default_rng(seed)
    r = rng.random(anh.shape[:2])
    ra = anh.copy()
    ra[r < ti_le / 2] = 0
    ra[r > 1 - ti_le / 2] = 255
    return ra


def ssim(a, b):
    """SSIM trên ảnh xám, cửa sổ Gaussian 11x11, sigma=1.5."""
    x, y = (cv2.cvtColor(i, cv2.COLOR_BGR2GRAY).astype(np.float64) for i in (a, b))
    g = lambda i: cv2.GaussianBlur(i, (11, 11), 1.5)
    mx, my = g(x), g(y)
    vx, vy, cov = g(x * x) - mx**2, g(y * y) - my**2, g(x * y) - mx * my
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    s = (2 * mx * my + c1) * (2 * cov + c2) / ((mx**2 + my**2 + c1) * (vx + vy + c2))
    return float(s.mean())


def luu_luoi(panels, tieu_de, ten, cols=3):
    save_comparison_grid(panels, tieu_de, THU_MUC / ten, cols=cols, show=False)


def main():
    THU_MUC.mkdir(exist_ok=True)
    duong_dan = resolve_image_path(sys.argv[1] if len(sys.argv) > 1 else None)
    anh = imread_unicode(duong_dan)
    print(f"Ảnh: {duong_dan} ({anh.shape[1]}x{anh.shape[0]})")

    # 1. Bốn bộ lọc làm mượt trên ảnh gốc
    luu_luoi([(anh, "Ảnh gốc")] + [(f(anh), t) for t, f in BO_LOC.items()],
             "Lọc làm mượt trên ảnh gốc", "1_anh_goc.png")

    # 2. Khử nhiễu, đo PSNR / SSIM so với ảnh gốc
    bang = ["| Nhiễu | Bộ lọc | PSNR (dB) | SSIM | Thời gian (ms) |", "|---|---|---|---|---|"]
    for so, (ten_nhieu, ham) in enumerate(
            [("Gaussian sigma=20", nhieu_gauss), ("Muối tiêu 5%", nhieu_muoi_tieu)], start=2):
        nhieu = ham(anh)
        imwrite_unicode(THU_MUC / f"{so}_dau_vao_nhieu.png", nhieu)
        bang.append(f"| {ten_nhieu} | Không lọc | {cv2.PSNR(anh, nhieu):.2f} | {ssim(anh, nhieu):.3f} | - |")
        panels = [(anh, "Ảnh gốc"), (nhieu, ten_nhieu)]
        for ten, loc in BO_LOC.items():
            t0 = time.perf_counter()
            ra = loc(nhieu)
            ms = (time.perf_counter() - t0) * 1000
            p, s = cv2.PSNR(anh, ra), ssim(anh, ra)
            bang.append(f"| {ten_nhieu} | {ten} | {p:.2f} | {s:.3f} | {ms:.1f} |")
            panels.append((ra, f"{ten}\nPSNR={p:.2f} dB, SSIM={s:.3f}"))
        luu_luoi(panels, f"Khử nhiễu: {ten_nhieu}", f"{so}_khu_nhieu.png")

    # 3. Ảnh hưởng của tham số lọc phi tuyến
    sp, ga = nhieu_muoi_tieu(anh), nhieu_gauss(anh)
    luu_luoi([(loc_median(sp, k), f"Median {k}x{k}") for k in (3, 5, 9)]
             + [(loc_bilateral(ga, sigma_color=c), f"Bilateral sigmaColor={c}") for c in (25, 75, 150)],
             "Tham số: median (muối tiêu), bilateral (nhiễu Gaussian)", "4_tham_so.png")

    # 4. Tất cả các loại lọc của nhóm trên cùng một ảnh
    xam = cv2.cvtColor(anh, cv2.COLOR_BGR2GRAY)
    luu_luoi([(anh, "Ảnh gốc")] + [(f(anh), t) for t, f in BO_LOC.items()] + [
        (apply_kernel(anh, get_sharpen_kernels()["4_neighbor"]["kernel"]), "Sắc nét 4-láng giềng"),
        (sobel(xam)[2], "Sobel"),
        (prewitt(xam)[2], "Prewitt"),
    ], "Tổng hợp: làm mượt, làm sắc nét, phát hiện cạnh", "5_tong_hop.png", cols=4)

    (THU_MUC / "bang_so_sanh.md").write_text("\n".join(bang) + "\n", encoding="utf-8")
    print("\n".join(bang))
    plt.close("all")
    print("Đã lưu vào:", THU_MUC)


if __name__ == "__main__":
    main()