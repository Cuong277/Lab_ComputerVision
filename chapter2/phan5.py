"""Chương 2 - Người 5: II.2 Lọc Gaussian và III.1 Phát hiện cạnh Sobel, Prewitt.

Cách chạy: python phan5.py [duong_dan_anh]   (mặc định: anh.jpg cạnh file này)
"""
import sys
from pathlib import Path

import cv2
import numpy as np


def loc_gaussian(anh, ksize=5, sigma=0):
    """II.2: làm mờ bằng kernel Gaussian (ksize lẻ; sigma=0 thì OpenCV tự tính)."""
    return cv2.GaussianBlur(anh, (ksize, ksize), sigma)


def _do_lon(gx, gy):
    """Độ lớn gradient sqrt(Gx^2 + Gy^2), giới hạn 0..255."""
    return np.clip(cv2.magnitude(gx, gy), 0, 255).astype(np.uint8)


def sobel(xam):
    """III.1: trả về (|Gx|, |Gy|, độ lớn). Dùng CV_64F để giữ giá trị âm."""
    gx = cv2.Sobel(xam, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(xam, cv2.CV_64F, 0, 1, ksize=3)
    return cv2.convertScaleAbs(gx), cv2.convertScaleAbs(gy), _do_lon(gx, gy)


def prewitt(xam):
    """III.1: OpenCV không có hàm Prewitt nên tự tạo kernel."""
    kx = np.array([[-1, 0, 1],
                   [-1, 0, 1],
                   [-1, 0, 1]], np.float32)
    ky = kx.T
    gx = cv2.filter2D(xam, cv2.CV_64F, kx)
    gy = cv2.filter2D(xam, cv2.CV_64F, ky)
    return cv2.convertScaleAbs(gx), cv2.convertScaleAbs(gy), _do_lon(gx, gy)


def ghep(danh_sach):
    """Ghép các ảnh thành một hàng, có nhãn."""
    o = []
    for nhan, a in danh_sach:
        if a.ndim == 2:
            a = cv2.cvtColor(a, cv2.COLOR_GRAY2BGR)
        k = 320 / a.shape[1]
        a = cv2.resize(a, (320, max(1, round(a.shape[0] * k))))
        cv2.putText(a, nhan, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4)
        cv2.putText(a, nhan, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 1)
        o.append(a)
    return np.hstack(o)


def main():
    duong_dan = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).with_name("anh.jpg")
    if not duong_dan.is_file():
        sys.exit(f"Không tìm thấy ảnh: {duong_dan}")
    # imdecode đọc được đường dẫn có dấu trên Windows
    anh = cv2.imdecode(np.fromfile(duong_dan, np.uint8), cv2.IMREAD_COLOR)
    if anh is None:
        sys.exit(f"File không phải ảnh hợp lệ: {duong_dan}")
    xam = cv2.cvtColor(anh, cv2.COLOR_BGR2GRAY)

    gauss = ghep([("Goc", anh)] + [(f"Gaussian {k}x{k}", loc_gaussian(anh, k)) for k in (3, 7, 15)])

    sx, sy, s = sobel(xam)
    px, py, p = prewitt(xam)
    hang_sobel = ghep([("Sobel X", sx), ("Sobel Y", sy), ("Sobel", s),
                       ("Gauss + Sobel", sobel(loc_gaussian(xam))[2])])
    hang_prewitt = ghep([("Prewitt X", px), ("Prewitt Y", py), ("Prewitt", p),
                         ("Gauss + Prewitt", prewitt(loc_gaussian(xam))[2])])
    canh = np.vstack([hang_sobel, hang_prewitt])

    thu_muc = Path(__file__).with_name("ket_qua_phan5")
    thu_muc.mkdir(exist_ok=True)
    for ten, a in [("gaussian.png", gauss), ("canh_sobel_prewitt.png", canh)]:
        cv2.imencode(".png", a)[1].tofile(thu_muc / ten)
        print("Đã lưu:", thu_muc / ten)

    cv2.imshow("II.2 Loc Gaussian", gauss)
    cv2.imshow("III.1 Phat hien canh", canh)
    cv2.waitKey(0)  # bấm phím bất kỳ để đóng
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()