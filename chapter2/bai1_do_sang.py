import cv2
import numpy as np

anh = cv2.imread("anh.jpg")
if anh is None:
    raise SystemExit("Không đọc được anh.jpg, kiểm tra lại tên và thư mục")

gia_tri = np.full(anh.shape, 50, dtype=np.uint8)
ket_qua = {"sang": cv2.add(anh, gia_tri), "toi": cv2.subtract(anh, gia_tri)}
for ten, hinh in ket_qua.items():
    cv2.imshow(ten, hinh)

cv2.waitKey(0)
cv2.destroyAllWindows()