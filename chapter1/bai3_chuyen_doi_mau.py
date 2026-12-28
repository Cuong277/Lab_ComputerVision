import cv2

anh = cv2.imread("anh.jpg")
if anh is None:
    raise SystemExit("Không đọc được anh.jpg, kiểm tra lại tên và thư mục")

ket_qua = {
    "grayscale": cv2.cvtColor(anh, cv2.COLOR_BGR2GRAY),
    "hsv": cv2.cvtColor(anh, cv2.COLOR_BGR2HSV),
    "lab": cv2.cvtColor(anh, cv2.COLOR_BGR2LAB),
}
for ten, hinh in ket_qua.items():
    cv2.imshow(ten, hinh)

cv2.waitKey(0)
cv2.destroyAllWindows()