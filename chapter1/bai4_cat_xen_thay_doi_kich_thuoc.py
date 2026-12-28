import cv2

anh = cv2.imread("anh.jpg")
if anh is None:
    raise SystemExit("Không đọc được anh.jpg, kiểm tra lại tên và thư mục")

cao, rong = anh.shape[:2]

ket_qua = {
    "anh goc": anh,
    "cat": anh[cao // 4 : cao * 3 // 4, rong // 4 : rong * 3 // 4],
    "resize ty le": cv2.resize(anh, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA),
    "resize co dinh": cv2.resize(anh, (400, 300)),
}
for ten, hinh in ket_qua.items():
    cv2.imshow(ten, hinh)

cv2.waitKey(0)
cv2.destroyAllWindows()