import cv2

anh = cv2.imread("anh.jpg")
if anh is None:
    raise SystemExit("Không đọc được anh.jpg, kiểm tra lại tên và thư mục")

cv2.imshow("Anh goc", anh)
print("Nhấn s để lưu ảnh sang PNG, phím khác để thoát.")

if cv2.waitKey(0) & 0xFF == ord("s"):
    cv2.imwrite("chapter1/anh_luu.png", anh)
cv2.destroyAllWindows()