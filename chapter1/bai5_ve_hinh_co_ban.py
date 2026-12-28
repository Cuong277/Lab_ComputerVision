import cv2

anh = cv2.imread("anh.jpg")
if anh is None:
    raise SystemExit("Không đọc được anh.jpg, kiểm tra lại tên và thư mục")

cao, rong = anh.shape[:2]
hinh = anh.copy()  

cv2.line(
    hinh,
    (0, 0),
    (rong - 1, cao - 1),
    (255, 0, 0),
    thickness=3,
)

tam_x = int(rong * 0.5)
tam_y = int(cao * 0.5)
ban_kinh = max(10, int(min(rong, cao) * 0.12))
cv2.circle(
    hinh,
    (tam_x, tam_y),
    ban_kinh,
    (0, 0, 255),
    thickness=3,
)

cv2.rectangle(