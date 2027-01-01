import cv2
import numpy as np
import matplotlib.pyplot as plt
import os

# --- CẤU HÌNH ---
# Đổi đường dẫn này thành đường dẫn tới ảnh gốc dùng chung của nhóm
IMAGE_PATH = "../images/sample.jpg"

# I.2: Thay đổi độ tương phản
def adjust_contrast(image, alpha=1.5):
    return np.clip(image.astype(np.float32) * alpha, 0, 255).astype(np.uint8)

# I.3: Biến đổi âm bản
def negative_image(image):
    return 255 - image

# I.4: Cắt ngưỡng
def thresholding(image, thresh=127):
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image
    _, binary = cv2.threshold(gray, thresh, 255, cv2.THRESH_BINARY)
    return binary

# II.1: Lọc trung bình
def mean_filter(image, kernel_size=5):
    return cv2.blur(image, (kernel_size, kernel_size))

def main():
    if not os.path.exists(IMAGE_PATH):
        print(f"Không tìm thấy ảnh tại: {IMAGE_PATH}")
        return

    img_bgr = cv2.imread(IMAGE_PATH)
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

    contrast_high = adjust_contrast(img_rgb, alpha=1.8)
    contrast_low = adjust_contrast(img_rgb, alpha=0.5)
    img_negative = negative_image(img_rgb)
    img_binary = thresholding(img_bgr, thresh=127)
    img_mean = mean_filter(img_rgb, kernel_size=7)

    plt.figure(figsize=(15, 8))

    plt.subplot(2, 3, 1)
    plt.imshow(img_rgb)
    plt.title("Ảnh gốc")
    plt.axis("off")

    plt.subplot(2, 3, 2)
    plt.imshow(contrast_high)
    plt.title("I.2: Tăng tương phản (alpha=1.8)")
    plt.axis("off")

    plt.subplot(2, 3, 3)
    plt.imshow(contrast_low)
    plt.title("I.2: Giảm tương phản (alpha=0.5)")
    plt.axis("off")

    plt.subplot(2, 3, 4)
    plt.imshow(img_negative)
    plt.title("I.3: Biến đổi âm bản")
    plt.axis("off")

    plt.subplot(2, 3, 5)
    plt.imshow(img_binary, cmap="gray")
    plt.title("I.4: Cắt ngưỡng (thresh=127)")
    plt.axis("off")

    plt.subplot(2, 3, 6)
    plt.imshow(img_mean)
    plt.title("II.1: Lọc trung bình (7x7)")
    plt.axis("off")

    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    main()