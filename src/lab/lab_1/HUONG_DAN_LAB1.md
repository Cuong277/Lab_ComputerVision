# Hướng dẫn Lab 1: Xử lý ảnh cơ bản (OpenCV & Pillow)

> Xem dạng preview trong VS Code: mở file này rồi bấm `Ctrl + Shift + V`.

Mọi lệnh dưới đây chạy trong PowerShell, tại **thư mục dự án** (thư mục có file `pyproject.toml`).

---

## 1. Chạy notebook

```powershell
.venv\Scripts\activate
python -m notebook src/lab/lab_1/notebook/notebook_lab1.ipynb
```

### Chạy từng cell
1. Vào menu **Kernel → Restart Kernel**.
2. Bấm vào **cell code đầu tiên** (cell có `import sys`).
3. Bấm `Shift + Enter` để chạy và nhảy xuống cell kế tiếp. Làm lần lượt đến hết.

| Ký hiệu bên trái cell | Ý nghĩa |
|---|---|
| `[ ]` | Chưa chạy |
| `[*]` | Đang chạy, hãy đợi |
| `[3]` | Đã chạy, là lượt chạy thứ 3 |

### Lỗi thường gặp

| Thông báo | Nguyên nhân | Cách sửa |
|---|---|---|
| `NameError: name 'img' is not defined` (hoặc `paths`, `pixels`...) | Bỏ qua cell phía trên | **Run → Run All Cells** |
| `ModuleNotFoundError: No module named 'cv2'` | Notebook dùng Python khác, không phải `.venv` | Đóng notebook, `activate` rồi mở lại bằng lệnh ở trên |
| `Hãy mở notebook từ bên trong thư mục dự án` | Notebook bị chép ra ngoài | Mở đúng file trong `src/lab/lab_1/notebook` |
| `[*]` mãi không xong | Kernel bị treo | **Kernel → Restart Kernel**, chạy lại từ đầu |

Nếu dùng VS Code: bấm **Select Kernel** (góc trên bên phải) và chọn Python trong `.venv`.

---

## 2. Luồng xử lý

```
.data/lab/lab1/computer_vision_image.png
        │  pixels.read_image
        ▼
   ảnh BGR (mảng NumPy)
        ├── chuyển màu   (pixels.py)
        ├── cắt, resize  (pixels.py, geometry.py)
        └── vẽ, chèn chữ (drawing.py)
        ▼
output/run_.../  (ảnh, report.json, report.html)
```

| File | Vai trò |
|---|---|
| `config/paths.py` | Đường dẫn ảnh vào, thư mục ra |
| `config/settings.py` | Tham số: chữ chèn, kích thước, góc xoay, vùng cắt |
| `src/processing/` | Các hàm xử lý ảnh |
| `src/figures.py` | Xếp ảnh thành lưới để xem trong notebook |
| `src/export.py` | Tạo thư mục kết quả, lưu ảnh |
| `src/html_visualize/renderer.py` | Tạo trang `report.html` |

---

## 3. Từng task và code quan trọng

### Task 1: Cài thư viện
```powershell
python -m pip install numpy opencv-python Pillow matplotlib pytest jupyter
```

### Task 2: Đọc, hiển thị, lưu định dạng khác (cell 2 và cell cuối)
```python
data = np.fromfile(path, dtype=np.uint8)
img = cv2.imdecode(data, cv2.IMREAD_COLOR)
```
- Không dùng `cv2.imread`, vì trên Windows nó không đọc được đường dẫn có dấu như `Tuấn Anh`.
- Ảnh là mảng `(cao, rộng, 3)`, kiểu `uint8` (0 đến 255).
- OpenCV xếp kênh theo **BGR**, còn matplotlib và Pillow dùng **RGB**. Quên đổi thì màu đỏ và xanh dương bị đảo.
- Định dạng lưu được chọn theo đuôi file: `.png`, `.jpg`, `.bmp`.

### Task 3: Chuyển không gian màu (cell 3)
```python
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
hsv  = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
lab  = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
```

| Không gian | Các kênh | Dùng khi |
|---|---|---|
| Gray | Độ sáng | Đơn giản hóa ảnh, tìm cạnh |
| HSV | Sắc màu, độ bão hòa, độ sáng | Lọc vật thể theo màu |
| LAB | Độ sáng, xanh lá–đỏ, xanh dương–vàng | So sánh màu, chỉnh sáng |

Với ảnh 8-bit, kênh H chạy từ 0 đến 179. File `hsv.png` và `lab.png` có màu lạ là bình thường.

### Task 4: Cắt và thay đổi kích thước (cell 4)
```python
cropped = img[y1:y2, x1:x2].copy()          # hàng (y) trước, cột (x) sau
scale = max_side / max(img.shape[:2])       # giữ tỷ lệ, không méo
fixed = cv2.resize(img, (400, 300))         # (rộng, cao), có thể méo
```
- `INTER_AREA` dùng khi thu nhỏ, `INTER_LINEAR` dùng khi phóng to.
- Hàm `rotate` nới khung ảnh để không bị mất góc.
- Muốn đổi vùng cắt, sửa `CROP_RATIO` trong `settings.py`.

### Task 5: Vẽ hình và chèn chữ (cell 5)
```python
out = canvas.copy()                                    # không sửa ảnh gốc
cv2.line(out, pt1, pt2, color, thickness)
cv2.circle(out, center, radius, color, thickness)
cv2.rectangle(out, pt1, pt2, color, thickness)
cv2.putText(out, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness)
```
- Tọa độ là `(x, y)`, gốc `(0, 0)` ở góc trên bên trái.
- Màu là `(B, G, R)`: `(0, 0, 255)` là màu đỏ.
- `annotate` vẽ chữ hai lần (viền đen dày, rồi chữ trắng) để dễ đọc.
- `putText` không viết được tiếng Việt có dấu.

### Lưu kết quả (cell 6)
Mỗi lần chạy tạo một thư mục `run_...` mới, không ghi đè kết quả cũ. Mở `report.html` để xem ảnh trước và sau.

---

## 4. Đưa code lên Git, mỗi lab một branch

Cách tổ chức:

```
main    khung dự án và các lab còn trống
 ├── lab-1   main + code Lab 1
 └── lab-2   main + code Lab 2 (làm sau)
```

> **Trước khi push:** ảnh trong `.data` cũng được đưa lên. Nếu là ảnh cá nhân, hãy tạo repository **Private**. Output đã lưu trong notebook cũng chứa ảnh đó, nên xóa bằng **Kernel → Restart Kernel and Clear Outputs of All Cells**, rồi lưu (`Ctrl + S`).

### 4.1 Chuẩn bị (làm một lần)
1. Cài Git từ https://git-scm.com và mở lại PowerShell.
2. Khai báo tên và email:
   ```powershell
   git config --global user.name "Ten Cua Ban"
   git config --global user.email "email-github-cua-ban@example.com"
   ```
3. Trên https://github.com/new, tạo repository **trống** (không tích thêm README, .gitignore hay license).

### 4.2 Đẩy khung dự án lên `main` (làm một lần)
```powershell
git init
git branch -M main
git add .gitignore .env.example pyproject.toml README.md
git add src/lab/__init__.py src/lab/commons
git add src/lab/lab_2 src/lab/lab_3 src/lab/lab_4 src/lab/lab_5
git add .data/lab/lab2 .data/lab/lab3 .data/lab/lab4 .data/lab/lab5
git commit -m "Khung du an"
git remote add origin https://github.com/TEN_GITHUB/TEN_REPO.git
git push -u origin main
```
Thay `TEN_GITHUB/TEN_REPO` bằng địa chỉ repository của bạn. Lần push đầu, Git thường mở trình duyệt để bạn đăng nhập.

### 4.3 Đẩy Lab 1 lên branch `lab-1`
```powershell
git switch -c lab-1
Remove-Item src\lab\lab_1\notebook\ran.ipynb -ErrorAction SilentlyContinue
git add src/lab/lab_1 .data/lab/lab1
git status
git commit -m "Lab 1: xu ly anh co ban"
git push -u origin lab-1
```
Xem `git status` trước khi commit: không được có `.venv` hay các thư mục `run_...`.

### 4.4 Sửa Lab 1 sau khi đã push
```powershell
git switch lab-1
git add src/lab/lab_1 .data/lab/lab1
git commit -m "Sua Lab 1"
git push
```

### 4.5 Khi làm Lab 2
Commit hết thay đổi của Lab 1 trước, rồi:
```powershell
git switch main
git switch -c lab-2
# ... viết code trong src/lab/lab_2 ...
git add src/lab/lab_2 .data/lab/lab2
git commit -m "Lab 2"
git push -u origin lab-2
```
Khi đứng ở `main` hoặc `lab-2`, code Lab 1 tạm không hiện trong thư mục. Nó **không mất**: gõ `git switch lab-1` là có lại. (Các thư mục `output` và `__pycache__` không do Git quản lý nên vẫn nằm đó.)

### 4.6 Lỗi Git thường gặp

| Thông báo | Cách sửa |
|---|---|
| `git : The term 'git' is not recognized` | Cài Git, mở lại PowerShell |
| `remote origin already exists` | `git remote set-url origin <địa chỉ>` |
| `failed to push some refs` | Repository trên GitHub không trống: tạo repository mới, trống |
| `LF will be replaced by CRLF` | Chỉ là cảnh báo, bỏ qua được |

Kiểm tra đang ở branch nào: `git branch`.
