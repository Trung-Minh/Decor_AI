# 🧠 KaThoDe Decor - High-Performance AI Service

Chào mừng bạn đến với kho lưu trữ mã nguồn AI Service của dự án **KaThoDe Decor**. Đây là một Microservice hoàn toàn độc lập, đảm nhận vai trò cốt lõi trong tính năng **Tìm kiếm bằng hình ảnh (Visual Search)** của hệ thống.

Hệ thống AI này thực hiện quy trình khép kín: Tải ảnh $\rightarrow$ Xóa phông nền (Loại bỏ nhiễu) $\rightarrow$ Trích xuất đặc trưng ảnh thành Vector toán học $\rightarrow$ Trả về Backend để truy vấn sản phẩm tương tự bằng thuật toán Vector Search trên MongoDB.

---

## 🌐 Trải nghiệm trực tiếp (Live Demo)

AI Service này đã được tích hợp hoàn chỉnh vào ứng dụng chính. Bạn có thể trực tiếp trải nghiệm tốc độ và độ chính xác của nó tại:

- **🔗 Website:** [https://kathode-decor.vercel.app/](https://kathode-decor.vercel.app/)
- **✨ Cách test AI:** Tại thanh tìm kiếm trên giao diện, bấm vào biểu tượng Máy ảnh (Camera) $\rightarrow$ Tải lên một hình ảnh đồ trang trí (đèn, bình gốm, tranh...) $\rightarrow$ Trải nghiệm kết quả tìm kiếm thông minh!

---

## 🚀 Công nghệ sử dụng (Tech Stack)

Dịch vụ AI được thiết kế ưu tiên hiệu năng cao (High-Performance) ngay cả khi chạy trên môi trường CPU:

### Core Framework

- **[Python (v3.9+)](https://www.python.org/):** Ngôn ngữ lập trình chính cho các tác vụ Machine Learning / Deep Learning.
- **[FastAPI](https://fastapi.tiangolo.com/):** Web framework hiện đại, tốc độ cực cao (ngang ngửa NodeJS), chuyên dùng để xây dựng RESTful API cho Python. Tự động sinh tài liệu Swagger UI.
- **[Uvicorn](https://www.uvicorn.org/):** ASGI server chịu tải cao dành cho Python.

### Trí tuệ nhân tạo (AI Models & Processing)

- **[PyTorch](https://pytorch.org/):** Framework Deep Learning mạnh mẽ. Ở đây hệ thống được cấu hình chuyên biệt chạy trên CPU (tiết kiệm chi phí triển khai).
- **[ResNet50 (Torchvision)](https://pytorch.org/vision/main/models/generated/torchvision.models.resnet50.html):** Mô hình mạng nơ-ron tích chập (CNN) đã được huấn luyện trước (Pre-trained). Tầng phân loại (FC layer) được thay thế bằng `nn.Identity()` để lấy Vector đặc trưng.
- **[Rembg (U^2-Net)](https://github.com/danielgatis/rembg):** Tự động nhận diện chủ thể và xóa phông nền (Background Removal) trước khi đưa vào ResNet50, giúp tăng độ chính xác của Vector.
- **[Pillow (PIL)](https://python-pillow.org/):** Thư viện thao tác, cắt gọt và chuyển đổi định dạng hình ảnh.

---

## ⚙️ Hướng dẫn cài đặt chi tiết

### 1. Yêu cầu hệ thống

- **Python**: Cài đặt phiên bản từ `3.9` đến `3.11`.
- **Pip**: Trình quản lý thư viện mặc định của Python.

### 2. Khởi tạo môi trường ảo (Khuyến nghị)

Để tránh xung đột thư viện với các dự án Python khác trên máy, bạn nên tạo một môi trường ảo (Virtual Environment).
Mở Terminal tại thư mục chứa file `app.py`:

```bash
# Tạo môi trường ảo có tên là "venv"
python -m venv venv

# Kích hoạt trên Windows:
venv\Scripts\activate

# Kích hoạt trên macOS/Linux:
source venv/bin/activate
```

_(Nếu kích hoạt thành công, bạn sẽ thấy chữ `(venv)` hiện ở đầu dòng Terminal)._

### 3. Cài đặt các thư viện phụ thuộc

Sử dụng pip để cài đặt các gói trong file `requirements.txt`. Hệ thống đã được chỉ định tải trực tiếp phiên bản PyTorch dành cho CPU để cài đặt nhanh hơn và không cần GPU:

```bash
pip install -r requirements.txt
```

### 4. Khởi chạy AI Service

Khởi động Uvicorn server tại port `7860`:

```bash
python app.py
```

_Ghi chú: Lần chạy đầu tiên sẽ tốn khoảng 1-2 phút vì hệ thống tự động tải các file weights (trọng số) của mô hình ResNet50 và U2Netp về máy._

Khi Terminal báo `=== HOÀN TẤT NẠP MÔ HÌNH, SẴN SÀNG TỐC ĐỘ CAO ===`, Service đã sẵn sàng tại: `http://localhost:7860`

---

## 📡 Danh sách API Endpoints (Giao tiếp)

Bạn có thể truy cập `http://localhost:7860/docs` để mở giao diện **Swagger UI** test API trực tiếp.

- **Kiểm tra trạng thái (Health Check)**
  - **GET** `/api/ai`
  - Trả về thông báo xác nhận hệ thống đang hoạt động tốt.

- **Trích xuất Vector từ URL**
  - **POST** `/api/ai/extract-vector`
  - **Body (JSON):** `{"image_url": "https://link-anh.com/image.jpg"}`
  - Tự động tải ảnh từ URL, xử lý và trả về danh sách mảng Vector.

- **Trích xuất Vector từ File Upload**
  - **POST** `/api/ai/extract-vector-file`
  - **Body (Multipart Form-Data):** Key `file` chứa tệp hình ảnh.
  - Nhận trực tiếp luồng dữ liệu file từ Client và trả về mảng Vector.

---

## 📚 Tài liệu tham khảo (References)

Dưới đây là danh sách các tài liệu kỹ thuật chính thức được sử dụng để xây dựng kiến trúc AI này:

1. **FastAPI Documentation:** [https://fastapi.tiangolo.com/](https://fastapi.tiangolo.com/)
2. **PyTorch ResNet Models:** [https://pytorch.org/vision/stable/models/resnet.html](https://pytorch.org/vision/stable/models/resnet.html)
3. **Rembg - Background Removal tool:** [https://github.com/danielgatis/rembg](https://github.com/danielgatis/rembg)
4. **Pillow (PIL Fork) Documentation:** [https://pillow.readthedocs.io/en/stable/](https://pillow.readthedocs.io/en/stable/)
5. **REST API with FastAPI & Uvicorn:** [https://www.uvicorn.org/](https://www.uvicorn.org/)

---

_Được phát triển với ❤️ bởi Team KaThoDe Decor._
