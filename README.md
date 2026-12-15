# NT120 Comment Guard

Tiện ích Chrome (Manifest V3) phân loại **Thái độ** (`-1 / 0 / +1`) và **Mức độ độc hại** (`T0–T3`) cho bình luận trên **YouTube** và **Facebook**, hỗ trợ 3 thế hệ mô hình NLP:

- **TF-IDF Local / Server:** gọn nhẹ, có thể tải về trình duyệt (~18 MB) để chạy offline hoàn toàn qua `IndexedDB`.
- **FastText (`ParallelNet` Bi-GRU + Conv1D):** chạy trên Rust API Server kèm tự học OOV khi server rảnh.
- **BamiBERT (5-fold ONNX):** chạy trên Rust API Server với lazy-load và tự giải phóng RAM khi rảnh.

---

## Cài đặt & dùng thử Extension (Clone & Build)

Thành viên trong nhóm **không cần cài Rust, Docker hay tải model nặng** — chỉ cần:

- **Node.js ≥ 18** (kèm `npm`)
- **Google Chrome** (hoặc trình duyệt nhân Chromium)
- Chuỗi **`X-API-Key`** do trưởng nhóm cung cấp

### 1. Clone repo và build Extension

```bash
git clone https://github.com/TiLDyiou/NT120-Extension.git
cd NT120-Extension/extension
npm install
npm run build
```

Sau khi chạy xong, thư mục đầu ra nằm tại `extension/dist/`.

### 2. Nạp Extension vào Chrome

1. Mở Chrome và truy cập `chrome://extensions`.
2. Bật **Developer mode** (góc trên bên phải).
3. Bấm **Load unpacked**.
4. Chọn đúng thư mục **`extension/dist`** vừa build.

### 3. Nhập API Key & bắt đầu sử dụng

1. Bấm biểu tượng **cái khiên** của **NT120 Comment Guard** trên thanh công cụ Chrome.
2. Mở mục **Máy chủ** → dán chuỗi **`X-API-Key`** vào ô tương ứng *(Server URL `https://nt120-api-relay.dain03242.workers.dev` đã được cấu hình sẵn)*.
3. Bấm **Lưu** → trạng thái chuyển sang chấm xanh **Online** là đã kết nối thành công.
4. Mở tab **YouTube** hoặc **Facebook**:
   - Các model chạy trên server (`TF-IDF Server`, `FastText`, `BamiBERT`) hoạt động ngay lập tức.
   - Nếu muốn dùng **TF-IDF Local** (chạy trực tiếp trên máy không cần gửi bình luận lên server), chọn **TF-IDF Local** → bấm **Tải về** (~18 MB, chỉ tải 1 lần duy nhất).

### 4. Cập nhật khi repo có code mới

```bash
cd NT120-Extension
git pull
cd extension
npm install
npm run build
```

Sau đó vào `chrome://extensions` bấm **Reload (↻)** ở **NT120 Comment Guard** và tải lại (`F5`) các tab YouTube/Facebook đang mở.

---

## Cấu trúc dự án

| Thư mục | Mô tả |
| :--- | :--- |
| `extension/` | Mã nguồn Chrome MV3 Extension (TypeScript, Vite, Vitest) |
| `server/` | Rust API Server suy luận TF-IDF / FastText / BamiBERT + Outbound Relay Client + script tự khôi phục |
| `relay/` | Cloudflare Workers + SQLite Durable Objects WebSocket relay và phân phối static assets TF-IDF |
| `tools/` | Script Python export trọng số & kiểm định độ khớp đầu ra giữa Python và Rust/JS |

> **Dành cho người vận hành server:** xem hướng dẫn triển khai, cấu hình `.env` và cơ chế tự khôi phục tại [`server/OPERATIONS_HANDOVER.md`](server/OPERATIONS_HANDOVER.md).
