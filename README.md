# NT120 Comment Guard

## Cài đặt & chạy thử Extension

Yêu cầu: **Node.js ≥ 18**, **Chrome**, và **`X-API-Key`**.

```bash
git clone https://github.com/TiLDyiou/NT120-Extension.git
cd NT120-Extension/extension
npm install
npm run build
```

1. Mở `chrome://extensions` → bật **Developer mode** → **Load unpacked** → chọn thư mục **`extension/dist`**.
2. Bấm icon extension → mở **Máy chủ** → nhập **`X-API-Key`** → bấm **Lưu** *(URL server đã cài sẵn)*.
3. Mở YouTube hoặc Facebook để sử dụng *(muốn dùng **TF-IDF Local** offline thì chọn và bấm **Tải về** 1 lần)*.
