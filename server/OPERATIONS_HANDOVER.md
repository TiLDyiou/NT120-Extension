# Tài Liệu Bàn Giao Vận Hành Server — NT120 Social Comment Classifier API

Tài liệu hướng dẫn triển khai, cấu hình, giám sát, sao lưu và xử lý sự cố cho **NT120 Rust API Server** (`nt120-api-server`) phục vụ Chrome Extension phân loại bình luận tiếng Việt trên YouTube và Facebook.

---

## 1. Tổng Quan Kiến Trúc & Đặc Tính Vận Hành

API Server được viết hoàn toàn bằng **Rust thuần** (`axum` + `tokio` + `ort` / ONNX Runtime tĩnh + `tokenizers`), đóng gói bằng **Docker** (`rust:1-trixie` build → `debian:trixie-slim` runtime), **không cài Python hay PyTorch** lúc chạy.

```mermaid
flowchart LR
    EXT["Chrome Extension MV3"] -->|"HTTPS + X-API-Key"| RP["Reverse Proxy (Caddy / Nginx :443)"]
    RP -->|"HTTP :8080"| AUTH["Middleware: X-API-Key (constant-time) + Activity Timestamp"]

    subgraph Docker["Container nt120-api-server (mem_limit 5500M, Debian Trixie)"]
        AUTH --> API["Axum Router (/health, /v1/classify, /v1/assets/tfidf/*)"]
        API --> LRU["Moka LRU Cache (key: model + learned_oov + sha256)"]
        LRU -->|"tfidf"| TF["TF-IDF Engine (~18 MB RAM)"]
        LRU -->|"fasttext"| FT["FastText Engine (Zero-OOV lúc có tải)"]
        LRU -->|"bamibert"| BB["BamiBERT Manager (Lazy-load, Semaphore=1, Auto-unload 10p)"]
        FT -.->|"Ghi từ mới"| OOVQ["OovTracker (oov_pending.json)"]
        IDLE["Idle Watcher (60s tick)"] -.->|"Idle >= 5p & freq >= 2"| OOVQ
        IDLE -.->|"Disk seek (~25 MB RAM)"| FT
        IDLE -.->|"Idle >= 10p -> drop + malloc_trim(0)"| BB
    end

    subgraph Volumes["Host Volumes trên VPS"]
        V1["artifacts_runtime/tfidf (:ro, 18 MB)"]
        V2["artifacts_runtime/fasttext (:ro, 55 MB)"]
        V3["models/exported_model_bamibert (:ro, 2.0 GB)"]
        V4["cc.vi.300.bin (:ro, 6.8 GB)"]
        V5["server/data/oov (:rw)"]
    end

    TF --- V1
    FT --- V2
    BB --- V3
    IDLE --- V4
    IDLE --- V5
```

### Nguyên tắc vận hành cốt lõi
1. **Phục vụ 3 thế hệ NLP trên 1 endpoint thống nhất (`POST /v1/classify`):**
   - `tfidf`: Dùng chung đúng bộ file binary với chế độ TF-IDF Local của Extension. Nạp sẵn trong RAM (`~18 MB`), xử lý `< 3 ms`/batch.
   - `fasttext`: Chạy ở chế độ `Zero-OOV` trong lúc phục vụ request để giữ latency `~2 ms`. Các từ chưa có trong từ điển gốc (`24.805` từ) được ghi nhận tần suất vào `oov_pending.json`; khi server rảnh (`OOV_IDLE_SECS`, mặc định `300s`), worker nền tự tra `cc.vi.300.bin` trực tiếp trên đĩa bằng file seek (`~25 MB` RAM) cho những từ gặp `>= 2` lần (trần `50.000` từ), dừng ngay nếu có request mới từ user, lưu bền vững ra đĩa và hot-update vào RAM.
   - `bamibert`: Mô hình 5-fold FP32 (`2.0 GB`). Để bảo vệ VPS `6 GB` RAM, BamiBERT **không nạp lúc khởi động** mà chỉ lazy-load ở request đầu tiên (`~2.6s`), khóa đồng thời tối đa 1 lượt chạy (`Mutex` đóng vai trò semaphore), chia mini-batch `<= 4` câu kèm dynamic padding, và tự drop `ort::Session` + gọi `malloc_trim(0)` để trả RAM về Linux kernel sau `10 phút` rảnh (`BAMIBERT_IDLE_SECS=600`).
2. **Không tự fallback giữa các model:** Khi model không khả dụng (ví dụ `BAMIBERT_ENABLED=false`) hoặc sai `X-API-Key`, server trả mã lỗi HTTP rõ ràng (`503` / `401`).
3. **Bắt buộc xác thực `X-API-Key`:** Mọi route `/v1/*` đều yêu cầu header `X-API-Key` khớp `API_KEY`. Riêng `GET /health` không yêu cầu key để Docker healthcheck và reverse proxy thăm dò.

---

## 2. Yêu Cầu Hạ Tầng & Danh Mục Bàn Giao (BOM)

### 2.1. Thông số VPS mục tiêu đã tối ưu sẵn
| Tài nguyên | Cấu hình thiết kế | Ghi chú |
| :--- | :--- | :--- |
| **Kiến trúc & OS** | Linux `x86_64`, CPU hỗ trợ **AVX2** | Đã kiểm thử trên AMD EPYC 9D25 (~1.5 core ổn định) |
| **RAM** | **~6 GB** khả dụng (+ 1 GiB swap) | Container giới hạn cứng `mem_limit: 5500m`, `memswap_limit: 6500m` |
| **Ổ đĩa** | Tối thiểu **15 GB trống** cho mã nguồn + image + model | Tổng gói hiện tại ~`9.1 GB` (tính cả `cc.vi.300.bin` `6.8 GB`) |
| **Phần mềm trên VPS** | Docker Engine + Docker Compose v2 (`docker compose`) | Không cần cài Rust toolchain hay Python trên VPS nếu build bằng Docker |

### 2.2. Danh mục file & SHA-256 kiểm toàn vẹn trước khi chạy

> [!WARNING]
> **Lưu ý quyền file `model.onnx.data`:** Trên máy nguồn, file `models/exported_model_bamibert/model.onnx.data` đang có quyền `-rw-------` (`0600`). Sau khi copy sang VPS, chạy `chmod 644 models/exported_model_bamibert/model.onnx.data` để container hoặc user khác đều đọc được cleanly.

| Thư mục / File (từ gốc `NT120-Extension/`) | Kích thước | Vai trò | SHA-256 đối chiếu |
| :--- | :---: | :--- | :--- |
| `server/` (`Dockerfile`, `docker-compose.yml`, `.env.example`, `Cargo.toml`, `Cargo.lock`, `src/`) | `~150 KB` | Mã nguồn Rust API Server & cấu hình Docker | — |
| `artifacts_runtime/tfidf/tfidf_meta.json` | `3.8 KB` | Tham số Platt 5-fold, thresholds, SHA-256 gói (`nt120-tfidf-v1`) | — |
| `artifacts_runtime/tfidf/tfidf_vocab.bin` | `10 MB` (`10,485,760 B`) | Bảng băm 64-bit word + char n-gram | `42edf235f9ac694d58bd45c83abb42d17d16b4d380a60599f471a430c2ccbb13` |
| `artifacts_runtime/tfidf/tfidf_weights.bin` | `7.5 MB` (`7,817,250 B`) | Trọng số `Float16` (`111,675 × 35`) | `607513d7582c50b3c7d78ab3c7202879f6dfa896e31e9b11c26b4027cbc4276c` |
| `artifacts_runtime/fasttext/parallel_net.onnx` | `2.3 MB` | Thân mạng Bi-GRU + Conv1D (`k=2,3`) | `d6fac4ad8b64f1f33613dc8b9c0631c93398e41eb892b9eccc09a06faea87b06` |
| `artifacts_runtime/fasttext/embeddings.bin` | `29 MB` | Bảng Embedding `24,805 × 300 × float32` | `c2d026308dacfdefbc5c127c0001f66bc9e17267caac85133732f7784c72634e` |
| `artifacts_runtime/fasttext/cc.vi.300.idx` | `23 MB` | Chỉ mục `2,000,000` từ để seek đĩa `cc.vi.300.bin` | `80cafd9796f4029afce57a1b2c29079b76cc5aaecad70f8cc016d82dfb363ec2` |
| `artifacts_runtime/fasttext/token_to_id.json` & `config.json` | `403 KB` | Từ điển `24,805` token & tham số calibration (`t_bar_*`, `tau_k`) | — |
| `models/exported_model_bamibert/model.onnx` | `1.2 MB` | Graph ONNX của ensemble 5-fold BamiBERT FP32 | `cfc99dec58e212fd4ab7071b73408e345780d25a929d26e68cd6297baaeca90c` |
| `models/exported_model_bamibert/model.onnx.data` | `2.0 GB` | Trọng số ngoài FP32 của BamiBERT (`max_length = 256`) | — |
| `models/exported_model_bamibert/tokenizer.json`, `tokenizer_config.json`, `metadata.json` | `1.4 MB` | Tokenizer BPE & metadata tiền xử lý | — |
| *(Ngoài thư mục repo)* `cc.vi.300.bin` | `6.8 GB` | Từ điển subword fastText tiếng Việt (tùy chọn cho Idle OOV Worker; thiếu vẫn chạy Zero-OOV bình thường) | — |

*(Các file `golden_*.json` trong `artifacts_runtime/` dùng cho `cargo test`; giữ lại hoặc mount cùng thư mục `:ro` bình thường, dung lượng chỉ ~150 KB.)*

### 2.3. Số liệu benchmark tham chiếu (đã đo trên `nt120-api-server` release binary)
| Chỉ số đo thực tế | Giá trị ghi nhận |
| :--- | :--- |
| **Kích thước Docker image (`nt120-api-server:latest`)** | `205 MB` trên đĩa (`52.6 MB` compressed), binary `38 MB` |
| **Idle RSS (TF-IDF + FastText đã nạp, BamiBERT đang ngủ)** | **`82 MB`** (`84,092 KB`) |
| **RSS sau khi nạp BamiBERT FP32** | **`1,780 MB`** (~`1.74 GiB`) |
| **Độ trễ `tfidf` (2 câu)** | `2.93 ms` |
| **Độ trễ `fasttext` (2 câu)** | `1.97 ms` (trực tiếp) / `2.38 ms` (trong Docker container) |
| **Độ trễ `bamibert` (2 câu kèm cold lazy-load từ SSD)** | `2,644.65 ms` (~`2.64 s`) |

---

## 3. Quy Trình Triển Khai Lên VPS Từ Đầu

### Bước 1: Đồng bộ gói bàn giao lên VPS
Từ máy dev (hoặc máy chứa bộ repo), dùng `rsync` để chuyển mã nguồn server + model sang `/opt/nt120` trên VPS (thay `user@vps-ip` bằng thông tin SSH thật của VPS):

```bash
# Tạo thư mục đích trên VPS trước nếu cần: ssh user@vps-ip "sudo mkdir -p /opt/nt120 && sudo chown $USER:$USER /opt/nt120"

rsync -avz --progress \
  server artifacts_runtime models \
  --exclude 'server/target' --exclude 'server/data' \
  user@vps-ip:/opt/nt120/

# Đồng bộ thêm cc.vi.300.bin (6.8 GB) nếu bật cơ chế tự học OOV lúc rảnh:
ssh user@vps-ip "mkdir -p /opt/nt120/fasttext_bin"
rsync -avz --progress \
  /home/tildy/Documents/Projects/NT120/NT120-fastText/embeddings/cc.vi.300.bin \
  user@vps-ip:/opt/nt120/fasttext_bin/cc.vi.300.bin
```

Trên VPS, cấp lại quyền đọc chuẩn và kiểm tra checksum:
```bash
cd /opt/nt120
chmod 644 models/exported_model_bamibert/model.onnx.data
mkdir -p server/data/oov

sha256sum \
  artifacts_runtime/tfidf/tfidf_vocab.bin \
  artifacts_runtime/tfidf/tfidf_weights.bin \
  artifacts_runtime/fasttext/parallel_net.onnx \
  artifacts_runtime/fasttext/embeddings.bin \
  artifacts_runtime/fasttext/cc.vi.300.idx \
  models/exported_model_bamibert/model.onnx
```

### Bước 2: Tạo file `.env` và sinh `API_KEY` mạnh
**Server sẽ từ chối khởi động (`exit != 0`) nếu thiếu hoặc để trống `API_KEY`.**
```bash
cd /opt/nt120/server
cp .env.example .env
# Sinh API_KEY ngẫu nhiên 32 byte hex:
openssl rand -hex 32
```
Mở `/opt/nt120/server/.env` chỉnh tối thiểu 2 dòng sau (để trống `FASTTEXT_BIN_HOST_DIR` trỏ đúng thư mục chứa `cc.vi.300.bin` trên VPS; ví dụ `/opt/nt120/fasttext_bin`):
```dotenv
API_KEY=<dan-chuoi-64-ky-tu-vua-sinh>
PORT=8080
FASTTEXT_BIN_HOST_DIR=/opt/nt120/fasttext_bin
```
Đặt quyền chặt cho `.env` chứa secret:
```bash
chmod 600 /opt/nt120/server/.env
```

> [!IMPORTANT]
> Nếu không muốn lộ cổng `:8080` ra Internet công cộng khi dùng Reverse Proxy ở Bước 4, hãy sửa dòng `ports:` trong `server/docker-compose.yml` thành `127.0.0.1:${PORT:-8080}:8080` để chỉ `localhost` (Caddy/Nginx) truy cập được vào container.

### Bước 3: Build & Khởi chạy container
```bash
cd /opt/nt120/server
docker compose build
docker compose up -d
```
Kiểm tra container đang chạy và trạng thái healthcheck:
```bash
docker compose ps
docker compose logs -f --tail=50
```
Log khởi động thành công sẽ tương tự:
```text
Loaded TF-IDF (nt120-tfidf-v1) and FastText (base vocab + 0 learned OOV); BamiBERT lazy-load=true
NT120 Rust API Server listening on http://0.0.0.0:8080
```

### Bước 4: Cấu hình Reverse Proxy HTTPS (Khuyên dùng cho Chrome Extension)
Chrome Extension hoạt động trên các trang HTTPS (`youtube.com`, `facebook.com`) và dễ bị chặn nếu gọi HTTP thuần tới IP lạ (Mixed Content). Nên trỏ một subdomain (ví dụ `api-nt120.yourdomain.com`) về VPS và bọc TLS:

**Lựa chọn A — Caddy (`/etc/caddy/Caddyfile`, tự cấp SSL Let's Encrypt):**
```caddyfile
api-nt120.yourdomain.com {
    reverse_proxy 127.0.0.1:8080 {
        transport http {
            response_header_timeout 90s
        }
    }
}
```

**Lựa chọn B — Nginx (`/etc/nginx/sites-available/nt120-api` + Certbot):**
```nginx
server {
    listen 80;
    server_name api-nt120.yourdomain.com;

    client_max_body_size 1m;

    location / {
        proxy_pass http://127.0.0.1:8080;
        proxy_http_version 1.1;
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
        proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
        proxy_set_header X-Forwarded-Proto $scheme;

        # Quan trong: BamiBERT cold lazy-load + batch 8 cau tren CPU 1.5 core co the mat 10-30s
        proxy_connect_timeout 10s;
        proxy_send_timeout 90s;
        proxy_read_timeout 90s;
    }
}
```
> [!TIP]
> Không cấu hình header CORS trùng trong Nginx/Caddy! Rust server (`tower-http` `CorsLayer`) đã trả sẵn header CORS cho `GET`, `POST`, `OPTIONS`, `Content-Type`, và `X-API-Key`. Thêm header CORS lần thứ 2 ở proxy sẽ làm trình duyệt báo lỗi duplicate `Access-Control-Allow-Origin`.

### Bước 5: Mở tường lửa tối thiểu (`ufw`)
```bash
sudo ufw allow 22/tcp     # Hoac chi cho phep qua tailscale0
sudo ufw allow 80/tcp     # Cho ACME/HTTP redirect
sudo ufw allow 443/tcp    # HTTPS vao Reverse Proxy
sudo ufw deny 8080/tcp    # Chan truy cap thang cong 8080 tu ben ngoai neu da dung proxy
sudo ufw reload
sudo ufw status
```

---

## 4. Từ Điển Đầy Đủ Biến Môi Trường (`server/src/config.rs` & Docker)

Toàn bộ cấu hình được đọc từ biến môi trường (trong `server/.env` hoặc `docker-compose.yml`):

| Biến môi trường | Mặc định trong Rust (`config.rs`) | Mặc định trong Docker (`docker-compose.yml` / `.env.example`) | Mô tả & Khuyến nghị tinh chỉnh |
| :--- | :--- | :--- | :--- |
| **`API_KEY`** | *(Bắt buộc — không có mặc định)* | `change-me-to-a-strong-secret` | Khóa bí mật bắt buộc cho `/v1/*`. Đổi sang chuỗi ngẫu nhiên `>= 32` ký tự. |
| `PORT` | *(Docker Compose)* | `8080` | Cổng publish ra host của `docker-compose.yml`. |
| `BIND_ADDR` | `0.0.0.0:8080` | `0.0.0.0:8080` | Địa chỉ lắng nghe bên trong binary/container. |
| `TFIDF_DIR` | `../artifacts_runtime/tfidf` | `/app/models/tfidf` | Thư mục chứa `tfidf_meta.json`, `tfidf_vocab.bin`, `tfidf_weights.bin`. |
| `FASTTEXT_DIR` | `../artifacts_runtime/fasttext` | `/app/models/fasttext` | Thư mục chứa `parallel_net.onnx`, `embeddings.bin`, `token_to_id.json`, `config.json`. |
| `BAMIBERT_DIR` | `../models/exported_model_bamibert` | `/app/models/bamibert` | Thư mục chứa BamiBERT ONNX và `tokenizer.json`. |
| `BAMIBERT_MODEL_FILE` | `model.onnx` | `model.onnx` | Tên file ONNX trong `BAMIBERT_DIR`. Đổi thành `model.int8.onnx` nếu dùng bản quantized. |
| `BAMIBERT_ENABLED` | `true` | `true` | Đặt `false` nếu muốn tắt hoàn toàn BamiBERT (ví dụ server RAM thấp). |
| `BAMIBERT_IDLE_SECS` | `600` | `600` | Số giây rảnh trước khi tự giải phóng session BamiBERT khỏi RAM (`0` = giữ luôn không unload). |
| `BAMIBERT_MAX_BATCH` | `4` | `4` | Kích thước mini-batch mỗi lần gọi ORT cho BamiBERT. Giữ `2–4` trên VPS 6 GB RAM để tránh tăng đột biến peak RAM. |
| `BAMIBERT_THREADS` | `2` | `2` | Số intra-op thread ORT cho BamiBERT. Phù hợp với VPS ~1.5–2 core chia sẻ; đặt quá cao gây thrashing CPU. |
| `FASTTEXT_THREADS` | `2` | `2` | Số intra-op thread ORT cho `parallel_net.onnx`. |
| `FASTTEXT_BIN_HOST_DIR` | *(Docker Compose)* | `/home/tildy/.../embeddings` | Thư mục trên **host VPS** chứa file `cc.vi.300.bin` (`6.8 GB`) để mount vào `/app/fasttext_bin:ro`. |
| `FASTTEXT_BIN_PATH` | `None` | `/app/fasttext_bin/cc.vi.300.bin` | Đường dẫn tới `cc.vi.300.bin`. Nếu file không tồn tại, FastText vẫn chạy bình thường ở chế độ Zero-OOV. |
| `FASTTEXT_IDX_PATH` | `None` | `/app/models/fasttext/cc.vi.300.idx` | Đường dẫn tới chỉ mục `cc.vi.300.idx` (`23 MB`). Phải có cả `BIN` và `IDX` thì Idle OOV Worker mới chạy. |
| `OOV_DATA_DIR` | `./data/oov` | `/app/data/oov` | Nơi lưu `oov_pending.json`, `oov_learned.json`, `oov_learned.bin` (`:rw`). |
| `OOV_IDLE_SECS` | `300` | `300` | Thời gian không có request `/v1/*` trước khi Idle OOV Worker bắt đầu tra đĩa. |
| `OOV_MIN_FREQ` | `2` | `2` | Tần suất tối thiểu (đếm trên số bình luận khác nhau có chứa từ đó) để được đưa vào học OOV, lọc typo/rác 1 lần. |
| `OOV_MAX_LEARNED` | `50000` | `50000` | Trần số từ OOV tối đa được học thêm (`50,000 × 300 × 4B ≈ 60 MB` RAM). |
| `MAX_TEXTS_PER_REQUEST` | `32` | `32` | Số câu tối đa cho phép trong 1 request `POST /v1/classify` (vượt quá trả `400 Bad Request`). |
| `CACHE_CAPACITY` | `10000` | `10000` | Số mục cache LRU in-memory (`moka`), key theo `(model, learned_oov_count, sha256(text))`. |
| `MALLOC_ARENA_MAX` | *(glibc env)* | `2` | Giới hạn arena của glibc để tránh giữ RAM phân mảnh sau khi unload BamiBERT. |
| `RUST_LOG` | `info` | `info` | Mức log (`error`, `warn`, `info`, `debug`). |

*(Ngoài ra `RequestBodyLimitLayer` ở `api.rs` khóa cứng thân request tối đa `1 MB` để chống payload quá khổ.)*

---

## 5. Đặc Tả API & Kịch Bản Nghiệm Thu `curl`

### 5.1. Danh sách Endpoint
| Method & Path | Xác thực `X-API-Key` | Mục đích | Mã trả về chính |
| :--- | :---: | :--- | :--- |
| `GET /health` | Không | Kiểm tra server sống, trạng thái nạp từng model, số liệu OOV, phiên bản TF-IDF | `200 OK` |
| `POST /v1/classify` | **Bắt buộc** | Phân loại mảng `texts` (`1..MAX_TEXTS_PER_REQUEST`) bằng `"tfidf"`, `"fasttext"`, hoặc `"bamibert"` | `200 OK`, `400`, `401`, `500`, `503` |
| `GET /v1/assets/tfidf/meta` | **Bắt buộc** | Tải `tfidf_meta.json` (chứa tham số & SHA-256 kiểm toàn vẹn) | `200 OK`, `401` |
| `GET /v1/assets/tfidf/vocab` | **Bắt buộc** | Tải `tfidf_vocab.bin` (`application/octet-stream`, `Cache-Control: max-age=86400`) | `200 OK`, `401` |
| `GET /v1/assets/tfidf/weights` | **Bắt buộc** | Tải `tfidf_weights.bin` (`application/octet-stream`, `Cache-Control: max-age=86400`) | `200 OK`, `401` |

### 5.2. Quy ước nhãn đầu ra (`results[]`)
- `sentiment`: `-1` (Tiêu cực), `0` (Trung tính), `1` (Tích cực)
- `sentiment_proba`: `[p(-1), p(0), p(+1)]` (tổng ≈ `1.0`)
- `toxicity`: `0` (Không độc hại), `1` (Thiếu lịch sự), `2` (Xúc phạm cá nhân), `3` (Thù ghét / Đe dọa)
- `toxicity_proba`: `[p(0), p(1), p(2), p(3)]` (tổng ≈ `1.0`)

### 5.3. Bộ lệnh nghiệm thu 6 bước ngay sau khi deploy
Thay `BASE_URL` (ví dụ `http://127.0.0.1:8080` hoặc `https://api-nt120.yourdomain.com`) và `API_KEY`:

```bash
export BASE_URL="http://127.0.0.1:8080"
export API_KEY="<api-key-trong-.env>"

# 1. Kiem tra /health (ky vong status=ok, bamibert_loaded=false, oov.index_available=true neu co cc.vi.300.bin)
curl -fsS "$BASE_URL/health" | jq .

# 2. Kiem tra chan truy cap khi thieu X-API-Key (bat buoc ra 401)
curl -s -o /dev/null -w "HTTP=%{http_code}\n" -X POST "$BASE_URL/v1/classify" \
  -H "Content-Type: application/json" \
  -d '{"model":"tfidf","texts":["tốt"]}'

# 3. Kiem tra phan loai TF-IDF
curl -fsS -X POST "$BASE_URL/v1/classify" \
  -H "Content-Type: application/json" \
  -H "X-API-Key: $API_KEY" \
  -d '{"model":"tfidf","texts":["Sản phẩm dùng rất tốt 😍","Đồ ngu, cút đi"]}' | jq .

# 4. Kiem tra phan loai FastText + xac nhan LRU cache hit o lan goi thu 2 (cached_count = 2)
curl -fsS -X POST "$BASE_URL/v1/classify" \
  -H "Content-Type: application/json" \
  -H "X-API-Key: $API_KEY" \
  -d '{"model":"fasttext","texts":["Sản phẩm dùng rất tốt 😍","Đồ ngu, cút đi"]}' | jq .

curl -fsS -X POST "$BASE_URL/v1/classify" \
  -H "Content-Type: application/json" \
  -H "X-API-Key: $API_KEY" \
  -d '{"model":"fasttext","texts":["Sản phẩm dùng rất tốt 😍","Đồ ngu, cút đi"]}' | jq '{cached_count, latency_ms}'

# 5. Kiem tra BamiBERT lazy-load + kiem tra /health thay bamibert_loaded=true
curl -fsS -X POST "$BASE_URL/v1/classify" \
  -H "Content-Type: application/json" \
  -H "X-API-Key: $API_KEY" \
  -d '{"model":"bamibert","texts":["Sản phẩm dùng rất tốt 😍","Đồ ngu, cút đi"]}' | jq .
curl -fsS "$BASE_URL/health" | jq .models

# 6. Kiem tra endpoint tai goi TF-IDF cho Extension
curl -fsS -H "X-API-Key: $API_KEY" "$BASE_URL/v1/assets/tfidf/meta" | jq '{version, vocab_bytes, weights_bytes}'
```

---

## 6. Vận Hành Hằng Ngày & Bảo Trì

### 6.1. Giám sát tài nguyên & log
```bash
# Xem RAM/CPU container theo thoi gian thuc
docker stats nt120-api-server

# Xem log cac su kien lazy-load / unload BamiBERT va Idle OOV Worker
docker compose -f /opt/nt120/server/docker-compose.yml logs -f --since 1h
```
Các thông điệp log vận hành quan trọng cần nắm:
- `Lazy-loading BamiBERT from ...` → BamiBERT vừa được nạp theo yêu cầu đầu tiên.
- `Unloaded idle BamiBERT session and trimmed memory back to OS` → Sau `BAMIBERT_IDLE_SECS` không có traffic BamiBERT, RAM đã tự thu hồi từ `~1.78 GB` về `~82–150 MB`.
- `Idle OOV worker learned N new token vector(s) from disk` → Worker rảnh đã tra xong `N` từ mới từ `cc.vi.300.bin` và hot-update vào RAM + ghi đĩa.
- `User traffic detected; yielding idle OOV lookup early` → Có request mới từ user trong lúc tra OOV → worker tự nhường CPU/IO ngay lập tức.

### 6.2. Quản lý & sao lưu dữ liệu tự học OOV (`server/data/oov/`)
Thư mục `server/data/oov/` trên host chứa 3 file bền vững qua các lần restart:
- `oov_pending.json`: bảng đếm tần suất từ mới chưa đủ điều kiện hoặc đang chờ rảnh (được flush mỗi 60s khi dirty và khi graceful shutdown `SIGTERM`/`SIGINT`).
- `oov_learned.json`: mảng các token đã học (tối đa `OOV_MAX_LEARNED`, mặc định `50,000`).
- `oov_learned.bin`: mảng vector `float32` tương ứng (`N × 300 × 4` byte).

**Sao lưu định kỳ:**
```bash
tar -czf "/opt/nt120/backups/oov-$(date +%F).tar.gz" -C /opt/nt120/server/data oov
```
**Reset dữ liệu OOV (chỉ làm khi muốn xóa sạch từ điển đã học động):**
```bash
cd /opt/nt120/server
docker compose stop nt120-api
rm -f data/oov/oov_pending.json data/oov/oov_learned.json data/oov/oov_learned.bin
docker compose start nt120-api
```

### 6.3. Xoay vòng (Rotate) `API_KEY`
1. Sinh key mới (`openssl rand -hex 32`) và cập nhật `API_KEY=` trong `/opt/nt120/server/.env`.
2. Khởi động lại container để nạp env mới:
   ```bash
   cd /opt/nt120/server
   docker compose up -d --force-recreate
   ```
3. Cập nhật lại `X-API-Key` trong Popup của Chrome Extension và bấm **Lưu & Kiểm tra**.

### 6.4. Nâng cấp server khi có code mới
```bash
cd /opt/nt120/server
docker compose build
docker compose up -d
```
Vì `oov_learned.{json,bin}` nằm trên volume `./data/oov` và model nằm trên volume `:ro`, việc rebuild image giữ nguyên toàn bộ trạng thái OOV đã học.

### 6.5. Tùy chọn chuyển BamiBERT sang INT8 (nếu CPU 1.5 core bị chậm hoặc cần giảm RAM thêm)
Nếu tải thực tế có nhiều request BamiBERT và latency FP32 trên 1.5 core chưa đủ nhanh, trên máy có Python + `onnxruntime` chạy:
```bash
python3 tools/quantize_bamibert_int8.py \
  --input models/exported_model_bamibert/model.onnx \
  --output models/exported_model_bamibert/model.int8.onnx
```
Copy `model.int8.onnx` vào `/opt/nt120/models/exported_model_bamibert/` trên VPS, sửa `.env` thành:
```dotenv
BAMIBERT_MODEL_FILE=model.int8.onnx
```
Sau đó `docker compose up -d --force-recreate`. *(Lưu ý: cần tự đánh giá lại F1 trên tập mẫu nếu yêu cầu độ chính xác tuyệt đối như bản FP32.)*

---

## 7. Playbook Xử Lý Sự Cố (Troubleshooting)

| Triệu chứng | Nguyên nhân thường gặp | Cách kiểm tra & xử lý |
| :--- | :--- | :--- |
| Container thoát ngay khi khởi động (`Exit 1`) | Thiếu `API_KEY` trong `.env` hoặc sai đường dẫn mount model / lỗi quyền `model.onnx.data` | Chạy `docker compose logs nt120-api`. Kiểm tra `.env` có `API_KEY` khác rỗng và chạy `chmod 644` cho các file trong `models/exported_model_bamibert/`. |
| Lỗi `Illegal instruction (core dumped)` khi chạy binary | CPU máy ảo không bật cờ **AVX2** (prebuilt ONNX Runtime của `ort` yêu cầu AVX2 trên `x86_64`) | Chạy `grep -o avx2 /proc/cpuinfo \| head -n 1`. Nếu trống, yêu cầu nhà cung cấp VPS bật `host-passthrough` / `x86-64-v3` CPU flag. |
| `GET /health` báo `oov.index_available: false` | Thiếu `cc.vi.300.bin` hoặc `FASTTEXT_BIN_HOST_DIR` trong `.env` trỏ sai thư mục | Kiểm tra `ls -lh $FASTTEXT_BIN_HOST_DIR/cc.vi.300.bin` và đối chiếu volume mount trong container: `docker exec nt120-api-server ls -lh /app/fasttext_bin /app/models/fasttext`. |
| Extension báo `401 Unauthorized` dù đã nhập key | Dư khoảng trắng/ký tự xuống dòng trong `.env` hoặc Popup chưa bấm **Lưu & Kiểm tra** | Kiểm tra `API_KEY` trong `.env` không bọc dấu ngoặc thừa nếu không cần; kiểm tra bằng lệnh `curl` mục 5.3 bước 3. |
| Request `bamibert` đầu tiên bị `504 Gateway Timeout` | Timeout ở Nginx/Caddy mặc định (60s) hoặc CPU VPS đang bị throttle lúc vừa lazy-load vừa suy luận batch lớn | Tăng `proxy_read_timeout 90s` ở Nginx (hoặc `response_header_timeout 90s` ở Caddy), giảm `BAMIBERT_MAX_BATCH=2`, hoặc chuyển sang `model.int8.onnx`. |
| RAM container tiến sát `5500m` hoặc bị OOM (`Exit 137`) | Tăng `BAMIBERT_MAX_BATCH` quá cao hoặc tắt `BAMIBERT_IDLE_SECS` trong khi swap nhỏ | Giữ `BAMIBERT_MAX_BATCH <= 4`, `BAMIBERT_THREADS=2`, `MALLOC_ARENA_MAX=2`, và `BAMIBERT_IDLE_SECS=300..600`. Nếu VPS chỉ cần nhẹ tối đa, đặt `BAMIBERT_ENABLED=false`. |
| Container `unhealthy` khi mới bật | Kiểm tra endpoint `http://127.0.0.1:8080/health` bên trong container xem port `BIND_ADDR` có bị đổi khỏi `8080` không | Giữ nguyên `BIND_ADDR=0.0.0.0:8080` trong container; chỉ đổi cổng ra ngoài qua biến `PORT=` trong `.env`. |
| Idle OOV Worker không học thêm từ mới nào | Không có request đủ `5 phút`? Hoặc các từ đều mới xuất hiện `1` lần (`< OOV_MIN_FREQ=2`)? Hoặc đã chạm trần `50,000` | Gọi `curl -s $BASE_URL/health \| jq .oov` để xem `pending_total`, `pending_eligible`, `learned_count`, `max_learned`. |

---

## 8. Checklist Ký Nhận Bàn Giao Vận Hành

- [ ] Đã kiểm tra đủ 3 nhóm artifact (`artifacts_runtime/tfidf`, `artifacts_runtime/fasttext`, `models/exported_model_bamibert`) khớp SHA-256 và `chmod 644` cho `model.onnx.data`.
- [ ] Đã đặt `API_KEY` ngẫu nhiên mạnh (`chmod 600 .env`) và đồng bộ `cc.vi.300.bin` (nếu dùng Idle OOV Worker).
- [ ] `docker compose ps` hiển thị trạng thái **`Up (healthy)`**.
- [ ] `GET /health` trả `status: "ok"`, `models.tfidf: true`, `models.fasttext: true`, `models.bamibert_available: true`.
- [ ] Gọi `POST /v1/classify` không có `X-API-Key` trả chính xác **`401`**.
- [ ] Đã test thành công cả 3 model (`tfidf`, `fasttext`, `bamibert`) và xác nhận Extension tải được gói `TF-IDF Local` qua `/v1/assets/tfidf/*`.
- [ ] Reverse proxy HTTPS và tường lửa `ufw` đã chặn truy cập trực tiếp cổng `:8080` từ Internet (nếu dùng proxy).
- [ ] Đã thiết lập lịch sao lưu thư mục `server/data/oov/`.

---

## 9. Triển Khai Trên Muse VM (`muse.ai` — Không Docker, Vượt `HTTPS_PROXY`, Tự Khôi Phục Trong `~3s`)

Khi chạy trên máy ảo **Muse** có các đặc thù:
- Chỉ ra Internet qua `HTTP_PROXY` / `HTTPS_PROXY` hệ thống (`cloudflared` và `zrok` bị lỗi qua proxy, Tailscale của Muse không có `funnel`).
- Thư mục chính `~` (`150 GB`) **được giữ lại** khi thay máy ảo, nhưng **tiến trình đang chạy** và cấu hình ngoài `~` (`/etc/systemd`, `/var/spool/cron`, `/var/lib/docker`) **bị mất**.

Giải pháp tích hợp sẵn trong `nt120-api-server` và thư mục `relay/`:
1. **Cloudflare Workers + SQLite Durable Objects (`relay/`)** làm cầu nối HTTPS/WSS 24/7 (gói **Free 0đ, không cần thẻ tín dụng**, `100,000` req/ngày, Hibernation API giữ kết nối không tốn quota lúc rảnh).
2. **Rust Outbound Relay Client tích hợp thẳng trong `nt120-api-server`** (`server/src/relay_client.rs`): chủ động nối `wss://.../\_tunnel` ra Cloudflare cổng `443` **qua `HTTP CONNECT` dùng `HTTPS_PROXY` hệ thống** (TLS pure-Rust `rustls` — không cần `libssl` hay `cloudflared`).
3. **Bộ script tự khôi phục trong `~/nt120/`** (`server/scripts/`): `ensure_up.sh`, `watchdog.sh`, `install_muse_home.sh` dùng `flock`, giữ lại systemd user unit trong `~/.config/systemd/user/`, tự cài lại user `crontab`, và móc 1 dòng vào `~/.bashrc` + `~/.profile`.

### Bước 9.1 — Deploy Relay lên Cloudflare Workers (chỉ làm 1 lần từ máy cá nhân)
```bash
cd relay
npm install
npx wrangler login        # Đăng nhập tài khoản Cloudflare miễn phí (không cần thẻ)
npx wrangler deploy       # In ra URL cố định, vd: https://nt120-api-relay.<user>.workers.dev

# Đặt 2 secret bắt buộc:
openssl rand -hex 32      # -> dán giá trị này cho RELAY_SECRET
npx wrangler secret put RELAY_SECRET
npx wrangler secret put API_KEY
```

*(Để Chrome Extension tải gói TF-IDF Local `18 MB` qua CDN miễn phí không đi qua WebSocket 1 MB frame limit:)*
Upload 3 file `artifacts_runtime/tfidf/{tfidf_meta.json,tfidf_vocab.bin,tfidf_weights.bin}` lên **GitHub Releases** (hoặc **Cloudflare Pages**), rồi đặt URL thư mục vào `TFIDF_ASSETS_BASE_URL` trong [wrangler.toml](file:///home/tildy/Documents/Projects/NT120/NT120-Extension/relay/wrangler.toml) và chạy lại `npx wrangler deploy`.

### Bước 9.2 — Chuẩn bị gói tự chứa `~/nt120/` trên Muse VM (không cần Docker)
```bash
mkdir -p ~/nt120/bin ~/nt120/data/oov ~/nt120/logs ~/nt120/run
```
Copy các thành phần sau từ máy `tildy` vào `~/nt120/` trên Muse:
- Binary release: `server/target/release/nt120-api-server` → `~/nt120/bin/nt120-api-server` (binary đã static-link ONNX Runtime & `rustls`, không phụ thuộc `libssl`)
- Scripts: `server/scripts/{ensure_up.sh,watchdog.sh,install_muse_home.sh}` → `~/nt120/`
- Models: `artifacts_runtime/` → `~/nt120/artifacts_runtime/`, `models/exported_model_bamibert/` → `~/nt120/models/exported_model_bamibert/` (`chmod 644` cho `model.onnx.data`), và `cc.vi.300.bin` → `~/nt120/fasttext_bin/cc.vi.300.bin`

Tạo `~/nt120/.env` (`chmod 600 ~/nt120/.env`):
```dotenv
API_KEY=<dung-gia-tri-API_KEY-da-nap-vao-wrangler>
BIND_ADDR=127.0.0.1:8080
PORT=8080

# Kich hoat outbound WebSocket tunnel qua HTTPS_PROXY cua Muse:
RELAY_URL=wss://nt120-api-relay.<user>.workers.dev/_tunnel
RELAY_SECRET=<dung-gia-tri-RELAY_SECRET-da-nap-vao-wrangler>
# De trong RELAY_PROXY de tu dong lay HTTPS_PROXY / HTTP_PROXY cua he thong Muse
RELAY_PROXY=

BAMIBERT_ENABLED=true
BAMIBERT_IDLE_SECS=600
BAMIBERT_MAX_BATCH=4
BAMIBERT_THREADS=2
FASTTEXT_THREADS=2
OOV_IDLE_SECS=300
OOV_MIN_FREQ=2
OOV_MAX_LEARNED=50000
MALLOC_ARENA_MAX=2
RUST_LOG=info
```

### Bước 9.3 — Cài đặt cơ chế tự khôi phục & kiểm tra
```bash
cd ~/nt120
./install_muse_home.sh
```
Lệnh này sẽ tự động:
1. Tạo `~/.config/systemd/user/nt120-api.service` (nằm trong `~`, sống sót qua lần thay VM).
2. Thêm hook nền 1 dòng vào `~/.bashrc` & `~/.profile` để tự chạy `ensure_up.sh --quiet` ngay khi VM mới có phiên shell/SSH đầu tiên.
3. Chạy `ensure_up.sh` (khóa `flock`, khởi động `watchdog.sh` + `nt120-api-server`, tự cài lại user `crontab` mỗi 2 phút).

**Kiểm tra đầu-cuối qua Cloudflare URL công khai (từ bất kỳ máy nào của người thứ 3):**
```bash
curl -fsS https://nt120-api-relay.<user>.workers.dev/health
curl -fsS -X POST https://nt120-api-relay.<user>.workers.dev/v1/classify \
  -H "Content-Type: application/json" \
  -H "X-API-Key: <API_KEY>" \
  -d '{"model":"fasttext","texts":["Sản phẩm quá tốt 😍"]}'
```

**Test diễn tập tự khôi phục sau khi thay VM:**
```bash
# Giả lập VM bị thay (giết sạch tiến trình đang chạy)
kill -9 "$(cat ~/nt120/run/watchdog.pid)" "$(cat ~/nt120/run/server.pid)" 2>/dev/null || true
# Chạy lại ensure_up (hoặc mở shell mới) -> tự dựng lại sau ~2-3s:
~/nt120/ensure_up.sh
tail -n 20 ~/nt120/logs/server.log
```

*(Ghi chú: Để **tự thức dậy 100% Zero-Touch** ngay cả khi chưa ai mở SSH/shell sau khi Muse vừa thay VM, bạn có thể tạo 1 workflow GitHub Actions cron chạy mỗi 5 phút gọi `curl -fsS https://nt120-api-relay.<user>.workers.dev/health`: nếu lỗi 502 thì gửi thông báo Telegram/Discord hoặc SSH vào kích `~/nt120/ensure_up.sh`.)*
