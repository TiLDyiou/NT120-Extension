# ĐẶC TẢ PIPELINE PHÂN LOẠI ĐA NHIỆM (SENTIMENT & TOXICITY)

## 1. TIỀN XỬ LÝ DỮ LIỆU (MINIMALIST PREPROCESSING)

- **Đồng nhất bảng mã (Unicode NFC & Lọc ký tự điều khiển):**
  - **Cơ chế:** Chuyển toàn bộ văn bản về chuẩn dựng sẵn NFC; loại bỏ ký tự BOM đầu file, ký tự trắng không độ rộng (zero-width space) và các mã điều khiển ẩn.
  - **Mục đích:** Đảm bảo các từ tiếng Việt hiển thị giống nhau luôn tạo ra cùng một chuỗi token, tránh phân mảnh từ vựng do lệch bảng mã.
- **Làm sạch nhiễu phi ngôn ngữ:**
  - **Cơ chế:** Xóa thẻ HTML, đường dẫn URL và gộp các khoảng trắng liên tiếp thành một khoảng trắng duy nhất.
  - **Mục đích:** Loại bỏ rác kỹ thuật sinh ra trong quá trình thu thập dữ liệu mà không làm thay đổi cấu trúc câu.
- **Bảo toàn nguyên trạng tín hiệu ngôn ngữ tự nhiên:**
  - **Cơ chế:** Không tách từ thủ công; giữ nguyên chữ viết hoa, dấu câu lặp lại, biểu tượng cảm xúc (emoji) và từ lóng/viết tắt (teencode).
  - **Mục đích:** Giữ lại toàn bộ tín hiệu biểu cảm nguyên bản (viết hoa toàn câu, spam dấu chấm than/chấm hỏi) để đánh giá đúng năng lực tự thân của bộ tách từ subword và mô hình gốc.
- **Khử trùng lặp trước khi chia tập (Pre-split Deduplication):**
  - **Cơ chế:** Đối chiếu và loại bỏ các bình luận trùng khớp hoàn toàn sau bước chuẩn hóa văn bản, thực hiện trước khi chia tập dữ liệu.
  - **Mục đích:** Triệt tiêu rò rỉ dữ liệu (Data Leakage) giữa tập huấn luyện và tập kiểm định/đánh giá.
- **Đệm động theo lô (Dynamic Padding):**
  - **Cơ chế:** Đệm token `<pad>` theo độ dài thực tế của câu dài nhất trong từng lô (batch) thay vì đệm cứng toàn bộ tập dữ liệu về ngưỡng trần.
  - **Mục đích:** Giảm khối lượng tính toán dư thừa trên các vị trí trống và tăng tốc độ huấn luyện mà không làm mất thông tin.

---

## 2. KIẾN TRÚC HỌC ĐA NHIỆM (MULTI-TASK ARCHITECTURE)

- **Tổng hợp đa tầng đặc trưng (Multi-Layer Feature Fusion):**
  - **Cơ chế:** Trích xuất và kết hợp biểu diễn ẩn từ các tầng cuối của bộ mã hóa (Encoder) thay vì chỉ sử dụng tầng cuối cùng.
  - **Mục đích:** Kết hợp đồng thời đặc trưng từ vựng/cú pháp bề mặt ở các tầng dưới (nhạy với từ ngữ độc hại, chửi thề) và đặc trưng ngữ nghĩa toàn cục ở tầng trên cùng (nhạy với sắc thái tình cảm).
- **Gộp thông tin bằng cơ chế chú ý có mặt nạ (Masked Attention Pooling):**
  - **Cơ chế:** Tính trọng số chú ý cho từng token trong câu, gán giá trị âm vô cùng cho các vị trí `<pad>` trước khi chuẩn hóa xác suất (Softmax), sau đó lấy trung bình có trọng số để tạo vector đại diện câu.
  - **Mục đích:** Quét toàn bộ câu để tập trung vào các từ khóa mang tính quyết định ở bất kỳ vị trí nào, đồng thời ngăn chặn hoàn toàn việc cộng lẫn các token đệm vào vector biểu diễn.
- **Nhánh suy luận chuyên biệt (Task-Specific Heads):**
  - **Cơ chế:** Tách vector biểu diễn chung thành hai nhánh độc lập cho Sentiment và Toxicity. Mỗi nhánh đi qua cụm biến đổi riêng: `Linear → GELU → LayerNorm`.
  - **Mục đích:** Tách biệt không gian đặc trưng của hai nhiệm vụ, giải quyết xung đột ngữ nghĩa trên các câu phê bình lịch sự (cảm xúc tiêu cực nhưng không độc hại).
- **Dropout đa mẫu (Multi-Sample Dropout):**
  - **Cơ chế:** Đưa đặc trưng của mỗi nhánh qua nhiều mặt nạ Dropout độc lập song song, thực hiện dự đoán trên từng luồng rồi lấy trung bình cộng kết quả đầu ra.
  - **Mục đích:** Giảm phương sai dự đoán, tăng tốc độ hội tụ và chống học vẹt (overfitting) trên các lớp thiểu số.

---

## 3. XỬ LÝ LỆCH LỚP & RANH GIỚI MỜ (IMBALANCE & AMBIGUITY HANDLING)

- **Nhánh Toxicity — Hiệu chỉnh Logit theo tần suất lớp (Logit-Adjusted Cross-Entropy):**
  - **Cơ chế:** Cộng bù một lượng tỷ lệ với logarit tần suất xuất hiện của từng lớp (điều chỉnh qua hệ số τ) trực tiếp vào giá trị dự đoán thô (logits) trước khi tính Cross-Entropy.
  - **Mục đích:** Mở rộng biên quyết định cho các mức độ độc hại hiếm gặp một cách mượt mà, tránh hiện tượng nổ đạo hàm (gradient explosion) thường gặp khi nhân trọng số nghịch đảo trực tiếp vào hàm mất mát.
- **Nhánh Sentiment — Làm mịn nhãn (Label-Smoothed Cross-Entropy):**
  - **Cơ chế:** Phân bổ một phần nhỏ xác suất mục tiêu (hệ số ε) từ nhãn đúng sang các nhãn còn lại.
  - **Mục đích:** Giảm sự tự tin cực đoan của mô hình tại vùng ranh giới chủ quan, chồng lấn giữa các sắc thái cảm xúc (đặc biệt giữa Trung tính và Tiêu cực).

---

## 4. HÀM MỤC TIÊU TỔNG HỢP (JOINT OBJECTIVE FUNCTION)

- **Tổ hợp mất mát có kiểm soát:**
  - **Cơ chế:** Kết hợp hàm mất mát của hai nhánh thông qua tổ hợp tuyến tính có trọng số cố định khớp với thước đo đánh giá (hoặc cơ chế tự cân bằng có kẹp biên độ trên/dưới).
  - **Mục đích:** Duy trì sự cân bằng đạo hàm giữa hai nhiệm vụ có cùng bản chất Cross-Entropy, ngăn chặn việc mô hình dồn toàn bộ trọng số vào nhánh dễ tối ưu hơn và gây học vẹt trên các lớp hiếm.

---

## 5. CHIẾN LƯỢC HUẤN LUYỆN & KIỂM ĐỊNH (TRAINING & VALIDATION STRATEGY)

- **Chia tập phân tầng theo tổ hợp nhãn (Jointly Stratified Splitting):**
  - **Cơ chế:** Phân chia dữ liệu dựa trên tổ hợp nhãn ghép `(Sentiment, Toxicity)`, đồng thời gom nhóm dự phòng đối với các tổ hợp nhãn có số lượng mẫu quá nhỏ trước khi chia.
  - **Mục đích:** Giữ nguyên phân phối đồng thời của cả hai nhãn trên mọi tập con mà không gây lỗi chia tập trên các tổ hợp cực hiếm.
- **Tốc độ học phân tầng (Differential Learning Rate):**
  - **Cơ chế:** Thiết lập tốc độ học thấp cho bộ khung ngôn ngữ gốc (Backbone) và tốc độ học cao hơn cho các nhánh suy luận mới khởi tạo (Heads).
  - **Mục đích:** Bảo tồn tri thức tiếng Việt đã được tiền huấn luyện của bộ khung gốc (tránh Catastrophic Forgetting) trong khi cho phép hai nhánh phân loại mới hội tụ nhanh.
- **Tối ưu hóa và điều hòa đạo hàm (Optimization & Gradient Control):**
  - **Cơ chế:** Sử dụng bộ tối ưu AdamW kèm suy giảm trọng số (Weight Decay), lịch trình tăng tốc độ học tuyến tính đầu chu kỳ (Warmup) kết hợp giảm dần theo hàm Cosine, và cắt ngưỡng chuẩn đạo hàm (Gradient Clipping).
  - **Mục đích:** Ổn định quá trình cập nhật trọng số ở giai đoạn đầu khi hai nhánh mới chưa khớp với bộ khung gốc, đồng thời chặn đứng các xung đột đạo hàm đột biến giữa hai nhiệm vụ.
- **Dừng sớm đa mục tiêu (Composite Early Stopping):**
  - **Cơ chế:** Lưu trạng thái mô hình tốt nhất và dừng huấn luyện dựa trên điểm số tổng hợp có trọng số từ Macro-F1 của cả hai nhánh trên tập kiểm định.
  - **Mục đích:** Chọn đúng thời điểm cả hai nhiệm vụ cùng đạt hiệu năng đỉnh, tránh hiện tượng một nhánh đã học vẹt trong khi nhánh kia chưa hội tụ xong.
- **Học kết hợp chéo (K-Fold Cross-Validation Ensemble):**
  - **Cơ chế:** Huấn luyện các mô hình độc lập trên K phần dữ liệu giao thoa, sau đó lấy trung bình cộng phân phối xác suất của toàn bộ K mô hình khi suy luận.
  - **Mục đích:** Giảm thiểu sai số ngẫu nhiên giữa các lần chia tập và nâng cao tính ổn định trên dữ liệu thực tế.

---

## 6. ĐÁNH GIÁ & SUY LUẬN (EVALUATION & INFERENCE)

- **Hiệu chỉnh Logit hậu kỳ cho lớp cực hiếm (Post-hoc Logit Adjustment):**
  - **Cơ chế:** Trong quá trình huấn luyện, nhánh Toxicity dùng `τ = 1.0` giúp bảo toàn độ nhạy (Recall) và khả năng tách lớp (PR-AUC) cho lớp cực hiếm `Extremely Toxic (3)` (`0.66%` dữ liệu), nhưng tạo nhiều cảnh báo giả trên câu sạch. Ở giai đoạn suy luận, cộng thêm lượng bù `bias_3 = (τ_train - τ_3) × log(prior_3) ≈ -3.2627` (với `τ_3 = 0.35`, `prior_3 = 246 / 37,230`) trực tiếp vào logit lớp 3 trước Softmax của từng fold, rồi lấy trung bình cộng xác suất 5 fold và chọn `argmax`.
  - **Nguyên tắc chọn tham số:** Giá trị `τ_3 = 0.35` được dò thuần trên tập kiểm định chéo Out-of-Fold (OOF — 7,450 mẫu phân tầng đều cả 5 fold, cải thiện 5/5 fold), hoàn toàn không chạm tập Challenge để triệt tiêu rò rỉ dữ liệu.
- **Hệ thống thước đo đánh giá:**
  - **Macro-F1:** Thước đo chính, đánh giá bình đẳng hiệu năng của mọi lớp bất kể số lượng mẫu nhiều hay ít.
  - **Per-class F1:** Theo dõi chi tiết năng lực phân loại trên từng mức độ cảm xúc và từng cấp độ độc hại.
  - **PR-AUC (Precision-Recall AUC):** Đánh giá chất lượng phân tách các lớp độc hại thiểu số độc lập với ngưỡng quyết định.
  - **Confusion Matrix:** Ma trận nhầm lẫn phục vụ kiểm tra trực quan các lỗi giao thoa giữa hai chiều cảm xúc và độc hại.

---

## 7. ĐÓNG GÓI MÔ HÌNH ĐỘC LẬP (STANDALONE ONNX BUNDLE)

- **Gộp 5-Fold Ensemble FP32 thành 1 đồ thị ONNX duy nhất (`export_onnx.py`):**
  - **Cơ chế:** Đóng gói cả 5 fold `Qualcomm-AI-Research/BamiBERT` (dạng FP32 nguyên bản, không lượng tử hóa mất mát) kèm bước cộng bù hậu kỳ `τ_3 = 0.35`, Softmax từng fold và trung bình cộng xác suất vào duy nhất `exported_model/model.onnx` + file trọng số ngoài `exported_model/model.onnx.data` (~1.99 GB), đi kèm `tokenizer.json` và `metadata.json`.
  - **Mục đích:** Chạy hoàn toàn offline, không phụ thuộc Python/PyTorch, sẵn sàng tích hợp trực tiếp vào backend Rust (`ort` + `tokenizers`) với sai số số học `< 1e-6` so với PyTorch FP32.

---

## 8. KẾT QUẢ BENCHMARK (BACKBONE: `Qualcomm-AI-Research/BamiBERT`)

### 8.1. Kiểm định chéo 5-Fold trên tập Train + Valid (37,230 mẫu)
- **5-Fold Mean Composite Macro-F1 (`τ = 1.0`, `result/best_metrics.json`):** `0.6648 ± 0.0045` (`Fold 1..5`: `0.6590`, `0.6670`, `0.6597`, `0.6696`, `0.6686`).
  - Sentiment Macro-F1: `0.7293` (`Negative`: `0.6119` | `Neutral`: `0.7957` | `Positive`: `0.7803`).
  - Toxicity Macro-F1: `0.6002` (`Clean`: `0.9466` | `Toxic`: `0.5799` | `Very Toxic`: `0.6819` | `Extremely Toxic`: `0.1925`).
- **Tối ưu hậu kỳ trên OOF phân tầng (7,450 mẫu, 5/5 fold đều tăng):** Chuyển `τ_3 = 1.00 → 0.35` nâng Toxicity Macro-F1 từ `0.6020 → 0.6528` (`+0.0508`), giảm báo nhầm câu sạch thành lớp 3 từ `156 → 11` câu (`-93%`).

### 8.2. Đánh giá cuối cùng trên tập Challenge độc lập (3,237 mẫu — 5-Fold Ensemble)

| Chỉ số | 5-Fold gốc (`τ_3 = 1.00`) | 5-Fold + Post-hoc (`τ_3 = 0.35`) | Chênh lệch |
|---|---:|---:|---:|
| **Composite Macro-F1** | 0.6701 | **0.6837** | **+0.0136** |
| **Sentiment Macro-F1** | 0.6883 | **0.6883** | 0.0000 |
| • Negative (-1) / Neutral (0) / Positive (1) | 0.5894 / 0.7239 / 0.7517 | 0.5894 / 0.7239 / 0.7517 | Giữ nguyên |
| **Toxicity Macro-F1** | 0.6520 | **0.6792** | **+0.0272** |
| • Clean (0) F1 \| PR-AUC | 0.9590 \| 0.9897 | **0.9613** \| 0.9897 | +0.0023 |
| • Toxic (1) F1 \| PR-AUC | 0.6294 \| 0.6910 | **0.6383** \| **0.7025** | +0.0089 |
| • Very Toxic (2) F1 \| PR-AUC | 0.6557 \| 0.7137 | 0.6520 \| 0.7108 | -0.0037 |
| • Extremely Toxic (3) F1 \| PR-AUC | 0.3636 \| 0.3853 | **0.4651** \| **0.4255** | **+0.1015** |
| **Toxicity Accuracy (4 lớp)** | 90.45% | **91.23%** | **+0.78%** |
| **Phân biệt Sạch vs Độc hại (nhị phân)** | 93.08% | **93.42%** | **+0.34%** |
| **Câu Sạch bị báo nhầm lớp 3** | 34 câu | **2 câu** | **-94%** |
| **Phê bình lịch sự bị nhầm Toxic (651 mẫu)** | 9.98% (65) | **7.99% (52)** | **-1.99%** |
| **Khen có từ thô bắt đúng Toxic (51 mẫu)** | 88.24% (45) | 86.27% (44) | -1.97% |

*(Chi tiết dự đoán và thống kê lưu tại `result/challenge_predictions.csv` và `result/challenge_metrics.json`.)*
