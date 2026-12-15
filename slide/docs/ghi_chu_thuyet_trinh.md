# Ghi chú thuyết trình — NT120 (Phân loại thái độ & độc hại bình luận tiếng Việt)

Slide chỉ ghi ý chính. File này là phần **người trình bày nói thêm** cho từng slide.
Chi tiết số liệu lấy từ `docs/*_metric.json` và `docs/*_pipeline.md`.

---

## 1. Bài toán: phân loại hai trục
- Đầu vào: một bình luận tiếng Việt. Đầu ra: **2 nhãn cùng lúc**.
- Sentiment: -1 tiêu cực, 0 trung tính, +1 tích cực.
- Toxicity: 0 không độc hại, 1 thiếu lịch sự, 2 xúc phạm, 3 thù ghét / đe dọa.

## 2. Mục tiêu
- **Hiệu năng và chi phí**: so độ chính xác, dung lượng bộ nhớ, tốc độ suy luận của 3 thế hệ mô hình.
- **Lệch lớp Toxicity**: kiểm chứng kỹ thuật cân bằng lớp và hiệu chỉnh ngưỡng cho lớp hiếm.

## 3. Bộ dữ liệu
- 37.230 câu (train + valid). Mức 0 chiếm 88,12%, mức 3 chỉ 0,66% (246 câu) → **lệch 133,4 lần**.
- Sentiment: tiêu cực 20,55%, trung tính 48,68%, tích cực 30,77%.
- Vì lệch mạnh nên mọi bước đều dùng **Macro-F1** (lớp hiếm có trọng lượng ngang lớp đông).
- Tập challenge 3.237 câu, đánh giá mù một lần, không trùng dữ liệu huấn luyện.

## 4. Mô hình 1 — TF-IDF + LinearSVC
- Word n-gram (cụm từ vựng) + char n-gram (chuỗi ký tự con, bắt từ viết sai / viết tắt).
- Lọc đặc trưng cân bằng lớp: giữ từ khóa đặc trưng của lớp hiếm khi rút gọn chiều (111.675 cột).
- LinearSVC biên lớn → Platt scaling đổi sang xác suất → **nhân ngưỡng** trục Toxicity để nâng recall lớp hiếm.
- Công thức: xem phụ lục.

## 5. Mô hình 2 — fastText + Bi-GRU + Conv1D
- Nhúng fastText 300 chiều từ ký tự con → tự sinh vector cho từ ngoài từ điển / viết sai.
- Bi-GRU: ngữ cảnh toàn câu. Conv1D: cụm từ ghép 2–3 âm tiết.
- Masked pooling (max + trung bình, bỏ phần đệm).
- Trọng số lớp làm dịu (lớp 3 chỉ nặng ~11,5 lần thay vì >130 lần) + temperature scaling.
- Kết quả trung bình 3 seed.

## 6. Mô hình 3 — BamiBERT đa nhiệm
- Backbone BamiBERT (Transformer) → gộp đa tầng + chú ý có mặt nạ.
- Hai nhánh riêng: Sentiment (làm mịn nhãn), Toxicity (bù tần suất lớp — logit adjustment).
- Tổ hợp 5 fold, hậu chỉnh logit lớp 3 với **τ₃ = 0,35**.
- τ₃ được dò trên OOF 7.450 mẫu, **không chạm tập challenge** → không rò rỉ dữ liệu (dễ bị hỏi).

## 7. Kết quả trên tập challenge
| Mô hình | Sentiment F1 | Toxicity F1 | Composite |
|---|---|---|---|
| TF-IDF + LinearSVC | 0,6355 | 0,6644 | 0,6500 |
| fastText (3 seed) | 0,6439 | 0,6593 | 0,6516 |
| **BamiBERT (τ₃ = 0,35)** | **0,6883** | **0,6792** | **0,6837** |

- BamiBERT dẫn đầu cả hai trục.
- TF-IDF và fastText đạt ~95% Composite của BamiBERT, dung lượng nhỏ hơn 36–110 lần.

## 8. Hiệu quả xử lý lệch lớp
- **BamiBERT hậu chỉnh τ₃ = 0,35**: câu sạch bị báo nhầm mức 3 giảm 34 → 2 câu (−94%). Phê bình lịch sự bị nhầm độc hại giảm 9,98% → 7,99%. Toxicity F1 0,6520 → 0,6792.
- **TF-IDF nhân ngưỡng**: F1 mức 3 tăng 0,378 → 0,578; Toxicity F1 0,596 → 0,664; tỉ lệ báo nhầm câu sạch chỉ 0,58%.
- **fastText trọng số làm dịu**: xác suất hiệu chuẩn tốt, ECE Toxicity khoảng 0,02 (0,017–0,020 tùy seed); độ lệch giữa các seed nhỏ.

## 9. Đánh đổi hiệu năng và tài nguyên
- TF-IDF: đĩa 18 MB, RAM 18 MB, độ trễ 2,93 ms → hợp môi trường hạn chế (chạy được trong trình duyệt).
- fastText: đĩa 55 MB, RSS 82 MB, độ trễ 1,97 ms → cân bằng tốc độ và độ ổn định.
- BamiBERT: đĩa 2,0 GB, RSS 1,78 GB, nạp lạnh 2,64 s → chính xác nhất nhưng nặng nhất.
- RAM của hai mô hình nhẹ thấp hơn BamiBERT **khoảng 22 lần (fastText) đến 100 lần (TF-IDF)**.
- Lưu ý: file mô hình TF-IDF gốc (`.joblib`) nặng ~30 MB; 18 MB là bản triển khai. Nếu bị hỏi thì giải thích.

## 10. Phân tích lỗi
- **Bỏ sót tiêu cực**: recall lớp tiêu cực chỉ 37,09% (TF-IDF) và 38,93% (fastText); câu mỉa mai, phàn nàn nhẹ bị đẩy sang trung tính.
  Ví dụ: *"Cố mỉm cười nhưng lòng chẳng được vui :)))"* bị đoán tích cực.
- **Nhầm vì từ ngữ**: 7,99% phê bình lịch sự (52/651) bị BamiBERT gán độc hại; 13,73% câu khen có từ khẩu ngữ thô bị bỏ sót.
- **Thiếu mẫu và ngữ cảnh**: mức 3 chỉ 0,90% tập challenge (29 câu) nên F1 mức 3 dao động mạnh. Điểm Composite của TF-IDF theo từng người gán nhãn dao động 0,4851–0,6784. Mô hình chỉ xem từng bình luận riêng lẻ, chưa có ngữ cảnh bài đăng.

## 11. Kết luận và hướng phát triển
- **Ngữ cảnh tạo khác biệt**: BamiBERT hơn TF-IDF 0,053 Sentiment F1 nhờ ngữ cảnh sâu.
- **Hiệu chỉnh quan trọng hơn quy mô**: BamiBERT chưa hậu chỉnh chỉ đạt 0,6520 Toxicity F1, thấp hơn TF-IDF đã chỉnh ngưỡng (0,6644).
- **Đánh đổi tài nguyên**: BamiBERT chỉ hơn TF-IDF 0,034 Composite nhưng cần 1,78 GB RAM → mô hình nhẹ đủ dùng khi thiếu tài nguyên.
- **Hướng phát triển**: chưng cất / lượng tử hóa INT8 BamiBERT; ghép ngữ cảnh bài đăng gốc; bổ sung mẫu mức 3 và câu mỉa mai.

## Phụ lục (mở khi hội đồng hỏi)
- Bảng F1 chi tiết theo từng lớp.
- Công thức trọng tâm của từng mô hình.
