# Slide đồ án NT120 — Comment Guard

Bộ slide thuyết trình (LaTeX Beamer, theme UITLab) cho đồ án cuối kỳ NT120:
phân loại thái độ và mức độ độc hại bình luận tiếng Việt bằng 3 thế hệ mô hình
(TF-IDF, fastText, BaMiBERT) và tiện ích trình duyệt Comment Guard.

- **Nguồn:** `NT120_final.tex` — file deck chính.
- **Kết quả:** `NT120_final.pdf` (29 trang: 22 trang chính + phụ lục dự phòng).
- **Hình:** `figs/fig_method.tex` (kiến trúc tổng thể), `figs/fig_results.tex` (biểu đồ kết quả).
- **Thông tin nhóm:** `config.tex`.

## Biên dịch

Yêu cầu: **XeLaTeX** (MiKTeX/TeX Live) + font **Montserrat** + Python (tuỳ chọn, để kiểm tra).

```bash
python build.py            # dựng hình trong figs/ rồi biên dịch NT120_final
# hoặc thủ công:
xelatex NT120_final.tex    # chạy 2 lần để cập nhật mục lục
```

## Cần điền trước khi trình bày

Các ô `\ph{...}` hiện ra **chữ cam nghiêng ‹...›** trong PDF là chỗ cần thay. Sửa trong `config.tex`:

- `\groupname` — tên nhóm.
- `\presenter` — họ tên 3 thành viên (An, Đại, Huy → tên đầy đủ).
- `\presenteremail` — MSSV người trình bày.
- `\advisor` — học hàm/học vị + tên GVHD.
- `\talkvenue`, `\talkdate` — lớp/hội đồng và ngày trình bày.

Ngoài ra, trong `NT120_final.tex` còn 1 ô cần xác nhận:

- Backbone thật của **BaMiBERT** (PhoBERT / XLM-R / …) ở slide "Mô hình 3".
- **Điểm BaMiBERT trên tập challenge**: hiện bảng mới có điểm 5-fold CV trên
  train+valid; bổ sung điểm challenge để so sánh công bằng với 2 mô hình kia
  (slide "Bảng kết quả chi tiết" và `figs/fig_results.tex`).
