# Slide đồ án NT120 — Phân loại thái độ & độc hại bình luận tiếng Việt

Bộ slide LaTeX Beamer (theme UITLab), **bản tổng quát, ít chữ**: slide chỉ ghi ý chính,
phần chi tiết do người trình bày nói (xem ghi chú bên dưới).

| File | Nội dung |
|---|---|
| `NT120_final.tex` / `.pdf` | Deck chính: 12 slide + trang cảm ơn + phụ lục (bảng F1 chi tiết, công thức) |
| `NT120_final_canva.pdf` | Bản ảnh phẳng để **import Canva** không bị vỡ chữ |
| `export_png/` | Từng trang dạng PNG 1920×1080 |
| `docs/ghi_chu_thuyet_trinh.md` | **Lời nói cho từng slide**, kèm toàn bộ số liệu chi tiết |
| `docs/NT120_final_chitiet.tex` | Bản slide chi tiết trước đây (lưu lại để tham khảo) |
| `docs/*_metric.json`, `docs/*_pipeline.md` | Số liệu và mô tả pipeline gốc của 3 mô hình |
| `figs/` | Hình TikZ của từng slide |

## Biên dịch

Cần XeLaTeX (MiKTeX/TeX Live) + font Montserrat.

```bash
python build.py NT120_final     # chạy 3 lượt, kiểm tra tràn lề / cỡ chữ
```

- **Đóng mọi trình xem đang mở `NT120_final.pdf`** trước khi build, nếu không file bị khóa.
- **Không import `NT120_final.pdf` vào Canva** (chữ sẽ vỡ); dùng `NT120_final_canva.pdf`.
- Thông tin nhóm, GVHD sửa trong `config.tex`.
