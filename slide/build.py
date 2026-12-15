# -*- coding: utf-8 -*-
"""
Biên dịch và kiểm tra slide của nhóm (XeLaTeX).

  python build.py                  # mọi hình trong figs/ + journal_club + defense
  python build.py defense          # chỉ một bài (tên tệp .tex, không cần đuôi)
  python build.py defense --sheet  # thêm ảnh lưới 3x3 các trang để soát bằng mắt

Kiểm tra sau khi biên dịch:
  - Overfull/Underfull > 1 pt, thiếu ký tự (Missing character).
  - Chữ nhỏ hơn 7,9 pt (trừ chân trang và dòng "Nguồn:", tối thiểu 6 pt) -- cần PyMuPDF.
  - Hình trong figs/: cỡ chữ >= 7,9 pt.
"""
import re
import subprocess
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parent
DECKS = ["NT120_final"]

try:
    import fitz  # PyMuPDF
except ImportError:
    fitz = None


def xelatex(tex: Path, runs=1):
    for _ in range(runs):
        r = subprocess.run(["xelatex", "-interaction=nonstopmode", "-halt-on-error", tex.name],
                           cwd=tex.parent, capture_output=True, text=True, encoding="utf-8", errors="replace")
        if r.returncode != 0:
            tail = "\n".join(r.stdout.splitlines()[-25:])
            print(f"[LỖI] {tex.name} không biên dịch được:\n{tail}")
            sys.exit(1)


def log_issues(log: Path):
    out = []
    if not log.exists():
        return out
    txt = log.read_text(encoding="utf-8", errors="replace")
    for m in re.finditer(r"^(Overfull|Underfull) \\[hv]box \((\d+\.\d+)pt[^\n]*", txt, re.M):
        if float(m.group(2)) > 1.0:
            out.append(m.group(0)[:120])
    for m in re.finditer(r"^Missing character[^\n]*", txt, re.M):
        out.append(m.group(0)[:120])
    return out


def small_text(pdf: Path, limit=7.9, skip_bottom_mm=7.5):
    """Các đoạn chữ < limit pt (bỏ qua dải chân trang và dòng ghi nguồn)."""
    if fitz is None:
        return ["(bỏ qua kiểm tra cỡ chữ: chưa cài PyMuPDF -- pip install pymupdf)"]
    out = []
    with fitz.open(str(pdf)) as doc:
        for pno, page in enumerate(doc, 1):
            ymax = page.rect.height - skip_bottom_mm / 25.4 * 72
            for b in page.get_text("dict")["blocks"]:
                for line in b.get("lines", []):
                    for s in line["spans"]:
                        t = s["text"].strip()
                        if not t or s["size"] >= limit:
                            continue
                        if s["bbox"][1] > ymax or t.startswith("Nguồn"):
                            continue
                        # dòng ghi nguồn (\srcnote, 6 pt) ở góc dưới trái
                        if s["size"] >= 5.9 and s["bbox"][1] > page.rect.height - 20 / 25.4 * 72:
                            continue
                        if s["size"] >= 5.0 and len(t) <= 2:   # chỉ số trên/dưới
                            continue
                        out.append(f"trang {pno}: {s['size']:.1f} pt '{t[:40]}'")
    return out[:15]


def contact_sheet(pdf: Path):
    if fitz is None:
        return
    from PIL import Image
    with fitz.open(str(pdf)) as doc:
        thumbs = [Image.frombytes("RGB", (p.width, p.height), p.samples)
                  for p in (page.get_pixmap(dpi=60) for page in doc)]
    w, h = thumbs[0].size
    for k in range(0, len(thumbs), 9):
        sheet = Image.new("RGB", (3 * w + 40, 3 * h + 40), "#999999")
        for i, im in enumerate(thumbs[k:k + 9]):
            sheet.paste(im, (10 + (i % 3) * (w + 10), 10 + (i // 3) * (h + 10)))
        out = pdf.with_name(f"{pdf.stem}_sheet{k // 9 + 1}.png")
        sheet.save(out)
        print(f"     ảnh soát: {out.name}")


def build_figs():
    for tex in sorted((ROOT / "figs").glob("fig_*.tex")):
        pdf = tex.with_suffix(".pdf")
        if not pdf.exists() or pdf.stat().st_mtime < tex.stat().st_mtime:
            xelatex(tex)
        probs = small_text(pdf, skip_bottom_mm=0) if pdf.exists() else ["không có PDF"]
        print(("[OK ] " if not probs else "[CẢNH BÁO] ") + pdf.name)
        for p in probs:
            print("     -", p)


def build_deck(name: str, sheet: bool):
    tex = ROOT / f"{name}.tex"
    xelatex(tex, runs=3)   # 3 lượt để toạ độ remember-picture (nền tối bìa/divider) hội tụ
    pdf = tex.with_suffix(".pdf")
    probs = log_issues(tex.with_suffix(".log")) + small_text(pdf)
    pages = len(fitz.open(str(pdf))) if fitz else "?"
    print(("[OK ] " if not probs else "[CẢNH BÁO] ") + f"{pdf.name}: {pages} trang")
    for p in probs:
        print("     -", p)
    if sheet:
        contact_sheet(pdf)


def main(argv):
    names = [a for a in argv if not a.startswith("--")] or DECKS
    build_figs()
    for n in names:
        build_deck(n, "--sheet" in argv)


if __name__ == "__main__":
    main(sys.argv[1:])
