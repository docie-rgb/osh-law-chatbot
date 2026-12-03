"""별표 HWP 파싱 결과 ↔ 공식 PDF 텍스트 대조 (내용 누락 점검).

PDF 텍스트의 2글자 단위(바이그램) 중 파싱 결과에도 있는 비율 = 커버리지.
사용: python -P data/check_byl_pdf.py   → data/byl-check.md
"""
import io
import json
import re
import subprocess
import sys
import time
from pathlib import Path

from pypdf import PdfReader

sys.stdout.reconfigure(encoding="utf-8")
HERE = Path(__file__).resolve().parent
PDF_DIR = HERE / "raw" / "byl" / "pdf"


def norm(s):
    return re.sub(r"[^가-힣0-9a-zA-Z]", "", s)


def bigrams(s):
    return {s[i:i + 2] for i in range(len(s) - 1)}


def parsed_text(b):
    parts = []
    for bl in b["blocks"]:
        if bl["kind"] == "para":
            parts.append(bl["text"])
        elif bl["kind"] == "table":
            parts += bl["caption"] + bl["columns"]
            for r in bl["rows"]:
                parts += r["cells"]
    return "".join(parts)


def main():
    byls = json.loads((HERE / "byl-parsed.json").read_text(encoding="utf-8"))
    PDF_DIR.mkdir(parents=True, exist_ok=True)
    rows = ["| 별표 | 제목 | 표 | 데이터 행 | PDF 글자 | 커버리지 | 비고 |", "|---|---|---|---|---|---|---|"]
    low = []
    for b in byls:
        pdf = PDF_DIR / f"{b['id']}.pdf"
        if not pdf.exists() and b["pdf"]:
            subprocess.run(["curl", "-sS", "-m", "120", "-o", str(pdf), b["pdf"]], check=True)
            time.sleep(0.5)
        try:
            text = "".join(p.extract_text() or "" for p in PdfReader(io.BytesIO(pdf.read_bytes())).pages)
        except Exception as e:  # noqa: BLE001
            text, note = "", f"PDF 읽기 실패 {type(e).__name__}"
        else:
            note = ""
        pt, mine = norm(text), bigrams(norm(parsed_text(b)))
        pb = bigrams(pt)
        cov = len(pb & mine) / len(pb) if pb else 0
        if len(pt) < 50:
            note = note or "PDF 텍스트 거의 없음(이미지 PDF)"
        n_t = sum(1 for x in b["blocks"] if x["kind"] == "table")
        n_r = sum(len(x["rows"]) for x in b["blocks"] if x["kind"] == "table")
        if cov < 0.95 and len(pt) >= 50:
            low.append(b["id"])
            note = note or "확인 필요"
        rows.append(f"| {b['id']} | {b['title'][:40]} | {n_t} | {n_r} | {len(pt)} | {cov:.1%} | {note} |")
    summary = f"\n총 {len(byls)}개 · 커버리지 95% 미만: {', '.join(low) or '없음'}\n"
    (HERE / "byl-check.md").write_text("# 별표 HWP 파싱 ↔ 공식 PDF 대조\n\n" + "\n".join(rows) + summary, encoding="utf-8")
    print("\n".join(rows[-80:]) + summary)


if __name__ == "__main__":
    main()
