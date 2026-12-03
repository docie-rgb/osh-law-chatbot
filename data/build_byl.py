"""별표(공식 HWP) → 구조 보존 JSON.

국가법령정보센터 flDownload.do 의 HWP 원본을 내려받아 pyhwp(hwp5html)로 XHTML 변환한 뒤,
표는 rowspan/colspan을 펼친 격자(grid)로 복원해 열 제목·행 값의 대응을 보존한다.
표 밖 문단(비고·단서·적용 조건)은 순서대로 text 블록으로 남긴다.

사용: python -I data/build_byl.py      → data/byl-parsed.json
의존: pip install pyhwp lxml  (변환은 HWP 5.0만 지원)
"""
import json
import re
import subprocess
import sys
import time
from pathlib import Path

from lxml import etree

sys.stdout.reconfigure(encoding="utf-8")
HERE = Path(__file__).resolve().parent
HWP_DIR = HERE / "raw" / "byl" / "hwp"
XHTML_DIR = HERE / "raw" / "byl" / "xhtml"
PREFIX = {"시행령": "D", "시행규칙": "R", "기준규칙": "S"}
LAW_NAME = {"시행령": "산업안전보건법 시행령", "시행규칙": "산업안전보건법 시행규칙", "기준규칙": "산업안전보건기준에 관한 규칙"}
NS = {"x": "http://www.w3.org/1999/xhtml"}


def download(b):
    out = HWP_DIR / b["law"] / f"{b['bylSeq']}.hwp"
    if out.exists() and out.stat().st_size > 0:
        return out
    out.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["curl", "-sS", "-m", "120", "-o", str(out),
                    f"https://www.law.go.kr/LSW/flDownload.do?gubun=&flSeq={b['hwp']}&bylClsCd=110201"], check=True)
    time.sleep(0.5)  # 공공 서버 예의
    return out


def convert(b, hwp):
    out = XHTML_DIR / b["law"] / b["bylSeq"]
    if (out / "index.xhtml").exists():
        return out / "index.xhtml"
    out.mkdir(parents=True, exist_ok=True)
    code = ("import sys; from hwp5.hwp5html import main; "
            f"sys.argv=['hwp5html','--output',r'{out}',r'{hwp}']; main()")
    subprocess.run([sys.executable, "-P", "-c", code], check=True, capture_output=True)
    return out / "index.xhtml"


def clean(s):
    s = s.replace("\r", "").replace("\xa0", " ").replace("​", "")
    return re.sub(r"[ \t]+", " ", s).strip()


def para_text(p):
    return clean("".join(p.itertext()))


def cell_text(td):
    """셀 안 문단은 줄바꿈으로, 셀 안 표는 '|'로 이어 붙인다."""
    parts = []
    for el in td:
        tag = etree.QName(el).localname
        if tag == "p":
            # 문단 안에 표가 들어 있는 경우(HWP 컨트롤)
            inner = el.findall(".//x:table", NS)
            if inner:
                for t in inner:
                    parts.append(table_as_text(t))
                el_txt = clean("".join(x for x in el.xpath("text()|x:span/text()", namespaces=NS)))
                if el_txt:
                    parts.append(el_txt)
            else:
                t = para_text(el)
                if t:
                    parts.append(t)
        elif tag == "table":
            parts.append(table_as_text(el))
    return "\n".join(parts)


def table_as_text(t):
    g = grid(t)
    return " / ".join(" | ".join(c for c in row if c) for row in g["cells"])


def grid(table):
    """rowspan·colspan을 펼친 격자. 병합 셀 값은 해당 칸마다 반복하고, origin으로 원래 셀 위치를 기록."""
    rows = table.findall("x:tr", NS)
    cells, spans, occupied = [], [], {}
    for r, tr in enumerate(rows):
        c = 0
        row_cells = {}
        for td in tr.findall("x:td", NS):
            while (r, c) in occupied:
                c += 1
            rs = int(td.get("rowspan", "1") or 1)
            cs = int(td.get("colspan", "1") or 1)
            txt = cell_text(td)
            for dr in range(rs):
                for dc in range(cs):
                    occupied[(r + dr, c + dc)] = (txt, r, c, rs, cs)
            c += cs
    if not occupied:
        return {"cells": [], "origin": []}
    nr = max(k[0] for k in occupied) + 1
    nc = max(k[1] for k in occupied) + 1
    cells = [[occupied.get((r, c), ("", r, c, 1, 1))[0] for c in range(nc)] for r in range(nr)]
    origin = [[occupied.get((r, c), ("", r, c, 1, 1))[1:] for c in range(nc)] for r in range(nr)]
    return {"cells": cells, "origin": origin}


def box_blocks(td):
    """1열 상자 표의 셀: 문단은 para, 안에 든 표는 다시 구조화한다."""
    blocks = []
    for el in td:
        tag = etree.QName(el).localname
        tables = [el] if tag == "table" else el.findall(".//x:table", NS)
        if tables:
            own = clean("".join(el.xpath("text()|x:span/text()", namespaces=NS))) if tag == "p" else ""
            if own:
                blocks.append({"kind": "para", "text": own})
            for t in tables:
                if t.getparent() is not None and any(etree.QName(a).localname == "table" for a in t.iterancestors() if a is not el and a in tables):
                    continue
                blocks += structure(t)
        elif tag == "p":
            t = para_text(el)
            if t:
                blocks.append({"kind": "para", "text": t})
    return blocks


def structure(table):
    """표 → 블록 목록. 1열 상자 표는 안쪽을 풀어 쓰고, 다열 표는 캡션·열 제목·데이터 행으로 나눈다."""
    g = grid(table)
    if g["cells"] and len(g["cells"][0]) == 1:
        out = []
        for tr in table.findall("x:tr", NS):
            for td in tr.findall("x:td", NS):
                out += box_blocks(td)
        return out
    s = structure_grid(g)
    return [s] if s else []


def structure_grid(g):
    cells, origin = g["cells"], g["origin"]
    if not cells:
        return None
    nc = len(cells[0])
    caption, r = [], 0
    # 맨 위 전체 폭 병합 행 = 표 제목/조건
    while r < len(cells) and nc > 1 and origin[r][0][3] == nc and all(origin[r][c][:2] == origin[r][0][:2] for c in range(nc)):
        if cells[r][0]:
            caption.append(cells[r][0])
        r += 1
    while r < len(cells) and not any(cells[r]):
        r += 1
    if nc == 1 or r >= len(cells):
        return {"kind": "text", "caption": caption, "text": [c[0] for c in cells[r:] if c and c[0]]}
    # 열 제목: 첫 행 + (가로 병합이 있거나 세로 병합이 다음 행으로 이어지면) 다음 행까지
    hdr_rows = [r]
    while True:
        last = hdr_rows[-1]
        nxt = last + 1
        if nxt >= len(cells) or len(hdr_rows) >= 3:
            break
        has_colspan = any(origin[last][c][3] > 1 for c in range(nc))
        spans_down = any(origin[nxt][c][0] < nxt for c in range(nc))  # 위 행에서 내려온 셀
        if has_colspan and spans_down:
            hdr_rows.append(nxt)
        else:
            break
    columns = []
    for c in range(nc):
        labels = []
        for hr in hdr_rows:
            t = cells[hr][c].replace("\n", " ")
            if t and (not labels or labels[-1] != t):
                labels.append(t)
        columns.append(" > ".join(labels) or f"열{c + 1}")
    body = []
    for rr in range(hdr_rows[-1] + 1, len(cells)):
        row = cells[rr]
        if not any(x.strip() for x in row):
            continue
        # 전체 폭 병합 행(중간 소제목·비고)
        full = nc > 1 and all(origin[rr][c][:2] == origin[rr][0][:2] for c in range(nc))
        body.append({"row": rr, "full": full, "cells": row})
    return {"kind": "table", "caption": caption, "columns": columns, "rows": body}


def parse_xhtml(path):
    doc = etree.parse(str(path))
    root = doc.getroot()
    blocks = []
    page_divs = root.findall(".//x:div[@class='Page']", NS) or [root.find(".//x:body", NS)]
    for page in page_divs:
        for el in page:
            tag = etree.QName(el).localname
            if tag == "p":
                tables = el.findall(".//x:table", NS)
                if tables:
                    for t in tables:
                        if any(a in tables for a in t.iterancestors()):
                            continue  # 바깥 표에서 처리
                        blocks += structure(t)
                else:
                    t = para_text(el)
                    if t:
                        blocks.append({"kind": "para", "text": t})
            elif tag == "table":
                blocks += structure(el)
    return blocks


def byl_id(b):
    m = re.match(r"\[별표\s*(\d+)(?:의(\d+))?\]", b["title"])
    num = m.group(1) + (f"-{m.group(2)}" if m.group(2) else "")
    return f"{PREFIX[b['law']]}B{num}", num.replace("-", "의")


def main():
    byls = json.loads((HERE / "byl-list.json").read_text(encoding="utf-8"))
    out = []
    for b in byls:
        bid, num = byl_id(b)
        try:
            hwp = download(b)
            xhtml = convert(b, hwp)
            blocks = parse_xhtml(xhtml)
            err = None
        except Exception as e:  # noqa: BLE001 — 실패 목록은 보고서에 남긴다
            blocks, err = [], f"{type(e).__name__}: {e}"
        title = re.sub(r"^\[별표[^\]]*\]\s*", "", b["title"])
        rel = re.search(r"\(([^()]*관련)\)\s*$", title)
        amend = None
        for bl in blocks[:3]:
            if bl["kind"] == "para":
                m = re.search(r"<(개정|신설)[^>]*>", bl["text"])
                if m:
                    amend = m.group(0)
        n_tables = sum(1 for x in blocks if x["kind"] == "table")
        n_rows = sum(len(x["rows"]) for x in blocks if x["kind"] == "table")
        out.append({
            "id": bid, "law": b["law"], "lawName": LAW_NAME[b["law"]], "num": num, "title": title,
            "related": rel.group(1) if rel else "", "amend": amend,
            "hwp": f"https://www.law.go.kr/LSW/flDownload.do?flSeq={b['hwp']}&bylClsCd=110201",
            "pdf": f"https://www.law.go.kr/LSW/flDownload.do?flSeq={b['pdf']}&bylClsCd=110201" if b["pdf"] else None,
            "url": b["viewer"], "blocks": blocks, "error": err,
        })
        print(f"{bid:8} 표 {n_tables} 행 {n_rows:3} 블록 {len(blocks):3} {title[:40]}{' ERR ' + err if err else ''}")
    (HERE / "byl-parsed.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
