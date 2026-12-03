"""국가법령정보센터 공식 본문(lsInfoR.do) HTML → 조문·항·호 구조 JSON + 별표 목록.

사용: python -I data/parse_official.py [--fetch]
  --fetch : 공식 본문 HTML을 다시 내려받는다(data/raw/official/*.html)
출력: data/official-articles.json, data/byl-list.json
"""
import json
import re
import subprocess
import sys
from html import unescape
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
HERE = Path(__file__).resolve().parent
RAW = HERE / "raw" / "official"

# 2026-12-03 기준 '현행'(국가법령정보센터가 현행으로 표시하는 판, efYd = 그 판의 시행일 보기)
LAWS = [
    dict(key="법률", prefix="L", name="산업안전보건법", slug="산업안전보건법", lsiSeq="291447", efYd="20261027",
         promulgation="법률 제22122호, 2026. 10. 27., 일부개정", effective="2026-10-27",
         pending="법률 제21497호(2026.12.8. 시행)·제21900호(2027.1.8.)·제22122호 일부(2027.4.28.)는 미반영"),
    dict(key="시행령", prefix="D", name="산업안전보건법 시행령", slug="산업안전보건법시행령", lsiSeq="288347", efYd="20260801",
         promulgation="대통령령 제36540호, 2026. 7. 28., 일부개정", effective="2026-08-01",
         pending="별표 35 제4호머목의2~6(2027.1.1./2028.1.1. 시행)은 시행 전"),
    dict(key="시행규칙", prefix="R", name="산업안전보건법 시행규칙", slug="산업안전보건법시행규칙", lsiSeq="292337", efYd="20261203",
         promulgation="(공식 머리글에서 채움)", effective="2026-12-03", pending=""),
    dict(key="기준규칙", prefix="S", name="산업안전보건기준에 관한 규칙", slug="산업안전보건기준에관한규칙", lsiSeq="273603", efYd="20260302",
         promulgation="고용노동부령 제450호, 2025. 9. 1., 일부개정", effective="2026-03-02", pending=""),
]


def fetch(law):
    out = RAW / f"{law['key']}.html"
    RAW.mkdir(parents=True, exist_ok=True)
    subprocess.run(["curl", "-sS", "-m", "120", "-X", "POST", "-o", str(out), "https://www.law.go.kr/LSW/lsInfoR.do",
                    "--data", f"lsiSeq={law['lsiSeq']}&efYd={law['efYd']}&chrClsCd=010202&ancYnChk=0"], check=True)


def text_of(fragment):
    t = re.sub(r"<input[^>]*>", "", fragment)
    t = re.sub(r"<[^>]+>", "", t)
    t = unescape(t).replace("\xa0", " ")
    return re.sub(r"[ \t\r\n]+", " ", t).strip()


LEVEL = {"pty1_p4": "조", "pty1_de2_1": "항", "pty1_de2": "항", "pty1_de2h": "호", "pty1_de3": "목", "pty1_de4": "세목"}


def parse(law):
    html = (RAW / f"{law['key']}.html").read_text(encoding="utf-8")
    header = re.search(r"\[시행[^\]]{0,30}\]\s*\[[^\]]{0,80}\]", html)
    body = html[: html.find("부칙 영역")] if "부칙 영역" in html else html
    # 장·절 제목(gtit)과 조문(pgroup) 순서대로 훑는다
    tokens = re.split(r'(<p class="gtit"[^>]*>.*?</p>|<a name="J\d+:\d+" id="J\d+:\d+"></a>)', body, flags=re.S)
    chapter = section = ""
    articles = []
    i = 0
    while i < len(tokens):
        tk = tokens[i]
        if tk.startswith('<p class="gtit"'):
            h = text_of(tk)
            if re.match(r"제\d+장", h):
                chapter, section = h, ""
            elif re.match(r"제\d+(절|관)", h):
                section = h
            i += 1
            continue
        m = re.match(r'<a name="J(\d+):(\d+)"', tk)
        if m and i + 1 < len(tokens):
            block = tokens[i + 1]
            label = re.search(r'<span class="bl">\s*<label[^>]*>(.*?)</label>', block, re.S)
            if not label:
                i += 2
                continue
            lab = text_of(label.group(1))
            am = re.match(r"(제\d+조(?:의\d+)?)\s*(?:\((.*)\))?", lab)
            lines = []
            for pm in re.finditer(r'<p class="(pty1_[a-z0-9_]+)"[^>]*>(.*?)</p>', block, re.S):
                cls, inner = pm.group(1), pm.group(2)
                inner = re.sub(r'<span class="bl">.*?</span>', "", inner, count=1, flags=re.S) if cls == "pty1_p4" else inner
                t = text_of(inner)
                if t:
                    lines.append({"level": LEVEL.get(cls, cls), "text": t})
            byl = sorted(set(re.findall(r"'BE'[^>]*>([^<]*별표\s*\d+(?:의\d+)?)<", block)))
            articles.append({
                "law": law["key"], "article": am.group(1), "title": (am.group(2) or "").strip(),
                "chapter": chapter, "section": section, "lines": lines,
                "bylLinks": [re.sub(r"\s+", " ", b).strip() for b in byl],
            })
            i += 2
            continue
        i += 1

    byls = []
    for bm in re.finditer(r"bylInfoDiv\('(\d+)'\);\" href=\"#AJAX\">\s*(\[별표[^<]*?)\s*</a>(.*?)</span>", html, re.S):
        seq, title, rest = bm.group(1), unescape(bm.group(2)).strip(), bm.group(3)
        hwp = re.search(r'flSeq=(\d+)[^"]*"\s*>\s*<img alt="HWP', rest)
        pdf = re.search(r'flSeq=(\d+)[^"]*"\s*>\s*<img alt="PDF', rest)
        byls.append({
            "law": law["key"], "bylSeq": seq, "title": re.sub(r"\s+", " ", title),
            "hwp": hwp.group(1) if hwp else None, "pdf": pdf.group(1) if pdf else None,
            "viewer": f"https://www.law.go.kr/LSW/lsBylInfoPLinkR.do?bylSeq={seq}&lsiSeq={law['lsiSeq']}&viewerPopYn=Y",
        })
    return (header.group(0) if header else ""), articles, byls


def main():
    all_articles, all_byl, meta = [], [], []
    for law in LAWS:
        if "--fetch" in sys.argv or not (RAW / f"{law['key']}.html").exists():
            fetch(law)
        header, arts, byls = parse(law)
        all_articles += arts
        all_byl += byls
        hm = re.search(r"\[시행 (\d{4})\. (\d{1,2})\. (\d{1,2})\.\]\s*\[([^\]]+)\]", header)
        if hm:  # 판 정보는 공식 머리글에서 읽는다
            law["effective"] = f"{hm.group(1)}-{int(hm.group(2)):02d}-{int(hm.group(3)):02d}"
            law["promulgation"] = hm.group(4)
        meta.append({**law, "officialHeader": header, "articles": len(arts), "byl": len(byls)})
        print(f"{law['key']}: {header} | 조문 {len(arts)} | 별표 {len(byls)}")
    (HERE / "official-articles.json").write_text(json.dumps({"laws": meta, "articles": all_articles}, ensure_ascii=False, indent=1), encoding="utf-8")
    (HERE / "byl-list.json").write_text(json.dumps(all_byl, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
