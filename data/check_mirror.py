"""미러(legalize-kr) 원문 ↔ 국가법령정보센터 공식 본문 조문별 대조.
사용: python -I data/check_mirror.py   → data/mirror-check.md
"""
import json
import re
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
HERE = Path(__file__).resolve().parent

MIRRORS = {
    "법률": [("법률_시행예정_20270428.md", "MST 291447 (main)"), ("법률.md", "MST 283449 (2026.6.1. 시행판)")],
    "시행령": [("시행령.md", "MST 288347")],
    "시행규칙": [("시행규칙.md", "MST 292337")],
    "기준규칙": [("기준규칙.md", "MST 280187")],
}


def norm(s):
    s = re.sub(r"<(개정|신설|전문개정|본조신설|타법개정|제목개정)[^>]*>", "", s)
    s = re.sub(r"\[(?:전문개정|제목개정|본조신설|종전)[^\]]*\]", "", s)
    s = s.replace("“", '"').replace("”", '"').replace("‘", "'").replace("’", "'").replace("·", "ㆍ")
    s = re.sub(r"\\\.", ".", s)
    s = re.sub(r"\*\*", "", s)
    return re.sub(r"[\s\"'.,()\[\]「」『』<>:;]", "", s)


def mirror_articles(path):
    md = path.read_text(encoding="utf-8")
    md = re.split(r"^## 부칙", md, flags=re.M)[0]
    arts = {}
    cur = None
    for line in md.splitlines():
        h = re.match(r"^##### (제\d+조(?:의\d+)?)", line)
        if h:
            cur = h.group(1)
            arts[cur] = []
            continue
        if line.startswith("#"):
            cur = None
            continue
        if cur and line.strip():
            arts[cur].append(line)
    return {k: norm("".join(v)) for k, v in arts.items()}


def main():
    d = json.loads((HERE / "official-articles.json").read_text(encoding="utf-8"))
    official = {}
    for a in d["articles"]:
        official.setdefault(a["law"], {})[a["article"]] = norm("".join(l["text"] for l in a["lines"]))
    out = ["# 미러 ↔ 공식 본문 대조 결과", "", "| 법령 | 미러 판 | 공식 조문 수 | 일치 | 불일치 | 미러에 없음 | 불일치 조문(최대 12) |", "|---|---|---|---|---|---|---|"]
    for law, files in MIRRORS.items():
        off = official[law]
        for fname, label in files:
            p = HERE / "raw" / fname
            if not p.exists():
                continue
            mir = mirror_articles(p)
            same = [k for k in off if k in mir and mir[k] == off[k]]
            diff = [k for k in off if k in mir and mir[k] != off[k]]
            missing = [k for k in off if k not in mir]
            out.append(f"| {law} | {label} | {len(off)} | {len(same)} | {len(diff)} | {len(missing)} | {', '.join(diff[:12])} |")
            print(out[-1])
    (HERE / "mirror-check.md").write_text("\n".join(out) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
