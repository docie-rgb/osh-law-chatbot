// 공식 본문(official-articles.json) + 별표(byl-parsed.json) → 청크 JSON
// 사용: node data/build-chunks.mjs   (출력: app/public/chunks.json, app/public/byl-tables.json)
//
// 조문 청크: 1조 = 1청크, 1,000자를 넘으면 항 경계(필요 시 호 경계)에서 나눈다.
// 별표 청크: 표는 '열 제목: 값' 형태로 행을 직렬화하고(병합 셀 값은 각 행에 펼쳐 대응 보존),
//           행 묶음마다 별표 제목·관련 조문·열 제목을 반복한다. 표 밖 문단(비고·단서·조건)은 별도 청크.
import { readFileSync, writeFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const here = dirname(fileURLToPath(import.meta.url));
const PUB = join(here, "..", "app", "public");
const MAX_CHARS = 1000;

const official = JSON.parse(readFileSync(join(here, "official-articles.json"), "utf8"));
const byls = JSON.parse(readFileSync(join(here, "byl-parsed.json"), "utf8"));
const LAW = Object.fromEntries(official.laws.map((l) => [l.key, l]));
const PREFIX = { 법률: "L", 시행령: "D", 시행규칙: "R", 기준규칙: "S" };

const articleKey = (a) => {
  const m = a.match(/^제(\d+)조(?:의(\d+))?$/);
  return m[2] ? `${m[1]}-${m[2]}` : m[1];
};
const bylKey = (n) => n.replace("의", "-"); // "4의2" → "4-2"

/** 본문에서 다른 법령 조문·별표 인용 → 청크 기본 ID */
function extractRefs(body, law) {
  const refs = new Set();
  for (const m of body.matchAll(/(법|영|시행령|규칙|시행규칙)\s?제(\d+)조(?:의(\d+))?/g)) {
    const [, kind, n, sub] = m;
    const p = kind === "법" ? "L" : kind === "영" || kind === "시행령" ? "D" : "R";
    if (p === PREFIX[law]) continue;
    if (p === "L" && law === "법률") continue;
    refs.add(`${p}${n}${sub ? `-${sub}` : ""}`);
  }
  for (const m of body.matchAll(/(영\s?|시행령\s?|규칙\s?|시행규칙\s?)?별표\s?(\d+)(?:의\s?(\d+))?/g)) {
    const [, kind, n, sub] = m;
    const k = (kind ?? "").trim();
    const p = k === "영" || k === "시행령" ? "D" : k === "규칙" || k === "시행규칙" ? "R" : PREFIX[law];
    if (p === "L") continue;
    refs.add(`${p}B${n}${sub ? `-${sub}` : ""}`);
  }
  return [...refs];
}

/** 항·호 단위 표시: ["①", "①1", "①2", "②"] */
function units(lines) {
  const out = [];
  let hang = "";
  for (const l of lines) {
    const h = l.text.match(/^([①-⑳㉑-㉟])/);
    if (h) {
      hang = h[1];
      out.push(hang);
      continue;
    }
    const ho = l.level === "호" && l.text.match(/^(\d+(?:의\d+)?)\./);
    if (ho) out.push(`${hang}${ho[1]}`);
  }
  return out;
}

const INDENT = { 조: "", 항: "", 호: "  ", 목: "    ", 세목: "      " };
const render = (lines) => lines.map((l) => `${INDENT[l.level] ?? ""}${l.text}`).join("\n");

function splitLines(lines) {
  const groups = [];
  let cur = [];
  for (const l of lines) {
    if (/^[①-⑳㉑-㉟]/.test(l.text) && cur.length) {
      groups.push(cur);
      cur = [];
    }
    cur.push(l);
  }
  if (cur.length) groups.push(cur);
  const fine = [];
  for (const g of groups) {
    if (render(g).length <= MAX_CHARS) {
      fine.push(g);
      continue;
    }
    let sub = [];
    let len = 0;
    for (const l of g) {
      if (sub.length && len + l.text.length > MAX_CHARS) {
        fine.push(sub);
        sub = [];
        len = 0;
      }
      sub.push(l);
      len += l.text.length + 1;
    }
    if (sub.length) fine.push(sub);
  }
  const parts = [];
  let buf = [];
  let len = 0;
  for (const g of fine) {
    const gl = render(g).length;
    if (buf.length && len + gl > MAX_CHARS) {
      parts.push(buf);
      buf = [];
      len = 0;
    }
    buf.push(...g);
    len += gl;
  }
  if (buf.length) parts.push(buf);
  return parts;
}

const latestAmend = (s) => {
  const ds = [...s.matchAll(/<(?:개정|신설|전문개정)[^>]*?(\d{4})\.\s?(\d{1,2})\.\s?(\d{1,2})\.?[^>]*>/g)].map(
    (m) => `${m[1]}-${m[2].padStart(2, "0")}-${m[3].padStart(2, "0")}`,
  );
  return ds.sort().at(-1) ?? null;
};

const chunks = [];
const stats = {};
const bump = (law, k) => {
  stats[law] ??= { 조문: 0, 조문청크: 0, 별표: 0, 별표청크: 0 };
  stats[law][k]++;
};

// ── 조문 ─────────────────────────────────────────────────────────────
for (const a of official.articles) {
  const law = LAW[a.law];
  const body = render(a.lines).trim();
  if (!body || /^(삭제|제\d+조(의\d+)?\s*삭제)\s*(<[^>]*>)?\s*$/.test(body)) continue;
  bump(a.law, "조문");
  const key = articleKey(a.article);
  const label = `${a.article}(${a.title})`;
  const header = `[${law.name} ${label}]`;
  const sectionPath = [law.name, a.chapter, a.section, label].filter(Boolean).join(" > ");
  const parts = body.length > MAX_CHARS ? splitLines(a.lines) : [a.lines];
  parts.forEach((p, i) => {
    const text = `${header}${parts.length > 1 ? ` (${i + 1}/${parts.length})` : ""}\n${render(p)}`;
    chunks.push({
      id: `${law.prefix}${key}${parts.length > 1 ? `.p${i + 1}` : ""}`,
      kind: "article",
      law: a.law,
      lawName: law.name,
      article: a.article,
      title: a.title,
      units: units(p),
      section: sectionPath,
      text,
      url: `https://www.law.go.kr/법령/${law.slug}/${a.article}`,
      effective: law.effective,
      version: law.promulgation,
      status: "현행",
      amended: latestAmend(render(p)),
      refs: extractRefs(render(p), a.law),
    });
    bump(a.law, "조문청크");
  });
}

// ── 별표 ─────────────────────────────────────────────────────────────
/** 같은 열 제목이 이어지면 값을 하나로 합친다(가로 병합 셀 중복 제거) */
function mergeColumns(columns, cells) {
  const out = [];
  columns.forEach((c, i) => {
    const v = (cells[i] ?? "").replace(/\s*\n\s*/g, " / ").trim();
    const last = out.at(-1);
    if (last && last.col === c) {
      if (v && !last.vals.includes(v)) last.vals.push(v);
    } else out.push({ col: c, vals: v ? [v] : [] });
  });
  return out.map((x) => ({ col: x.col, val: x.vals.join(" > ") }));
}

const bylTables = {};
for (const b of byls) {
  if (b.error) continue;
  const law = LAW[b.law];
  bump(b.law, "별표");
  const head = `[${law.name} 별표 ${b.num}] ${b.title}${b.amend ? ` ${b.amend}` : ""}`;
  const parentRefs = [];
  if (b.related) {
    const prefix = PREFIX[b.law];
    for (const m of b.related.matchAll(/제(\d+)조(?:의(\d+))?/g)) parentRefs.push(`${prefix}${m[1]}${m[2] ? `-${m[2]}` : ""}`);
  }
  const base = {
    kind: "byl",
    law: b.law,
    lawName: law.name,
    article: `별표 ${b.num}`,
    title: b.title,
    url: b.url,
    files: { hwp: b.hwp, pdf: b.pdf },
    effective: law.effective,
    version: law.promulgation,
    status: "현행",
    amended: b.amend ? latestAmend(b.amend) : null,
  };
  const section = `${law.name} > 별표 ${b.num} ${b.title}`;
  const parts = []; // {text, units, table?, rows?}

  // 블록 순회: 표 밖 문단은 모아 두었다가 다음 표 앞/끝에서 텍스트 청크로
  let paras = [];
  const flushParas = (label) => {
    const txt = paras.filter((p) => !/^■/.test(p)).join("\n");
    paras = [];
    if (!txt.trim()) return;
    let buf = "";
    for (const line of txt.split("\n")) {
      if (buf && buf.length + line.length > MAX_CHARS) {
        parts.push({ text: buf, units: [label] });
        buf = "";
      }
      buf += (buf ? "\n" : "") + line;
    }
    if (buf) parts.push({ text: buf, units: [label] });
  };
  let tIdx = 0;
  const tables = [];
  for (const bl of b.blocks) {
    if (bl.kind === "para") {
      paras.push(bl.text);
      continue;
    }
    if (bl.kind !== "table") continue;
    // 표 바로 앞 짧은 문단(예: "4. 개별기준")은 표의 맥락(적용 조건)으로 붙인다
    const lead = [];
    while (paras.length && lead.join("").length < 120 && paras.at(-1).length < 120 && !/^■/.test(paras.at(-1))) lead.unshift(paras.pop());
    flushParas("본문");
    const caption = [...bl.caption.filter((c) => !/^■/.test(c) && c.replace(/\s+/g, "") !== b.title.replace(/\s+/g, "")), ...lead];
    const tableNo = tIdx++;
    const cols = bl.columns;
    tables.push({ caption, columns: cols, rows: bl.rows.map((r) => r.cells), full: bl.rows.map((r) => r.full) });
    const colLine = `열: ${[...new Set(cols)].join(" | ")}`;
    let capText = caption.join(" / ");
    if (capText.length > 300) {
      // 긴 머리말(일반기준 등)은 별도 청크로 두고 표 청크에는 앞부분만 반복
      parts.push({ text: caption.join("\n"), units: [`표${tableNo + 1} 머리말`] });
      capText = `${capText.slice(0, 120)}… (머리말은 별도 청크)`;
    }
    // 한 셀 안에 여러 항목이 줄 단위로 놓여 열끼리 줄 수가 다르면 행 대응을 보장할 수 없다
    //  (위험 패턴: 짧은 값만 줄줄이 있는 '값 목록' 셀 + 줄 수가 다른 다른 여러 줄 셀)
    const isValueList = (c) => {
      const ls = c.split("\n").filter(Boolean);
      return ls.length >= 3 && ls.filter((l) => l.length <= 25 && !/^([가-하]\.|\d+\.|\(\d+\)|○|-)/.test(l)).length / ls.length >= 0.8;
    };
    const misaligned = bl.rows.some((r) => {
      const cells = [...new Set(r.cells)];
      return cells.some((v) => isValueList(v) && cells.some((o) => o !== v && o.split("\n").length >= 3 && o.split("\n").length !== v.split("\n").length));
    });
    const warn = misaligned
      ? "※ 주의: 원문 표의 한 셀 안에 여러 항목이 줄 단위로 배치되어 열 사이 항목 대응이 자동 변환으로 보장되지 않습니다. 항목별 수치는 원문 PDF로 확인하세요."
      : "";
    const ctx = [capText, colLine, warn].filter(Boolean).join("\n");
    let group = [];
    let len = 0;
    let prev = null;
    const emit = () => {
      if (!group.length) return;
      parts.push({
        text: `${ctx}\n${group.map((g) => g.line).join("\n")}`,
        units: [`표${tableNo + 1} 행${group[0].n}–${group.at(-1).n}`],
        table: tableNo,
        rows: group.map((g) => g.i),
        misaligned,
      });
      group = [];
      len = 0;
      prev = null;
    };
    bl.rows.forEach((r, i) => {
      let line;
      if (r.full || new Set(r.cells).size === 1) {
        line = `· ${r.cells[0].replace(/\s*\n\s*/g, " / ")}`;
      } else {
        const kv = mergeColumns(cols, r.cells);
        line = `- ${kv
          .map((x, k) => {
            // 같은 청크 안에서 바로 위 행과 같은 긴 값은 '〃'로 줄인다(청크 첫 행에는 항상 전체 값)
            const same = prev && prev[k] && prev[k].val === x.val && x.val.length > 60;
            return `${x.col}: ${same ? "〃(위 행과 같음)" : x.val || "-"}`;
          })
          .join(" ‖ ")}`;
        prev = kv;
      }
      if (group.length && len + line.length > MAX_CHARS) emit();
      if (!group.length && !r.full) {
        // 청크 첫 행은 '〃' 없이 다시 직렬화
        const kv = mergeColumns(cols, r.cells);
        line = `- ${kv.map((x) => `${x.col}: ${x.val || "-"}`).join(" ‖ ")}`;
        prev = kv;
      }
      group.push({ line, n: i + 1, i });
      len += line.length;
    });
    emit();
  }
  flushParas("본문");
  bylTables[b.id] = { title: `${law.name} 별표 ${b.num} ${b.title}`, url: b.url, files: base.files, tables };

  // 비고가 짧으면 표 청크마다 덧붙여 단서·조건을 잃지 않게 한다
  const notes = parts.filter((p) => p.table === undefined && /^\s*(비고|※|주)/m.test(p.text));
  const noteText = notes.map((n) => n.text).join("\n");
  parts.forEach((p, i) => {
    let text = p.text;
    if (p.table !== undefined && noteText && noteText.length <= 400) text += `\n${noteText}`;
    const id = `${b.id}${parts.length > 1 ? `.p${i + 1}` : ""}`;
    chunks.push({
      id,
      ...base,
      units: p.units,
      section,
      text: `${head}${parts.length > 1 ? ` (${i + 1}/${parts.length})` : ""}${b.related ? ` [${b.related}]` : ""}\n${text}`,
      table: p.table === undefined ? undefined : { byl: b.id, index: p.table, rows: p.rows, misaligned: p.misaligned || undefined },
      refs: [...new Set([...parentRefs, ...extractRefs(text, b.law)])].filter((r) => r !== b.id),
    });
    bump(b.law, "별표청크");
  });
}

// 하위 → 상위 연결을 양방향으로 쓰기 위해, 조문 본문의 '별표 N' 인용도 refs에 들어 있다.
const ids = new Set();
for (const c of chunks) {
  if (ids.has(c.id)) throw new Error(`중복 ID: ${c.id}`);
  ids.add(c.id);
}
writeFileSync(join(PUB, "chunks.json"), JSON.stringify(chunks, null, 1));
writeFileSync(join(PUB, "byl-tables.json"), JSON.stringify(bylTables));
const lens = chunks.map((c) => c.text.length).sort((a, b) => a - b);
console.table(stats);
console.log(`총 ${chunks.length}개 청크 (조문 ${chunks.filter((c) => c.kind === "article").length}, 별표 ${chunks.filter((c) => c.kind === "byl").length})`);
console.log(`길이: 최소 ${lens[0]}, 중앙 ${lens[lens.length >> 1]}, 최대 ${lens.at(-1)}`);
