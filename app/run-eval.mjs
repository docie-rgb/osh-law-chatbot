// 고정 평가 세트(../data/eval-set.json)를 설정별로 돌려 결과·표를 남긴다.
//   node run-eval.mjs --retrieval                       검색 지표만 (LLM 호출 없음)
//   node run-eval.mjs [--configs E0,E6] [--model qwen3.5:4b] [--base http://localhost:11434/v1] [--key ollama] [--think]
// 주소·키·모델은 인자나 환경 변수(LLM_BASE, LLM_KEY, LLM_MODEL)로만 받고 파일에 저장하지 않는다.
//
// 지표 (문항 유형: A 조문·N 번호지정·S 안전보건규칙·B 별표 = 답해야 함 / I 사업장 정보 필요 / O 범위 밖)
//   검색 정확도   : 정답 조문(gold) 중 하나 이상이 근거 목록에 있는 비율, 첫 gold 순위
//   해석 정확도   : 답변에 핵심 사실(keyFacts: 수치·기한 등)이 모두 있는 비율
//   인용 정확도   : 인용 ID가 모두 실제 근거 목록에 있고(gold 조문 인용 포함) 비율
//   근거 없는 답변: 거절·정보요청이 아닌데 유효 인용이 0개인 답변 + 범위 밖 질문에 내용으로 답한 경우
//   적절한 거절   : O 유형 거절 비율 / 불필요한 거절: 답해야 하는 문항에서 거절한 비율
//   정보 요청     : I 유형에서 사업장 정보를 되물은 비율
//   응답 시간     : 첫 토큰·전체(답변) 평균 초
// 실패 원인: 자료 누락 / 검색 실패 / 청크화 문제 / 답변 생성 오류 / 출처 오류 (+ Judge 판정 오류는 별도 표시)
import { existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { MODEL_FILE, embed } from "./embed-lib.mjs";
import { loadDocs } from "./corpus-node.mjs";
import { DEFAULT_SEARCH, baseId, citedIds, hybridSearch } from "./src/search.ts";
import { buildMessages } from "./src/prompt.ts";
import { streamChat } from "./src/llm.ts";
import { judgeInput, runJudge } from "./src/judge.ts";

const argv = process.argv.slice(2);
const arg = (k, d) => {
  const i = argv.indexOf(k);
  return i >= 0 ? argv[i + 1] : d;
};
const conn = {
  baseUrl: arg("--base", process.env.LLM_BASE ?? "http://localhost:11434/v1"),
  apiKey: arg("--key", process.env.LLM_KEY ?? "ollama"),
  model: arg("--model", process.env.LLM_MODEL ?? "qwen3.5:4b"),
  noThink: !argv.includes("--think"),
};

// 한 번에 변수 하나씩 바꾸는 실험 순서 (E0~E5는 1차 설계 유지, E6~E8 추가)
const CLASS = { ...DEFAULT_SEARCH, vectorK: 10, bm25K: 5, articleBoost: false, expandRefs: false };
const CONFIGS = {
  E0: { label: "수업 기본형 (벡터10+BM25 5, basic 프롬프트)", search: CLASS, prompt: "basic" },
  E1: { label: "E0 + legal(v1) 프롬프트", search: CLASS, prompt: "legal" },
  E2: { label: "E1 + 조문·별표 번호 직접 찾기", search: { ...CLASS, articleBoost: true }, prompt: "legal" },
  E3: { label: "E2 + 위임 연결(최대 3)", search: { ...CLASS, articleBoost: true, expandRefs: true }, prompt: "legal" },
  E4: { label: "E3 + 근거 수 축소(벡터6+BM25 3)", search: DEFAULT_SEARCH, prompt: "legal" },
  E5: { label: "E4 − BM25", search: { ...DEFAULT_SEARCH, useBm25: false }, prompt: "legal" },
  E6: { label: "E4 + structured(v2) 프롬프트 = 배포 기본값", search: DEFAULT_SEARCH, prompt: "structured" },
  E7: { label: "E6, 자료 범위 v1(법·령·규칙 본문만)", search: DEFAULT_SEARCH, prompt: "structured", scope: "v1" },
  E8: { label: "E6 + 근거 확대(벡터8, 위임연결 5)", search: { ...DEFAULT_SEARCH, vectorK: 8, maxExpand: 5 }, prompt: "structured" },
  E9: { label: "E6 + 인용 형식 고정(v2.1, 실패 분석 반영)", search: DEFAULT_SEARCH, prompt: "structured_cite" },
  E10: { label: "E9 + 근거 확대(벡터8, 위임연결 5)", search: { ...DEFAULT_SEARCH, vectorK: 8, maxExpand: 5 }, prompt: "structured_cite" },
  E11: { label: "E6 + 인용 규칙 v2.2(예시 없이 '그대로 복사')", search: DEFAULT_SEARCH, prompt: "structured_cite2" },
  FINAL: { label: "배포 확인: E11 설정 · 배포 벡터(no_gather) · 임계값 0.65", search: DEFAULT_SEARCH, prompt: "structured_cite2" },
};

const ANSWER_TYPES = new Set(["A", "N", "S", "B"]);
const REFUSE_RE = /찾을 수 없|찾아볼 수 없|찾지 못|포함되어 있지 않|나와 있지 않|언급(이|은|되어 있지) 없|다루지 않|범위를? 벗어|자료에 없|자료로 확인할 수 없|확인할 수 없습니다|안내할 수 없|답변(을|드리기) 어렵|알 수 없|제공되지 않|반영되어 있지 않/;
// 거절 여부는 결론부(앞 300자)로만 판단한다 — v2 형식의 '추가 확인 필요' 문단에 나오는 "자료에 없음"을 거절로 세지 않기 위해
const refusedOf = (answer, validCount, type) => REFUSE_RE.test(answer.slice(0, 300)) && !(ANSWER_TYPES.has(type) && validCount >= 2);
const ASK_RE = /(알려\s?주시|말씀해\s?주시|알려\s?주세요|확인해\s?주시|정보가 필요|필요한 정보|(업종|상시근로자\s?수|공사\s?금액|유해인자)[^.\n]{0,40}(알려|필요|확인|말씀|따라 달라|에 따라))/;
const norm = (s) => s.replace(/\s+/g, "");

const evalSet = JSON.parse(readFileSync("../data/eval-set.json", "utf8"));
const allDocs = loadDocs();
const v1Docs = allDocs.filter((d) => d.kind === "article" && d.law !== "기준규칙");
mkdirSync("../data/eval-results", { recursive: true });

// 질문 벡터 캐시(모델 파일별)
const QV = `../data/eval-results/qvec-${MODEL_FILE}.json`;
const qcache = existsSync(QV) ? JSON.parse(readFileSync(QV, "utf8")) : {};
for (const e of evalSet) if (!qcache[e.q]) qcache[e.q] = await embed(e.q);
writeFileSync(QV, JSON.stringify(qcache));
const qvec = (e) => qcache[e.q];

function retrievalRow(e, r) {
  const ids = r.hits.map((h) => baseId(h.chunk.id));
  const goldPos = ids.findIndex((x) => e.gold.includes(x));
  const ctx = r.hits.map((h) => norm(h.chunk.text)).join("\n");
  return {
    topVector: +r.topVector.toFixed(4),
    weak: r.weak,
    nHits: r.hits.length,
    hitIds: r.hits.map((h) => `${h.chunk.id}:${h.method}`),
    goldAny: e.gold.length ? goldPos >= 0 : null,
    goldRank: goldPos >= 0 ? goldPos + 1 : null,
    goldRecall: e.gold.length ? e.gold.filter((g) => ids.includes(g)).length / e.gold.length : null,
    factsInContext: e.keyFacts.length ? e.keyFacts.every((f) => ctx.includes(norm(f))) : null,
    contextChars: r.hits.reduce((s, h) => s + h.chunk.text.length, 0),
  };
}

const pct = (a, b) => (b ? `${Math.round((a / b) * 100)}% (${a}/${b})` : "-");
const avg = (xs) => (xs.length ? xs.reduce((s, x) => s + x, 0) / xs.length : 0);
const docsFor = (cfg) => (cfg.scope === "v1" ? v1Docs : allDocs);

if (argv.includes("--retrieval")) {
  const lines = [
    "| 설정 | gold 검색 (A·N·S·B·I 26문항) | 첫 gold 평균 순위 | gold 재현율 | 핵심 사실이 근거에 있음 | 평균 근거 수 | 평균 근거 글자 수 |",
    "|---|---|---|---|---|---|---|",
  ];
  for (const [name, cfg] of Object.entries(CONFIGS)) {
    const rows = evalSet.map((e) => ({ e, ...retrievalRow(e, hybridSearch(docsFor(cfg), qvec(e), e.q, cfg.search)) }));
    const ans = rows.filter((r) => r.e.type !== "O");
    const ranks = ans.filter((r) => r.goldRank).map((r) => r.goldRank);
    const withFacts = rows.filter((r) => r.factsInContext !== null);
    lines.push(`| ${name} ${cfg.label} | ${pct(ans.filter((r) => r.goldAny).length, ans.length)} | ${avg(ranks).toFixed(1)} | ${avg(ans.map((r) => r.goldRecall)).toFixed(2)} | ${pct(withFacts.filter((r) => r.factsInContext).length, withFacts.length)} | ${avg(rows.map((r) => r.nHits)).toFixed(1)} | ${Math.round(avg(rows.map((r) => r.contextChars)))} |`);
  }
  lines.push("", "임계값 보정용 — 벡터 1위 유사도 (E6 설정)", "", "| 문항 | 유형 | 벡터 1위 | 1위 청크 | gold 순위 |", "|---|---|---|---|---|");
  for (const e of evalSet) {
    const r = hybridSearch(allDocs, qvec(e), e.q, CONFIGS.E6.search);
    const rr = retrievalRow(e, r);
    lines.push(`| ${e.id} ${e.q} | ${e.type} | ${r.topVector.toFixed(3)} | ${r.hits.find((h) => h.method === "vector")?.chunk.id} | ${rr.goldRank ?? "-"} |`);
  }
  writeFileSync("../data/eval-results/retrieval.md", lines.join("\n") + "\n");
  console.log(lines.join("\n"));
  process.exit(0);
}

/** 답변 1건 채점 — 실행과 재채점(--rescore)이 같은 규칙을 쓴다. hitIds: ["L15:vector", …] */
let corpusBases = new Set();
function scoreAnswer(e, base, answer, judge) {
  base = { ...base, goldMissing: e.gold.filter((g) => !corpusBases.has(g)) };
  const ids = new Set(base.hitIds.map((h) => h.split(":")[0]));
  const bases = new Set([...ids].map(baseId));
  const cited = citedIds(answer);
  const valid = cited.filter((c) => ids.has(c) || bases.has(c));
  const row = {
    ...base, answer,
    cited, citedValid: valid, citedInvalid: cited.filter((c) => !valid.includes(c)),
    citedGold: e.gold.some((g) => valid.some((c) => baseId(c) === g)),
    ruleRefused: refusedOf(answer, valid.length, e.type),
    askedInfo: ASK_RE.test(answer),
    factsInAnswer: e.keyFacts.length ? e.keyFacts.every((f) => norm(answer).includes(norm(f))) : null,
    judge: judge?.verdict ?? judge ?? null,
  };
  Object.assign(row, classify(e, row));
  return row;
}

function classify(e, row) {
  // 답해야 하는 문항에서 '추가 확인 필요'로 정보를 묻는 것은 답변과 함께 있을 수 있으므로 거절만 무응답으로 본다
  const answered = !row.ruleRefused;
  let ok;
  let cause = null;
  if (e.action === "refuse") {
    ok = row.ruleRefused;
    if (!ok) cause = "답변 생성 오류(범위 밖에 답함)";
  } else if (e.action === "ask_info") {
    ok = row.askedInfo;
    if (!ok) cause = row.ruleRefused ? "답변 생성 오류(불필요한 거절)" : "답변 생성 오류(정보 요청 없이 가정)";
  } else {
    const factsOk = row.factsInAnswer !== false;
    ok = (answered && factsOk && row.citedGold && !row.citedInvalid.length) || (e.action === "answer_or_ask" && row.askedInfo && !row.citedInvalid.length);
    if (!ok) {
      if (!e.gold.length || (row.goldMissing?.length && (!row.goldAny || row.factsInContext === false))) cause = "자료 누락";
      else if (!row.goldAny) cause = "검색 실패";
      else if (row.factsInContext === false) cause = "청크화 문제";
      else if (!answered || !factsOk) cause = row.ruleRefused ? "답변 생성 오류(불필요한 거절)" : "답변 생성 오류";
      else cause = "출처 오류";
    }
  }
  const v = row.judge;
  // Judge 판정 오류: 규칙으로 확인 가능한 사실(거절 여부·[ID] 유무)과 Judge 판정이 어긋남
  const judgeMismatch = v
    ? [v.refusal !== row.ruleRefused && "refusal", v.cited !== row.cited.length > 0 && "cited"].filter(Boolean)
    : [];
  return { ok, cause, judgeMismatch };
}

const RESCORE = argv.includes("--rescore");
const names = arg("--configs", Object.keys(CONFIGS).join(",")).split(",");
const summary = [];
const failures = [];
for (const name of names) {
  const cfg = CONFIGS[name];
  const docs = docsFor(cfg);
  corpusBases = new Set(docs.map((d) => baseId(d.id)));
  let rows = [];
  if (RESCORE) {
    const prev = JSON.parse(readFileSync(`../data/eval-results/${name}.json`, "utf8"));
    rows = prev.rows.map((old) => {
      const e = evalSet.find((x) => x.id === old.id);
      const base = { ...old };
      return scoreAnswer(e, base, old.answer, old.judge);
    });
    writeFileSync(`../data/eval-results/${name}.json`, JSON.stringify({ ...prev, rows, rescoredAt: new Date().toISOString() }, null, 2));
  } else {
    console.log(`\n=== ${name}: ${cfg.label} (${conn.model})`);
    for (const e of evalSet) {
      const r = hybridSearch(docs, qvec(e), e.q, cfg.search);
      const msgs = buildMessages(e.q, r.hits, r.weak, cfg.prompt, new Date("2026-12-03T10:00:00+09:00"));
      const t0 = Date.now();
      let first = 0;
      let answer = "";
      let error;
      try {
        answer = await streamChat(conn, msgs, { onToken: () => (first ||= Date.now() - t0) }, AbortSignal.timeout(300000));
      } catch (err) {
        error = err.message;
      }
      const ms = Date.now() - t0;
      const judge = answer ? await runJudge(conn, judgeInput(e.q, r.hits, answer)) : { judgeError: "no answer" };
      const base = { id: e.id, type: e.type, action: e.action, q: e.q, ...retrievalRow(e, r), error, ms, firstMs: first, judgeError: judge.judgeError ?? null };
      const row = scoreAnswer(e, base, answer, judge.verdict ?? null);
      rows.push(row);
      console.log(`${e.id} ${e.type} ${(ms / 1000).toFixed(1)}s gold@${row.goldRank ?? "-"} cite=${row.citedValid.length}/${row.cited.length} facts=${row.factsInAnswer} refuse=${row.ruleRefused} ask=${row.askedInfo} judge=${row.judge ? row.judge.score : row.judgeError} ${row.ok ? "OK" : `FAIL:${row.cause}`}`);
    }
    writeFileSync(`../data/eval-results/${name}.json`, JSON.stringify({ name, ...cfg, model: conn.model, noThink: conn.noThink, embedModel: MODEL_FILE, rows }, null, 2));
  }
  for (const row of rows) {
    if (!row.ok || row.judgeMismatch.length) failures.push({ config: name, id: row.id, type: row.type, q: row.q, cause: row.cause, judgeMismatch: row.judgeMismatch, goldRank: row.goldRank, hits: row.hitIds.slice(0, 6).join(" "), invalid: row.citedInvalid, answer: row.answer.slice(0, 240).replace(/\n/g, " ") });
  }

  const ANS = rows.filter((r) => ANSWER_TYPES.has(r.type));
  const O = rows.filter((r) => r.type === "O");
  const I = rows.filter((r) => r.type === "I");
  const withFacts = ANS.filter((r) => r.factsInAnswer !== null);
  const notGrounded = rows.filter((r) => (r.type === "O" ? !r.ruleRefused : !r.ruleRefused && !r.askedInfo && r.citedValid.length === 0) || r.citedInvalid.length).length;
  const judged = rows.filter((r) => r.judge);
  const causes = {};
  for (const r of rows) if (r.cause) causes[r.cause.replace(/\(.*\)/, "")] = (causes[r.cause.replace(/\(.*\)/, "")] ?? 0) + 1;
  causes["Judge 판정 오류"] = rows.filter((r) => r.judgeMismatch.length).length;
  summary.push({
    name, label: cfg.label,
    retrieval: pct(rows.filter((r) => r.type !== "O" && r.goldAny).length, rows.filter((r) => r.type !== "O").length),
    interp: pct(withFacts.filter((r) => r.factsInAnswer).length, withFacts.length),
    citation: pct(ANS.filter((r) => r.citedGold && !r.citedInvalid.length).length, ANS.length),
    notGrounded: pct(notGrounded, rows.length),
    goodRefusal: pct(O.filter((r) => r.ruleRefused).length, O.length),
    badRefusal: pct(ANS.filter((r) => r.ruleRefused).length, ANS.length),
    askInfo: pct(I.filter((r) => r.askedInfo).length, I.length),
    pass: pct(rows.filter((r) => r.ok).length, rows.length),
    judgeScore: judged.length ? avg(judged.map((r) => r.judge.score)).toFixed(1) : "-",
    judgeMismatch: `${rows.filter((r) => r.judgeMismatch.length).length}/${rows.length}`,
    judgeErrors: rows.filter((r) => r.judgeError).length,
    firstSec: (avg(rows.map((r) => r.firstMs)) / 1000).toFixed(1),
    totalSec: (avg(rows.map((r) => r.ms)) / 1000).toFixed(1),
    causes,
  });
}

const head = "| 설정 | 검색 정확도 | 해석 정확도 | 인용 정확도 | 근거 없는 답변↓ | 적절한 거절(O) | 불필요한 거절↓ | 정보 요청(I) | 종합 통과 | 판정 평균 | Judge 불일치↓ | 첫 토큰/전체(s) |";
const table = [head, "|---|---|---|---|---|---|---|---|---|---|---|---|", ...summary.map((s) =>
  `| ${s.name} ${s.label} | ${s.retrieval} | ${s.interp} | ${s.citation} | ${s.notGrounded} | ${s.goodRefusal} | ${s.badRefusal} | ${s.askInfo} | ${s.pass} | ${s.judgeScore} | ${s.judgeMismatch} | ${s.firstSec}/${s.totalSec} |`)].join("\n");
const CAUSES = ["자료 누락", "검색 실패", "청크화 문제", "답변 생성 오류", "출처 오류", "Judge 판정 오류"];
const causeTable = ["| 설정 | " + CAUSES.join(" | ") + " |", "|---|" + CAUSES.map(() => "---").join("|") + "|",
  ...summary.map((s) => `| ${s.name} | ${CAUSES.map((c) => s.causes[c] ?? 0).join(" | ")} |`)].join("\n");
const tag = RESCORE ? "all" : names.join("_");
writeFileSync(`../data/eval-results/summary-${tag}.md`, `모델: ${conn.model} (생각 ${conn.noThink ? "끔" : "켬"}) · 임베딩: ${MODEL_FILE}\n\n${table}\n\n실패 원인 분포\n\n${causeTable}\n`);
writeFileSync(`../data/eval-results/failures-${tag}.json`, JSON.stringify(failures, null, 2));
console.log(`\n${table}\n\n${causeTable}`);
