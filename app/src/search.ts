// 하이브리드 검색 (브라우저·Node 공용, 순수 함수)
//  1) 조문 번호 직접 지정("제38조", "시행령 제16조") → 해당 조문 우선 포함
//  2) 벡터(코사인) 상위 vectorK
//  3) BM25 상위 bm25K (앞 결과와 중복 제외, 점수는 이번 질문 최고점으로 정규화)
//  4) 위임 조문 확장: 결과 조문을 인용하는 하위 법령 / 결과 조문이 인용하는 상위 법령

export type LawKey = "법률" | "시행령" | "시행규칙" | "기준규칙";

export interface DocChunk {
  /** L·D·R·S(법·영·규칙·기준규칙) + 조 번호(-가지번호) / 별표는 DB3·RB4·SB1 형태, 나뉜 청크는 .pN */
  id: string;
  kind: "article" | "byl";
  law: LawKey;
  lawName: string;
  /** "제16조" 또는 "별표 3" */
  article: string;
  title: string;
  /** 항·호(조문) 또는 표·행 범위(별표) — 예: ["①", "①1", "②"], ["표1 행3–5"] */
  units: string[];
  section: string;
  text: string;
  url: string;
  /** 이 판의 시행일(YYYY-MM-DD)과 공포 정보, 상태(현행만 수록) */
  effective: string;
  version: string;
  status: "현행";
  amended: string | null;
  /** 인용한 다른 법령 조문·별표의 기본 ID (위임 연결에 사용) */
  refs: string[];
  files?: { hwp: string; pdf: string | null };
  table?: { byl: string; index: number; rows: number[]; misaligned?: boolean };
  /** int8 벡터 배율 (osh-vectors.bin) */
  vs?: number;
  vector: ArrayLike<number>;
}

/** osh-docs.json + osh-vectors.bin(int8) → vector(Float32Array) 복원 */
export function attachVectors(docs: DocChunk[], bin: ArrayBuffer, dim = 768): DocChunk[] {
  const q = new Int8Array(bin);
  if (q.length !== docs.length * dim) throw new Error(`벡터 파일 크기 불일치: ${q.length} ≠ ${docs.length}×${dim}`);
  docs.forEach((d, i) => {
    const v = new Float32Array(dim);
    const s = d.vs ?? 1;
    for (let k = 0; k < dim; k++) v[k] = q[i * dim + k] * s;
    d.vector = v;
  });
  return docs;
}

export const LAW_LABEL: Record<LawKey, string> = { 법률: "법", 시행령: "시행령", 시행규칙: "시행규칙", 기준규칙: "안전보건규칙" };
export const ID_RE = /^[LDRS]B?\d+(-\d+)?(\.p\d+)?$/;

export type Method = "article" | "vector" | "bm25" | "delegation";

export interface Retrieved {
  chunk: DocChunk;
  /** article·delegation은 해당 청크의 코사인 유사도, bm25는 정규화 점수 */
  score: number;
  method: Method;
  /** delegation일 때 어떤 조문에서 확장됐는지 */
  via?: string;
}

export interface SearchOptions {
  vectorK: number;
  bm25K: number;
  useBm25: boolean;
  articleBoost: boolean;
  expandRefs: boolean;
  maxExpand: number;
  weakThreshold: number;
}

export const DEFAULT_SEARCH: SearchOptions = {
  vectorK: 6,
  bm25K: 3,
  useBm25: true,
  articleBoost: true,
  expandRefs: true,
  maxExpand: 3,
  weakThreshold: 0.65, // 평가 세트 보정: 답할 수 있는 질문 최저 0.704, 날씨 질문 0.598 (README 실험 4)
};

export interface SearchResult {
  hits: Retrieved[];
  /** 벡터 1위 코사인 유사도 */
  topVector: number;
  weak: boolean;
}

/** "L38.p2" → "L38" */
export const baseId = (id: string) => id.replace(/\.p\d+$/, "");

const STOPWORDS = new Set([
  "에서", "에게", "한테", "부터", "까지", "처럼", "같이", "마다", "보다", "라는",
  "무엇", "무엇인가요", "뭐야", "뭔가요", "언제", "어디", "누구", "어떤", "어떻게", "인가요", "나요",
  "있는", "없는", "하는", "하는지", "인지", "이며", "하고", "있나요", "되나요", "하나요", "해야",
  "주세요", "알려줘", "알려주세요", "말해줘", "해줘", "해주세요", "요약해줘", "설명해줘",
  "그리고", "그래서", "하지만", "그런데", "내용", "관련", "대해", "대한", "경우", "무슨",
  "산업안전보건법", "산안법", "시행령", "시행규칙", "법률", "법령", "조문",
  "안전보건규칙", "기준규칙", "산업안전보건기준에", "규칙", "별표", "사업장", "우리", "회사",
]);

export function queryTerms(q: string): string[] {
  return q
    .toLowerCase()
    .split(/[^가-힣a-z0-9]+/)
    .filter((t) => t.length >= 2 && !STOPWORDS.has(t) && !/^제?\d+조/.test(t));
}

// 문서 토큰은 말뭉치마다 한 번만 계산
const tokCache = new WeakMap<DocChunk[], { toks: string[][]; avgdl: number }>();
function docTokens(docs: DocChunk[]) {
  let c = tokCache.get(docs);
  if (!c) {
    // 머리말([산업안전보건법 … 제N조(제목)])의 조 제목은 남기고 법령명은 불용어로 빠진다
    const toks = docs.map((d) => queryTerms(d.text));
    c = { toks, avgdl: toks.reduce((s, t) => s + t.length, 0) / docs.length };
    tokCache.set(docs, c);
  }
  return c;
}

const K1 = 1.5;
const B = 0.75;
export function bm25(docs: DocChunk[], terms: string[]): number[] {
  const scores = new Array<number>(docs.length).fill(0);
  if (!terms.length) return scores;
  const { toks, avgdl } = docTokens(docs);
  for (const t of new Set(terms)) {
    let df = 0;
    const tfs = toks.map((dt) => {
      let tf = 0;
      for (const x of dt) if (x.includes(t)) tf++;
      if (tf) df++;
      return tf;
    });
    if (!df) continue;
    const idf = Math.log((docs.length - df + 0.5) / (df + 0.5) + 1);
    tfs.forEach((tf, i) => {
      if (!tf) return;
      const dl = toks[i].length || 1;
      scores[i] += (idf * tf * (K1 + 1)) / (tf + K1 * (1 - B + (B * dl) / avgdl));
    });
  }
  return scores;
}

const KIND_PREFIX: [RegExp, string][] = [
  [/^(안전보건규칙|기준규칙|산업안전보건기준에\s?관한\s?규칙)$/, "S"],
  [/^(시행규칙|규칙)$/, "R"],
  [/^(시행령|영)$/, "D"],
  [/^법$/, "L"],
];
const kindPrefix = (k?: string) => (k ? KIND_PREFIX.find(([re]) => re.test(k.replace(/\s+/g, "")))?.[1] ?? null : null);
const KIND_RE = "(안전보건규칙|기준규칙|산업안전보건기준에\\s?관한\\s?규칙|시행규칙|시행령|규칙|영|법)";

/** 질문에서 언급된 법령 종류(접두어 없는 번호의 기본값) */
function defaultPrefix(question: string, forByl: boolean): string {
  if (/안전보건규칙|기준규칙|기준에\s?관한\s?규칙/.test(question)) return "S";
  if (/시행규칙/.test(question)) return "R";
  if (/시행령/.test(question)) return "D";
  return forByl ? "D" : "L";
}

/** 질문 속 조문·별표 번호 → 청크 기본 ID 목록.
 *  "시행령 제16조" → D16, "규칙 27조" → R27, "제15조" → L15, "안전보건규칙 제42조" → S42, "시행령 별표 3" → DB3 */
export function articleRefs(question: string): string[] {
  const out: string[] = [];
  // "제38조", "법 38조", "규칙 27조의2" — '1조원' 같은 금액은 제외
  const artRe = new RegExp(`${KIND_RE}?\\s*(제\\s*)?(?<!\\d)(\\d+)\\s*조(?![원억만천])(?:\\s*의\\s*(\\d+))?`, "g");
  for (const m of question.matchAll(artRe)) {
    if (!m[1] && !m[2]) continue; // 법령 종류나 '제'가 없는 숫자+조는 무시
    const p = kindPrefix(m[1]) ?? defaultPrefix(question, false);
    out.push(`${p}${m[3]}${m[4] ? `-${m[4]}` : ""}`);
  }
  const bylRe = new RegExp(`${KIND_RE}?\\s*별표\\s*(\\d+)(?:\\s*의\\s*(\\d+))?`, "g");
  for (const m of question.matchAll(bylRe)) {
    const p = kindPrefix(m[1]) ?? defaultPrefix(question, true);
    if (p === "L") continue; // 법률에는 별표가 없다
    out.push(`${p}B${m[2]}${m[3] ? `-${m[3]}` : ""}`);
  }
  return [...new Set(out)];
}

export function hybridSearch(
  docs: DocChunk[],
  qVec: ArrayLike<number>,
  question: string,
  opts: SearchOptions = DEFAULT_SEARCH,
): SearchResult {
  const cos = docs.map((d) => {
    let s = 0;
    for (let i = 0; i < d.vector.length; i++) s += d.vector[i] * qVec[i];
    return s;
  });
  const order = docs.map((_, i) => i).sort((a, b) => cos[b] - cos[a]);
  const hits: Retrieved[] = [];
  const picked = new Set<string>();
  const add = (i: number, score: number, method: Method, via?: string) => {
    const c = docs[i];
    if (picked.has(c.id)) return;
    picked.add(c.id);
    hits.push({ chunk: c, score, method, via });
  };

  if (opts.articleBoost) {
    const wanted = new Set(articleRefs(question));
    docs.forEach((d, i) => {
      if (wanted.has(baseId(d.id))) add(i, cos[i], "article");
    });
  }

  for (const i of order.slice(0, opts.vectorK)) add(i, cos[i], "vector");

  if (opts.useBm25 && opts.bm25K > 0) {
    const raw = bm25(docs, queryTerms(question));
    const cand = docs
      .map((_, i) => i)
      .filter((i) => raw[i] > 0 && !picked.has(docs[i].id))
      .sort((a, b) => raw[b] - raw[a])
      .slice(0, opts.bm25K);
    const top = cand.length ? raw[cand[0]] : 0;
    for (const i of cand) add(i, top > 0 ? raw[i] / top : 0, "bm25");
  }

  if (opts.expandRefs && opts.maxExpand > 0) {
    // 하위 → 상위: 결과 청크가 인용한 조문 / 상위 → 하위: 결과 조문을 인용한 청크
    const hitBases = new Set(hits.map((h) => baseId(h.chunk.id)));
    const cand = new Map<number, string>();
    docs.forEach((d, i) => {
      if (picked.has(d.id)) return;
      const up = hits.find((h) => h.chunk.refs.includes(baseId(d.id)));
      if (up) return void cand.set(i, up.chunk.id);
      const down = d.refs.find((r) => hitBases.has(r));
      if (down) cand.set(i, down);
    });
    [...cand.keys()]
      .sort((a, b) => cos[b] - cos[a])
      .slice(0, opts.maxExpand)
      .forEach((i) => add(i, cos[i], "delegation", cand.get(i)));
  }

  const topVector = cos[order[0]] ?? 0;
  return { hits, topVector, weak: topVector < opts.weakThreshold };
}

/** 답변 속 [ID] 인용 추출 (규칙 기반 근거 확인용) */
export function citedIds(answer: string): string[] {
  const ids = new Set<string>();
  // [L15], [L15, D16.p1], [ID:L38], [ID: R73.p1], [L54 | 산업안전보건법 > …], [S43②] 등 변형을 모두 읽는다
  for (const m of answer.matchAll(/\[([^\]\n]{1,160})\]/g)) {
    for (const t of m[1].matchAll(/(?<![A-Za-z0-9])([LDRS]B?\d+(?:-\d+)?(?:\.p\d+)?)(?![0-9-])/g)) ids.add(t[1]);
  }
  return [...ids];
}
