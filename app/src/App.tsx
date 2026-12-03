import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import "./App.css";
import { embed, ensureEmbedder, onEmbedProgress, peekModelCache, type EmbedProgress } from "./embed.ts";
import { ERR_HELP, LlmError, listModels, streamChat, trimBase, type Conn } from "./llm.ts";
import { buildMessages, CORPUS, type PromptVariant } from "./prompt.ts";
import { attachVectors, citedIds, DEFAULT_SEARCH, hybridSearch, LAW_LABEL, type DocChunk, type Retrieved, type SearchOptions } from "./search.ts";
import { checkCitations, judgeInput, runJudge, type CitationCheck, type JudgeOutcome } from "./judge.ts";

// ── 타입 ──────────────────────────────────────────────────────────────
type Stage = "model" | "embed" | "search" | "generate" | "judge" | "done" | "stopped" | "error";
type Hit = Omit<Retrieved, "chunk"> & { chunk: Omit<DocChunk, "vector"> };
interface Feedback { vote?: "up" | "down"; comment?: string; at?: string }
interface Turn {
  id: string;
  question: string;
  askedAt: string;
  stage: Stage;
  hits: Hit[];
  topVector: number;
  weak: boolean;
  answer: string;
  reasoningChars: number;
  error?: { kind: string; message: string };
  citation?: CitationCheck;
  judge?: JudgeOutcome;
  feedback: Feedback;
  config: { model: string; baseUrl: string; search: SearchOptions; prompt: PromptVariant; noThink: boolean };
  ms?: { search?: number; firstToken?: number; total?: number };
}
type ConnState = { status: "idle" | "checking" | "ok" | "fail"; models?: string[]; message?: string };

const PRESETS: { name: string; baseUrl: string; model: string; key: string; hint: string }[] = [
  { name: "Colab vLLM (ngrok)", baseUrl: "https://<터널주소>.ngrok-free.app/v1", model: "cyankiwi/Qwen3.5-4B-AWQ-4bit", key: "local", hint: "수업용 Colab 서버. 키는 아무 값." },
  { name: "로컬 Ollama", baseUrl: "http://localhost:11434/v1", model: "qwen3.5:4b", key: "ollama", hint: "OLLAMA_ORIGINS에 이 페이지 주소를 허용해야 합니다(README)." },
  { name: "Gemini (선택 엔진)", baseUrl: "https://generativelanguage.googleapis.com/v1beta/openai", model: "gemini-2.5-flash", key: "", hint: "본인 Gemini API 키 필요. 키는 저장되지 않습니다." },
];

const EXAMPLES = [
  "안전보건관리책임자는 어떤 업무를 총괄하나요?",
  "산업재해 발생 기록은 몇 년간 보존해야 하나요?",
  "근로자가 급박한 위험이 있으면 작업을 중지할 수 있나요?",
  "시행령 제16조 내용 요약해줘",
  "상시근로자 300명인 식료품 제조업 사업장은 안전관리자를 몇 명 두어야 하나요?",
  "사무직 근로자 정기 안전보건교육 시간은?",
  "안전보건규칙에서 추락 위험 장소의 안전난간 설치 기준은?",
  "안전관리자를 몇 명 선임해야 하나요?",
  "내일 날씨 어때?",
];

const METHOD_LABEL: Record<string, string> = { article: "조문지정", vector: "의미", bm25: "단어", delegation: "위임연결" };
const LAW_CLASS: Record<string, string> = { 법률: "law-L", 시행령: "law-D", 시행규칙: "law-R", 기준규칙: "law-S" };
type BylTable = { caption: string[]; columns: string[]; rows: string[][]; full: boolean[] };
type BylTables = Record<string, { title: string; url: string; files: { hwp: string; pdf: string | null }; tables: BylTable[] }>;
const STAGES: [Stage, string][] = [["model", "모델 준비"], ["embed", "질문 임베딩"], ["search", "검색"], ["generate", "답변 생성"], ["judge", "판정"]];

// ── localStorage 유틸 (실패해도 앱은 동작) ─────────────────────────────
function load<T>(k: string, d: T): T {
  try {
    const v = localStorage.getItem(k);
    return v ? (JSON.parse(v) as T) : d;
  } catch {
    return d;
  }
}
function save(k: string, v: unknown) {
  try {
    localStorage.setItem(k, JSON.stringify(v));
  } catch {
    /* 저장 불가 환경 */
  }
}

let corpusPromise: Promise<DocChunk[]> | null = null;
function loadCorpus(): Promise<DocChunk[]> {
  if (!corpusPromise) {
    const base = import.meta.env.BASE_URL;
    corpusPromise = Promise.all([fetch(`${base}osh-docs.json`), fetch(`${base}osh-vectors.bin`)])
      .then(async ([d, v]) => {
        if (!d.ok) throw new Error(`벡터스토어 로드 실패: osh-docs.json HTTP ${d.status}`);
        if (!v.ok) throw new Error(`벡터스토어 로드 실패: osh-vectors.bin HTTP ${v.status}`);
        return attachVectors((await d.json()) as DocChunk[], await v.arrayBuffer());
      })
      .catch((e) => {
        corpusPromise = null;
        throw e;
      });
  }
  return corpusPromise;
}

let bylPromise: Promise<BylTables> | null = null;
function loadBylTables(): Promise<BylTables> {
  bylPromise ??= fetch(`${import.meta.env.BASE_URL}byl-tables.json`).then((r) => r.json() as Promise<BylTables>);
  return bylPromise;
}

const stripVector = (h: Retrieved): Hit => {
  const { vector: _v, ...chunk } = h.chunk;
  void _v;
  return { ...h, chunk };
};

function copy(text: string) {
  navigator.clipboard?.writeText(text).catch(() => undefined);
}

function download(name: string, data: unknown) {
  const blob = new Blob([JSON.stringify(data, null, 2)], { type: "application/json" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = name;
  a.click();
  URL.revokeObjectURL(a.href);
}

// ── 앱 ───────────────────────────────────────────────────────────────
export default function App() {
  const saved = load("osh-conn", { baseUrl: PRESETS[1].baseUrl, model: PRESETS[1].model, noThink: true });
  const [baseUrl, setBaseUrl] = useState<string>(saved.baseUrl);
  const [model, setModel] = useState<string>(saved.model);
  const [apiKey, setApiKey] = useState<string>("");
  const [noThink, setNoThink] = useState<boolean>(saved.noThink);
  const [conn, setConn] = useState<ConnState>({ status: "idle" });
  const [search, setSearch] = useState<SearchOptions>(() => ({ ...DEFAULT_SEARCH, ...load("osh-search-v2", {}) }));
  const [promptVariant, setPromptVariant] = useState<PromptVariant>(() => load("osh-prompt-v2", "structured_cite2"));
  const [turns, setTurns] = useState<Turn[]>(() => load<Turn[]>("osh-turns", []).map((t) =>
    ["done", "stopped", "error"].includes(t.stage) ? t : { ...t, stage: "stopped" }));
  const [input, setInput] = useState("");
  const [busy, setBusy] = useState(false);
  const [progress, setProgress] = useState<EmbedProgress | null>(null);
  const [cached, setCached] = useState<boolean | null>(null);
  const [docCount, setDocCount] = useState<{ total: number; byl: number; by: Record<string, number> } | null>(null);
  const [docError, setDocError] = useState<string | null>(null);
  const [modal, setModal] = useState<{ hit: Hit } | { json: string; title: string } | null>(null);
  const abortRef = useRef<AbortController | null>(null);
  const endRef = useRef<HTMLDivElement>(null);

  const connObj: Conn = useMemo(() => ({ baseUrl, apiKey, model, noThink }), [baseUrl, apiKey, model, noThink]);

  useEffect(() => { save("osh-conn", { baseUrl, model, noThink }); }, [baseUrl, model, noThink]);
  useEffect(() => { save("osh-search-v2", search); }, [search]);
  useEffect(() => { save("osh-prompt-v2", promptVariant); }, [promptVariant]);
  useEffect(() => { save("osh-turns", turns.slice(-50)); }, [turns]);
  useEffect(() => { onEmbedProgress(setProgress); }, []);
  useEffect(() => {
    peekModelCache().then(setCached);
    loadCorpus()
      .then((d) => {
        const by: Record<string, number> = {};
        for (const x of d) by[x.law] = (by[x.law] ?? 0) + 1;
        setDocCount({ total: d.length, byl: d.filter((x) => x.kind === "byl").length, by });
      })
      .catch((e) => setDocError((e as Error).message));
  }, []);

  const checkConn = useCallback(async () => {
    setConn({ status: "checking" });
    try {
      const models = await listModels(connObj);
      setConn({ status: "ok", models });
    } catch (e) {
      const err = e as LlmError;
      setConn({ status: "fail", message: `${ERR_HELP[err.kind] ?? ""} (${err.message})` });
    }
  }, [connObj]);

  useEffect(() => {
    void checkConn();
    // 첫 화면에서 한 번만 확인
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const patch = (id: string, p: Partial<Turn> | ((t: Turn) => Partial<Turn>)) =>
    setTurns((ts) => ts.map((t) => (t.id === id ? { ...t, ...(typeof p === "function" ? p(t) : p) } : t)));

  async function ask(question: string, reuseId?: string) {
    question = question.trim();
    if (!question || busy) return;
    setBusy(true);
    const id = reuseId ?? `t${Date.now()}`;
    const t0 = performance.now();
    const turn: Turn = {
      id, question, askedAt: new Date().toISOString(), stage: "model", hits: [], topVector: 0, weak: false,
      answer: "", reasoningChars: 0, feedback: {},
      config: { model, baseUrl: trimBase(baseUrl), search, prompt: promptVariant, noThink },
    };
    setTurns((ts) => (reuseId ? ts.map((x) => (x.id === id ? turn : x)) : [...ts, turn]));
    setInput("");
    const ctrl = new AbortController();
    abortRef.current = ctrl;
    let hits: Retrieved[] = [];
    let answer = "";
    try {
      // 1) 임베딩 모델 + 벡터스토어
      const [docs] = await Promise.all([loadCorpus(), ensureEmbedder()]);
      patch(id, { stage: "embed" });
      const qv = await embed(question);
      (window as unknown as { questionVector: number[] }).questionVector = qv;
      console.log("questionVector", qv);
      console.log(JSON.stringify(qv));
      // 2) 검색
      patch(id, { stage: "search" });
      const r = hybridSearch(docs, qv, question, search);
      hits = r.hits;
      const tSearch = performance.now() - t0;
      patch(id, { hits: r.hits.map(stripVector), topVector: r.topVector, weak: r.weak, stage: "generate", ms: { search: tSearch } });
      // 3) 생성 (스트리밍)
      let first = 0;
      const messages = buildMessages(question, r.hits, r.weak, promptVariant);
      answer = await streamChat(connObj, messages, {
        onToken: (tok) => {
          if (!first) first = performance.now() - t0;
          answer += tok;
          const a = answer;
          patch(id, (t) => ({ answer: a, ms: { ...t.ms, firstToken: first } }));
        },
        onReasoning: (s) => patch(id, (t) => ({ reasoningChars: t.reasoningChars + s.length })),
      }, ctrl.signal);
      const citation = checkCitations(answer, r.hits);
      patch(id, (t) => ({ answer, citation, stage: "judge", ms: { ...t.ms, total: performance.now() - t0 } }));
      // 4) 판정 — 실패해도 답변은 유지
      const judge = await runJudge(connObj, judgeInput(question, r.hits, answer));
      patch(id, { judge, stage: "done" });
    } catch (e) {
      const citation = answer ? checkCitations(answer, hits) : undefined;
      if ((e as Error).name === "AbortError") {
        patch(id, { stage: "stopped", citation, answer });
      } else {
        const err = e as LlmError;
        const kind = err.kind ?? "other";
        patch(id, { stage: "error", citation, answer, error: { kind, message: `${ERR_HELP[kind as keyof typeof ERR_HELP] ?? ""} ${err.message}` } });
        if (["network", "auth", "notfound"].includes(kind)) setConn({ status: "fail", message: ERR_HELP[kind as keyof typeof ERR_HELP] });
      }
    } finally {
      abortRef.current = null;
      setBusy(false);
      setProgress(null);
      setCached(true);
    }
  }

  useEffect(() => { endRef.current?.scrollIntoView({ behavior: "smooth", block: "end" }); }, [turns.length]);

  const modelMissing = conn.status === "ok" && conn.models && !conn.models.includes(model);

  return (
    <div className="page">
      <header className="top">
        <div>
          <h1>산업안전보건법령 조문 안내 챗봇</h1>
          <p className="sub">법 · 시행령 · 시행규칙 · 안전보건규칙 조문과 별표에서 찾아 답하고, 근거를 함께 보여 줍니다.</p>
        </div>
        <span className={`status-dot ${conn.status}`}>{conn.status === "ok" ? "서버 연결됨" : conn.status === "checking" ? "확인 중…" : conn.status === "fail" ? "연결 안 됨" : "미확인"}</span>
      </header>
      <div className="notice" role="note">
        <b>교육용 법령 RAG 프로토타입</b> · 법령 데이터 기준일 <b>2026-12-03</b>(국가법령정보센터 현행 판) ·
        답변은 소형 AI 모델이 생성하므로 틀릴 수 있습니다. 실제 법적 판단 전에는 반드시{" "}
        <a href="https://www.law.go.kr" target="_blank" rel="noreferrer">국가법령정보센터</a>의 공식 법령 원문을 확인하세요.
      </div>
      <OllamaGuide />

      {/* 연결 패널 */}
      <section className="card conn">
        <div className="presets">
          {PRESETS.map((p) => (
            <button key={p.name} className="chip-btn" title={p.hint} onClick={() => { setBaseUrl(p.baseUrl); setModel(p.model); setApiKey(p.key); }}>
              {p.name}
            </button>
          ))}
        </div>
        <div className="conn-grid">
          <label>API 주소 (/v1까지)<input value={baseUrl} onChange={(e) => setBaseUrl(e.target.value)} placeholder="https://xxxx.ngrok-free.app/v1" /></label>
          <label>키 (저장 안 됨)<input type="password" value={apiKey} onChange={(e) => setApiKey(e.target.value)} placeholder="Colab·Ollama는 아무 값" /></label>
          <label>모델명
            <input value={model} onChange={(e) => setModel(e.target.value)} list="model-list" />
            <datalist id="model-list">{conn.models?.map((m) => <option key={m} value={m} />)}</datalist>
          </label>
        </div>
        <div className="conn-row">
          <label className="check"><input type="checkbox" checked={noThink} onChange={(e) => setNoThink(e.target.checked)} /> 생각(reasoning) 끄기 — 작은 모델에서 빠름</label>
          <button onClick={checkConn} disabled={conn.status === "checking"}>연결 확인</button>
        </div>
        {conn.status === "ok" && (
          <p className={modelMissing ? "warn" : "ok"}>
            {modelMissing ? `⚠ 서버에 '${model}' 모델이 없습니다. 목록: ${conn.models!.join(", ")}` : `✓ 연결됨 · 모델 '${model}' 확인 (${conn.models!.length}개 중)`}
          </p>
        )}
      </section>
      {conn.status === "fail" && (
        <div className="banner error">
          <span>API 서버 연결 실패 — {conn.message}</span>
          <button onClick={checkConn}>재시도</button>
        </div>
      )}
      {docError && (
        <div className="banner error">
          <span>{docError}</span>
          <button onClick={() => location.reload()}>새로고침</button>
        </div>
      )}

      {/* 소개 */}
      <section className="card intro">
        <h2>이 챗봇이 답하는 범위</h2>
        <ul>
          <li><b>대상:</b> 안전관리자·관리감독자·사업주 등 산업안전보건 의무를 조문 단위로 확인하려는 사람</li>
          <li><b>자료 (2026-12-03 기준 현행, 국가법령정보센터 공식 본문·별표 HWP):</b>
            <table className="corpus">
              <tbody>
                {CORPUS.map((c) => (
                  <tr key={c.law}><td>{c.law}</td><td>시행 {c.effective}</td><td>{c.version}</td><td>{c.byl ?? "—"}</td></tr>
                ))}
              </tbody>
            </table>
            {docCount && <span className="muted small">청크 {docCount.total}개 (별표 {docCount.byl}) — 법 {docCount.by["법률"]} · 시행령 {docCount.by["시행령"]} · 시행규칙 {docCount.by["시행규칙"]} · 안전보건규칙 {docCount.by["기준규칙"]}. 공포됐지만 아직 시행 전인 개정은 넣지 않았습니다.</span>}
          </li>
          <li><b>범위 밖:</b> 별지 서식, 고시·훈령, 판례·행정해석, KOSHA 가이드, 중대재해처벌법 등 다른 법령 → "찾을 수 없다"고 답합니다. 사업장 정보(업종·인원·공사금액)가 필요하면 되묻습니다.</li>
          <li><b>근거 원칙:</b> 답변 속 <code>[L15]</code>(법) · <code>[D16.p1]</code>(시행령) · <code>[R26]</code>(시행규칙) · <code>[S13]</code>(안전보건규칙) · <code>[DB3.p2]</code>(시행령 별표 3) 표시를 누르면 원문·시행일·법제처 링크가 열립니다.</li>
          <li className="muted">임베딩 모델(약 200MB)은 첫 질문 때 한 번 내려받습니다 {cached === null ? "" : cached ? "— 이 브라우저에 캐시됨 ✓" : "— 아직 캐시 없음"}.</li>
        </ul>
        <p className="disclaimer">⚖ 이 챗봇의 답변은 법률 자문이 아닙니다. 중요한 판단은 반드시 법제처 원문과 전문가 확인을 거치세요.</p>
        <div className="examples">
          {EXAMPLES.map((q) => <button key={q} className="chip-btn" disabled={busy} onClick={() => ask(q)}>{q}</button>)}
        </div>
      </section>

      {/* 실험 설정 */}
      <details className="card settings">
        <summary>실험 설정 (검색·프롬프트)</summary>
        <div className="settings-grid">
          <label>벡터 후보 수 <input type="number" min={1} max={30} value={search.vectorK} onChange={(e) => setSearch({ ...search, vectorK: +e.target.value })} /></label>
          <label>BM25 추가 수 <input type="number" min={0} max={10} value={search.bm25K} onChange={(e) => setSearch({ ...search, bm25K: +e.target.value })} /></label>
          <label>위임 연결 최대 <input type="number" min={0} max={10} value={search.maxExpand} onChange={(e) => setSearch({ ...search, maxExpand: +e.target.value })} /></label>
          <label>약한 근거 임계값 <input type="number" step={0.01} min={0} max={1} value={search.weakThreshold} onChange={(e) => setSearch({ ...search, weakThreshold: +e.target.value })} /></label>
          <label className="check"><input type="checkbox" checked={search.useBm25} onChange={(e) => setSearch({ ...search, useBm25: e.target.checked })} /> BM25 사용</label>
          <label className="check"><input type="checkbox" checked={search.articleBoost} onChange={(e) => setSearch({ ...search, articleBoost: e.target.checked })} /> 조문 번호 직접 찾기</label>
          <label className="check"><input type="checkbox" checked={search.expandRefs} onChange={(e) => setSearch({ ...search, expandRefs: e.target.checked })} /> 법→령→규칙 위임 연결</label>
          <label>프롬프트
            <select value={promptVariant} onChange={(e) => setPromptVariant(e.target.value as PromptVariant)}>
              <option value="structured_cite2">structured v2.2 (역할·과업·형식·제약 + 인용 규칙) — 기본</option>
              <option value="structured">structured v2 (인용 규칙 없음)</option>
              <option value="structured_cite">structured v2.1 (인용 예시 포함 — 역효과 확인용)</option>
              <option value="legal">legal v1 (결론→근거, 별표 추측 금지)</option>
              <option value="basic">basic (수업 기본형)</option>
            </select>
          </label>
        </div>
        <button className="link" onClick={() => { setSearch(DEFAULT_SEARCH); setPromptVariant("structured_cite2"); }}>기본값으로</button>
      </details>

      {/* 대화 */}
      <main className="chat">
        {turns.map((t) => (
          <TurnView key={t.id} t={t} busy={busy}
            onOpen={(hit) => setModal({ hit })}
            onJson={(title, json) => setModal({ title, json })}
            onStop={() => abortRef.current?.abort()}
            onRetry={() => ask(t.question, t.id)}
            onFeedback={(f) => patch(t.id, (x) => ({ feedback: { ...x.feedback, ...f, at: new Date().toISOString() } }))}
            progress={t.stage === "model" ? progress : null}
          />
        ))}
        <div ref={endRef} />
      </main>

      <form className="composer" onSubmit={(e) => { e.preventDefault(); void ask(input); }}>
        <input value={input} onChange={(e) => setInput(e.target.value)} placeholder="예: 안전보건교육은 누가, 얼마나 해야 하나요?" disabled={busy} />
        {busy ? <button type="button" className="stop" onClick={() => abortRef.current?.abort()}>■ 중지</button> : <button type="submit" disabled={!input.trim()}>질문</button>}
      </form>
      <footer className="foot">
        <button className="link" onClick={() => download(`osh-chat-log-${Date.now()}.json`, turns)}>대화·판정·피드백 내보내기 (JSON)</button>
        <button className="link" onClick={() => { if (confirm("대화 기록을 모두 지울까요?")) setTurns([]); }}>기록 지우기</button>
        <span className="muted">교육용 프로토타입 · 자료 기준일 2026-12-03 · 원문: <a href="https://www.law.go.kr/법령/산업안전보건법" target="_blank" rel="noreferrer">국가법령정보센터</a></span>
        <span className="muted small">임베딩: EmbeddingGemma(onnx-community/embeddinggemma-300m-ONNX) — Gemma is provided under and subject to the <a href="https://ai.google.dev/gemma/terms" target="_blank" rel="noreferrer">Gemma Terms of Use</a>.</span>
      </footer>

      {modal && (
        <div className="modal-back" onClick={() => setModal(null)}>
          <div className="modal" onClick={(e) => e.stopPropagation()}>
            {"hit" in modal ? (
              <EvidenceView hit={modal.hit} />
            ) : (
              <>
                <h3>{modal.title}</h3>
                <pre className="json">{modal.json}</pre>
                <button onClick={() => copy(modal.json)}>복사</button>
              </>
            )}
            <button className="close" onClick={() => setModal(null)}>닫기</button>
          </div>
        </div>
      )}
    </div>
  );
}

// ── 한 턴 ────────────────────────────────────────────────────────────
function TurnView(props: {
  t: Turn; busy: boolean; progress: EmbedProgress | null;
  onOpen: (h: Hit) => void; onJson: (title: string, json: string) => void;
  onStop: () => void; onRetry: () => void; onFeedback: (f: Feedback) => void;
}) {
  const { t, progress } = props;
  const running = !["done", "stopped", "error"].includes(t.stage);
  const hitById = new Map(t.hits.map((h) => [h.chunk.id, h]));
  const findHit = (id: string) => hitById.get(id) ?? t.hits.find((h) => h.chunk.id.startsWith(`${id}.p`));
  const stageIdx = STAGES.findIndex(([s]) => s === t.stage);
  const [comment, setComment] = useState(t.feedback.comment ?? "");

  // 답변 속 [ID]를 클릭 가능한 칩으로
  const parts = t.answer.split(/(\[[^\]\n]{1,160}\])/g);

  return (
    <article className="turn">
      <div className="q">🙋 {t.question}<span className="time">{new Date(t.askedAt).toLocaleString("ko-KR")}</span></div>

      {running && (
        <ol className="stages">
          {STAGES.map(([s, label], i) => (
            <li key={s} className={i < stageIdx ? "done" : i === stageIdx ? "now" : ""}>{label}</li>
          ))}
        </ol>
      )}
      {progress && (
        <div className="progress">
          {progress.cached ? `캐시에서 불러옴: ${progress.file}` : `임베딩 모델 내려받는 중 ${progress.file} ${progress.pct}%${progress.total ? ` (${(progress.loaded! / 1e6).toFixed(0)}/${(progress.total / 1e6).toFixed(0)}MB)` : ""}`}
          <div className="bar"><div style={{ width: `${progress.pct}%` }} /></div>
        </div>
      )}

      {t.weak && t.hits.length > 0 && (
        <div className="badge-warn">⚠ 근거 약함 — 벡터 1위 유사도 {t.topVector.toFixed(3)} &lt; {t.config.search.weakThreshold}. 자료에 답이 없을 수 있습니다.</div>
      )}

      {(t.answer || t.stage === "generate") && (
        <div className="answer">
          {t.stage === "generate" && !t.answer && <span className="muted">{t.reasoningChars ? `모델이 생각 중… (${t.reasoningChars}자)` : "답변 기다리는 중…"}</span>}
          {parts.map((p, i) => {
            const m = p.match(/^\[([^\]]+)\]$/);
            if (!m) return <span key={i}>{p}</span>;
            const ids = citedIds(p);
            if (!ids.length) return <span key={i}>{p}</span>;
            return ids.map((x) => {
              const h = findHit(x);
              return h
                ? <button key={`${i}-${x}`} className={`cite ${LAW_CLASS[h.chunk.law]}`} onClick={() => props.onOpen(h)}>{x}</button>
                : <span key={`${i}-${x}`} className="cite invalid" title="검색 결과에 없는 ID">{x}?</span>;
            });
          })}
          {t.stage === "generate" && t.answer && <span className="cursor">▍</span>}
        </div>
      )}
      {running && t.stage === "generate" && <button className="stop small" onClick={props.onStop}>■ 중지</button>}

      {t.stage === "stopped" && <div className="banner info">⏹ 중지됨 — 받은 부분까지 보존했습니다. <button onClick={props.onRetry} disabled={props.busy}>다시 질문</button></div>}
      {t.error && (
        <div className="banner error">
          <span>{t.error.message}</span>
          <button onClick={props.onRetry} disabled={props.busy}>재시도</button>
        </div>
      )}

      {t.hits.length > 0 && (
        <div className="sources">
          <div className="label">검색된 근거 {t.hits.length}개</div>
          {t.hits.map((h) => (
            <button key={h.chunk.id} className={`src ${LAW_CLASS[h.chunk.law]} ${t.citation?.valid.includes(h.chunk.id) ? "used" : ""}`} onClick={() => props.onOpen(h)}
              title={h.chunk.section}>
              <b>{h.chunk.id}</b> {LAW_LABEL[h.chunk.law]} {h.chunk.article}{h.chunk.kind === "byl" ? ` ${h.chunk.title.slice(0, 18)}…` : `(${h.chunk.title})`}
              <span className="meta">{METHOD_LABEL[h.method]} {h.score.toFixed(2)}</span>
            </button>
          ))}
        </div>
      )}

      {/* 두 사실을 구분: 출처 기반 여부(규칙) vs 판정(LLM) */}
      {t.citation && (
        <div className="checks">
          <div className={`check-row ${t.citation.valid.length ? "pass" : "fail"}`}>
            <b>출처 확인(규칙)</b>{" "}
            {t.citation.cited.length === 0
              ? "답변에 [ID] 인용이 없습니다 — 출처 없는 문장입니다."
              : `인용 ${t.citation.cited.length}개 중 ${t.citation.valid.length}개가 실제 검색 결과에 있음${t.citation.invalid.length ? ` · 없는 ID: ${t.citation.invalid.join(", ")}` : ""}`}
          </div>
          <div className="check-row judge">
            <b>LLM 판정</b>{" "}
            {t.stage === "judge" && "판정 중…"}
            {t.judge?.verdict && (
              <>
                <span className={`score s${Math.floor(t.judge.verdict.score / 34)}`}>{t.judge.verdict.score}</span>
                <span className={t.judge.verdict.grounded ? "pill ok" : "pill no"}>근거 {t.judge.verdict.grounded ? "O" : "X"}</span>
                <span className={t.judge.verdict.noHalluc ? "pill ok" : "pill no"}>환각없음 {t.judge.verdict.noHalluc ? "O" : "X"}</span>
                <span className={t.judge.verdict.cited ? "pill ok" : "pill no"}>인용 {t.judge.verdict.cited ? "O" : "X"}</span>
                {t.judge.verdict.refusal && <span className="pill info">답변 거절</span>}
                <span className="comment">“{t.judge.verdict.comment}”</span>
              </>
            )}
            {t.judge?.judgeError && <span className="warn">judgeError: {t.judge.judgeError}</span>}
            {t.judge && (
              <span className="json-links">
                <button className="link" onClick={() => props.onJson("판정 결과 JSON", JSON.stringify({ ...t.judge, model: t.config.model }, null, 2))}>결과 JSON</button>
                <button className="link" onClick={() => props.onJson("판정 입력 JSON", JSON.stringify(judgeInput(t.question, t.hits as unknown as Retrieved[], t.answer), null, 2))}>입력 JSON</button>
              </span>
            )}
          </div>
          <p className="muted small">※ 문장이 자연스러운 것과 출처를 가진 답인 것은 다릅니다. 위 ‘출처 확인’은 인용 ID가 검색 결과에 실제로 있는지를, ‘LLM 판정’은 내용이 근거에서 나왔는지를 봅니다.</p>
        </div>
      )}

      {(t.stage === "done" || t.stage === "stopped") && t.answer && (
        <div className="feedback">
          <span>이 답변이 도움이 됐나요?</span>
          <button className={t.feedback.vote === "up" ? "on" : ""} onClick={() => props.onFeedback({ vote: "up" })}>👍</button>
          <button className={t.feedback.vote === "down" ? "on" : ""} onClick={() => props.onFeedback({ vote: "down" })}>👎</button>
          <input value={comment} onChange={(e) => setComment(e.target.value)} placeholder="한 줄 의견 (선택)" onBlur={() => comment !== (t.feedback.comment ?? "") && props.onFeedback({ comment })} />
          {t.feedback.vote && t.judge?.verdict && (
            <span className={`agree ${(t.feedback.vote === "up") === (t.judge.verdict.score >= 70) ? "same" : "diff"}`}>
              {(t.feedback.vote === "up") === (t.judge.verdict.score >= 70) ? "사람·자동 판정 일치" : "사람·자동 판정 불일치"}
            </span>
          )}
        </div>
      )}
      {t.ms?.total && <div className="muted small">검색 {(t.ms.search! / 1000).toFixed(1)}s · 첫 토큰 {((t.ms.firstToken ?? 0) / 1000).toFixed(1)}s · 답변 완료 {(t.ms.total / 1000).toFixed(1)}s · {t.config.model}</div>}
    </article>
  );
}

// ── 근거 모달: 조문 원문 + 메타데이터, 별표는 원래 표의 해당 행을 표로 보여 준다 ──────────
function EvidenceView({ hit }: { hit: Hit }) {
  const c = hit.chunk;
  const [byl, setByl] = useState<BylTables[string] | null>(null);
  useEffect(() => {
    if (c.kind === "byl") loadBylTables().then((t) => setByl(t[c.table?.byl ?? c.id.replace(/\.p\d+$/, "")] ?? null)).catch(() => setByl(null));
  }, [c]);
  const table = c.table && byl ? byl.tables[c.table.index] : null;
  return (
    <>
      <h3>
        <span className={`law-tag ${LAW_CLASS[c.law]}`}>{c.lawName}</span> {c.article}{c.kind === "article" ? `(${c.title})` : ""} <code>{c.id}</code>
      </h3>
      {c.kind === "byl" && <p className="byl-title">{c.title}</p>}
      <dl className="meta-grid">
        <dt>위치</dt><dd>{c.section}</dd>
        <dt>{c.kind === "byl" ? "표·행" : "항·호"}</dt><dd>{c.units?.join(" · ") || "—"}</dd>
        <dt>시행일</dt><dd>{c.effective} ({c.version}) · {c.status}{c.amended ? ` · 최근 개정 표시 ${c.amended}` : ""}</dd>
        <dt>참조</dt><dd>{c.refs?.length ? c.refs.join(", ") : "—"}</dd>
        <dt>찾은 방식</dt><dd>{METHOD_LABEL[hit.method]}{hit.via ? ` (${hit.via}에서 연결)` : ""} · 점수 {hit.score.toFixed(3)}{hit.method === "bm25" ? " (BM25 정규화)" : " (코사인)"}</dd>
      </dl>
      {c.table?.misaligned && <p className="badge-warn">⚠ 원문 표의 한 셀 안에 여러 항목이 줄 단위로 배치되어 있어 열 사이 대응을 자동으로 보장하지 못합니다. 원문 PDF로 확인하세요.</p>}
      {table && c.table ? (
        <div className="table-wrap">
          {table.caption.length > 0 && <p className="muted small">{table.caption.join(" / ")}</p>}
          <table className="byl">
            <thead><tr>{dedupeCols(table.columns).map((h, i) => <th key={i} colSpan={h.span}>{h.label}</th>)}</tr></thead>
            <tbody>
              {c.table.rows.map((ri) => {
                const row = table.rows[ri];
                if (table.full[ri] || new Set(row).size === 1) return <tr key={ri}><td colSpan={table.columns.length} className="full">{row[0]}</td></tr>;
                return <tr key={ri}>{dedupeCols(table.columns).map((h, i) => <td key={i} colSpan={h.span}>{[...new Set(row.slice(h.start, h.start + h.span))].join(" › ")}</td>)}</tr>;
              })}
            </tbody>
          </table>
          <p className="muted small">원문 표 {c.table.index + 1}의 {c.table.rows.length}개 행 (병합 셀 값은 행마다 펼쳐 표시)</p>
        </div>
      ) : (
        <pre className="law-text">{c.text}</pre>
      )}
      <div className="links">
        <a className="btn" href={c.url} target="_blank" rel="noreferrer">법제처 원문 보기 ↗</a>
        {c.files?.pdf && <a className="btn ghost" href={c.files.pdf} target="_blank" rel="noreferrer">별표 PDF</a>}
        {c.files?.hwp && <a className="btn ghost" href={c.files.hwp} target="_blank" rel="noreferrer">별표 HWP</a>}
      </div>
      {table && <details><summary className="small">청크 본문(검색·프롬프트에 들어간 텍스트)</summary><pre className="law-text">{c.text}</pre></details>}
    </>
  );
}

function dedupeCols(cols: string[]): { label: string; start: number; span: number }[] {
  const out: { label: string; start: number; span: number }[] = [];
  cols.forEach((label, i) => {
    const last = out.at(-1);
    if (last && last.label === label) last.span++;
    else out.push({ label, start: i, span: 1 });
  });
  return out;
}

// ── 로컬 Ollama 연결 안내 (한국어) ─────────────────────────────────────
function OllamaGuide() {
  const origin = typeof location !== "undefined" ? location.origin : "https://<계정>.github.io";
  return (
    <details className="card guide">
      <summary>로컬 Ollama로 사용하기 — 설치·모델 다운로드·실행·CORS 설정 안내</summary>
      <ol>
        <li><b>설치:</b> <a href="https://ollama.com/download" target="_blank" rel="noreferrer">ollama.com/download</a>에서 운영체제에 맞는 설치 파일을 받아 설치합니다.</li>
        <li><b>모델 다운로드:</b> 터미널에서 <code>ollama pull qwen3.5:4b</code> (약 3.3GB, GPU 메모리 6GB 이상 권장. 사양이 낮으면 더 작은 모델을 받고 모델명 칸을 바꿉니다)</li>
        <li><b>실행 + CORS 허용:</b> 트레이(메뉴 막대)의 Ollama를 종료한 뒤, 이 페이지 주소(<code>{origin}</code>)를 허용해 다시 실행합니다.
          <pre>{`# Windows PowerShell
$env:OLLAMA_ORIGINS = "${origin}"
$env:OLLAMA_CONTEXT_LENGTH = "16384"
ollama serve

# macOS · Linux
OLLAMA_ORIGINS="${origin}" OLLAMA_CONTEXT_LENGTH=16384 ollama serve`}</pre>
          <span className="muted small">OLLAMA_CONTEXT_LENGTH는 근거 조문이 잘리지 않도록 문맥 길이를 늘립니다(기본 4096).</span>
        </li>
        <li><b>연결:</b> 위의 <b>로컬 Ollama</b> 프리셋(주소 <code>http://localhost:11434/v1</code>, 키 아무 값, 모델명 <code>qwen3.5:4b</code>)을 누르고 <b>연결 확인</b>. 브라우저가 "로컬 네트워크 기기 접근"을 물으면 허용합니다.</li>
        <li><b>안 될 때:</b> 연결 실패 배너가 뜨면 Ollama 실행 여부와 OLLAMA_ORIGINS 값(페이지 주소와 정확히 일치)을 확인하고, 404면 <code>ollama list</code>로 모델명을 확인합니다.</li>
      </ol>
    </details>
  );
}
