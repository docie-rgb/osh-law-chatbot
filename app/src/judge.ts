// LLM-as-a-Judge (브라우저·Node 공용)
import { completeJson, type Conn } from "./llm.ts";
import type { ChatMessage } from "./prompt.ts";
import { baseId, citedIds, type Retrieved } from "./search.ts";

export interface Verdict {
  grounded: boolean;
  noHalluc: boolean;
  cited: boolean;
  refusal: boolean;
  score: number;
  comment: string;
}

export interface JudgeInput {
  question: string;
  chunks: { id: string; section: string; text: string }[];
  answer: string;
}

export interface JudgeOutcome {
  verdict?: Verdict;
  judgeError?: string;
  dropped?: string[];
  raw?: string;
}

/** 규칙 기반 인용 검증 — LLM 판정과 별개로 '출처를 가진 답'인지 기계적으로 확인 */
export interface CitationCheck {
  cited: string[];
  valid: string[];
  invalid: string[];
}

export function checkCitations(answer: string, hits: Retrieved[]): CitationCheck {
  const ids = new Set(hits.map((h) => h.chunk.id));
  const bases = new Set(hits.map((h) => baseId(h.chunk.id)));
  const cited = citedIds(answer);
  const valid = cited.filter((c) => ids.has(c) || bases.has(c));
  return { cited, valid, invalid: cited.filter((c) => !valid.includes(c)) };
}

export function judgeInput(question: string, hits: Retrieved[], answer: string): JudgeInput {
  return {
    question,
    chunks: hits.map((h) => ({ id: h.chunk.id, section: h.chunk.section, text: h.chunk.text })),
    answer,
  };
}

export function judgeMessages(inp: JudgeInput): ChatMessage[] {
  const ctx = inp.chunks.map((c) => `[${c.id} | ${c.section}] ${c.text}`).join("\n\n");
  return [
    {
      role: "system",
      content: [
        "당신은 산업안전보건법령 RAG 챗봇 답변의 평가자입니다. [질문], [근거자료], [답변]을 읽고 다음 기준으로 JSON만 출력합니다.",
        "grounded: 답변 내용이 근거자료에서 나왔는가 (true 또는 false). 답을 거절한 경우 근거자료에 정말 답이 없으면 true",
        "noHalluc: 근거에 없는 사실(숫자·기한·금액·조문 번호 포함)을 지어내지 않았는가 (true 또는 false)",
        "cited: 답변에 [ID] 표시가 있는가 (true 또는 false)",
        "refusal: 근거자료에 답이 없어 답을 찾을 수 없다고 응답했으면 true, 그 외에는 false (사업장 정보를 되물으며 기준을 안내한 경우는 false)",
        "근거자료에는 조문과 별표(표를 '열 제목: 값'으로 풀어 쓴 것)가 있습니다. 별표의 수치를 그대로 옮긴 답은 근거가 있는 답입니다.",
        "score: grounded, noHalluc, cited를 반영한 0~100 사이 정수",
        "comment: 짧은 한국어 평어",
        "",
        "출력 예시:",
        '{"grounded":true,"noHalluc":true,"cited":true,"refusal":false,"score":90,"comment":"법 제15조에 있는 업무로 답했고 ID를 표시했습니다."}',
      ].join("\n"),
    },
    { role: "user", content: `[질문] ${inp.question}\n\n[근거자료]\n${ctx}\n\n[답변]\n${inp.answer}` },
  ];
}

export function parseVerdict(content: string): Verdict {
  const s = content.replace(/<think>[\s\S]*?<\/think>/g, "").replace(/```(?:json)?/g, "");
  const a = s.indexOf("{");
  const b = s.lastIndexOf("}");
  if (a < 0 || b < a) throw new Error("JSON 객체를 찾지 못함");
  const j = JSON.parse(s.slice(a, b + 1)) as Record<string, unknown>;
  for (const k of ["grounded", "noHalluc", "cited", "refusal"]) {
    if (typeof j[k] !== "boolean") throw new Error(`${k}가 불리언이 아님`);
  }
  const score = Number(j.score);
  if (!Number.isInteger(score) || score < 0 || score > 100) throw new Error("score가 0~100 정수가 아님");
  if (typeof j.comment !== "string") throw new Error("comment가 문자열이 아님");
  return {
    grounded: j.grounded as boolean,
    noHalluc: j.noHalluc as boolean,
    cited: j.cited as boolean,
    refusal: j.refusal as boolean,
    score,
    comment: j.comment,
  };
}

export async function runJudge(c: Conn, inp: JudgeInput, signal?: AbortSignal): Promise<JudgeOutcome> {
  try {
    const r = await completeJson(c, judgeMessages(inp), signal);
    if (r.finish && r.finish !== "stop") return { judgeError: `finish_reason=${r.finish}`, raw: r.content, dropped: r.dropped };
    try {
      return { verdict: parseVerdict(r.content), dropped: r.dropped, raw: r.content };
    } catch (e) {
      return { judgeError: `판정 JSON 검증 실패: ${(e as Error).message}`, raw: r.content, dropped: r.dropped };
    }
  } catch (e) {
    return { judgeError: (e as Error).message };
  }
}
