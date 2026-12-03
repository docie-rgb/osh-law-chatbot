// OpenAI 호환 API 클라이언트 (브라우저·Node 공용) — Colab vLLM / Ollama / Gemini 호환 엔드포인트
import type { ChatMessage } from "./prompt.ts";

export interface Conn {
  baseUrl: string; // .../v1 까지
  apiKey: string;
  model: string;
  /** 생각(reasoning) 끄기 — vLLM: chat_template_kwargs, Ollama·Gemini: reasoning_effort */
  noThink: boolean;
}

export type ErrKind = "network" | "auth" | "notfound" | "ratelimit" | "server" | "badrequest" | "timeout" | "stream" | "other";

export class LlmError extends Error {
  kind: ErrKind;
  status?: number;
  constructor(kind: ErrKind, message: string, status?: number) {
    super(message);
    this.kind = kind;
    this.status = status;
  }
}

export const ERR_HELP: Record<ErrKind, string> = {
  network: "서버에 연결하지 못했습니다. 주소(/v1까지)와 서버·터널이 켜져 있는지, CORS(OLLAMA_ORIGINS 등) 설정을 확인하세요.",
  auth: "401/403 인증 오류 — 키를 확인하세요.",
  notfound: "404 — 주소의 /v1 경로와 모델명을 확인하세요(없는 모델은 보통 404).",
  ratelimit: "429 요청률 제한 — 잠시 후 다시 시도하세요. 잔액·한도도 확인하세요.",
  server: "5xx 서버 오류 — 잠시 후 다시 시도하세요.",
  badrequest: "400 — 서버가 요청 옵션을 거부했습니다.",
  timeout: "응답 없음 — 모델이 생각 중일 수 있습니다. 잠시 기다리거나 '생각 끄기'를 켜 보세요.",
  stream: "응답이 중단되었습니다([DONE] 전에 연결이 끊김).",
  other: "알 수 없는 오류",
};

export const trimBase = (u: string) => u.trim().replace(/\/+$/, "");

function headers(c: Conn): Record<string, string> {
  const h: Record<string, string> = {
    Authorization: `Bearer ${c.apiKey || "local"}`,
    "Content-Type": "application/json",
  };
  // ngrok 안내 페이지 건너뛰기 헤더는 ngrok 주소에만 보낸다 — Ollama 등은 CORS 사전 요청에서 이 헤더를 거부한다
  if (/ngrok/i.test(c.baseUrl)) h["ngrok-skip-browser-warning"] = "1";
  return h;
}

function httpError(status: number, body: string, retryAfter?: string | null): LlmError {
  const snippet = body.slice(0, 300);
  if (status === 401 || status === 403) return new LlmError("auth", `HTTP ${status}: ${snippet}`, status);
  if (status === 404) return new LlmError("notfound", `HTTP 404: ${snippet}`, status);
  if (status === 429) return new LlmError("ratelimit", `HTTP 429${retryAfter ? ` (Retry-After ${retryAfter}s)` : ""}: ${snippet}`, status);
  if (status >= 500) return new LlmError("server", `HTTP ${status}: ${snippet}`, status);
  if (status === 400) return new LlmError("badrequest", `HTTP 400: ${snippet}`, status);
  return new LlmError("other", `HTTP ${status}: ${snippet}`, status);
}

async function doFetch(url: string, init: RequestInit): Promise<Response> {
  try {
    return await fetch(url, init);
  } catch (e) {
    if ((e as Error).name === "AbortError") throw e;
    if ((e as Error).name === "TimeoutError") throw new LlmError("timeout", "시간 초과");
    throw new LlmError("network", (e as Error).message);
  }
}

export async function listModels(c: Conn, signal?: AbortSignal): Promise<string[]> {
  const res = await doFetch(`${trimBase(c.baseUrl)}/models`, {
    headers: headers(c),
    signal: signal ?? AbortSignal.timeout(15000),
  });
  const text = await res.text();
  if (!res.ok) throw httpError(res.status, text);
  let json: { data?: { id: string }[] };
  try {
    json = JSON.parse(text);
  } catch {
    throw new LlmError("other", "JSON이 아닌 응답(ngrok 안내 페이지일 수 있음)");
  }
  return (json.data ?? []).map((m) => m.id);
}

function thinkExtras(c: Conn): Record<string, unknown> {
  return c.noThink ? { chat_template_kwargs: { enable_thinking: false }, reasoning_effort: "none" } : {};
}

export interface StreamEvents {
  onToken: (t: string) => void;
  onReasoning?: (t: string) => void;
}

/** 스트리밍 답변. 정상 종료 시 전체 텍스트 반환. 중지 시 AbortError, 끊김 시 LlmError("stream") */
export async function streamChat(
  c: Conn,
  messages: ChatMessage[],
  ev: StreamEvents,
  signal: AbortSignal,
  extra: Record<string, unknown> = {},
): Promise<string> {
  const send = (body: Record<string, unknown>) =>
    doFetch(`${trimBase(c.baseUrl)}/chat/completions`, {
      method: "POST",
      headers: headers(c),
      signal,
      body: JSON.stringify(body),
    });
  const base = { model: c.model, messages, stream: true, ...extra };
  let res = await send({ ...base, ...thinkExtras(c) });
  if (res.status === 400 && c.noThink) {
    // 생각 끄기 옵션을 모르는 서버 — 옵션을 빼고 다시 보낸다
    await res.text();
    res = await send(base);
  }
  if (!res.ok) throw httpError(res.status, await res.text(), res.headers.get("retry-after"));
  if (!res.body) throw new LlmError("stream", "본문 스트림 없음");

  const reader = res.body.getReader();
  const dec = new TextDecoder();
  let buf = "";
  let full = "";
  let done = false;
  let inThink = false;
  for (;;) {
    const { done: end, value } = await reader.read();
    if (end) break;
    buf += dec.decode(value, { stream: true });
    let nl: number;
    while ((nl = buf.indexOf("\n")) >= 0) {
      const line = buf.slice(0, nl).trim();
      buf = buf.slice(nl + 1);
      if (!line.startsWith("data:")) continue;
      const data = line.slice(5).trim();
      if (data === "[DONE]") {
        done = true;
        continue;
      }
      let json: {
        error?: { message?: string } | string;
        choices?: { delta?: { content?: unknown; reasoning?: unknown; reasoning_content?: unknown } }[];
      };
      try {
        json = JSON.parse(data);
      } catch {
        continue;
      }
      if (json.error) {
        const msg = typeof json.error === "string" ? json.error : json.error.message ?? JSON.stringify(json.error);
        throw new LlmError("stream", `서버 오류 프레임: ${msg}`);
      }
      const delta = json.choices?.[0]?.delta;
      const r = delta?.reasoning ?? delta?.reasoning_content;
      if (typeof r === "string" && r) ev.onReasoning?.(r);
      const c0 = delta?.content;
      if (typeof c0 !== "string" || !c0) continue;
      let t: string = c0;
      // <think>…</think>가 본문으로 오는 서버 대응
      if (t.includes("<think>")) inThink = true;
      if (inThink) {
        const endIdx = t.indexOf("</think>");
        ev.onReasoning?.(t.replace(/<\/?think>/g, ""));
        if (endIdx < 0) continue;
        inThink = false;
        t = t.slice(endIdx + 8);
        if (!t) continue;
      }
      full += t;
      ev.onToken(t);
    }
  }
  if (!done) throw new LlmError("stream", "응답이 중단됨");
  return full;
}

/** 비스트리밍 호출 (판정용) — 400이면 거부된 옵션을 하나씩 빼고 재시도 */
export async function completeJson(
  c: Conn,
  messages: ChatMessage[],
  signal?: AbortSignal,
): Promise<{ content: string; finish: string; dropped: string[] }> {
  const attempts: { body: Record<string, unknown>; dropped: string[] }[] = [
    { body: { response_format: { type: "json_object" }, temperature: 0, ...thinkExtras({ ...c, noThink: true }) }, dropped: [] },
    { body: { response_format: { type: "json_object" }, temperature: 0 }, dropped: ["thinking-off"] },
    { body: { temperature: 0 }, dropped: ["thinking-off", "response_format"] },
  ];
  let last: LlmError | null = null;
  for (const a of attempts) {
    const msgs = a.dropped.includes("response_format")
      ? [...messages.slice(0, -1), { ...messages.at(-1)!, content: `${messages.at(-1)!.content}\n\nJSON 객체 하나로만 답하세요.` }]
      : messages;
    const res = await doFetch(`${trimBase(c.baseUrl)}/chat/completions`, {
      method: "POST",
      headers: headers(c),
      signal: signal ?? AbortSignal.timeout(180000),
      body: JSON.stringify({ model: c.model, messages: msgs, stream: false, ...a.body }),
    });
    if (res.status === 400) {
      last = httpError(400, await res.text());
      continue;
    }
    if (!res.ok) throw httpError(res.status, await res.text(), res.headers.get("retry-after"));
    const json = (await res.json()) as { choices?: { finish_reason?: string; message?: { content?: string } }[] };
    const ch = json.choices?.[0];
    return { content: ch?.message?.content ?? "", finish: ch?.finish_reason ?? "", dropped: a.dropped };
  }
  throw last ?? new LlmError("badrequest", "판정 요청 실패");
}
