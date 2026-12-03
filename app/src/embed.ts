// 브라우저 임베딩 — embeddinggemma-300m model_no_gather_q4 (WASM).
// 토크나이저는 transformers.js, 세션은 onnxruntime-web으로 직접 만든다(embed-lib.mjs와 동일 파일·pooling).
import * as ort from "onnxruntime-web";
import { AutoTokenizer, type PreTrainedTokenizer } from "@huggingface/transformers";

const MODEL_ID = "onnx-community/embeddinggemma-300m-ONNX";
const HF_ONNX = `https://huggingface.co/${MODEL_ID}/resolve/main/onnx`;
const ORT_VERSION = "1.26.0-dev.20260416-b7804b056c";
const MODEL_CACHE = "osh-embed-v1";
ort.env.wasm.wasmPaths = `https://cdn.jsdelivr.net/npm/onnxruntime-web@${ORT_VERSION}/dist/`;

export type EmbedProgress = { pct: number; file: string; cached?: boolean; loaded?: number; total?: number };
let progressCb: ((p: EmbedProgress) => void) | null = null;
export function onEmbedProgress(cb: (p: EmbedProgress) => void) {
  progressCb = cb;
}

export async function peekModelCache(): Promise<boolean> {
  try {
    const c = await caches.open(MODEL_CACHE);
    return (await c.match(`${HF_ONNX}/model_no_gather_q4.onnx_data`)) !== undefined;
  } catch {
    return false;
  }
}

async function putWithRetry(cache: Cache, url: string, body: Uint8Array<ArrayBuffer>) {
  for (let i = 0; i < 2; i++) {
    try {
      await cache.put(url, new Response(body));
      return;
    } catch (e) {
      console.warn(`임베딩 모델 캐시 저장 실패 (${i + 1}/2):`, e);
      await new Promise((r) => setTimeout(r, 400));
    }
  }
}

async function fetchWithProgress(url: string, file: string): Promise<Uint8Array<ArrayBuffer>> {
  let cache: Cache | null = null;
  try {
    cache = await caches.open(MODEL_CACHE);
    const hit = await cache.match(url);
    if (hit) {
      progressCb?.({ pct: 100, file, cached: true });
      return new Uint8Array(await hit.arrayBuffer());
    }
  } catch {
    cache = null; // 캐시를 못 써도 내려받은 파일로 계속 진행
  }
  const res = await fetch(url);
  if (!res.ok) throw new Error(`모델 파일 내려받기 실패 (${res.status}): ${file}`);
  const total = Number(res.headers.get("content-length") ?? 0);
  let out: Uint8Array<ArrayBuffer>;
  if (!res.body || !total) {
    out = new Uint8Array(await res.arrayBuffer());
  } else {
    const reader = res.body.getReader();
    const parts: Uint8Array[] = [];
    let got = 0;
    let last = -1;
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      parts.push(value);
      got += value.length;
      const pct = Math.round((got / total) * 100);
      if (pct !== last) {
        last = pct;
        progressCb?.({ pct, file, loaded: got, total });
      }
    }
    out = new Uint8Array(got);
    let o = 0;
    for (const p of parts) {
      out.set(p, o);
      o += p.length;
    }
  }
  if (cache && res.body && total) await putWithRetry(cache, url, out);
  return out;
}

let session: ort.InferenceSession | null = null;
let tokenizer: PreTrainedTokenizer | null = null;
let ready: Promise<void> | null = null;

export function ensureEmbedder(): Promise<void> {
  if (session && tokenizer) return Promise.resolve();
  if (!ready) {
    ready = (async () => {
      navigator.storage?.persist?.().catch(() => undefined);
      const core = await fetchWithProgress(`${HF_ONNX}/model_no_gather_q4.onnx`, "model_no_gather_q4.onnx");
      const data = await fetchWithProgress(`${HF_ONNX}/model_no_gather_q4.onnx_data`, "model_no_gather_q4.onnx_data");
      session = await ort.InferenceSession.create(core, {
        executionProviders: ["wasm"],
        externalData: [{ path: "model_no_gather_q4.onnx_data", data }],
      });
      tokenizer = await AutoTokenizer.from_pretrained(MODEL_ID);
    })().catch((e) => {
      ready = null;
      throw e;
    });
  }
  return ready;
}

/** 문장 → 768차원 벡터 (mean pooling + L2 정규화) */
export async function embed(text: string): Promise<number[]> {
  await ensureEmbedder();
  const enc = await tokenizer!(text, { truncation: true, max_length: 1024 });
  const ids = enc.input_ids as { data: BigInt64Array; dims: number[] };
  const mask = enc.attention_mask as { data: BigInt64Array; dims: number[] };
  const out = await session!.run({
    input_ids: new ort.Tensor("int64", ids.data, ids.dims),
    attention_mask: new ort.Tensor("int64", mask.data, mask.dims),
  });
  const hs = out.last_hidden_state;
  const [, seq, hid] = hs.dims as number[];
  const hd = hs.data as Float32Array;
  const acc = new Float64Array(hid);
  let cnt = 0;
  for (let s = 0; s < seq; s++) {
    const w = Number(mask.data[s]);
    if (!w) continue;
    cnt += w;
    for (let h = 0; h < hid; h++) acc[h] += hd[s * hid + h];
  }
  let norm = 0;
  for (let h = 0; h < hid; h++) {
    acc[h] /= cnt;
    norm += acc[h] * acc[h];
  }
  norm = Math.sqrt(norm);
  return Array.from(acc, (v) => v / norm);
}
