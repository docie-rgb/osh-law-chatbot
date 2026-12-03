// Node용 임베딩 — 브라우저(src/embed.ts)와 같은 토크나이저·ONNX 파일·pooling을 쓴다.
// embeddinggemma-300m model_no_gather_q4.onnx (+ external data), 768차원, mean pooling + L2 정규화
//
// 환경 변수
//   ORT_BACKEND=web     브라우저와 같은 onnxruntime-web(WASM, 느림 — 일치 검증용)
//   ORT_EP=dml          onnxruntime-node DirectML(GPU, Windows). 기본은 cpu
//   ORT_THREADS=N       CPU intra-op 스레드 수 (기본: ORT 기본값)
import { existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { AutoTokenizer } from "@huggingface/transformers";

const WEB = process.env.ORT_BACKEND === "web";
const ort = WEB ? await import("onnxruntime-web") : await import("onnxruntime-node");

export const MODEL_ID = "onnx-community/embeddinggemma-300m-ONNX";
export const MODEL_FILE = process.env.ORT_MODEL ?? "model_no_gather_q4.onnx";
export const MAX_TOKENS = 1024;
const HF_ONNX = `https://huggingface.co/${MODEL_ID}/resolve/main/onnx`;
const CACHE_DIR = join(dirname(fileURLToPath(import.meta.url)), ".model-cache");

async function cachedDownload(file) {
  mkdirSync(CACHE_DIR, { recursive: true });
  const path = join(CACHE_DIR, file);
  if (existsSync(path)) return new Uint8Array(readFileSync(path));
  process.stdout.write(`모델 파일 내려받는 중: ${file} ... `);
  const res = await fetch(`${HF_ONNX}/${file}`);
  if (!res.ok) throw new Error(`${file} 다운로드 실패: ${res.status}`);
  const buf = new Uint8Array(await res.arrayBuffer());
  writeFileSync(path, buf);
  console.log(`${(buf.length / 1e6).toFixed(1)}MB`);
  return buf;
}

let session = null;
let tokenizer = null;
export const runtimeInfo = { backend: WEB ? "onnxruntime-web(wasm)" : "onnxruntime-node", ep: null, threads: null };

export async function ready() {
  if (session) return;
  const core = await cachedDownload(MODEL_FILE);
  const data = await cachedDownload(`${MODEL_FILE}_data`);
  if (WEB) {
    ort.env.wasm.numThreads = 1;
    session = await ort.InferenceSession.create(core, {
      executionProviders: ["wasm"],
      externalData: [{ path: `${MODEL_FILE}_data`, data }],
    });
    runtimeInfo.ep = "wasm";
  } else {
    const ep = process.env.ORT_EP ?? "cpu";
    const opts = { executionProviders: [ep] };
    if (process.env.ORT_THREADS) opts.intraOpNumThreads = Number(process.env.ORT_THREADS);
    if (ep === "dml") Object.assign(opts, { enableMemPattern: false, executionMode: "sequential" });
    session = await ort.InferenceSession.create(join(CACHE_DIR, MODEL_FILE), opts);
    runtimeInfo.ep = ep;
    runtimeInfo.threads = opts.intraOpNumThreads ?? "default";
  }
  tokenizer = await AutoTokenizer.from_pretrained(MODEL_ID);
}

/** 배치 임베딩 — padding + attention_mask로 패딩 토큰을 제외한 mean pooling, L2 정규화 */
export async function embedBatch(texts) {
  await ready();
  const enc = await tokenizer(texts, { padding: true, truncation: true, max_length: MAX_TOKENS });
  const input_ids = new ort.Tensor("int64", enc.input_ids.data, enc.input_ids.dims);
  const attention_mask = new ort.Tensor("int64", enc.attention_mask.data, enc.attention_mask.dims);
  const out = await session.run({ input_ids, attention_mask });
  const hs = out.last_hidden_state;
  const [bsz, seq, hid] = hs.dims;
  const am = enc.attention_mask.data;
  const vecs = [];
  for (let b = 0; b < bsz; b++) {
    const acc = new Float64Array(hid);
    let cnt = 0;
    for (let s = 0; s < seq; s++) {
      const w = Number(am[b * seq + s]);
      if (!w) continue;
      cnt += w;
      const off = (b * seq + s) * hid;
      for (let h = 0; h < hid; h++) acc[h] += hs.data[off + h];
    }
    let norm = 0;
    for (let h = 0; h < hid; h++) {
      acc[h] /= cnt;
      norm += acc[h] * acc[h];
    }
    norm = Math.sqrt(norm);
    vecs.push(Array.from(acc, (v) => v / norm));
  }
  return vecs;
}

export async function embed(text) {
  return (await embedBatch([text]))[0];
}

/** 토큰 수 (배치 구성·통계용) */
export async function tokenCount(text) {
  await ready();
  return tokenizer(text, { truncation: true, max_length: MAX_TOKENS }).input_ids.dims[1];
}

export const dot = (a, b) => {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += a[i] * b[i];
  return s;
};
