// public/chunks.json → 청크마다 768차원 벡터 → public/osh-docs.json(메타·본문) + public/osh-vectors.bin(int8)
// 사용: node embed-docs-browser-path.mjs
//
// 증분 임베딩: ../data/embed-cache/<모델파일>.jsonl 에 sha1(본문)→벡터를 쌓아 두고,
//   본문이 바뀌었거나 새로 생긴 청크만 임베딩한다. 중간에 끊겨도 다시 실행하면 이어서 한다.
// 저장 형식: 벡터를 행마다 최대 절댓값으로 나눠 int8(-127~127)로 양자화하고, 배율은 청크의 `vs`에 둔다.
//   코사인 = vs_doc · Σ(q_doc · v_query) (질문 벡터는 float). JSON 실수 배열(약 12MB) 대비 1/9 크기.
import { createHash } from "node:crypto";
import { appendFileSync, existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { MODEL_FILE, embed, ready, runtimeInfo } from "./embed-lib.mjs";

const CACHE_DIR = "../data/embed-cache";
const CACHE = `${CACHE_DIR}/${MODEL_FILE}.jsonl`;
const sha1 = (s) => createHash("sha1").update(s).digest("hex");

const chunks = JSON.parse(readFileSync("public/chunks.json", "utf8"));
mkdirSync(CACHE_DIR, { recursive: true });
const cache = new Map();
if (existsSync(CACHE)) {
  for (const line of readFileSync(CACHE, "utf8").split("\n")) {
    if (!line) continue;
    const { h, v } = JSON.parse(line);
    cache.set(h, v);
  }
}
const before = cache.size;
const todo = chunks.filter((c) => !cache.has(sha1(c.text)));
console.log(`모델 ${MODEL_FILE} · 청크 ${chunks.length}개 · 캐시 재사용 ${chunks.length - todo.length}개 · 새로 임베딩 ${todo.length}개`);

await ready();
console.log(`런타임: ${runtimeInfo.backend} / ${runtimeInfo.ep} / threads ${runtimeInfo.threads}`);
const t0 = Date.now();
for (const [i, c] of todo.entries()) {
  const v = await embed(c.text);
  if (v.length !== 768 || v.some((x) => !Number.isFinite(x))) throw new Error(`잘못된 벡터: ${c.id}`);
  const norm = Math.sqrt(v.reduce((s, x) => s + x * x, 0));
  if (Math.abs(norm - 1) > 1e-3) throw new Error(`L2 길이 ${norm}: ${c.id}`);
  const h = sha1(c.text);
  const rounded = v.map((x) => Math.round(x * 1e6) / 1e6);
  cache.set(h, rounded);
  appendFileSync(CACHE, `${JSON.stringify({ h, id: c.id, v: rounded })}\n`);
  if ((i + 1) % 25 === 0 || i === todo.length - 1) {
    const sec = (Date.now() - t0) / 1000;
    console.log(`${i + 1}/${todo.length} (${c.id}) ${sec.toFixed(0)}s · 청크당 ${((sec / (i + 1)) * 1000).toFixed(0)}ms`);
  }
}

// int8 양자화 저장
const dim = 768;
const bin = new Int8Array(chunks.length * dim);
const docs = chunks.map((c, i) => {
  const v = cache.get(sha1(c.text));
  let m = 0;
  for (const x of v) m = Math.max(m, Math.abs(x));
  const scale = m / 127;
  for (let k = 0; k < dim; k++) bin[i * dim + k] = Math.round(v[k] / scale);
  return { ...c, vs: +scale.toPrecision(7) };
});
writeFileSync("public/osh-docs.json", JSON.stringify(docs));
writeFileSync("public/osh-vectors.bin", Buffer.from(bin.buffer));
writeFileSync(
  "public/osh-vectors.meta.json",
  JSON.stringify({ model: `onnx-community/embeddinggemma-300m-ONNX/${MODEL_FILE}`, dim, n: chunks.length, dtype: "int8", pooling: "mean+L2", builtAt: new Date().toISOString() }),
);
console.log(`저장: osh-docs.json · osh-vectors.bin (${chunks.length}×${dim} int8) · 캐시 ${before}→${cache.size}`);
