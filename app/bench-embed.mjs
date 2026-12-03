// 임베딩 성능 측정: 같은 표본 청크를 설정별로 임베딩해 청크당 시간과 기준 벡터와의 일치도를 잰다.
//   node bench-embed.mjs [표본수=48]          (ORT_EP / ORT_THREADS / BATCH 환경 변수로 설정 하나씩)
// 결과 한 줄을 ../data/embed-bench.jsonl에 덧붙인다.
import { appendFileSync, existsSync, readFileSync, writeFileSync } from "node:fs";
import os from "node:os";
import { dot, embedBatch, ready, runtimeInfo, tokenCount } from "./embed-lib.mjs";

const N = Number(process.argv[2] ?? 48);
const BATCH = Number(process.env.BATCH ?? 1);
const chunks = JSON.parse(readFileSync("public/chunks.json", "utf8"));
// 길이 분포가 고르게 섞이도록 일정 간격으로 표본 추출
const sample = Array.from({ length: N }, (_, i) => chunks[Math.floor((i * chunks.length) / N)]);

const t0 = performance.now();
await ready();
const tLoad = performance.now() - t0;
const toks = [];
for (const c of sample) toks.push(await tokenCount(c.text));

// 비슷한 길이끼리 묶어야 패딩 낭비가 적다
const order = sample.map((_, i) => i).sort((a, b) => toks[a] - toks[b]);
const vecs = new Array(N);
const t1 = performance.now();
for (let i = 0; i < N; i += BATCH) {
  const idx = order.slice(i, i + BATCH);
  const out = await embedBatch(idx.map((k) => sample[k].text));
  idx.forEach((k, j) => (vecs[k] = out[j]));
}
const ms = performance.now() - t1;

const REF = "../data/embed-bench-ref.json";
let agree = null;
if (existsSync(REF)) {
  const ref = JSON.parse(readFileSync(REF, "utf8"));
  const sims = vecs.map((v, i) => dot(v, ref[i]));
  agree = { min: Math.min(...sims), mean: sims.reduce((s, x) => s + x, 0) / N };
} else {
  writeFileSync(REF, JSON.stringify(vecs));
}
const row = {
  at: new Date().toISOString(),
  backend: runtimeInfo.backend,
  ep: runtimeInfo.ep,
  threads: runtimeInfo.threads,
  batch: BATCH,
  n: N,
  avgTokens: Math.round(toks.reduce((s, x) => s + x, 0) / N),
  maxTokens: Math.max(...toks),
  loadSec: +(tLoad / 1000).toFixed(1),
  msPerChunk: Math.round(ms / N),
  estFullMin: +((ms / N) * chunks.length / 60000).toFixed(1),
  cosVsRef: agree && { min: +agree.min.toFixed(5), mean: +agree.mean.toFixed(5) },
  cpu: `${os.cpus()[0].model} x${os.cpus().length}`,
};
appendFileSync("../data/embed-bench.jsonl", `${JSON.stringify(row)}\n`);
console.log(row);
