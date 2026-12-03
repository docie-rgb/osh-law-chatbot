// 문서 벡터를 model_q4(빠름)로 만들어도 브라우저 질문 벡터(model_no_gather_q4)와 검색 결과가 같은지 점검
//   node compare-embed-models.mjs        (두 캐시에 모두 있는 청크만 비교, 질문은 no_gather로 임베딩)
import { createHash } from "node:crypto";
import { readFileSync, writeFileSync } from "node:fs";
import { MODEL_FILE, dot, embed } from "./embed-lib.mjs";

if (MODEL_FILE !== "model_no_gather_q4.onnx") throw new Error("질문은 브라우저와 같은 no_gather 모델로 임베딩해야 합니다 (ORT_MODEL 미설정)");
const sha1 = (s) => createHash("sha1").update(s).digest("hex");
const readCache = (f) => {
  const m = new Map();
  for (const l of readFileSync(f, "utf8").split("\n")) if (l) { const { h, v } = JSON.parse(l); m.set(h, v); }
  return m;
};
const ng = readCache("../data/embed-cache/model_no_gather_q4.onnx.jsonl");
const q4 = readCache("../data/embed-cache/model_q4.onnx.jsonl");
const chunks = JSON.parse(readFileSync("public/chunks.json", "utf8"));
const both = chunks.filter((c) => ng.has(sha1(c.text)) && q4.has(sha1(c.text)));
const docSims = both.map((c) => dot(ng.get(sha1(c.text)), q4.get(sha1(c.text))));

const evalSet = JSON.parse(readFileSync("../data/eval-set.json", "utf8"));
const K = 10;
let overlapSum = 0, top1Same = 0, maxScoreDiff = 0;
const per = [];
for (const e of evalSet) {
  const q = await embed(e.q);
  const rank = (cache) => both.map((c) => ({ id: c.id, s: dot(cache.get(sha1(c.text)), q) })).sort((a, b) => b.s - a.s);
  const a = rank(ng), b = rank(q4);
  const ta = new Set(a.slice(0, K).map((x) => x.id));
  const ov = b.slice(0, K).filter((x) => ta.has(x.id)).length / K;
  overlapSum += ov;
  if (a[0].id === b[0].id) top1Same++;
  maxScoreDiff = Math.max(maxScoreDiff, Math.abs(a[0].s - b[0].s));
  per.push(`| ${e.id} | ${a[0].id} ${a[0].s.toFixed(3)} | ${b[0].id} ${b[0].s.toFixed(3)} | ${(ov * 100).toFixed(0)}% |`);
}
const avg = (xs) => xs.reduce((s, x) => s + x, 0) / xs.length;
const out = [
  `# 문서 벡터 모델 비교: model_no_gather_q4(브라우저 동일) vs model_q4(Node 고속)`,
  "",
  `- 비교 청크: ${both.length}개 (두 캐시에 모두 있는 청크), 질문 ${evalSet.length}개는 no_gather로 임베딩`,
  `- 같은 청크의 두 문서 벡터 코사인: 평균 ${avg(docSims).toFixed(4)}, 최소 ${Math.min(...docSims).toFixed(4)}`,
  `- 질문별 상위 ${K}개 일치율 평균: ${((overlapSum / evalSet.length) * 100).toFixed(1)}%`,
  `- 1위 청크 일치: ${top1Same}/${evalSet.length}, 1위 점수 차 최대: ${maxScoreDiff.toFixed(4)}`,
  "",
  "| 문항 | no_gather 1위 | q4 1위 | 상위10 일치 |",
  "|---|---|---|---|",
  ...per,
].join("\n");
writeFileSync("../data/embed-model-compare.md", out + "\n");
console.log(out);
