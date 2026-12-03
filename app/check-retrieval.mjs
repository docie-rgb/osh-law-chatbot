// 검색 점검
//   node check-retrieval.mjs "질문1" "질문2"           벡터 상위 10(+11위) 청크 ID와 코사인 유사도
//   node check-retrieval.mjs --hybrid "질문1" ...      앱과 같은 하이브리드 검색(조문지정·벡터·BM25·위임연결)
//   node check-retrieval.mjs --compare "앱에 보낸 질문" public/question-vector.json(브라우저 벡터)과 Node 벡터 비교
import { readFileSync } from "node:fs";
import { dot, embed } from "./embed-lib.mjs";
import { DEFAULT_SEARCH, hybridSearch } from "./src/search.ts";
import { loadDocs } from "./corpus-node.mjs";

const args = process.argv.slice(2);
const docs = loadDocs();

if (args[0] === "--compare") {
  const q = args[1];
  let browser = JSON.parse(readFileSync("public/question-vector.json", "utf8").replace(/^﻿/, ""));
  if (typeof browser === "string") browser = JSON.parse(browser);
  const node = await embed(q);
  console.log(`"${q}" 브라우저 ↔ Node 코사인 유사도: ${dot(browser, node).toFixed(5)} (0.99 이상이면 정상)`);
  process.exit(0);
}

const hybrid = args[0] === "--hybrid";
const questions = hybrid ? args.slice(1) : args;
if (!questions.length) {
  console.log('사용: node check-retrieval.mjs [--hybrid] "질문" ...');
  process.exit(1);
}

for (const q of questions) {
  const v = await embed(q);
  console.log(`\n■ ${q}`);
  if (hybrid) {
    const r = hybridSearch(docs, v, q, DEFAULT_SEARCH);
    console.log(`  벡터 1위 ${r.topVector.toFixed(3)} ${r.weak ? "⚠ 근거 약함" : ""}`);
    for (const h of r.hits) {
      console.log(`  ${h.method.padEnd(10)} ${h.chunk.id.padEnd(9)} ${h.score.toFixed(3)}  ${h.chunk.law} ${h.chunk.article}(${h.chunk.title})${h.via ? ` ← ${h.via}` : ""}`);
    }
  } else {
    const ranked = docs.map((d) => ({ d, s: dot(d.vector, v) })).sort((a, b) => b.s - a.s).slice(0, 11);
    ranked.forEach((r, i) => console.log(`  ${String(i + 1).padStart(2)}. ${r.d.id.padEnd(9)} ${r.s.toFixed(3)}  ${r.d.law} ${r.d.article}(${r.d.title})`));
  }
}
