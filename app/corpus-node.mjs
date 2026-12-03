// Node에서 벡터스토어 읽기 (osh-docs.json + osh-vectors.bin) — 브라우저 loadCorpus와 같은 복원 방식
import { readFileSync } from "node:fs";
import { attachVectors } from "./src/search.ts";

export function loadDocs(dir = "public") {
  const docs = JSON.parse(readFileSync(`${dir}/osh-docs.json`, "utf8"));
  const buf = readFileSync(`${dir}/osh-vectors.bin`);
  return attachVectors(docs, buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength));
}
