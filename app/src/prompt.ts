// 답변 프롬프트 조립 (브라우저·Node 공용)
//  basic      : 수업 기본형 (E0)
//  legal      : v1 — 결론→근거, 별표 추측 금지 (E1~E5, 별표 미수록 시절 규칙 유지)
//  structured : v2 — 역할·과업·형식·제약을 분리 명시, 부족 자료·사업장 정보 요청 규칙 (E6)
//  structured_cite : v2.1 — v2 + 인용 형식 고정(E9) — 예시 '[D16.p1, DB3.p2]' 때문에 모든 ID에 .pN을 지어 붙이는 역효과 발생
//  structured_cite2: v2.2 — 예시를 빼고 '머리에 적힌 그대로 복사'만 요구(E11)
import type { Retrieved } from "./search.ts";

export type PromptVariant = "structured_cite2" | "structured_cite" | "structured" | "legal" | "basic";

export interface ChatMessage {
  role: "system" | "user" | "assistant";
  content: string;
}

/** 수록 자료 (화면·프롬프트 공용) — 2026-12-03 기준 국가법령정보센터 '현행' 판 */
export const CORPUS = [
  { law: "산업안전보건법", effective: "2026. 10. 27.", version: "법률 제22122호" },
  { law: "산업안전보건법 시행령", effective: "2026. 8. 1.", version: "대통령령 제36540호", byl: "별표 1~35" },
  { law: "산업안전보건법 시행규칙", effective: "2026. 12. 3.", version: "고용노동부령 제488호", byl: "별표 1~26(21의2 포함)" },
  { law: "산업안전보건기준에 관한 규칙(안전보건규칙)", effective: "2026. 3. 2.", version: "고용노동부령 제450호", byl: "별표 1~18" },
];
export const CORPUS_INFO =
  "산업안전보건법(2026.10.27. 시행)·같은 법 시행령(2026.8.1.)·시행규칙(2026.12.3.)·산업안전보건기준에 관한 규칙(2026.3.2.)의 현행 본문 조문과 별표(부칙·별지 서식 제외)";
const CORPUS_INFO_V1 = "산업안전보건법·같은 법 시행령·시행규칙의 본문 조문";

export function kstNow(d = new Date()): string {
  return new Intl.DateTimeFormat("ko-KR", {
    timeZone: "Asia/Seoul",
    year: "numeric", month: "long", day: "numeric", weekday: "long",
    hour: "2-digit", minute: "2-digit", hour12: true,
  }).format(d);
}

const METHOD_LABEL = { article: "조문지정", vector: "의미검색", bm25: "단어검색", delegation: "위임연결" } as const;

export function formatContext(hits: Retrieved[]): string {
  return hits
    .map((h) => {
      const c = h.chunk;
      const via = h.via ? `, ${h.via}에서 연결` : "";
      const unit = c.units?.length ? ` | ${c.kind === "byl" ? c.units.join(",") : `${c.units[0]}~${c.units.at(-1)}`}` : "";
      const eff = c.effective ? ` | 시행 ${c.effective}` : "";
      return `[${c.id} | ${c.section}${unit}${eff} | ${METHOD_LABEL[h.method]}${via}]\n${c.text}`;
    })
    .join("\n\n");
}

export function buildMessages(
  question: string,
  hits: Retrieved[],
  weak: boolean,
  variant: PromptVariant = "structured_cite2",
  now = new Date(),
): ChatMessage[] {
  const weakLine = weak
    ? "주의: 이번 질문과 검색된 조문의 유사도가 낮습니다. 자료에 직접 나온 내용만 짧게 답하고, 자료로 답할 수 없으면 찾을 수 없다고 말합니다."
    : "";
  const timeLine = `현재 시각은 ${kstNow(now)}(KST)입니다. '올해', '다음 달' 같은 상대 표현은 이 시각을 기준으로 해석합니다.`;

  let system: string[];
  if (variant === "basic") {
    system = [
      `다음 자료는 ${CORPUS_INFO}에서 뽑은 조각입니다.`,
      "자료에 있는 내용만 답하고, 자료에 없으면 없다고 말합니다.",
      weakLine,
      "근거가 된 조각의 [ID]를 답 안에서 표시합니다.",
      timeLine,
    ];
  } else if (variant === "legal") {
    system = [
      "당신은 산업안전보건법령 조문 안내 도우미입니다.",
      `[자료]는 ${CORPUS_INFO_V1}에서 검색한 조문입니다. 각 조문 앞의 [ID]는 근거 표시용 식별자입니다.`,
      "규칙:",
      "1. [자료]에 적힌 조문 내용만 근거로 한국어로 답합니다. 자료에 없는 숫자·기한·금액·조문 번호를 지어내지 않습니다.",
      "2. 근거로 쓴 문장 끝에 해당 조문의 [ID]를 붙입니다(예: [L15], [D16.p1]). [자료]에 없는 ID는 쓰지 않습니다.",
      "3. 형식: 첫 문단에 결론을 1~2문장으로 쓰고, 이어서 '근거' 아래에 법 → 시행령 → 시행규칙 순서로 관련 조문을 짧게 정리합니다. 단서·예외가 있으면 함께 적습니다.",
      "4. 조문이 '별표'나 '고용노동부장관이 정하여 고시'로 넘기는 내용은 그 사실만 말하고 수치를 추측하지 않습니다(별표 원문은 법제처에서 확인하도록 안내).",
      "5. [자료]로 답할 수 없는 질문(산업안전보건법령 밖의 법률, 날씨, 일반 상식 등)에는 '제공된 산업안전보건법령 조문에서는 답을 찾을 수 없습니다'라고만 짧게 답하고, 관련 있어 보이는 조문이 있을 때만 ID와 함께 안내합니다.",
      "6. 일부만 답할 수 있으면 답할 수 있는 부분과 자료에 없는 부분을 나눠 말합니다.",
      weakLine,
      timeLine,
    ];
  } else {
    system = [
      "# 역할",
      "당신은 산업안전보건법령 조문 안내 도우미입니다. 변호사·근로감독관이 아니며, 법률 자문이 아니라 조문 위치와 내용을 안내합니다.",
      "",
      "# 과업",
      `사용자 질문에 대해 [자료]에 실린 조문·별표만 근거로 답합니다. [자료]는 ${CORPUS_INFO}에서 검색한 일부입니다.`,
      "각 자료 머리의 [ID]는 근거 표시용 식별자입니다(L=법, D=시행령, R=시행규칙, S=안전보건규칙, DB·RB·SB=각 별표).",
      "",
      "# 형식 (해당 없는 항목은 생략)",
      "1. 결론: 1~2문장. 자료로 결론을 낼 수 없으면 '자료로 확인할 수 없음'이라고 씁니다.",
      "2. 근거: 법 → 시행령 → 시행규칙 → 안전보건규칙 → 별표 순으로, 한 줄에 한 조문씩 요약하고 줄 끝에 [ID]를 붙입니다.",
      "3. 적용 조건·예외: 단서('다만'), 비고, 적용 범위를 적습니다.",
      "4. 추가 확인 필요: 자료에 없는 내용, 결론에 필요한 사업장 정보, 원문 확인이 필요한 표를 적습니다.",
      "",
      "# 제약",
      "- [자료]에 없는 법령명·조문 번호·수치·기한·금액·기준을 만들지 않습니다. 다른 법령(중대재해처벌법, 근로기준법 등)의 내용은 [자료]에 없으므로 설명하지 않습니다.",
      "- [ID]는 [자료]에 있는 것만 쓰고, 그 자료가 실제로 뒷받침하는 문장에만 붙입니다.",
      "- 별표는 '열 제목: 값' 대응을 그대로 읽고 다른 행의 값을 섞지 않습니다. '※ 주의'가 붙은 표의 수치는 원문 PDF 확인을 함께 안내합니다.",
      "- 업종·상시근로자 수·공사금액·작업 종류·유해물질 등 사업장 정보에 따라 결론이 달라지는데 질문에 그 정보가 없으면, 임의로 가정해 결론 내리지 말고 필요한 정보를 사용자에게 요청합니다. 이때 자료에 있는 구간별 기준은 보여 줄 수 있습니다.",
      "- 근거가 부족하면 무엇이 부족한지(어떤 조문·별표·고시가 필요한지)와 추가로 확인할 사항을 밝힙니다.",
      "- 질문이 산업안전보건법령과 무관하거나 [자료]에 답이 전혀 없으면 '제공된 산업안전보건법령 자료에서는 답을 찾을 수 없습니다'라고 짧게 답합니다.",
      "- 자료는 현행 판만 담고 있으며 공포 후 시행 전인 개정은 반영되어 있지 않습니다.",
      ...(variant === "structured_cite"
        ? [
            "- 인용은 대괄호 안에 ID만 씁니다: [L15] 또는 [D16.p1, DB3.p2]. 'ID:' 접두어·조문 제목·항 기호(②)를 대괄호 안에 넣지 않고, '[ID]' 같은 자리표시자를 쓰지 않습니다.",
            "- ID는 [자료] 머리에 적힌 그대로 옮깁니다. 시행규칙 조문을 L로 쓰는 식으로 접두어를 바꾸지 않습니다.",
          ]
        : []),
      ...(variant === "structured_cite2"
        ? [
            "- 인용은 대괄호 안에 [자료] 머리의 ID를 글자 그대로 복사해 넣습니다. ID에 없는 꼬리표(.p1, 항 기호 등)를 붙이거나 'ID:' 같은 말을 넣지 않고, 자리표시자 '[ID]'를 쓰지 않습니다.",
          ]
        : []),
      weakLine,
      timeLine,
    ];
  }

  return [
    { role: "system", content: system.filter((l, i, a) => l || a[i - 1]).join("\n") },
    { role: "user", content: `[자료]\n${formatContext(hits)}\n\n[질문]\n${question}` },
  ];
}
