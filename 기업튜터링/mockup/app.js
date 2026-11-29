// 화면 코드: 데이터는 전부 Api(api.js)에서 받고, 받은 응답을 그리기만 한다.
// 계산(모델·경로·정체 지수)은 백엔드 몫이며 지금은 mock/mock-api.js가 대신한다.

const $ = (s) => document.querySelector(s);
const STYLE_URL = "https://basemaps.cartocdn.com/gl/voyager-gl-style/style.json";

const state = {
  query: { address: "강남역" },
  resp: null,
  selected: null,
  centers: [],
  guCong: {},
  showCong: false,
  hour: new Date().getHours(),
  reqId: 0,
  guOpen: null, // 신고 구 단위 "관내 센터 출동 중 기록 수" 입력(null이면 서버 기본값: replay 재생값, live 평소값)
  openDspt: {}, // 센터별 "복귀 전 출동기록 수" 시연 입력(상황실 입력 대신)
};

const FEATURE_LABEL = {
  route_eta_min: "경로 예상 시간 (역추적)",
  route_eta_spread: "경로 시간 불확실성",
  dist_km: "출동 거리",
  center_dspt_60: "센터 직전 60분 출동",
  open_dspt_at_t: "센터 복귀 전 출동기록",
  gu_open_ctr: "관내 센터 출동 중 기록 수",
  sgg_calls_60: "구 직전 60분 신고",
  city_calls_60: "서울 직전 60분 신고",
  cong_idx: "구 정체 지수",
  rain_3h_mm: "3시간 강수(ASOS)",
  out_of_jur: "관외 출동",
};

// ---------- 형식 ----------
const pct = (p) => (p == null ? "-" : `${Math.round(p * 100)}%`);
const riskCls = { 양호: "good", 주의: "warn", 위험: "bad", "판정 불가": "na" };
const UNDECIDABLE_TEXT = "판정 불가(학습에 없던 센터)";
const ACTIVITY_FEATURES = ["city_calls_60", "sgg_calls_60", "sgg_dspt_60", "center_dspt_60"];
// API가 알려 준 모델 입력 피처 목록에 하나도 없으면 "미반영". 목록이 없으면(목업) 표시하지 않는다
const notUsed = (resp, names) => Array.isArray(resp.model_features) && names.every((n) => !resp.model_features.includes(n));
const barColor = (p) => (p == null ? "var(--line)" : p >= 0.7 ? "var(--good)" : p >= 0.5 ? "var(--warn)" : "var(--bad)");
function mmss(min) {
  const s = Math.round(Math.abs(min) * 60);
  return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`;
}
function etaText(min) {
  const s = Math.round(min * 60);
  return `${Math.floor(s / 60)}분 ${String(s % 60).padStart(2, "0")}초`;
}
const toLngLat = (latlon) => latlon.map(([la, lo]) => [lo, la]);
const selectedCand = () => state.resp.candidates.find((x) => x.center_id === state.selected) || state.resp.candidates[0];

// ---------- 요청 ----------
// query를 주면 그 위치로, 안 주면 마지막으로 성공한 위치로 다시 요청한다
async function load(fit, query = state.query) {
  const id = ++state.reqId;
  $("#summary").textContent = "계산 중…";
  try {
    if (query !== state.query) state.guOpen = null;
    const body = { ...query, timestamp: null };
    if (state.guOpen != null) body.gu_open_ctr = state.guOpen;
    if (Object.keys(state.openDspt).length) body.center_open_dspt = state.openDspt;
    const resp = await Api.compare(body);
    if (id !== state.reqId) return;
    state.query = query;
    state.resp = resp;
    if (!resp.candidates.some((x) => x.center_id === state.selected)) state.selected = resp.candidates[0].center_id;
    if (resp.location.address) setAddrMsg(resp.location.address, false);
    render(fit);
  } catch (e) {
    if (id !== state.reqId) return;
    setAddrMsg(e.message, true);
    if (state.resp) renderSummary();
  }
}

function setModeUi(mode) {
  const live = mode === "live";
  $(".badge.mock").textContent = live ? "실시간" : "실데이터 · 2024 재생";
  $("#opsMode").textContent = live ? "실시간 모드" : "재생 모드";
  $("footer.disclaimer").textContent = live
    ? "연구용 위험 비교이며 실제 출동 지령에 사용하지 않습니다. 현재 시각의 강수·교통 값이며 정확도나 검증 결과가 아닙니다."
    : "연구용 위험 비교이며 실제 출동 지령에 사용하지 않습니다. 과거 기록 재생 시각의 값이며 정확도나 검증 결과가 아닙니다.";
}

function render(fit) {
  if (!Api.isMock && state.resp.live && state.resp.live.mode) setModeUi(state.resp.live.mode);
  if (state.resp.model) $("#modelChip").textContent = `${state.resp.model} 모델`;
  renderLeft();
  renderSummary();
  renderCards();
  renderDetail();
  $("#apiJson").textContent = JSON.stringify(state.resp, (k, v) => (k === "geometry" ? `[${v.length}개 좌표]` : v), 2);
  renderMap(fit);
}

// ---------- 왼쪽 ----------
function renderLeft() {
  const { location: loc, live } = state.resp;
  const dong = [loc.hdong, loc.bdong && loc.bdong !== loc.hdong ? `(${loc.bdong})` : ""].filter(Boolean).join(" ");
  $("#locText").textContent = `${loc.sgg} ${dong} · ${loc.lat.toFixed(4)}, ${loc.lon.toFixed(4)}`;
  $("#congV").textContent = live.cong_idx.toFixed(2);
  $("#congV").style.color = live.cong_idx < 0.8 ? "var(--bad)" : live.cong_idx < 0.92 ? "var(--warn)" : "var(--ink)";
  const na = (el, off) => { $(el).hidden = !off; $(el).textContent = off ? `현재 모델(${state.resp.model}) 미반영: 확률 계산에 쓰이지 않음` : ""; };
  na("#congNa", notUsed(state.resp, ["cong_idx"]));
  na("#rainNa", notUsed(state.resp, ["rain_3h_mm"]));
  const linkOff = live.route_link_applied === false;
  $("#linkNote").hidden = !linkOff;
  $("#linkNote").textContent = linkOff ? "링크 속도 미적용(평소 속도 × 정체 지수): 경로 시간 피처를 도로 링크별 실시간 속도 없이 계산" : "";
  $("#congSrc").textContent = live.source !== "fallback" ? `TOPIS 도로 속도 · ${live.speed_hour} 완결 시간` : "평소값 사용 (실시간 수신 없음)";
  $("#rainV").textContent = live.rain_3h_mm == null ? "결측 (평소값)" : `${live.rain_3h_mm.toFixed(1)} mm`;
  renderGuOpen(live);
  const warn = state.resp.warnings;
  $("#liveWarn").hidden = !warn.length;
  $("#liveWarn").innerHTML = warn.join("<br>");
}

const GU_OPEN_SRC = {
  request: "상황실 입력값 사용 중",
  replay: "재생 기록 기준 (시각 t 직전까지의 출동·복귀 기록)",
  typical: "평소값 사용 중 (학습 기간 같은 구·요일유형·시간대 중앙값)",
};
function renderGuOpen(live) {
  const off = Api.isMock || notUsed(state.resp, ["gu_open_ctr"]);
  $("#guOpenRow").hidden = off;
  $("#guOpenSrc").hidden = off;
  $("#guOpenNa").hidden = !(off && !Api.isMock);
  $("#guOpenNa").textContent = off ? `현재 모델(${state.resp.model}) 미반영: 확률 계산에 쓰이지 않음` : "";
  if (off) return;
  const v = live.gu_open_ctr;
  const input = $("#guOpenIn");
  if (document.activeElement !== input) input.value = v == null ? "" : Math.round(v * 10) / 10;
  $("#guOpenSrc").textContent = v == null ? "값 없음 (모델은 결측으로 처리)" : `${state.resp.location.sgg} 소재 센터 합계 · ${GU_OPEN_SRC[live.gu_open_source] || live.gu_open_source}`;
  $("#guOpenReset").hidden = state.guOpen == null;
}
$("#guOpenIn").addEventListener("change", (e) => {
  const raw = e.target.value.trim();
  state.guOpen = raw === "" || +raw < 0 ? null : +raw;
  load(false);
});
$("#guOpenReset").addEventListener("click", () => {
  state.guOpen = null;
  load(false);
});

function setAddrMsg(t, err) {
  $("#addrMsg").textContent = t;
  $("#addrMsg").classList.toggle("err", err);
}

// ---------- 오른쪽 ----------
// 예상 도착(설명용) = 출동 전 예상(센터×시간대 과거 중앙값) + 이동 예상. 표가 없으면 경로선의 고정 준비 시간을 쓴다
function arrivalMin(x) {
  const d = x.delay_breakdown;
  if (d && d.pre_dispatch_min != null && d.travel_min != null) return d.pre_dispatch_min + d.travel_min;
  return x.route ? x.route.eta_min : null;
}

function renderSummary() {
  const c = state.resp.candidates;
  const known = c.filter((x) => x.route);
  $("#summary").innerHTML = known.length
    ? `후보 ${c.length}곳 · 순위는 <b>8분 내 도착 확률</b>로만 정합니다 <small>(경로 주행 시간은 설명용)</small>`
    : `후보 ${c.length}곳 · 경로 정보 없음`;

  // 관할 센터가 있으면 관할 vs 1위, 없으면 가장 가까운 센터 vs 1위를 비교한다
  const top = c[0];
  const jur = c.find((x) => x.is_jurisdiction);
  const base = jur || c.find((x) => x.center_id === state.resp.nearest_center_id);
  if (!base || base === top || base.p_ontime == null || top.p_ontime == null) { $("#why").hidden = true; return; }
  const reasons = [];
  if (base.open_dspt_at_t > top.open_dspt_at_t) reasons.push(`복귀 전 출동기록 ${base.open_dspt_at_t}건으로 더 바쁨 (1위 ${top.open_dspt_at_t}건)`);
  if (base.out_of_jur && !top.out_of_jur) reasons.push("신고 구 밖 센터 (관외 출동)");
  if (base.route_eta_min > top.route_eta_min + 0.3) reasons.push(`역추적 경로 예상 시간이 더 김 (${base.route_eta_min.toFixed(1)}분 vs ${top.route_eta_min.toFixed(1)}분)`);
  const b = base.route && base.route.bottleneck;
  if (b) reasons.push(`경로상 ${b.road} 정체 (시속 ${Math.round(b.kmh)}km, +${mmss(b.delay_min)})`);
  if (!reasons.length) reasons.push("여러 요인의 작은 차이가 합쳐진 결과");
  const who = jur ? `관할 ${base.center_id}` : `가장 가까운 ${base.center_id}`;
  $("#why").hidden = false;
  $("#why").innerHTML = `<b>${who}가 ${base.rank}위인 이유</b>
    <ul>${reasons.map((t) => `<li>${t}</li>`).join("")}</ul>
    <span class="why-note">순위는 확률로만 정하며, 실제 출동 결정은 상황실이 합니다</span>`;
}

// 최근 60분 출동은 입력받지 않고 태그로만 보인다(재생 이벤트 또는 평소값). 복귀 전 출동기록이 같을 때 모델 반응이 직관과 반대라서다
const OPEN_MAX = 5;
function activityHtml(x) {
  if (Api.isMock || x.p_ontime == null) return "";
  const o = state.openDspt[x.center_id] ?? x.open_dspt_at_t ?? 0;
  return `<label class="actrow" title="실제 운영에서는 119 상황실이 아는 현재 값(시연용 입력)">
      <span>복귀 전 출동기록 <b>${o}</b>건</span>
      <input type="range" class="actslider" data-id="${x.center_id}" min="0" max="${Math.max(OPEN_MAX, o)}" step="1" value="${o}">
    </label>`;
}

const PRE_BASIS = { center_hour: "센터 × 시간대", center: "센터 전체 시간대(표본 적음)", pooled: "전체 센터 × 시간대(센터 표본 적음)" };
// 지연 분해(설명용): 확률·순위와 무관한 별도 값
function delayHtml(x) {
  const d = x.delay_breakdown;
  if (!d || x.p_ontime == null) return "";
  const pre = d.pre_dispatch_min == null ? "-" : mmss(d.pre_dispatch_min);
  const preTip = d.pre_dispatch_basis ? `학습 기간(2019–22) 신고→출동 중앙값 · ${PRE_BASIS[d.pre_dispatch_basis]} · 기록 ${d.pre_dispatch_n}건` : "표 없음";
  const trv = d.travel_min == null ? "-" : mmss(d.travel_min);
  const s = d.slowest_segment;
  const slow = s ? `${s.road} ${s.km.toFixed(1)}km · 시속 ${Math.round(s.kmh)}km` : "-";
  return `<div class="delay" title="설명용, 확률에 반영되지 않음">
      <div><span>출동 전 예상</span><b title="${preTip}">${pre}</b></div>
      <div><span>이동 예상</span><b title="입력 좌표까지 경로선 계산(출동 준비 제외)">${trv}</b></div>
      <div class="slow"><span>경로상 가장 느린 구간</span><b>${slow}</b></div>
      <p>설명용, 확률에 반영되지 않음</p>
    </div>`;
}

function cardHtml(x) {
  const near = state.resp.nearest_center_id;
  const rt = x.route;
  const arr = arrivalMin(x);
  const eta = rt
    ? `<div class="eta" title="출동 전 예상 + 이동 예상. 이상적인 도로 주행 기준이라 실제보다 짧게 나오며 확률에 반영되지 않음"><b>${etaText(arr)}</b><span>경로 주행 시간(설명용)</span></div>`
    : `<div class="eta"><b>-</b><span>경로 없음</span></div>`;
  const tags = [
    x.is_jurisdiction ? `<span class="tag jur">관할 센터</span>` : "",
    `<span class="tag ${riskCls[x.risk_level]}">${x.risk_level}</span>`,
    `<span class="tag">거리 ${x.dist_km}km</span>`,
    `<span class="tag">60분 출동 ${x.center_dspt_60}건</span>`,
    x.out_of_jur ? `<span class="tag">관외 출동</span>` : "",
    x.route_missing === 1 ? `<span class="tag out" title="${x.route_missing_reason || ""}">경로 피처 결측</span>` : "",
    rt && rt.detour ? `<span class="tag detour">정체 우회</span>` : "",
    x.out_of_range ? `<span class="tag out">학습 범위 밖</span>` : "",
    x.center_id === near ? `<span class="tag near">가장 가까운 센터</span>` : "",
  ].join("");
  return `
    <div class="ccard ${x.is_jurisdiction ? "jur" : ""} ${x.center_id === state.selected ? "sel" : ""}" data-id="${x.center_id}">
      <div class="ctop">
        <div class="rank">${x.rank == null ? "-" : x.rank}</div>
        <div class="cname"><b>${x.center_id}</b><span>소속 ${x.center_sgg}</span></div>
        ${x.p_ontime == null
          ? `<div class="pval"><b style="font-size:13px">${UNDECIDABLE_TEXT}</b></div>`
          : `<div class="pval"><b>${pct(x.p_ontime)}</b><span>8분 내 도착 확률</span></div>`}
      </div>
      <div class="bar"><i style="width:${(x.p_ontime || 0) * 100}%;background:${barColor(x.p_ontime)}"></i></div>
      <div class="crow">${eta}<div class="tags">${tags}</div></div>
      ${activityHtml(x)}
      ${delayHtml(x)}
    </div>`;
}

function renderCards() {
  const { candidates: c, jurisdiction: j, location: loc } = state.resp;
  const jc = c.filter((x) => x.is_jurisdiction);
  const others = c.filter((x) => !x.is_jurisdiction);
  // D-011 3번 개정(2026-11-28): 관할 센터를 맨 위에 고정하지 않고 확률순 한 목록에 "관할 센터" 태그로 표시
  let head;
  if (jc.length) {
    const jcP = jc.map((y) => y.p_ontime).filter((v) => v != null);
    const better = jcP.length ? others.filter((x) => x.p_ontime != null && x.p_ontime > Math.max(...jcP)).length : 0;
    const jcRank = jc.map((y) => `${y.center_id} ${y.rank == null ? "-" : y.rank}위`).join(", ");
    head = `<div class="sec"><b>관할 센터</b><span>${j.matched_dong} 담당 · ${jcRank}</span></div>
      ${j.status === "multiple" ? `<p class="sec-note">이 동은 번지·일부 단위로 ${j.center_ids.length}개 센터가 나눠 맡아 관할 후보를 모두 표시합니다</p>` : ""}
      ${j.missing && j.missing.length ? `<p class="sec-note">관할 후보 중 ${j.missing.join(", ")}는 목업에 위치 정보가 없어 카드에서 빠졌습니다</p>` : ""}
      ${better ? `<p class="sec-note warn-note">관할 센터보다 8분 내 도착 확률이 높은 후보가 ${better}곳 있습니다</p>` : ""}`;
  } else {
    const why = j && j.missing && j.missing.length ? "관할 센터의 위치 정보가 목업에 없습니다" : `${loc.hdong || loc.bdong || "이 위치"}의 관할 센터를 판정하지 못했습니다`;
    head = `<div class="sec"><b>관할 센터</b></div><p class="sec-note">${why}</p>`;
  }
  const actNote = notUsed(state.resp, ACTIVITY_FEATURES)
    ? `<p class="sec-note warn-note">현재 모델(${state.resp.model}) 미반영: 아래 직전 60분 출동 건수는 확률 계산에 쓰이지 않습니다</p>` : "";
  const openNote = notUsed(state.resp, ["open_dspt_at_t"])
    ? `<p class="sec-note warn-note">현재 모델(${state.resp.model}) 미반영: 복귀 전 출동기록 수는 확률 계산에 쓰이지 않습니다</p>` : "";
  const actHint = Api.isMock ? "" : `<p class="sec-note">슬라이더: 실제 운영에서는 119 상황실이 아는 현재 값(시연용 입력). 복귀 전 출동기록은 출동했지만 아직 복귀하지 않은 기록 수. 60분 출동 건수는 기록에서 센 값(표시만)</p>`;
  $("#cards").innerHTML = `${actNote}${openNote}${actHint}${head}<div class="sec"><b>후보 · 8분 내 도착 확률순</b></div>${c.map(cardHtml).join("")}`;
  document.querySelectorAll(".ccard").forEach((el) => el.addEventListener("click", () => select(el.dataset.id)));
  document.querySelectorAll(".actslider").forEach((el) => {
    el.addEventListener("click", (e) => e.stopPropagation());
    el.addEventListener("input", () => { el.previousElementSibling.querySelector("b").textContent = el.value; });
    el.addEventListener("change", () => {
      state.openDspt[el.dataset.id] = +el.value;
      load(false);
    });
  });
}

function select(id) {
  state.selected = id;
  renderCards();
  renderDetail();
  renderMap(false);
}

function renderDetail() {
  const x = selectedCand();
  const rt = x.route;
  let etaHtml = `<p class="hint">경로 정보 없음</p>`;
  if (rt) {
    const b = rt.breakdown;
    const rows = !b ? [] : [
      ["접수·출동 준비", "과거 기록 평균", b.turnout_min, ""],
      ["기본 주행", `평소 속도 · ${rt.km.toFixed(1)}km`, b.base_min, ""],
      ["교통 지연", state.resp.live.source !== "fallback" ? "현재 도로별 속도" : "실시간 없음 · 평소값", b.traffic_min, "bad"],
      ["긴급자동차 특례", rt.contraflow_used ? "우선 통행 + 정체 구간 중앙선·역방향" : "우선 통행 (차량 양보)", b.contraflow_min, "good"],
    ];
    const scale = Math.max(10, rt.eta_min + 1);
    const stack = !b ? "" : [[b.turnout_min, "#9aa3ad"], [b.base_min, "#2b5cff"], [Math.max(0, b.traffic_min + b.contraflow_min), "#e5383b"]]
      .map(([v, c]) => `<i style="width:${(v / scale) * 100}%;background:${c}"></i>`).join("");
    let note = "경로 전반이 원활합니다";
    const d = x.delay_breakdown;
    if (!b) {
      const pre = d && d.pre_dispatch_min != null
        ? `출동 전 예상 ${etaText(d.pre_dispatch_min)} (센터 × 시간대 과거 중앙값)`
        : `출동 준비 ${etaText(rt.turnout_min)}`;
      note = `${pre} + 도로 주행 (도로 등급 속도 × 구 정체 지수). 긴급자동차 특례는 미반영`;
    } else if (rt.detour) {
      const gb = rt.general.bottleneck;
      note = `일반 차량 경로는 ${gb ? `<b>${gb.road}</b> 정체(시속 ${Math.round(gb.kmh)}km)로 ` : ""}${etaText(rt.general.eta_min)} 예상 →
        구급차 기준으로 <b>우회 경로</b>를 선택해 ${etaText(rt.eta_min)}`;
    } else if (rt.bottleneck) {
      const bn = rt.bottleneck;
      note = `주요 지연 구간: <b>${bn.road}</b> ${bn.km.toFixed(1)}km, 시속 ${Math.round(bn.kmh)}km (+${mmss(bn.delay_min)})`;
    }
    const arr = arrivalMin(x);
    etaHtml = `
      <div class="etabox">
        <div class="etahead">
          <span>경로 주행 시간(설명용)</span>
          <b>${etaText(arr)}</b>
          <em>이상적인 도로 주행 기준 · 확률에 반영되지 않음</em>
        </div>
        ${b ? `<div class="stack">${stack}<s style="left:${(8 / scale) * 100}%"></s></div>` : ""}
        <table class="brk">
          ${rows.map(([n, d, v, c]) => `<tr><td>${n}<small>${d}</small></td><td class="${c}">${c === "bad" ? "+" : v < 0 ? "−" : ""}${mmss(v)}</td></tr>`).join("")}
        </table>
        <p class="route-note">${note}</p>
      </div>`;
  }

  const max = Math.max(5, ...x.top_factors.map((f) => Math.abs(f.contribution_pp)));
  const rows = x.top_factors.map((f) => {
    const w = (Math.abs(f.contribution_pp) / max) * 50;
    const pos = f.contribution_pp >= 0;
    return `
      <div class="factor">
        <div class="fn">${FEATURE_LABEL[f.feature] || f.feature}<small>${f.feature} = ${typeof f.value === "number" && !Number.isInteger(f.value) ? f.value.toFixed(1) : f.value}</small></div>
        <div class="ftrack"><i style="${pos ? "left:50%" : "right:50%"};width:${w}%;background:${pos ? "var(--good)" : "var(--bad)"}"></i></div>
        <div class="fv" style="color:${pos ? "var(--good)" : "var(--bad)"}">${pos ? "+" : ""}${f.contribution_pp.toFixed(1)}%p</div>
      </div>`;
  }).join("");

  $("#detail").innerHTML = `
    <h3>${x.rank == null ? UNDECIDABLE_TEXT : `${x.rank}위`} ${x.center_id}</h3>
    ${etaHtml}
    <h4>확률 주요 요인 <small>${state.resp.model} · 기준값 대비</small></h4>
    ${rows}
    <p class="hint">확률은 과거 기록으로 학습·보정된 모델 결과이며, 재생 시각의 값은 정확도나 검증 결과가 아닙니다. 위 예상 시간은 설명 정보이고 순위는 확률로만 정합니다.</p>`;
}

// ---------- 지도 ----------
let map, mapReady = false, marker, bottleMarker;
const empty = () => ({ type: "FeatureCollection", features: [] });
const line = (coords, props) => ({ type: "Feature", geometry: { type: "LineString", coordinates: coords }, properties: props });
const CONG_COLOR = ["interpolate", ["linear"], ["coalesce", ["get", "cong"], 1], 0.65, "#e5383b", 0.82, "#f5a524", 1.0, "#e8eef3"];
const SPEED_COLOR = ["interpolate", ["linear"], ["get", "r"], 0.4, "#e5383b", 0.65, "#f59e0b", 0.85, "#12a150"];

function guGeojson() {
  const sgg = state.resp && state.resp.location.sgg;
  return {
    type: "FeatureCollection",
    features: window.SEOUL_GU.features.map((f) => ({
      ...f,
      properties: { ...f.properties, cong: state.guCong[f.properties.name], sel: f.properties.name === sgg ? 1 : 0 },
    })),
  };
}

function addGuLayers(m, id) {
  m.addSource(id, { type: "geojson", data: guGeojson() });
  m.addLayer({ id: `${id}-fill`, type: "fill", source: id, paint: { "fill-color": CONG_COLOR, "fill-opacity": 0.22 } });
  m.addLayer({ id: `${id}-line`, type: "line", source: id, paint: { "line-color": "#8a96a3", "line-width": 0.8, "line-opacity": 0.6 } });
}

function applyGuStyle() {
  if (!mapReady) return;
  const sel = ["==", ["get", "sel"], 1];
  map.setPaintProperty("gu-fill", "fill-color", state.showCong ? CONG_COLOR : "#2b5cff");
  map.setPaintProperty("gu-fill", "fill-opacity", state.showCong ? 0.4 : ["case", sel, 0.06, 0]);
  map.setPaintProperty("gu-line", "line-color", ["case", sel, "#2b5cff", "#7c8794"]);
  map.setPaintProperty("gu-line", "line-width", ["case", sel, 2.2, 0.7]);
  map.setPaintProperty("gu-line", "line-opacity", ["case", sel, 0.9, 0.45]);
}

function initMap() {
  map = new maplibregl.Map({ container: "map", style: STYLE_URL, center: [126.99, 37.56], zoom: 10.7, attributionControl: { compact: true } });
  map.addControl(new maplibregl.NavigationControl({ showCompass: false }), "top-right");
  const fallback = setTimeout(() => {
    if (!mapReady) map.setStyle({ version: 8, sources: {}, layers: [{ id: "bg", type: "background", paint: { "background-color": "#eef1f4" } }] });
  }, 6000);

  map.on("load", () => {
    clearTimeout(fallback);
    addGuLayers(map, "gu");
    map.addSource("routes", { type: "geojson", data: empty() });
    map.addLayer({ id: "routes-other", type: "line", source: "routes", filter: ["==", ["get", "kind"], "other"],
      layout: { "line-cap": "round" }, paint: { "line-color": "#2b5cff", "line-width": 2, "line-opacity": 0.3 } });
    map.addLayer({ id: "routes-general", type: "line", source: "routes", filter: ["==", ["get", "kind"], "general"],
      paint: { "line-color": "#6b7280", "line-width": 4, "line-opacity": 0.7, "line-dasharray": [1.2, 1.2] } });
    map.addLayer({ id: "routes-access", type: "line", source: "routes", filter: ["==", ["get", "kind"], "access"],
      paint: { "line-color": "#16191d", "line-width": 2, "line-dasharray": [1, 1.5] } });
    map.addLayer({ id: "routes-casing", type: "line", source: "routes", filter: ["==", ["get", "kind"], "sel"],
      layout: { "line-cap": "round", "line-join": "round" }, paint: { "line-color": "#ffffff", "line-width": 9 } });
    map.addLayer({ id: "routes-sel", type: "line", source: "routes", filter: ["==", ["get", "kind"], "sel"],
      layout: { "line-cap": "round", "line-join": "round" }, paint: { "line-color": SPEED_COLOR, "line-width": 6 } });
    map.addSource("centers", { type: "geojson", data: empty() });
    map.addLayer({ id: "centers", type: "circle", source: "centers", paint: {
      "circle-radius": ["case", ["==", ["get", "cand"], 1], 11, 5],
      "circle-color": ["case", ["==", ["get", "sel"], 1], "#16191d", ["==", ["get", "cand"], 1], "#2b5cff", "#b5bcc5"],
      "circle-stroke-color": ["case", ["==", ["get", "jur"], 1], "#e5383b", "#fff"],
      "circle-stroke-width": ["case", ["==", ["get", "jur"], 1], 3.5, 2],
    } });
    map.addLayer({ id: "center-rank", type: "symbol", source: "centers", filter: ["==", ["get", "cand"], 1],
      layout: { "text-field": ["get", "rank"], "text-size": 11, "text-font": ["Open Sans Bold"], "text-allow-overlap": true },
      paint: { "text-color": "#fff" } });

    const el = document.createElement("div");
    el.className = "pin";
    marker = new maplibregl.Marker({ element: el });
    const bel = document.createElement("div");
    bel.className = "bottle";
    bottleMarker = new maplibregl.Marker({ element: bel, anchor: "bottom", offset: [0, -6] });

    map.on("click", (e) => {
      const hit = map.queryRenderedFeatures(e.point, { layers: ["centers"] });
      if (hit.length && hit[0].properties.cand === 1) { select(hit[0].properties.id); return; }
      state.selected = null;
      $("#addr").value = "";
      setAddrMsg("지도에서 선택한 위치", false);
      load(true, { lat: e.lngLat.lat, lon: e.lngLat.lng });
    });
    const pop = new maplibregl.Popup({ closeButton: false, offset: 12 });
    map.on("mouseenter", "centers", (e) => {
      map.getCanvas().style.cursor = "pointer";
      const id = e.features[0].properties.id;
      const x = state.resp && state.resp.candidates.find((c) => c.center_id === id);
      const eta = x && x.route ? ` · 예상 ${etaText(arrivalMin(x))}` : "";
      pop.setLngLat(e.features[0].geometry.coordinates)
        .setHTML(`<b>${id}</b>${x ? (x.rank == null ? `<br>${UNDECIDABLE_TEXT}` : `<br>${x.rank}위 · 확률 ${pct(x.p_ontime)}${eta}`) : "<br>후보 아님"}`)
        .addTo(map);
    });
    map.on("mouseleave", "centers", () => { map.getCanvas().style.cursor = ""; pop.remove(); });

    mapReady = true;
    applyGuStyle();
    if (state.resp) renderMap(true);
  });
}

function renderMap(fit) {
  if (!mapReady || !state.resp) return;
  const { location: loc, candidates } = state.resp;
  marker.setLngLat([loc.lon, loc.lat]).addTo(map);
  map.getSource("gu").setData(guGeojson());

  const rank = new Map(candidates.map((x) => [x.center_id, x.rank]));
  const jurIds = new Set(candidates.filter((x) => x.is_jurisdiction).map((x) => x.center_id));
  map.getSource("centers").setData({
    type: "FeatureCollection",
    features: state.centers.map((c) => ({
      type: "Feature",
      geometry: { type: "Point", coordinates: [c.lon, c.lat] },
      properties: {
        id: c.center_id, cand: rank.has(c.center_id) ? 1 : 0, rank: String(rank.get(c.center_id) || ""),
        sel: c.center_id === state.selected ? 1 : 0, jur: jurIds.has(c.center_id) ? 1 : 0,
      },
    })),
  });

  const feats = [];
  let bottle = null;
  candidates.forEach((x) => {
    const sel = x.center_id === state.selected;
    const rt = x.route;
    if (!rt) { feats.push(line([[x.lon, x.lat], [loc.lon, loc.lat]], { kind: sel ? "general" : "other" })); return; }
    if (!sel) { rt.segments.forEach((s) => feats.push(line(toLngLat(s.geometry), { kind: "other" }))); return; }
    if (rt.detour) feats.push(line(toLngLat(rt.general.geometry), { kind: "general" }));
    rt.segments.forEach((s) => feats.push(line(toLngLat(s.geometry), s.access ? { kind: "access" } : { kind: "sel", r: s.speed_ratio })));
    const b = rt.detour ? rt.general.bottleneck : rt.bottleneck;
    if (b) bottle = { ...b, label: rt.detour ? `${b.road} 정체 → 우회` : `${b.road} 시속 ${Math.round(b.kmh)}km` };
  });
  map.getSource("routes").setData({ type: "FeatureCollection", features: feats });

  if (bottle) {
    bottleMarker.getElement().textContent = bottle.label;
    bottleMarker.setLngLat([bottle.lon, bottle.lat]).addTo(map);
  } else {
    bottleMarker.remove();
  }

  if (fit) {
    const b = new maplibregl.LngLatBounds([loc.lon, loc.lat], [loc.lon, loc.lat]);
    candidates.forEach((x) => b.extend([x.lon, x.lat]));
    map.fitBounds(b, { padding: 90, maxZoom: 13.5, duration: 600 });
  }
}

// ---------- 입력 ----------
function bindInputs() {
  $("#addrList").innerHTML = window.EXAMPLE_PLACES.map((p) => `<option value="${p.name}">${p.addr}</option>`).join("");
  const pick = (r) => {
    $("#addrResults").hidden = true;
    state.selected = null;
    setAddrMsg(r.precise ? r.label : `${r.label} (대략 위치 · 정확한 주소나 지도 클릭 권장)`, false);
    load(true, { lat: r.lat, lon: r.lon });
  };
  const search = async () => {
    const q = $("#addr").value.trim();
    if (!q) return;
    setAddrMsg("검색 중…", false);
    let list = [];
    try { list = await Api.geocode(q); } catch (e) { setAddrMsg(e.message, true); return; }
    if (!list.length) { setAddrMsg("주소를 찾을 수 없습니다. 장소 이름이나 도로명 주소로 다시 입력하세요", true); return; }
    if (list.length === 1) { pick(list[0]); return; }
    setAddrMsg(`검색 결과 ${list.length}곳 · 위치를 고르세요`, false);
    const box = $("#addrResults");
    box.innerHTML = list.map((r, i) => `<button data-i="${i}">${r.label}${r.precise ? "" : " <em>대략</em>"}</button>`).join("");
    box.hidden = false;
    box.querySelectorAll("button").forEach((b) => b.addEventListener("click", () => pick(list[+b.dataset.i])));
  };
  $("#addrBtn").addEventListener("click", search);
  $("#addr").addEventListener("keydown", (e) => { if (e.key === "Enter") search(); });
  $("#showCong").addEventListener("change", (e) => { state.showCong = e.target.checked; applyGuStyle(); });

  // 신고 접수 시각 = 현재 시각. 시(時)가 바뀌면 직전 완결 시간이 바뀌므로 다시 요청
  const clock = () => {
    const now = new Date();
    if (!Api.isMock) {
      if (state.resp && state.resp.timestamp) {
        const lv = state.resp.live && state.resp.live.mode === "live";
        $("#tsText").textContent = new Date(state.resp.timestamp).toLocaleString("ko-KR", { dateStyle: "medium", timeStyle: "medium" }) + (lv ? " (현재 시각)" : " (서버 재생 시각)");
      }
      return;
    }
    $("#tsText").textContent = now.toLocaleString("ko-KR", { dateStyle: "medium", timeStyle: "medium" });
    if (now.getHours() !== state.hour) { state.hour = now.getHours(); load(false); }
  };
  clock();
  setInterval(clock, 1000);

  if (!Api.isMock) {
    setModeUi("replay");
    Api.health().then((h) => setModeUi(h.mode)).catch(() => {});
  }
  if (Api.isMock) {
    $("#scenario").hidden = false;
    $("#liveOn").addEventListener("change", (e) => { MockApi.options.liveOff = !e.target.checked; load(false); refreshStatus(); });
    $("#rain").addEventListener("change", (e) => { MockApi.options.rainMm = +e.target.value; load(false); });
  }

  document.querySelectorAll(".tabs button").forEach((b) => b.addEventListener("click", () => {
    document.querySelectorAll(".tabs button").forEach((x) => x.classList.toggle("active", x === b));
    document.querySelectorAll(".tab").forEach((t) => t.classList.toggle("active", t.id === `tab-${b.dataset.tab}`));
    if (b.dataset.tab === "ops") initOps();
    if (b.dataset.tab === "compare" && map) map.resize();
  }));
}

// ---------- 운영 대시보드 ----------
let opsReady = false, thrChart, sggChart, map2;

async function refreshStatus() {
  const [h, s] = await Promise.all([Api.health(), Api.streamStatus()]);
  state.guCong = s.gu_cong_idx;
  if (mapReady) map.getSource("gu").setData(guGeojson());
  if (!opsReady) return;

  $("#kThr").textContent = s.throughput_eps;
  $("#kLat").textContent = s.latency_p95_s == null ? "-" : s.latency_p95_s.toFixed(1);
  $("#kLag").textContent = s.backlog_batches;
  $("#kDiff").textContent = s.batch_stream_mismatch ?? "-";
  $("#kApi").textContent = h.status === "ok" ? "정상" : "부분 저하";
  $("#kApi").className = h.status === "ok" ? "ok" : "ng";
  $("#opsUpdated").textContent = new Date(s.updated_at).toLocaleTimeString("ko-KR");

  const ok = (v) => (["ok", "replay", "live", "running", "checkpoint_ok", "server_done"].includes(v) || v === true ? "ok" : "ng");
  const feedText = (v) => ({ replay: "과거 재생", live: "수신 중", waiting: "수집 대기", no_key: "키 없음 · 평소값", down: "수신 없음 · 평소값" }[v] || v);
  const links = h.traffic_links_total ? ` · 대표 링크 ${h.traffic_links_ok ?? 0}/${h.traffic_links_total}` : "";
  const streamText = (v) => ({ running: "실행 중", checkpoint_ok: "체크포인트 정상", server_done: "서버 7일 재생 완료", stopped: "웹 연결 없음" }[v] || v);
  const rows = [
    ["TOPIS 도로 속도", ok(h.live_traffic), feedText(h.live_traffic) + (h.live_traffic === "live" ? links : "")],
    ["기상청 초단기실황", ok(h.live_weather), feedText(h.live_weather)],
    ["기록 재생기", ok(s.replayer), streamText(s.replayer)],
    ["Structured Streaming", ok(s.streaming), streamText(s.streaming)],
    [`모델 ${h.model} + 보정기`, ok(h.calibrator_loaded), h.calibrator_loaded ? "로드됨" : "없음"],
    ["도로망 그래프", ok(h.road_graph_loaded), h.road_graph_loaded ? "로드됨" : "없음"],
  ];
  $("#statusTbl").innerHTML = rows.map(([n, c, t]) => `<tr><td><i class="sdot ${c}"></i>${n}</td><td>${t}</td></tr>`).join("");

  const hist = s.throughput_history;
  const hl = s.history_labels || [];
  thrChart.data.labels = hl.length === hist.length ? hl : hist.map((_, i) => (i % 10 === 0 ? `-${hist.length - i}분` : ""));
  thrChart.options.scales.y.title.text = hl.length ? "30분 구간 처리 행" : "이벤트/초";
  $("#thrSub").textContent = s.source || "Structured Streaming · 1분 단위";
  thrChart.data.datasets[0].data = hist;
  thrChart.update("none");

  const known = Object.entries(s.gu_calls_60).filter((e) => e[1] != null);
  $("#sggSub").textContent = known.length ? "상위 10개 구" : "실시간 신고 자료 없음(공개 API 없음) · 표시 안 함";
  const top = known.sort((a, b) => b[1] - a[1]).slice(0, 10);
  sggChart.data.labels = top.map((t) => t[0]);
  sggChart.data.datasets[0].data = top.map((t) => t[1]);
  sggChart.update("none");

  if (map2 && map2.getSource("gu2")) map2.getSource("gu2").setData(guGeojson());
}

function initOps() {
  if (opsReady) { map2.resize(); return; }
  opsReady = true;
  Chart.defaults.font.family = "Pretendard, sans-serif";
  Chart.defaults.font.size = 11;
  Chart.defaults.color = "#7a828c";

  thrChart = new Chart($("#cThr"), {
    type: "line",
    data: { labels: [], datasets: [{ data: [], borderColor: "#2b5cff", backgroundColor: "rgba(43,92,255,.08)", fill: true, tension: 0.35, pointRadius: 0, borderWidth: 2 }] },
    options: { maintainAspectRatio: false, animation: false, plugins: { legend: { display: false } },
      scales: { x: { grid: { display: false }, ticks: { maxTicksLimit: 8, maxRotation: 0 } }, y: { grid: { color: "#eef0f2" }, title: { display: true, text: "이벤트/초" } } } },
  });
  sggChart = new Chart($("#cSgg"), {
    type: "bar",
    data: { labels: [], datasets: [{ data: [], backgroundColor: "#2b5cff", borderRadius: 4, barThickness: 12 }] },
    options: { indexAxis: "y", maintainAspectRatio: false, animation: false, plugins: { legend: { display: false } },
      scales: { x: { grid: { color: "#eef0f2" }, title: { display: true, text: "건" } }, y: { grid: { display: false } } } },
  });
  map2 = new maplibregl.Map({ container: "map2", style: STYLE_URL, center: [126.99, 37.56], zoom: 9.6, interactive: false, attributionControl: false });
  map2.on("load", () => {
    addGuLayers(map2, "gu2");
    map2.setPaintProperty("gu2-fill", "fill-opacity", 0.6);
    map2.setPaintProperty("gu2-line", "line-color", "#ffffff");
    map2.setPaintProperty("gu2-line", "line-width", 1);
  });
  refreshStatus();
}

// ---------- 시작 ----------
bindInputs();
initMap();
Api.centers().then((c) => { state.centers = c; renderMap(false); });
refreshStatus();
setInterval(refreshStatus, 5000);
load(true);
