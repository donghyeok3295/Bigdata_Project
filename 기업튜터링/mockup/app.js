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
  summary: null, // model_summary.json (모델 탭·요인 근거). 못 읽으면 null
  guOpen: null, // 신고 구 단위 "관내 센터 출동 중 기록 수" 입력(null이면 서버 기본값: replay 재생값, live 평소값)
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
  hour: "신고 시각(시)",
  dow: "요일(0=월)",
  month: "월",
  is_holiday: "공휴일",
  sgg_dspt_60: "구 직전 60분 출동",
  cong_missing: "정체 자료 없음",
};
const HIDDEN_FACTORS = ["center_id", "sgg"]; // 기준값이 최빈 센터·구라 오해를 사므로 화면에서만 숨김(API는 유지, D-039)
const BASIC_FACTORS = ["hour", "dow", "month", "is_holiday", "out_of_jur"];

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

const MINUS = "\u2212";
const dx = (v) => (v == null ? "-" : `${v < 0 ? MINUS : v > 0 ? "+" : ""}${Math.abs(v * 1e4).toFixed(1)}`); // ΔBrier ×10⁻⁴
const b4 = (v) => (v == null ? "-" : v.toFixed(4));
const ci = (e) => `${dx(e.d)} (${dx(e.lo)}, ${dx(e.hi)})`;
const pct1 = (p) => (p == null ? "-" : `${(p * 100).toFixed(1)}%`);
const NO_SUMMARY = "모델 요약 파일을 읽지 못했습니다";
const isLive = (live) => live && live.mode === "live";

function loadSummary() {
  return fetch("model_summary.json", { cache: "no-cache" })
    .then((r) => (r.ok ? r.json() : Promise.reject(new Error(r.status))))
    .then((j) => { state.summary = j; })
    .catch(() => { state.summary = null; });
}

// ---------- 요청 ----------
// query를 주면 그 위치로, 안 주면 마지막으로 성공한 위치로 다시 요청한다
async function load(fit, query = state.query) {
  const id = ++state.reqId;
  $("#summary").textContent = "계산 중…";
  try {
    if (query !== state.query) state.guOpen = null;
    const body = { ...query, timestamp: null };
    if (state.guOpen != null) body.gu_open_ctr = state.guOpen;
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
  const congSrc = live ? "실시간 TOPIS API · 대표 링크 500개 · 직전 완결 시간" : "2024 기록 재생 · 직전 완결 시간";
  $("#congMapSub").textContent = congSrc;
  $("#sggSub").textContent = `모델 입력 cong_idx · ${congSrc}`;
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
  $("#congSrc").textContent = congSrcText(live);
  $("#rainSrc").textContent = isLive(live)
    ? "기상청 초단기실황 API · 직전 완결 3시간"
    : live.mode === "replay" ? "ASOS 108 기록(2024) 재생 · 직전 완결 3시간 블록" : "ASOS 108 · 직전 완결 3시간 블록";
  $("#rainV").textContent = live.rain_3h_mm == null ? "결측 (평소값)" : `${live.rain_3h_mm.toFixed(1)} mm`;
  renderGuOpen(live);
  const warn = state.resp.warnings;
  $("#liveWarn").hidden = !warn.length;
  $("#liveWarn").innerHTML = warn.join("<br>");
}

function congSrcText(live) {
  if (live.source === "fallback") return "평소값 사용 (실시간 수신 없음)";
  if (isLive(live)) return `TOPIS 실시간 도로 속도 API · 구별 대표 링크 500개 · ${live.speed_hour} 완결 시간`;
  if (live.mode === "replay") return `TOPIS 도로 속도 기록(2024) 재생 · ${live.speed_hour} 완결 시간`;
  return `TOPIS 도로 속도 · ${live.speed_hour} 완결 시간`;
}
const GU_OPEN_SRC = {
  request: "상황실 입력값 사용 중",
  replay: "재생 기록 기준 (시각 t 직전까지의 출동·복귀 기록)",
  typical: "실시간 119 출동 자료는 공개되지 않아 학습 기간 평소값(같은 구·요일유형·시간대) 사용 · 상황실 입력으로 바꿀 수 있음",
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
  const routeOff = notUsed(state.resp, ["route_eta_min"]);
  const basis = routeOff
    ? `<br><small>확률은 출동 거리·시간대·관외 출동·출동 부하·정체 지수·강수로 계산합니다. 지도의 경로와 주행 시간은 길 설명용이며 <b>확률에 들어가지 않습니다</b></small>`
    : `<br><small>경로 주행 시간은 설명용입니다</small>`;
  $("#summary").innerHTML = known.length
    ? `후보 ${c.length}곳 · 순위는 <b>8분 내 도착 확률</b>로만 정합니다 <small>(같은 확률이면 도로 거리순)</small>${basis}`
    : `후보 ${c.length}곳 · 경로 정보 없음`;

  // 관할 센터가 있으면 관할 vs 1위, 없으면 가장 가까운 센터 vs 1위를 비교한다
  const top = c[0];
  const jur = c.find((x) => x.is_jurisdiction);
  const base = jur || c.find((x) => x.center_id === state.resp.nearest_center_id);
  if (!base || base === top || base.p_ontime == null || top.p_ontime == null) { $("#why").hidden = true; return; }
  // 이유는 모델 입력값으로만 쓴다. 경로 정보는 모델이 경로 피처를 쓸 때만 이유가 된다
  const reasons = [];
  if (base.dist_km > top.dist_km) reasons.push(`출동 거리가 더 멂 (${base.dist_km}km vs 1위 ${top.dist_km}km)`);
  if (base.out_of_jur && !top.out_of_jur) reasons.push("신고 구 밖 센터 (관외 출동)");
  if (!notUsed(state.resp, ["route_eta_min"])) {
    if (base.route_eta_min > top.route_eta_min + 0.3) reasons.push(`역추적 경로 예상 시간이 더 김 (${base.route_eta_min.toFixed(1)}분 vs ${top.route_eta_min.toFixed(1)}분)`);
    const b = base.route && base.route.bottleneck;
    if (b) reasons.push(`경로상 ${b.road} 정체 (시속 ${Math.round(b.kmh)}km, +${mmss(b.delay_min)})`);
  }
  if (!reasons.length) reasons.push("여러 요인의 작은 차이가 합쳐진 결과");
  const who = jur ? `관할 ${base.center_id}` : `가장 가까운 ${base.center_id}`;
  $("#why").hidden = false;
  $("#why").innerHTML = `<b>${who}가 ${base.rank}위인 이유</b>
    <ul>${reasons.map((t) => `<li>${t}</li>`).join("")}</ul>
    <span class="why-note">순위는 확률로만 정하며(같은 확률이면 도로 거리순), 실제 출동 결정은 상황실이 합니다</span>`;
}

// 센터 60분 출동·복귀 전 출동은 입력받지 않고 태그로만 보인다(재생 이벤트 또는 평소값). 센터 단위 값은 모델 반응이 작고 단조롭지 않아 입력으로 두면 오해를 산다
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
    ? `<div class="eta ref" title="출동 전 예상 + 이동 예상. 이상적인 도로 주행 기준이라 실제보다 짧게 나오며 확률에 반영되지 않음"><b>${etaText(arr)}</b><span>참고 경로 시간<br>확률 미반영</span></div>`
    : `<div class="eta"><b>-</b><span>경로 없음</span></div>`;
  const tags = [
    x.is_jurisdiction ? `<span class="tag jur">관할 센터</span>` : "",
    `<span class="tag ${riskCls[x.risk_level]}">${x.risk_level}</span>`,
    `<span class="tag">거리 ${x.dist_km}km</span>`,
    `<span class="tag">60분 출동 ${x.center_dspt_60}건</span>`,
    !Api.isMock && x.open_dspt_at_t != null ? `<span class="tag" title="출동했지만 아직 복귀하지 않은 기록 수">복귀 전 출동 ${x.open_dspt_at_t}건</span>` : "",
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
  const actHint = Api.isMock ? "" : `<p class="sec-note">60분 출동은 신고 직전 60분 동안 그 센터의 출동 수, 복귀 전 출동은 출동했지만 아직 복귀하지 않은 기록 수(신고 시각 기준)</p>`;
  $("#cards").innerHTML = `${actNote}${openNote}${actHint}${head}<div class="sec"><b>후보 · 8분 내 도착 확률순</b></div>${c.map(cardHtml).join("")}`;
  document.querySelectorAll(".ccard").forEach((el) => el.addEventListener("click", () => select(el.dataset.id)));
}

function select(id) {
  state.selected = id;
  renderCards();
  renderDetail();
  renderMap(false);
}

function renderDetail() {
  closeFollow();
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
          <span>경로 주행 시간</span>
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

  const facs = x.top_factors.filter((f) => !HIDDEN_FACTORS.includes(f.feature));
  const max = Math.max(5, ...facs.map((f) => Math.abs(f.contribution_pp)));
  const rows = facs.map((f) => {
    const w = (Math.abs(f.contribution_pp) / max) * 50;
    const pos = f.contribution_pp >= 0;
    const base = f.baseline == null ? "" : ` · 기준 ${fmtVal(f.baseline)}`;
    return `
      <div class="factor">
        <div class="fn">${FEATURE_LABEL[f.feature] || f.feature}<small>지금 ${fmtVal(f.value)}${base}</small></div>
        <div class="ftrack"><i style="${pos ? "left:50%" : "right:50%"};width:${w}%;background:${pos ? "var(--good)" : "var(--bad)"}"></i></div>
        <div class="fv" style="color:${pos ? "var(--good)" : "var(--bad)"}">${pos ? "+" : ""}${f.contribution_pp.toFixed(1)}%p</div>
      </div>`;
  }).join("");
  const evRows = facs.map((f) => {
    const ev = evidenceText(f.feature);
    return ev ? `<li><b>${FEATURE_LABEL[f.feature] || f.feature}</b> ${ev}</li>` : "";
  }).join("");
  const evNote = state.summary
    ? `<p class="fnote">ΔBrier ×10⁻⁴, 음수면 예측 오차 감소 · ΔBrier는 2025 시험(연 1회 보정, 일 블록 부트스트랩 95%) · 센터 수는 2024 보정 구간(2~12월)</p>`
    : `<p class="fnote">${NO_SUMMARY}</p>`;

  $("#detail").innerHTML = `
    <h3>${x.rank == null ? UNDECIDABLE_TEXT : `${x.rank}위`} ${x.center_id}</h3>
    ${processHtml(x)}
    <h4>확률 주요 요인 <small>평소 값 대비 · 원인 효과 아님</small></h4>
    ${rows}
    <details class="evd"><summary>근거와 계산 방법 보기</summary>
      <p class="fnote">각 요인은 "이 값 하나만 학습 기간(2019–2022)의 중앙값·최빈값으로 바꾸면 확률이 얼마나 달라지는가"를 계산한 값입니다. 요인을 더해도 전체 확률이 되지 않으며, 원인 효과가 아니라 모델(${state.resp.model})의 반응입니다. 서로 얽힌 값(구 신고·출동 수 등)을 하나만 바꾸면 실제로는 드문 조합이 될 수 있습니다. 센터·구 자체의 차이도 확률에 들어가지만, 기준값(최빈 센터·구)이 임의라 표시하지 않습니다.</p>
      ${evRows ? `<ul class="evl">${evRows}</ul>` : ""}
      ${evNote}
    </details>
    <p class="hint">확률은 과거 기록으로 학습·보정된 모델 결과이며, 재생 시각의 값은 정확도나 검증 결과가 아닙니다.</p>
    <h4>참고 경로 <small>길 설명용 · 확률에 반영되지 않음</small></h4>
    ${etaHtml}`;
  bindFollow(x);
}

function fmtVal(v) {
  if (v == null) return "-";
  if (typeof v === "number") return Number.isInteger(v) ? String(v) : String(+v.toFixed(2));
  return String(v);
}

// 요인별 근거: model_summary.json의 수치만 쓴다. 파일이 없으면 빈 문자열
function evidenceText(feat) {
  const sm = state.summary;
  if (!sm) return "";
  if (BASIC_FACTORS.includes(feat)) return "기본 입력(G0). 단계 비교 대상이 아니라 따로 낸 수치가 없습니다";
  const e = sm.factor_evidence && sm.factor_evidence[feat];
  if (!e) return "";
  if (feat === "dist_km") return `거리를 넣은 G0(D+) Brier ${b4(e.g0_dplus_brier)} · 뺀 G0(D−) ${b4(e.g0_dminus_brier)} (2025 시험) · 학습 거리는 대원 기재 정수 km(사후 기록 가능), 시스템은 도로 거리로 대신`;
  const zero = e.lo <= 0 && e.hi >= 0 ? " · 차이 확인 안 됨" : "";
  const n = sm.center_effect && sm.center_effect.pairs[0] ? sm.center_effect.pairs[0].n_centers : "-";
  const t = {
    gu_open_ctr: `2025 시험에서 이 변수를 더한 G5g는 G5보다 Brier ${ci(e)} · 2024 보정 구간 센터 ${n}곳 중 ${e.improved}곳 유의 개선, ${e.worsened}곳 악화(FDR 5%)`,
    open_dspt_at_t: `G5${MINUS}G4 ${ci(e)} (2025 시험) · 2024 보정 구간 센터별 개선 ${e.improved} · 악화 ${e.worsened}곳`,
    center_dspt_60: `G2b${MINUS}G2a ${ci(e)} (2025 시험): 더해도 예측이 나아지지 않음 · 2024 보정 구간 센터별 개선 ${e.improved} · 악화 ${e.worsened}곳으로 갈림`,
    sgg_calls_60: `구 활동량을 더한 G2a${MINUS}G1 ${ci(e)} (2025 시험)`,
    sgg_dspt_60: `구 활동량을 더한 G2a${MINUS}G1 ${ci(e)} (2025 시험)`,
    city_calls_60: `서울 활동량을 더한 G1${MINUS}R ${ci(e)} (2025 시험)`,
    rain_3h_mm: `강수를 더한 R${MINUS}G0 ${ci(e)} (2025 시험)`,
    cong_idx: `정체 지수를 더한 G3${MINUS}G1 ${ci(e)} (2025 시험)`,
    cong_missing: `정체 지수를 더한 G3${MINUS}G1 ${ci(e)} (2025 시험)`,
  }[feat];
  return t ? t + zero : "";
}

// 이 확률이 나온 과정: 입력 → LightGBM 점수 → 등위 회귀 보정 → 확률
function sourceBrief(live) {
  if (isLive(live)) return `교통: TOPIS 실시간 API · 기상: 기상청 초단기실황 API · 출동 부하: ${live.gu_open_source === "request" ? "상황실 입력값" : "평소값"}`;
  if (live.mode === "replay") return "교통·기상·출동: 2024 기록 재생";
  return "";
}
function processHtml(x) {
  if (x.p_ontime == null) return "";
  const { live } = state.resp;
  const sm = state.summary;
  const f = (name) => (x.top_factors.find((t) => t.feature === name) || {}).value;
  const hour = f("hour") != null ? f("hour") : state.resp.timestamp ? +state.resp.timestamp.slice(11, 13) : null;
  const parts = [
    x.dist_km != null ? `거리 ${x.dist_km}km` : "",
    hour != null ? `${hour}시` : "",
    x.out_of_jur != null ? (x.out_of_jur ? "관할 밖" : "관할 안") : "",
    live.gu_open_ctr != null ? `구 출동 중 ${fmtVal(live.gu_open_ctr)}건` : "",
    live.cong_idx != null ? `정체 ${live.cong_idx.toFixed(2)}` : "",
    live.rain_3h_mm != null ? `강수 ${live.rain_3h_mm.toFixed(1)}mm` : "",
  ].filter(Boolean).map((t) => t.replace(/ /g, "\u00a0")).join(" · ");
  const brief = sourceBrief(live).split(" · ").map((t) => t.replace(/ /g, "\u00a0")).join(" · ");
  const cal = sm && sm.service.calibration;
  const calTip = cal
    ? `${cal.fit_from}부터 2024년 말까지 ${cal.n.toLocaleString("ko-KR")}건의 실제 도착 비율에 맞춤 · 연 1회 · 점수 순서는 뒤집히지 않음(같은 확률로 묶일 수 있음)`
    : NO_SUMMARY;
  const raw = x.p_ontime_raw;
  return `
    <h4>이 확률이 나온 과정</h4>
    <div class="pflow">
      <div class="pnode"><em>① 신고 순간 정보</em><span>${parts}</span>${brief ? `<small>${brief}</small>` : ""}</div>
      <div class="pnode"><em>② 모델 점수 ${raw == null ? "" : raw.toFixed(2)}</em><span>${raw == null ? "보정 전 점수 없음" : "LightGBM · 보정 전이라 확률 아님"}</span></div>
      <div class="pnode" title="${calTip}"><em>③ 보정</em><span>2024년 실제 도착 비율에 맞춤</span></div>
      <div class="pnode last"><em>④ 확률 ${pct(x.p_ontime)}</em><span>순위는 이 값으로만</span></div>
    </div>
    ${raw == null ? "" : `<div class="followbar"><button type="button" class="fbtn" id="followBtn">▶ 한 건 따라가기 (크게 보기)</button></div>`}`;
}

// ---------- 한 건 따라가기 (가운데 큰 창, 한 번에 한 단계) ----------
const FOLLOW_STEP_MS = 3200;
const follow = { timers: [], raf: 0, chart: null, running: false, step: 0, x: null };

function stopFollow() {
  follow.timers.forEach(clearTimeout);
  follow.timers = [];
  cancelAnimationFrame(follow.raf);
  if (follow.chart) { follow.chart.destroy(); follow.chart = null; }
  follow.running = false;
}

function closeFollow() {
  stopFollow();
  const ov = $("#fov");
  if (ov) ov.hidden = true;
}

// 요인을 쉬운 말로: 값이 들어간 한 구절
function plainFactor(f) {
  const v = f.value;
  const t = {
    dist_km: `출동 거리 ${fmtVal(v)}km`,
    out_of_jur: v ? "관할 밖 출동" : "관할 안 출동",
    gu_open_ctr: `구 전체 출동 중 ${fmtVal(v)}건`,
    open_dspt_at_t: `센터 복귀 전 출동 ${fmtVal(v)}건`,
    center_dspt_60: `센터 직전 60분 출동 ${fmtVal(v)}건`,
    sgg_calls_60: `구 직전 60분 신고 ${fmtVal(v)}건`,
    sgg_dspt_60: `구 직전 60분 출동 ${fmtVal(v)}건`,
    city_calls_60: `서울 직전 60분 신고 ${fmtVal(v)}건`,
    cong_idx: `교통 정체 지수 ${fmtVal(v)}`,
    cong_missing: "정체 자료 없음",
    rain_3h_mm: `강수 ${fmtVal(v)}mm`,
    hour: `${fmtVal(v)}시 신고`,
    dow: `요일(${fmtVal(v)})`,
    month: `${fmtVal(v)}월`,
    is_holiday: v ? "공휴일" : "평일",
  }[f.feature];
  return t || FEATURE_LABEL[f.feature] || f.feature;
}

function followInputs(x) {
  const { live } = state.resp;
  const sm = state.summary;
  const f = (name) => (x.top_factors.find((t) => t.feature === name) || {}).value;
  const hour = f("hour") != null ? f("hour") : state.resp.timestamp ? +state.resp.timestamp.slice(11, 13) : null;
  const chips = [
    x.dist_km != null ? `거리 ${x.dist_km}km` : "",
    hour != null ? `${hour}시` : "",
    x.out_of_jur != null ? (x.out_of_jur ? "관할 밖" : "관할 안") : "",
    live && live.gu_open_ctr != null ? `구 출동 중 ${fmtVal(live.gu_open_ctr)}건` : "",
    live && live.cong_idx != null ? `정체 ${live.cong_idx.toFixed(2)}` : "",
    live && live.rain_3h_mm != null ? `강수 ${live.rain_3h_mm.toFixed(1)}mm` : "",
  ].filter(Boolean);
  const n = sm && sm.service && Array.isArray(sm.service.features) ? sm.service.features.length : 17;
  if (n > chips.length) chips.push(`외 ${n - chips.length}개`);
  return chips;
}

function followCurve() {
  const sm = state.summary;
  const c = sm && sm.service && sm.service.calibration && sm.service.calibration.curve;
  if (!c || !Array.isArray(c.x) || c.x.length < 2 || c.x.length !== c.y.length) return null;
  return c.x.map((v, i) => ({ x: 1 - v, y: 1 - c.y[i] })).sort((a, b) => a.x - b.x);
}

function ensureOverlay() {
  let ov = $("#fov");
  if (ov) return ov;
  ov = document.createElement("div");
  ov.id = "fov";
  ov.className = "fov";
  ov.hidden = true;
  ov.innerHTML = `
    <div class="fbox" role="dialog" aria-label="한 건 따라가기">
      <div class="fhd"><b id="fovTitle"></b><button type="button" class="fx" id="fovClose" aria-label="닫기">×</button></div>
      <div class="fbody" id="fovBody"></div>
      <div class="fft"><div class="fdots" id="fovDots"></div><div class="fbtns" id="fovBtns"></div></div>
    </div>`;
  document.body.appendChild(ov);
  ov.addEventListener("click", (e) => { if (e.target === ov) closeFollow(); });
  $("#fovClose").addEventListener("click", closeFollow);
  document.addEventListener("keydown", (e) => { if (e.key === "Escape" && !ov.hidden) closeFollow(); });
  return ov;
}

const FOLLOW_TITLES = ["신고 순간의 정보", "학습된 모델", "실제 도착 비율에 맞춤", "8분 안에 도착할 확률", "왜 이 확률인가"];

function playFollow(x, start = 0, auto = true) {
  stopFollow();
  follow.x = x;
  const ov = ensureOverlay();
  const body = $("#fovBody");
  const sm = state.summary;
  const nTrees = sm && sm.service ? sm.service.n_trees : null;
  const raw = x.p_ontime_raw;
  const reduce = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  const curve = typeof Chart === "undefined" ? null : followCurve();
  const later = (ms, fn) => follow.timers.push(setTimeout(fn, ms));
  const tween = (ms, fn) => {
    if (reduce) { fn(1); return; }
    const t0 = performance.now();
    const tick = (now) => {
      const p = Math.min(1, (now - t0) / ms);
      fn(p);
      if (p < 1) follow.raf = requestAnimationFrame(tick);
    };
    follow.raf = requestAnimationFrame(tick);
  };
  const steps = [0, 1, 2, 3, 4].filter((i) => i !== 1 || nTrees);

  ov.hidden = false;
  $("#fovTitle").textContent = `한 건 따라가기 · ${x.center_id}`;
  $("#fovDots").innerHTML = steps.map((i, k) => `<button type="button" data-k="${k}"><i></i>${FOLLOW_TITLES[i]}</button>`).join("");
  $("#fovDots").querySelectorAll("button").forEach((b) => b.addEventListener("click", () => playFollow(x, +b.dataset.k, false)));

  const show = (k) => {
    cancelAnimationFrame(follow.raf);
    if (follow.chart) { follow.chart.destroy(); follow.chart = null; }
    follow.step = k;
    $("#fovDots").querySelectorAll("button").forEach((b, j) => { b.classList.toggle("on", j === k); b.classList.toggle("done", j < k); });
    const i = steps[k];
    const head = `<div class="fno">${k + 1} / ${steps.length}</div><h2>${FOLLOW_TITLES[i]}</h2>`;
    if (i === 0) {
      const src = sourceBrief(state.resp.live);
      body.innerHTML = `${head}<div class="fchips"></div><p class="fsub">신고 시각 이전에 알 수 있는 값만 씁니다${src ? ` · ${src}` : ""}</p>`;
      const box = body.querySelector(".fchips");
      followInputs(x).forEach((c, j) => later(reduce ? 0 : j * 300, () => { const s = document.createElement("span"); s.textContent = c; box.appendChild(s); }));
    } else if (i === 1) {
      body.innerHTML = `${head}<div class="fgrid">${"<i></i>".repeat(nTrees)}</div>
        <p class="fsub">결정 나무 ${nTrees}개가 각자 점수를 내고 더합니다</p>
        <div class="fbig2" hidden>점수 ${raw.toFixed(2)}<small>보정 전 점수 · 아직 확률이 아님</small></div>`;
      const cells = [...body.querySelectorAll(".fgrid i")];
      tween(1600, (p) => cells.forEach((c, j) => c.classList.toggle("f", j < Math.round(p * cells.length))));
      later(reduce ? 0 : 1800, () => { body.querySelector(".fbig2").hidden = false; });
    } else if (i === 2) {
      body.innerHTML = `${head}${curve ? `<div class="fchart"><canvas></canvas></div>` : ""}
        <div class="fbig2">${raw.toFixed(2)} → ${pct(x.p_ontime)}<small>2024년 실제 도착 비율에 맞춰 점수를 확률로 바꿉니다</small></div>`;
      if (curve) {
        follow.chart = new Chart(body.querySelector("canvas"), {
          type: "scatter",
          data: { datasets: [
            { data: curve, showLine: true, pointRadius: 0, borderColor: "#2b5cff", borderWidth: 3, order: 2 },
            { data: [{ x: 0, y: 0 }, { x: 1, y: 1 }], showLine: true, pointRadius: 0, borderColor: "#c3c9d0", borderDash: [6, 5], borderWidth: 1.5, order: 3 },
            { data: [{ x: raw, y: raw }], pointRadius: 9, backgroundColor: "#e5383b", borderColor: "#fff", borderWidth: 3, order: 1 },
          ] },
          options: { animation: false, maintainAspectRatio: false, plugins: { legend: { display: false }, tooltip: { enabled: false } },
            scales: {
              x: { min: 0, max: 1, title: { display: true, text: "보정 전 점수", font: { size: 14 } }, ticks: { maxTicksLimit: 6, font: { size: 13 } } },
              y: { min: 0, max: 1, title: { display: true, text: "8분 안에 도착할 확률", font: { size: 14 } }, ticks: { callback: (v) => pct(v), maxTicksLimit: 6, font: { size: 13 } } },
            } },
        });
        later(reduce ? 0 : 600, () => tween(1600, (p) => {
          if (!follow.chart) return;
          follow.chart.data.datasets[2].data = [{ x: raw, y: raw + (x.p_ontime - raw) * p }];
          follow.chart.update("none");
        }));
      }
    } else if (i === 3) {
      const n = state.resp.candidates.length;
      body.innerHTML = `${head}<div class="fhuge">${pct(x.p_ontime)}</div>
        <p class="fsub">${x.rank != null ? `후보 ${n}곳 중 ${x.rank}위 · ` : ""}순위는 이 확률로만 정합니다</p>`;
    } else {
      const facs = x.top_factors.filter((f) => !HIDDEN_FACTORS.includes(f.feature))
        .sort((a, b) => Math.abs(b.contribution_pp) - Math.abs(a.contribution_pp)).slice(0, 4);
      const max = Math.max(5, ...facs.map((f) => Math.abs(f.contribution_pp)));
      body.innerHTML = `${head}<div class="fwhy">${facs.map((f) => {
        const up = f.contribution_pp >= 0;
        return `<div class="fw ${up ? "up" : "dn"}"><b>${plainFactor(f)}</b>
          <div class="fwt"><i data-w="${(Math.abs(f.contribution_pp) / max) * 100}"></i></div>
          <em>${up ? "▲" : "▼"} ${up ? "+" : MINUS}${Math.abs(f.contribution_pp).toFixed(1)}%p</em></div>`;
      }).join("")}</div>
        <p class="fsub">평소 값(학습 기간 기준값)과 비교한 모델의 반응이며, 원인 효과는 아닙니다</p>`;
      [...body.querySelectorAll(".fwt i")].forEach((el, j) => later(reduce ? 0 : 250 + j * 450, () => { el.style.width = `${el.dataset.w}%`; }));
    }
    const last = k === steps.length - 1;
    $("#fovBtns").innerHTML = last
      ? `<button type="button" id="fovAgain">↻ 다시 보기</button><button type="button" id="fovEnd">닫기</button>`
      : `<button type="button" id="fovNext">다음 ›</button>`;
    if (last) {
      $("#fovAgain").addEventListener("click", () => playFollow(x, 0, true));
      $("#fovEnd").addEventListener("click", closeFollow);
    } else {
      $("#fovNext").addEventListener("click", () => { stopFollow(); playFollow(x, k + 1, false); });
      if (auto) later(FOLLOW_STEP_MS, () => show(k + 1));
    }
  };
  follow.running = true;
  show(Math.min(start, steps.length - 1));
}

function bindFollow(x) {
  const btn = $("#followBtn");
  if (btn) btn.addEventListener("click", () => playFollow(x));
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
    if (b.dataset.tab === "model") initModel();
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

  const worst = Object.entries(s.gu_cong_idx || {}).filter((e) => e[1] != null).sort((p, q) => p[1] - q[1]).slice(0, 10);
  sggChart.data.labels = worst.map((t) => t[0]);
  sggChart.data.datasets[0].data = worst.map((t) => +t[1].toFixed(2));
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
    data: { labels: [], datasets: [{ data: [], backgroundColor: "#e5383b", borderRadius: 4, barThickness: 12 }] },
    options: { indexAxis: "y", maintainAspectRatio: false, animation: false, plugins: { legend: { display: false } },
      scales: { x: { grid: { color: "#eef0f2" }, beginAtZero: false, suggestedMin: 0.6, suggestedMax: 1.05, title: { display: true, text: "정체 지수(1 = 평소, 작을수록 느림)" } }, y: { grid: { display: false } } } },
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

// ---------- 모델 탭 ----------
let modelReady = false, recalChart;

async function initModel() {
  if (modelReady) return;
  if (!state.summary) await loadSummary();
  if (!state.summary) { $("#modelBody").innerHTML = `<p class="hint">${NO_SUMMARY}</p>`; return; }
  modelReady = true;
  renderModel(state.summary);
}

function flowSection(s) {
  const c = s.service.calibration;
  const n = c.n.toLocaleString("ko-KR");
  return `
    <div class="mcard">
      <h3>1. 모델이 하는 일</h3>
      <p class="mhead">신고 순간에 알 수 있는 정보만으로, 이 센터가 8분 안에 도착할 확률을 냅니다</p>
      <div class="pflow">
        <div class="pnode"><em>① 신고 위치·시각</em><span>주소를 넣으면 주변 후보 센터를 찾음</span></div>
        <div class="pnode"><em>② 그 순간 알 수 있는 정보</em><span>거리, 시간대, 관외 출동, 출동 부하, 교통 정체, 강수</span></div>
        <div class="pnode"><em>③ 학습된 모델</em><span>과거 출동 기록에서 배운 LightGBM</span></div>
        <div class="pnode last"><em>④ 8분 내 도착 확률</em><span>실제 도착 빈도에 맞게 보정한 값</span></div>
      </div>
      <details><summary>자세히</summary>
        <div class="split">
          <i style="flex:4">2019–2022 학습</i><i style="flex:1">2023 검증(튜닝·조기 종료)</i><i style="flex:1">2024 보정</i><i style="flex:1" class="test">2025 시험(모델 동결 freeze-v1 후)</i>
        </div>
        <p class="fnote">모델 LightGBM G5g · 등위 회귀 보정(${c.fit_from.slice(0, 7)}~12, ${n}건, 연 1회) · 순위는 보정된 확률로만 정함</p>
        <p class="fnote">실시간 모드: 교통 TOPIS API(대표 링크 500개), 기상 기상청 초단기실황 API, 출동 부하는 평소값(실시간 119 자료 없음)</p>
        <p class="fnote">경로 정보는 이 모델의 입력이 아닙니다. 지도 경로는 설명용입니다.</p>
        <p class="fnote">학습에 쓴 거리는 대원이 기재한 정수 km(사후 기록 가능, 거리 포함 D+ 설정)이고, 시스템은 신고 위치까지의 도로 거리로 대신합니다.</p>
      </details>
    </div>`;
}

// 10단계를 6묶음으로 줄여 보여 준다(값은 각 묶음의 마지막 단계 G0 대비 ΔBrier). 전체 단계는 "자세한 수치"에
const STAGE_GROUPS = [
  ["g0", "기본 정보", "센터·구·시간대·관외 출동·거리"],
  ["r", "+ 날씨", "3시간 강수"],
  ["g2b", "+ 신고 몰림", "서울·구·센터의 직전 60분 신고·출동"],
  ["g4", "+ 교통 정체", "구 정체 지수"],
  ["g5", "+ 센터 바쁨", "그 센터의 복귀 전 출동"],
  ["g5g", "+ 구 전체 바쁨", "신고 구 센터들의 출동 중 기록 수"],
];

function forestTable(st) {
  const vals = st.rows.filter((r) => r.d_vs_g0 != null).flatMap((r) => [r.lo, r.hi]).concat([0]);
  const lo = Math.min(...vals), hi = Math.max(...vals), pad = (hi - lo) * 0.06;
  const pos = (v) => ((v - (lo - pad)) / (hi - lo + 2 * pad)) * 100;
  const rows = st.rows.map((r) => {
    const hl = r.stage === st.highlight;
    const plot = r.d_vs_g0 == null
      ? `<div class="fp"><s style="left:${pos(0)}%"></s><span class="base">기준</span></div>`
      : `<div class="fp"><s style="left:${pos(0)}%"></s><i style="left:${pos(r.lo)}%;width:${pos(r.hi) - pos(r.lo)}%"></i><b style="left:${pos(r.d_vs_g0)}%"></b></div>`;
    const txt = r.d_vs_g0 == null ? "기준" : `${dx(r.d_vs_g0)} (${dx(r.lo)}, ${dx(r.hi)})`;
    return `<div class="frow ${hl ? "hl" : ""}"><div class="fl"><b>${r.label}</b>${hl ? ' <span class="chip">서비스 모델</span>' : ""}<small>${r.adds}</small></div>${plot}<div class="fvt">${txt}</div><div class="fb">${b4(r.brier)}</div></div>`;
  }).join("");
  const steps = st.steps.map((x) => `<tr><td>${x.stage[0].toUpperCase() + x.stage.slice(1)} ${MINUS} ${x.ref[0].toUpperCase() + x.ref.slice(1)}</td><td>${dx(x.d)}</td><td>${dx(x.lo)}</td><td>${dx(x.hi)}</td></tr>`).join("");
  return `
      <div class="fhead"><span>단계</span><span>G0 대비 ΔBrier ×10⁻⁴ (음수가 좋음)</span><span>값 (95% 구간)</span><span>Brier</span></div>
      ${rows}
      <p class="fnote">G0 대비 Brier 변화(×10⁻⁴, 음수면 예측 오차 감소). 2025 시험 · LightGBM D+ · 연 1회 보정. 일 단위 블록 부트스트랩 ${st.n_boot.toLocaleString("ko-KR")}회 95% 구간. G0 대비 구간은 시험 평가 후 같은 예측으로 계산한 사후 기술 분석(D-028)이며, 아래 "인접 단계 비교"가 사전 등록한 비교입니다.</p>
      <table class="mt"><tr><th>인접 단계 비교(사전 등록)</th><th>ΔBrier ×10⁻⁴</th><th>하한</th><th>상한</th></tr>${steps}</table>`;
}

function forestSection(s) {
  const st = s.stages;
  const by = Object.fromEntries(st.rows.map((r) => [r.stage, r]));
  const groups = STAGE_GROUPS.filter(([k]) => by[k]);
  const max = Math.max(...groups.map(([k]) => Math.max(0, -(by[k].d_vs_g0 || 0))));
  const cum = (k) => by[k].d_vs_g0 || 0;
  // 이 단계 변화 = 직전 묶음 대비(포함 관계라 사전 등록 인접 비교와 같은 값)
  const inc = Object.fromEntries(groups.map(([k], i) => [k, i === 0 ? null : cum(k) - cum(groups[i - 1][0])]));
  const f1 = (v) => (Math.abs(v) * 1e4).toFixed(1);
  const bars = groups.map(([k, name, desc]) => {
    const r = by[k], hl = k === st.highlight;
    const gain = r.d_vs_g0 == null ? null : -r.d_vs_g0;
    const w = gain == null || gain <= 0 ? 0 : (gain / max) * 100;
    const d = inc[k];
    const txt = gain == null ? "기준" : d > 0 ? `오히려 +${f1(d)}` : `누적 ${f1(gain)} · 이 단계 ${f1(d)} 감소`;
    return `<div class="grow ${hl ? "hl" : ""}"><div class="gl"><b>${name}</b><small>${desc}</small></div>
      <div class="gt"><i style="width:${w}%"></i></div><div class="gv">${txt}</div></div>`;
  }).join("");
  const lr = s.lr_robustness && s.lr_robustness.g5g_vs_g0;
  const g6 = st.steps.find((x) => x.stage === "g6" && x.ref === "g5g");
  return `
    <div class="mcard">
      <h3>2. 무엇을 넣으면 더 잘 맞았나</h3>
      <p class="mhead">구 전체의 바쁨을 더했을 때 오차가 가장 많이 줄었습니다 <small>그다음은 교통 정체</small></p>
      ${bars}
      <p class="fnote">막대 = 기본 정보만 쓴 모델보다 줄어든 예측 오차(Brier ×10⁻⁴, 정보를 차례로 더한 누적). 2025 시험 기준. 이 단계에서 줄어든 폭은 구 전체 바쁨(${f1(inc.g5g)})이 가장 컸고, 교통 정체(${f1(inc.g4)})가 그다음이었습니다. 센터 하나의 바쁨(${f1(inc.g5)})의 몫은 작았고, 날씨는 오차를 줄이지 못했습니다. 전체로는 Brier가 ${b4(by.g0.brier)}에서 ${b4(by.g5g.brier)}로 약 ${((1 - by.g5g.brier / by.g0.brier) * 100).toFixed(1)}% 줄었습니다.${g6 ? ` 경로 예상 시간(G6)을 더해도 차이가 확인되지 않았습니다(${dx(g6.d)}, 구간 ${dx(g6.lo)}~${dx(g6.hi)}).` : ""}${lr ? ` 로지스틱 회귀로 바꿔도 결론이 같았습니다(${dx(lr.d)}).` : ""}</p>
      <details><summary>자세한 수치 (전체 10단계 · 95% 구간)</summary>${forestTable(st)}</details>
    </div>`;
}

function recalSection(s) {
  const r = s.recal;
  const gap = (v) => `${(Math.abs(r.base_rate - v.mean_pred) * 100).toFixed(1)}%p`;
  const worst = Math.max(...r.monthly.map((m) => Math.abs(m.actual - m.monthly_pred)));
  const kpi = (title, v) => `<div class="mk"><h4>${title}</h4>
    <div><span>Brier</span><b>${b4(v.brier)}</b></div>
    <div><span>8분 초과 예측 평균</span><b>${pct1(v.mean_pred)}</b></div>
    <div><span>보정 절편 citl</span><b>${v.citl.toFixed(3)}</b></div></div>`;
  return `
    <div class="mcard">
      <h3>3. 해마다 달라지는 지연율에 맞춰 보정을 갱신</h3>
      <p class="mhead">1년에 한 번 보정하면 평균 ${gap(r.annual)} 어긋났고, 매달 갱신하면 ${gap(r.monthly_3m)}로 줄었습니다</p>
      <p class="fnote">2025년 연평균, 8분 초과 비율 기준(1년 보정은 실제보다 낮게 예측). 달마다는 월별 재보정 뒤에도 최대 ${(worst * 100).toFixed(1)}%p 어긋남이 남습니다.</p>
      <div class="cv"><canvas id="cRecal"></canvas></div>
      <p class="fnote">2025년 월별 8분 초과 비율. 검은 선(실제)에 가까울수록 확률이 잘 맞는 것입니다. 이 시스템의 확률은 연 1회 보정입니다(2025 Brier ${b4(r.annual.brier)}). 월별 재보정은 직전 달 도착 결과를 받을 수 있을 때의 운영 방식입니다. (사전 등록한 사후 분석, D-036)</p>
      <p class="fnote">모델 동결 시점의 평가는 연 1회 보정으로 먼저 수행했으며, 보정 주기 비교(연 1회·3개월·1개월)는 그 이후 2022~2024 자료로 수행하여 택한 방식을 사전 등록 후 2025에 적용하였다.</p>
      <details><summary>자세한 수치 (Brier · 보정 절편)</summary>
        <div class="mkrow">
          ${kpi("연 1회 보정 · 이 시스템이 쓰는 방식", r.annual)}
          <div class="mmid"><span>실제 8분 초과 비율</span><b>${pct1(r.base_rate)}</b><span>ΔBrier ×10⁻⁴</span><b>${dx(r.d_brier)}</b><small>(${dx(r.lo)}, ${dx(r.hi)})</small></div>
          ${kpi("매달 직전 3개월로 재보정", r.monthly_3m)}
        </div>
        <p class="fnote">2025 · LightGBM G5g D+ · 사후 분석 D-036 · 8분 초과 확률 기준</p>
      </details>
    </div>`;
}

function centerSection(s) {
  const c = s.center_effect;
  const names = { gu_open_ctr: "구 전체 바쁨 (관내 센터 출동 중 기록 수)", open_dspt_at_t: "센터 바쁨 (복귀 전 출동)", center_dspt_60: "센터 직전 60분 출동" };
  const bars = c.pairs.map((p) => {
    const ns = p.n_centers - p.improved - p.worsened;
    const seg = (n, cls, lab) => (n ? `<i class="${cls}" style="flex:${n}" title="${lab} ${n}곳">${n}</i>` : "");
    return `<div class="cbar"><div class="cl">${names[p.variable] || p.variable}</div>
      <div class="cs">${seg(p.improved, "imp", "개선")}${seg(ns, "ns", "유의하지 않음")}${seg(p.worsened, "wor", "악화")}</div></div>`;
  }).join("");
  const g = c.pairs.find((p) => p.variable === "gu_open_ctr") || c.pairs[0];
  return `
    <div class="mcard">
      <h3>4. 어느 센터에서 도움이 됐나</h3>
      <p class="mhead">구 전체의 바쁨은 ${g.n_centers}곳 중 ${g.improved}곳에서 예측을 나아지게 했습니다 <small>2024년 자료 · 유의하게 나빠진 곳 ${g.worsened}곳</small></p>
      <div class="clegend"><span><i class="imp"></i>개선</span><span><i class="ns"></i>유의하지 않음</span><span><i class="wor"></i>악화</span></div>
      ${bars}
      <p class="fnote">2024 보정 구간(2~12월) · LightGBM. 유의 = Benjamini–Hochberg FDR 5% 보정 후. 2025 시험이 아닌 2024 보정 구간 결과입니다. 구 단위 변수라 같은 구 센터의 결과는 서로 독립이 아니며, "어느 센터에서 예측이 나아졌는가"이지 인과 효과가 아닙니다. 이 구간은 G5g 채택 판단에 쓴 자료라 독립 확인이 아닙니다.</p>
    </div>`;
}

function renderModel(s) {
  $("#modelBody").innerHTML = flowSection(s) + forestSection(s) + recalSection(s) + centerSection(s);
  if (typeof Chart === "undefined") return;
  const m = s.recal.monthly;
  recalChart = new Chart($("#cRecal"), {
    type: "line",
    data: {
      labels: m.map((x) => `${+x.month.slice(5)}월`),
      datasets: [
        { label: "실제 8분 초과 비율", data: m.map((x) => x.actual), borderColor: "#16191d", borderWidth: 2, pointRadius: 2, tension: 0.2 },
        { label: "연 1회 보정 평균 예측", data: m.map((x) => x.annual_pred), borderColor: "#2b5cff", borderWidth: 2, pointRadius: 0, tension: 0.2 },
        { label: "월별 3개월 재보정 평균 예측", data: m.map((x) => x.monthly_pred), borderColor: "#e08600", borderWidth: 2, borderDash: [5, 4], pointRadius: 0, tension: 0.2 },
      ],
    },
    options: { maintainAspectRatio: false, animation: false, plugins: { legend: { position: "bottom", labels: { boxWidth: 14 } } },
      scales: { x: { grid: { display: false } }, y: { grid: { color: "#eef0f2" }, title: { display: true, text: "8분 초과 비율" }, ticks: { callback: (v) => `${(v * 100).toFixed(0)}%` } } } },
  });
}

// ---------- 시작 ----------
loadSummary().then(() => { if (state.resp) renderDetail(); });
bindInputs();
initMap();
Api.centers().then((c) => { state.centers = c; renderMap(false); });
refreshStatus();
setInterval(refreshStatus, 5000);
load(true);
