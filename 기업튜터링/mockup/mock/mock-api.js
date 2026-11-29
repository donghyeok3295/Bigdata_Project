// 목업 백엔드: 실제 FastAPI와 같은 형식(명세 5절)의 응답을 브라우저 안에서 만든다.
// 모든 수치는 가상 값이다. 실제 백엔드로 바꾸려면 config.js의 apiBase만 설정하면 되고 이 파일은 쓰이지 않는다.
(function () {
  function mulberry32(a) {
    return function () {
      a |= 0; a = (a + 0x6d2b79f5) | 0;
      let t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }
  const rnd = mulberry32(42);
  const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
  const sigmoid = (z) => 1 / (1 + Math.exp(-z));
  const round = (v, d = 1) => +v.toFixed(d);
  function hash(s) { let h = 0; for (const c of s) h = (h * 31 + c.charCodeAt(0)) | 0; return Math.abs(h); }

  // ---------- 지리 ----------
  const GU = window.SEOUL_GU.features.map((f) => ({ name: f.properties.name, geom: f.geometry }));
  const polys = (g) => (g.type === "Polygon" ? [g.coordinates] : g.coordinates);
  function inRing([x, y], ring) {
    let inside = false;
    for (let i = 0, j = ring.length - 1; i < ring.length; j = i++) {
      const [xi, yi] = ring[i], [xj, yj] = ring[j];
      if ((yi > y) !== (yj > y) && x < ((xj - xi) * (y - yi)) / (yj - yi) + xi) inside = !inside;
    }
    return inside;
  }
  const inGeom = (pt, g) => polys(g).some((p) => inRing(pt, p[0]) && !p.slice(1).some((h) => inRing(pt, h)));
  const guAt = (lng, lat) => (GU.find((g) => inGeom([lng, lat], g.geom)) || {}).name || null;
  function bbox(g) {
    const b = [180, 90, -180, -90];
    polys(g).forEach((p) => p[0].forEach(([x, y]) => {
      b[0] = Math.min(b[0], x); b[1] = Math.min(b[1], y); b[2] = Math.max(b[2], x); b[3] = Math.max(b[3], y);
    }));
    return b;
  }
  function km([lng1, lat1], [lng2, lat2]) {
    const r = Math.PI / 180, dLat = (lat2 - lat1) * r, dLng = (lng2 - lng1) * r;
    const a = Math.sin(dLat / 2) ** 2 + Math.cos(lat1 * r) * Math.cos(lat2 * r) * Math.sin(dLng / 2) ** 2;
    return 12742 * Math.asin(Math.sqrt(a));
  }
  const toLatLon = (coords) => coords.map(([x, y]) => [round(y, 6), round(x, 6)]);

  // ---------- 가상 상태 ----------
  const CORE = ["강남구", "서초구", "중구", "종로구", "영등포구", "마포구", "송파구", "용산구"];
  const guInfo = {};
  GU.forEach((g) => {
    guInfo[g.name] = { speedFactor: (CORE.includes(g.name) ? 0.86 : 0.95) + rnd() * 0.1, calls: Math.round(6 + rnd() * 14) };
  });
  // 센터 위치는 실제(공개 주소 → 근사 좌표), 출동 건수는 가상. 좌표가 소속 구 밖이면 제외
  const CENTERS = window.CENTERS_REAL
    .filter((c) => guAt(c.lnglat[0], c.lnglat[1]) === c.sgg)
    .map((c) => ({ ...c, baseDspt: Math.floor(rnd() * 4) }));

  // 시연용 시나리오: 실제 백엔드에는 없는 조작
  const options = { liveOff: false, rainMm: 0 };

  // ---------- 주소 → 좌표 (실제 백엔드: 카카오 주소·키워드 API) ----------
  // 목업: 예시 장소 → Photon(OSM 장소 검색) → Nominatim → 구 이름이면 구 중심 순서로 찾는다
  const SEOUL_BBOX = "126.76,37.42,127.19,37.70";
  const norm = (t) => t.replace(/\s/g, "");

  async function getJson(url) {
    const ctl = new AbortController();
    const t = setTimeout(() => ctl.abort(), 6000);
    try { return await (await fetch(url, { signal: ctl.signal })).json(); } catch { return null; } finally { clearTimeout(t); }
  }

  // 후보 여러 개를 돌려주고 화면에서 고르게 한다. precise=false는 지역 중심(대략 위치)
  const AREA_TYPES = ["city", "district", "county", "state", "locality"];
  async function searchPlaces(q) {
    const k = norm(q);
    if (!k) return [];
    const ex = window.EXAMPLE_PLACES.find((p) => norm(p.name) === k);
    if (ex) return [{ label: `${ex.name} · ${ex.addr}`, lat: ex.lnglat[1], lon: ex.lnglat[0], precise: true }];

    const isGuName = GU.some((g) => g.name === k || g.name === k + "구");
    const out = [];
    const ph = await getJson("https://photon.komoot.io/api/?" + new URLSearchParams({ q, lat: 37.56, lon: 126.98, limit: 6, bbox: SEOUL_BBOX, lang: "default" }));
    ((ph && ph.features) || []).forEach((f) => {
      const pr = f.properties;
      const area = AREA_TYPES.includes(pr.type);
      if (area && !isGuName) return;
      const road = [pr.street, pr.housenumber].filter(Boolean).join(" ");
      const where = [pr.district, road].filter(Boolean).join(" ");
      const [lon, lat] = f.geometry.coordinates;
      if (!guAt(lon, lat)) return;
      out.push({ label: [pr.name, where].filter(Boolean).join(" · "), lat, lon, precise: !area });
    });
    if (!out.length) {
      const nm = await getJson("https://nominatim.openstreetmap.org/search?" + new URLSearchParams({ q, format: "json", limit: 3, countrycodes: "kr", "accept-language": "ko", viewbox: "126.76,37.70,127.19,37.42", bounded: 1 }));
      (nm || []).forEach((x) => out.push({ label: x.display_name.split(", ").slice(0, 4).join(" "), lat: +x.lat, lon: +x.lon, precise: true }));
    }
    if (!out.length) {
      const gu = GU.find((g) => k.includes(g.name) || g.name === k + "구");
      if (gu) {
        const [x0, y0, x1, y1] = bbox(gu.geom);
        const mid = [(x0 + x1) / 2, (y0 + y1) / 2];
        const [lon, lat] = inGeom(mid, gu.geom) ? mid : CENTERS.find((c) => c.sgg === gu.name).lnglat;
        out.push({ label: `${gu.name} 중심`, lat, lon, precise: false });
      }
    }
    return out.slice(0, 5);
  }

  async function geocode(q) {
    const r = (await searchPlaces(q))[0];
    return r ? { lnglat: [r.lon, r.lat], address: r.label } : null;
  }

  // ---------- 실시간 입력 (실제: TOPIS·초단기실황 수집기) ----------
  function hourFactor(ts) {
    const h = (ts.getHours() + 23) % 24;
    const we = ts.getDay() === 0 || ts.getDay() === 6;
    if (!we) {
      if (h >= 7 && h <= 9) return 0.8;
      if (h >= 17 && h <= 19) return 0.76;
      if (h >= 10 && h <= 16) return 0.93;
    } else if (h >= 12 && h <= 19) return 0.9;
    return 1.0;
  }
  const congIdx = (gu, ts) => (options.liveOff ? 1 : clamp(hourFactor(ts) * guInfo[gu].speedFactor + 0.04, 0.6, 1.12));

  // ---------- 모델 G6 / D+ (실제: LightGBM + 보정기) ----------
  // 역추적 경로 예상 시간: 학습과 같은 함수(센터, 정수 km 도로 거리, 신고 구, 시각)
  function ringEta(c, distKm, sgg, ts) {
    const cong = congIdx(sgg, ts);
    const kmh = 27 * cong * guInfo[c.sgg].speedFactor;
    return { mean: (distKm / kmh) * 60, spread: (0.4 + 0.25 * distKm) * (1.4 - cong) };
  }
  const BASE = { route_eta_min: 6, route_eta_spread: 1, dist_km: 2, center_dspt_60: 1, sgg_calls_60: 12, city_calls_60: 180, cong_idx: 1, rain_3h_mm: 0, out_of_jur: 0 };
  function logit(f) {
    let z = 2.2;
    z -= 0.35 * (f.route_eta_min - 6);
    z -= 0.08 * (f.route_eta_spread - 1);
    z -= 0.1 * (f.dist_km - 2);
    z -= 0.32 * f.center_dspt_60;
    z -= 0.035 * (f.sgg_calls_60 - 12);
    z -= 0.003 * (f.city_calls_60 - 180);
    z -= 0.8 * (1 - f.cong_idx);
    z -= f.rain_3h_mm > 0 ? 0.15 + 0.03 * Math.min(f.rain_3h_mm, 20) : 0;
    z -= 0.35 * f.out_of_jur;
    return z;
  }
  const predict = (f) => sigmoid(logit(f));
  function topFactors(f) {
    const p = predict(f);
    return Object.keys(BASE)
      .map((k) => ({ feature: k, value: round(f[k], 2), contribution_pp: round((p - predict({ ...f, [k]: BASE[k] })) * 100) }))
      .sort((a, b) => Math.abs(b.contribution_pp) - Math.abs(a.contribution_pp))
      .slice(0, 5);
  }
  const riskLevel = (p) => (p >= 0.7 ? "양호" : p >= 0.5 ? "주의" : "위험");

  // ---------- 구급차 경로 (실제: OSM 도로망 + TOPIS 링크 속도 + 특례, 명세 3.8) ----------
  // 목업: 경로 후보는 공개 OSRM 데모 서버, 도로별 현재 속도는 가상 값
  const TURNOUT_MIN = 2.0;
  const HOT_ROADS = ["강남대로", "테헤란로", "올림픽대로", "강변북로", "을지로", "퇴계로", "종로", "도산대로", "영동대로",
    "남부순환로", "동일로", "내부순환로", "서부간선", "동부간선", "세종대로", "한강대로", "양화로", "신촌로", "왕산로",
    "천호대로", "도봉로", "시흥대로", "경인로", "봉은사로", "삼일대로", "사직로", "율곡로", "마포대로", "통일로", "의주로"];
  const routeCache = new Map();

  function fetchRoutes(c, pt) {
    const key = `${c.id}|${pt[0].toFixed(5)},${pt[1].toFixed(5)}`;
    if (!routeCache.has(key)) {
      const url = `https://router.project-osrm.org/route/v1/driving/${c.lnglat.join(",")};${pt.join(",")}` +
        "?overview=full&geometries=geojson&steps=true&alternatives=true";
      const timeout = new Promise((resolve) => setTimeout(() => resolve(null), 8000));
      const req = fetch(url).then((r) => r.json()).then((j) => (j.code !== "Ok" ? null : j.routes.map((rt) => ({
        km: rt.distance / 1000,
        geometry: rt.geometry.coordinates,
        steps: rt.legs[0].steps.map((s) => ({ name: s.name, dist: s.distance, dur: s.duration, coords: s.geometry.coordinates })),
      })))).catch(() => null);
      routeCache.set(key, Promise.race([req, timeout]));
    }
    return routeCache.get(key);
  }

  function linkRatio(name, [lng, lat], ts) {
    if (options.liveOff) return 1;
    const hf = hourFactor(ts);
    const n = (hash(`${name}|${Math.floor(lng * 150)}|${Math.floor(lat * 150)}`) % 1000) / 1000;
    let r = hf * (0.5 + 0.65 * n);
    if (HOT_ROADS.some((h) => name.includes(h))) r *= hf < 0.9 ? 0.6 : 0.72;
    return clamp(r, 0.22, 1.05);
  }

  function analyzeRoute(rt, ts) {
    let base = 0, cur = 0, amb = 0;
    const segs = [];
    rt.steps.forEach((s) => {
      if (s.dist < 1 || s.coords.length < 2) return;
      const vNorm = Math.max(4, (s.dist / Math.max(s.dur, 1)) * 0.9);
      const name = s.name || "이름 없는 도로";
      const r = linkRatio(name, s.coords[Math.floor(s.coords.length / 2)], ts);
      const vCur = vNorm * r;
      const contra = r < 0.7;
      const vAmb = vCur * (contra ? 1.4 : 1.12);
      base += s.dist / vNorm; cur += s.dist / vCur; amb += s.dist / vAmb;
      segs.push({ name, coords: s.coords, r, kmh: vCur * 3.6, dist: s.dist, delay: (s.dist / vCur - s.dist / vNorm) / 60, contra });
    });
    const byName = {};
    segs.forEach((s) => {
      const g = byName[s.name] || (byName[s.name] = { name: s.name, dist: 0, delay: 0, time: 0, coords: s.coords });
      g.dist += s.dist; g.delay += s.delay; g.time += s.dist / (s.kmh / 3.6);
    });
    const worst = Object.values(byName).sort((a, b) => b.delay - a.delay)[0];
    const at = worst && worst.coords[Math.floor(worst.coords.length / 2)];
    return {
      km: rt.km, geometry: rt.geometry, segs,
      bottleneck: worst && worst.delay > 0.3
        ? { road: worst.name, km: round(worst.dist / 1000, 2), kmh: round((worst.dist / worst.time) * 3.6), delay_min: round(worst.delay), lat: at[1], lon: at[0] }
        : null,
      base: base / 60, traffic: (cur - base) / 60, contraflow: (amb - cur) / 60,
      eta: TURNOUT_MIN + amb / 60,
      contraflow_used: segs.some((s) => s.contra),
    };
  }

  // 경로 끝점은 가장 가까운 도로로 붙으므로, 센터·신고 지점까지 진입 구간을 따로 이어 준다
  function accessLeg(a, b) {
    return km(a, b) > 0.005 ? [{ road: "진입 구간", speed_ratio: 1, access: true, geometry: toLatLon([a, b]) }] : [];
  }

  async function routeFor(c, pt, ts) {
    const routes = await fetchRoutes(c, pt);
    if (!routes) return null;
    const all = routes.map((rt) => analyzeRoute(rt, ts));
    const general = all[0];
    const amb = all.reduce((a, b) => (b.eta < a.eta ? b : a));
    const detour = amb !== general && general.eta - amb.eta > 0.2;
    const generalEta = TURNOUT_MIN + general.base + general.traffic;
    return {
      shortestKm: general.km,
      body: {
        eta_min: round(amb.eta, 2),
        km: round(amb.km, 2),
        detour,
        contraflow_used: amb.contraflow_used,
        breakdown: { turnout_min: TURNOUT_MIN, base_min: round(amb.base, 2), traffic_min: round(amb.traffic, 2), contraflow_min: round(amb.contraflow, 2) },
        bottleneck: amb.bottleneck,
        segments: [
          ...accessLeg(c.lnglat, amb.geometry[0]),
          ...amb.segs.map((s) => ({ road: s.name, speed_ratio: round(s.r, 2), geometry: toLatLon(s.coords) })),
          ...accessLeg(amb.geometry[amb.geometry.length - 1], pt),
        ],
        general: detour ? { eta_min: round(generalEta, 2), geometry: toLatLon(general.geometry), bottleneck: general.bottleneck } : null,
      },
    };
  }

  // ---------- 관할 센터 (실제 백엔드: 카카오 coord2regioncode → 법정동·행정동) ----------
  // 목업: OSM 역지오코딩(Nominatim suburb=행정동, quarter=법정동)으로 동 이름을 받는다
  async function reverseDong(lat, lon) {
    const j = await getJson("https://nominatim.openstreetmap.org/reverse?" + new URLSearchParams({ lat, lon, format: "json", zoom: 18, "accept-language": "ko" }));
    const a = (j && j.address) || {};
    const names = [a.suburb, a.quarter, a.neighbourhood].filter((x) => x && /[동가]$/.test(x));
    return { gu: a.borough || a.city_district || null, hdong: a.suburb || null, bdong: a.quarter || null, names: [...new Set(names)] };
  }

  const bdongOf = (d) => d.replace(/(본|\d+)동$/, "동");
  // src/spatial/jurisdiction.py의 find_centers와 같은 규칙
  function findJurisdiction(sgg, names) {
    const all = new Set([...names, ...names.map(bdongOf)]);
    const hits = window.JURISDICTION.filter((r) => r.g === sgg && all.has(r.d));
    const exact = hits.filter((r) => names.includes(r.d));
    const rows = exact.length ? exact : hits;
    const ids = [...new Set(rows.map((r) => r.c))];
    if (!ids.length) return { center_ids: [], status: "unknown", matched_dong: null };
    return {
      center_ids: ids,
      status: ids.length === 1 ? "single" : "multiple",
      matched_dong: rows[0].d,
      split_by_lot: rows.some((r) => r.p === 1),
    };
  }

  // ---------- 엔드포인트 ----------
  class ApiError extends Error { constructor(status, detail) { super(detail); this.status = status; } }

  // POST /compare
  async function compare(req) {
    const ts = req.timestamp ? new Date(req.timestamp) : new Date();
    let lng = req.lon, lat = req.lat, address = req.address || null;
    if (lat == null || lng == null) {
      const g = address && (await geocode(address));
      if (!g) throw new ApiError(400, "주소를 찾을 수 없습니다. 장소 이름이나 도로명 주소로 다시 입력하세요");
      [lng, lat] = g.lnglat;
      address = g.address;
    }
    const pt = [lng, lat];
    if (!guAt(lng, lat)) throw new ApiError(400, "서울 밖 위치입니다");
    // 목업의 구 경계(2013년 단순화본)는 경계 부근이 부정확해 역지오코딩의 구를 우선한다
    const dong = await reverseDong(lat, lng);
    const sgg = dong.gu && guInfo[dong.gu] ? dong.gu : guAt(lng, lat);
    const cong = congIdx(sgg, ts);
    const rain = options.liveOff ? null : options.rainMm;

    const jur = findJurisdiction(sgg, dong.names);
    const byDist = CENTERS.map((c) => ({ c, d: km(c.lnglat, pt) })).sort((a, b) => a.d - b.d);
    // 후보 = 가까운 5곳 + 관할 센터(5곳 밖이어도 포함)
    const nearest = byDist.slice(0, 5);
    byDist.slice(5).filter(({ c }) => jur.center_ids.includes(c.id)).forEach((x) => nearest.push(x));
    jur.missing = jur.center_ids.filter((id) => !CENTERS.some((c) => c.id === id));
    const routes = await Promise.all(nearest.map(({ c }) => routeFor(c, pt, ts)));

    const cands = nearest.map(({ c, d }, i) => {
      const rt = routes[i];
      const distKm = Math.max(1, Math.round(rt ? rt.shortestKm : d * 1.3));
      const ring = ringEta(c, distKm, sgg, ts);
      const f = {
        route_eta_min: ring.mean, route_eta_spread: ring.spread, dist_km: distKm,
        center_dspt_60: c.baseDspt, sgg_calls_60: guInfo[sgg].calls, city_calls_60: 180,
        cong_idx: cong, rain_3h_mm: rain || 0, out_of_jur: c.sgg === sgg ? 0 : 1,
      };
      const p = predict(f);
      return {
        center_id: c.id, center_sgg: c.sgg, lat: c.lnglat[1], lon: c.lnglat[0],
        is_jurisdiction: jur.center_ids.includes(c.id),
        p_ontime: round(p, 3), risk_level: riskLevel(p),
        dist_km: distKm, out_of_range: distKm > 6, out_of_jur: f.out_of_jur,
        center_dspt_60: f.center_dspt_60,
        route_eta_min: round(ring.mean, 2), route_eta_spread: round(ring.spread, 2),
        top_factors: topFactors(f),
        route: rt ? rt.body : null,
      };
    }).sort((a, b) => b.p_ontime - a.p_ontime);
    cands.forEach((x, i) => (x.rank = i + 1));

    const h = ts.getHours();
    const warnings = [];
    if (options.liveOff) warnings.push("실시간 교통·기상 자료 없음: 평소값으로 계산");
    cands.filter((x) => x.out_of_range).forEach((x) => warnings.push(`${x.center_id}: 학습 범위 밖 거리`));
    cands.filter((x) => !x.route).forEach((x) => warnings.push(`${x.center_id}: 경로 계산 실패`));
    return {
      location: { lat, lon: lng, sgg, address, hdong: dong.hdong, bdong: dong.bdong },
      jurisdiction: jur,
      live: {
        rain_3h_mm: rain, cong_idx: round(cong, 2),
        source: options.liveOff ? "fallback" : "live",
        speed_hour: `${(h + 23) % 24}시–${h}시`,
      },
      candidates: cands,
      nearest_center_id: nearest[0].c.id,
      model: "G6/dplus",
      warnings,
      disclaimer: "연구용 위험 비교이며 실제 출동 지령에 사용하지 않습니다.",
    };
  }

  // GET /centers
  async function centers() {
    return CENTERS.map((c) => ({ center_id: c.id, sgg: c.sgg, lat: c.lnglat[1], lon: c.lnglat[0] }));
  }

  // GET /health
  async function health() {
    const live = !options.liveOff;
    return {
      status: live ? "ok" : "degraded",
      model: "G6/dplus", calibrator_loaded: true, road_graph_loaded: true,
      live_traffic: live ? "ok" : "down", live_weather: live ? "ok" : "down",
      last_traffic_at: live ? new Date(Date.now() - 5 * 60000).toISOString() : null,
    };
  }

  // GET /stream/status
  // 최근 60분 처리량(1분 단위). 호출할 때마다 최신 값이 갱신된다
  const thrHist = [];
  for (let i = 0, v = 400; i < 60; i++) thrHist.push((v = clamp(v + (rnd() - 0.5) * 60, 250, 560)));
  async function streamStatus() {
    thrHist[thrHist.length - 1] = clamp(thrHist[thrHist.length - 2] + (Math.random() - 0.5) * 50, 250, 560);
    const thr = thrHist[thrHist.length - 1];
    const ts = new Date();
    const guCalls = {}, guCong = {};
    Object.entries(guInfo).forEach(([g, i]) => {
      guCalls[g] = Math.round(i.calls * (0.85 + Math.random() * 0.3));
      guCong[g] = round(congIdx(g, ts), 2);
    });
    return {
      mode: "replay", replay_date: "2024-11-20",
      throughput_eps: Math.round(thr),
      throughput_history: thrHist.map(Math.round),
      latency_p95_s: round(1.4 + Math.random() * 0.8),
      backlog_batches: Math.random() < 0.85 ? 0 : 1,
      batch_stream_mismatch: 0,
      replayer: "running", streaming: "checkpoint_ok",
      gu_calls_60: guCalls, gu_cong_idx: guCong,
      updated_at: ts.toISOString(),
    };
  }

  // GET /geocode?q=
  window.MockApi = { compare, geocode: searchPlaces, centers, health, streamStatus, options };
})();
