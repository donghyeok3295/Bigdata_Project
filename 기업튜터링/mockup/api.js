// 화면은 이 파일의 함수만 호출한다. 요청·응답 형식은 명세 5절을 따른다.
// apiBase가 있으면 실제 FastAPI로, 없으면 목업으로 보낸다.
window.Api = (() => {
  const base = (window.APP_CONFIG || {}).apiBase;

  async function call(method, path, body) {
    const res = await fetch(base + path, {
      method,
      headers: { "Content-Type": "application/json" },
      body: body ? JSON.stringify(body) : undefined,
    });
    const json = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(json.detail || `HTTP ${res.status}`);
    return json;
  }

  return {
    isMock: !base,
    compare: (body) => (base ? call("POST", "/compare", body) : window.MockApi.compare(body)),
    geocode: (q) => (base ? call("GET", `/geocode?q=${encodeURIComponent(q)}`) : window.MockApi.geocode(q)),
    centers: () => (base ? call("GET", "/centers") : window.MockApi.centers()),
    health: () => (base ? call("GET", "/health") : window.MockApi.health()),
    streamStatus: () => (base ? call("GET", "/stream/status") : window.MockApi.streamStatus()),
  };
})();
