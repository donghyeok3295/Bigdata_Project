const OUT = "C:/Users/DONGHY~1/AppData/Local/Temp/claude/bc9bfa601609d185/35f07d5f-35ca-46dd-936c-166a6d8ac7d6/scratchpad/video6/";

const CARD_CSS = `
<link rel="stylesheet" href="https://cdn.jsdelivr.net/gh/orioncactus/pretendard@v1.3.9/dist/web/static/pretendard.min.css">
<style>
  html,body{margin:0;height:100%;font-family:Pretendard,'Malgun Gothic',sans-serif;background:#fff;color:#16191d}
  .c{height:100%;display:flex;flex-direction:column;align-items:center;justify-content:center;text-align:center;animation:f .8s ease}
  .tag{display:flex;align-items:center;gap:12px;font-size:20px;color:#6b7280;font-weight:600;margin-bottom:40px}
  .logo{width:44px;height:44px;border-radius:11px;background:#e5383b;color:#fff;font-weight:800;font-size:18px;display:flex;align-items:center;justify-content:center}
  .big{font-size:180px;font-weight:800;letter-spacing:-6px;color:#e5383b;line-height:1}
  .t{font-size:40px;font-weight:700;letter-spacing:-1px;margin-top:24px;line-height:1.4}
  .s{font-size:20px;color:#6b7280;margin-top:22px}
  .q{font-size:56px;font-weight:800;letter-spacing:-1.5px;line-height:1.35}
  .q b{color:#2b5cff}
  .end{font-size:34px;font-weight:700;letter-spacing:-.5px;line-height:1.5}
  .team{font-size:22px;color:#6b7280;margin-top:36px}
  @keyframes f{from{opacity:0;transform:translateY(10px)}to{opacity:1;transform:none}}
</style>`;
const TAG = `<div class="tag"><div class="logo">119</div>서울 119 구급 출동 · 8분 내 도착 확률 예측</div>`;
const CARDS = {
  problem: `${CARD_CSS}<div class="c">${TAG}<div class="big">47.9%</div><div class="t">2024년 서울 구급 출동 중<br>신고부터 현장 도착까지 8분을 넘긴 비율</div><div class="s">서울 2024 구급 출동 550,251건</div></div>`,
  question: `${CARD_CSS}<div class="c">${TAG}<div class="q">신고가 들어온 순간,<br><b>어느 센터</b>가 가면 <b>8분 안에</b> 도착할 수 있을까?</div></div>`,
  end: `${CARD_CSS}<div class="c">${TAG}<div class="end">연구용 위험 비교이며<br>실제 출동 지령에 사용하지 않습니다</div><div class="team">출동 레스큐 · 최동혁 · 길현수 · 함인수 · 유혜나</div></div>`,
};

// 녹화할 때만 화면 위에 강조 상자와 번호 이름표를 얹는다(웹 코드는 그대로)
async function mark(p, sel, label, side = "top") {
  await p.evaluate(([s, lab, sd]) => {
    document.querySelectorAll(".__mk").forEach((e) => e.remove());
    const el = document.querySelector(s);
    if (!el) return;
    const r = el.getBoundingClientRect();
    const vw = innerWidth, vh = innerHeight;
    const x = Math.max(4, r.left - 6), y = Math.max(4, r.top - 6);
    const w = Math.min(vw - 8, r.right + 6) - x, h = Math.min(vh - 8, r.bottom + 6) - y;
    const box = document.createElement("div");
    box.className = "__mk";
    box.style.cssText = `position:fixed;left:${x}px;top:${y}px;width:${w}px;height:${h}px;border:4px solid #ff8a00;border-radius:14px;box-shadow:0 0 0 9999px rgba(15,20,30,.38);z-index:9998;pointer-events:none;transition:all .3s`;
    const tag = document.createElement("div");
    tag.className = "__mk";
    tag.textContent = lab;
    const ty = sd === "top" ? Math.max(6, y - 50) : Math.min(vh - 54, y + h + 8);
    tag.style.cssText = `position:fixed;left:${Math.min(x, vw - 520)}px;top:${ty}px;background:#ff8a00;color:#fff;font:800 22px Pretendard,'Malgun Gothic',sans-serif;padding:8px 16px;border-radius:10px;z-index:9999;pointer-events:none;box-shadow:0 6px 18px rgba(0,0,0,.25)`;
    document.body.append(box, tag);
  }, [sel, label, side]);
}
const unmark = (p) => p.evaluate(() => document.querySelectorAll(".__mk").forEach((e) => e.remove()));

export default async function run(page) {
  const browser = page.context().browser();
  if (!browser) return { error: "no browser handle" };
  const ctx = await browser.newContext({ viewport: { width: 1600, height: 900 }, recordVideo: { dir: OUT, size: { width: 1600, height: 900 } } });
  const p = await ctx.newPage();
  const wait = (ms) => p.waitForTimeout(ms);
  const log = [];

  // 1. 문제 · 질문
  await p.setContent(CARDS.problem, { waitUntil: "networkidle" });
  await wait(6000);
  await p.setContent(CARDS.question, { waitUntil: "networkidle" });
  await wait(6000);

  await p.goto("http://127.0.0.1:8000/app/");
  await p.waitForSelector(".ccard", { timeout: 90000 });
  await wait(800);

  // 2. 목표: 모델 탭 1번 칸
  await p.click('button[data-tab="model"]');
  await wait(7000);

  // 3. 만든 것: 파이프라인 → 운영 대시보드
  await p.click('button[data-tab="pipe"]');
  await wait(9000);
  await p.click('button[data-tab="ops"]');
  await wait(4500);

  // 4. 적용하면: 센터 비교 (화면 구성 강조)
  await p.click('button[data-tab="compare"]');
  await wait(600);
  await mark(p, ".search", "① 신고 위치 입력", "bottom");
  await p.fill("#addr", "");
  await p.type("#addr", "강남역", { delay: 180 });
  await p.click("#addrBtn");
  await wait(2000);
  const pick = p.locator("#addrResults button").first();
  if (await pick.count() && await pick.isVisible()) { await pick.click(); }
  await wait(2500);
  await mark(p, ".block.live", "② 실시간 교통·기상 (공공 API)", "bottom");
  await wait(4500);
  log.push(await p.locator(".block.live").innerText());
  await mark(p, "#map", "③ 후보 센터 5곳 · 관할 구역 · 참고 경로", "top");
  await wait(4000);
  await p.evaluate(() => document.querySelector(".panel.right").scrollTo({ top: 0 }));
  await mark(p, "#cards", "④ 8분 내 도착 확률 순위", "top");
  await wait(4500);
  log.push(await p.evaluate(() => [...document.querySelectorAll(".ccard")].map((c) => c.querySelector(".cname b").innerText + " " + c.querySelector(".pval b").innerText)));
  await unmark(p);

  // 1위 후보 → 확률의 계산 과정 → 한 건 따라가기
  await p.locator(".ccard").first().click();
  await wait(900);
  await p.evaluate(() => document.querySelector("#detail .pflow")?.scrollIntoView({ block: "center", behavior: "smooth" }));
  await wait(900);
  await mark(p, "#detail .pflow", "⑤ 이 확률이 나온 과정", "top");
  await wait(3500);
  await unmark(p);
  await p.click("#followBtn");
  await wait(18500);
  await p.click("#fovEnd").catch(() => {});
  await wait(700);

  // 출동 부하 입력 → 확률이 바뀜
  await mark(p, "#guOpenRow", "⑥ 출동 부하 입력 → 확률이 바뀜", "bottom");
  await wait(1500);
  const before = await p.inputValue("#guOpenIn");
  await p.fill("#guOpenIn", "10");
  await p.locator("#guOpenIn").dispatchEvent("change");
  await wait(1500);
  await p.evaluate(() => document.querySelector(".panel.right").scrollTo({ top: 0, behavior: "smooth" }));
  await mark(p, "#cards", "⑥ 출동 중 10건 → 확률이 함께 내려감", "top");
  await wait(4500);
  log.push({ before, after: await p.evaluate(() => [...document.querySelectorAll(".ccard")].map((c) => c.querySelector(".cname b").innerText + " " + c.querySelector(".pval b").innerText)) });
  await unmark(p);

  // 5. 결론: 모델 탭 2·3번 칸
  await p.click('button[data-tab="model"]');
  await wait(700);
  await p.evaluate(() => document.querySelector("#tab-model .mcard:nth-child(2)")?.scrollIntoView({ behavior: "smooth", block: "start" }));
  await wait(8500);
  await p.evaluate(() => document.querySelector("#tab-model .mcard:nth-child(3)")?.scrollIntoView({ behavior: "smooth", block: "start" }));
  await wait(9000);

  // 마무리
  await p.setContent(CARDS.end, { waitUntil: "networkidle" });
  await wait(7000);

  const video = p.video();
  await p.close();
  const path = video ? await video.path() : null;
  await ctx.close();
  return { path, log };
}
