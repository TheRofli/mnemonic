// mnemonic v9.1 pixel light field: the aura under the glass drawn at one pixel per 7 screen pixels, ordered-dithered with
// a 4x4 Bayer matrix into a few brightness levels of the aura's own colours and scaled up with hard edges, as on the README
// banner; a handful of pixel stars twinkle on it. It stands still while a reply is generated, while the window is in the
// background, and with reduced motion. Canvas 2D, about 12 frames a second, well under a millisecond a frame.

const shell = document.getElementById("app-shell");
const bg = document.getElementById("vibe-stage-bg");

function parseColor(s) {
  s = (s || "").trim();
  let m = /^#([0-9a-f]{6})$/i.exec(s);
  if (m) {
    const v = parseInt(m[1], 16);
    return [(v >> 16) & 255, (v >> 8) & 255, v & 255];
  }
  m = /^#([0-9a-f]{3})$/i.exec(s);
  if (m) return m[1].split("").map((c) => parseInt(c + c, 16));
  m = /rgba?\(\s*([\d.]+)[ ,]+([\d.]+)[ ,]+([\d.]+)/i.exec(s);
  if (m) return [Number(m[1]), Number(m[2]), Number(m[3])];
  return [46, 230, 197];
}

if (shell && bg) {
  const cv = document.createElement("canvas");
  cv.className = "dither-field";
  cv.setAttribute("aria-hidden", "true");
  bg.insertAdjacentElement("afterend", cv);
  const ctx = cv.getContext("2d");
  const PX = 7;
  const LEVELS = 5;
  const BAYER = [0, 8, 2, 10, 12, 4, 14, 6, 3, 11, 1, 9, 15, 7, 13, 5].map((v) => (v + 0.5) / 16);
  const reduce = window.matchMedia ? window.matchMedia("(prefers-reduced-motion: reduce)") : null;
  let w = 0, h = 0, img = null, colors = null, timer = 0;
  const stars = [];

  const readColors = () => {
    const cs = getComputedStyle(document.documentElement);
    colors = ["--vibe-core", "--vibe-mid", "--vibe-outer"].map((v) => parseColor(cs.getPropertyValue(v)));
  };

  const seedStars = () => {
    stars.length = 0;
    // a few, in the top band only: lower down they sit on charts and read as dead pixels
    const n = Math.max(4, Math.round((w * h) / 4500));
    for (let i = 0; i < n; i++) {
      stars.push({ x: (Math.random() * w) | 0, y: (Math.random() * h * 0.22) | 0, p: Math.random() * 6.283, s: 0.4 + Math.random() * 0.9 });
    }
  };

  const resize = () => {
    const nw = Math.max(16, Math.ceil(cv.clientWidth / PX));
    const nh = Math.max(16, Math.ceil(cv.clientHeight / PX));
    if (nw === w && nh === h && img) return false;
    w = nw; h = nh;
    cv.width = w; cv.height = h;
    img = ctx.createImageData(w, h);
    seedStars();
    return true;
  };

  const draw = (tMs) => {
    if (!img || !colors) return;
    const T = tMs / 1000;
    // the core sits where the aura does (top right), the middle glow drifts under it, the outer one fills the lower left
    const blobs = [
      { x: 0.80 + 0.025 * Math.sin(T * 0.21), y: 0.15 + 0.03 * Math.cos(T * 0.17), r: 0.36, c: colors[0], a: 0.9 },
      { x: 0.64 + 0.05 * Math.sin(T * 0.13 + 1.0), y: 0.32 + 0.04 * Math.sin(T * 0.11), r: 0.50, c: colors[1], a: 0.5 },
      { x: 0.22 + 0.04 * Math.cos(T * 0.09), y: 0.95, r: 0.62, c: colors[2], a: 0.38 },
    ];
    const d = img.data;
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        let r = 0, g = 0, b = 0, I = 0;
        for (let k = 0; k < 3; k++) {
          const bl = blobs[k];
          const dx = (x - bl.x * w) / h, dy = (y - bl.y * h) / h;
          let f = 1 - Math.sqrt(dx * dx + dy * dy) / bl.r;
          if (f <= 0) continue;
          f = f * f * bl.a;
          r += bl.c[0] * f; g += bl.c[1] * f; b += bl.c[2] * f; I += f;
        }
        const i4 = (y * w + x) * 4;
        if (I <= 0.001) { d[i4 + 3] = 0; continue; }
        const lum = Math.min(1, I);
        const q = Math.floor(lum * LEVELS + BAYER[((y & 3) << 2) | (x & 3)]) / LEVELS;
        const s = q / I;
        d[i4] = Math.min(255, r * s); d[i4 + 1] = Math.min(255, g * s); d[i4 + 2] = Math.min(255, b * s);
        d[i4 + 3] = q > 0 ? Math.round(255 * Math.min(1, q * 1.1)) : 0;
      }
    }
    const sc = colors[0];
    for (const st of stars) {
      const tw = 0.5 + 0.5 * Math.sin(T * st.s + st.p);
      if (tw < 0.75) continue;
      const i4 = (st.y * w + st.x) * 4;
      // the core's colour lifted towards white, at most about half strength
      d[i4] = (sc[0] + 255) >> 1; d[i4 + 1] = (sc[1] + 255) >> 1; d[i4 + 2] = (sc[2] + 255) >> 1;
      d[i4 + 3] = Math.round(140 * tw);
    }
    ctx.putImageData(img, 0, 0);
  };

  const still = () => {
    const gen = document.getElementById("btn-chat-stop");
    return document.hidden || document.documentElement.classList.contains("window-blurred") || (reduce && reduce.matches)
      || (gen && !gen.classList.contains("hidden"));
  };

  const tick = () => {
    timer = 0;
    if (!still()) draw(performance.now());
    timer = window.setTimeout(tick, 80);
  };

  readColors();
  resize();
  draw(performance.now());
  tick();
  if (window.ResizeObserver) new ResizeObserver(() => { if (resize()) draw(performance.now()); }).observe(cv);
  new MutationObserver(() => { readColors(); draw(performance.now()); })
    .observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme", "data-overload", "data-running"] });
}
