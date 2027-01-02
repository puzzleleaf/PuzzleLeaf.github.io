// 첫 화면의 퍼즐 나무. 이 파일이 실패해도 글 목록은 그대로 보여요.
const canvas = document.getElementById("scene");
const hero = canvas.parentElement;
const play = document.getElementById("play");
const hint = document.getElementById("hint");
const count = document.getElementById("count");
const pause = document.getElementById("pause");
const night = () => (document.documentElement.dataset.theme === "dark" ? 1 : 0);
const calm = matchMedia("(prefers-reduced-motion: reduce)");
const HINT = hint.textContent;
const DONE = hint.dataset.done;
const PAUSE = pause.textContent;
const SEASON = [3, 3, 0, 0, 0, 1, 1, 1, 2, 2, 2, 3][new Date().getMonth()];

const { instance } = await WebAssembly.instantiateStreaming(fetch("/scene.wasm"), { puzzle: { now_ms: () => Date.now() } });
const scene = instance.exports;
const pen = canvas.getContext("2d", { alpha: false });
let size = [0, 0], scale = 1, last = 0, frame = 0, seen = true, paused = calm.matches, shown = -1, held = null, skip = false;

function measure() {
  const ratio = devicePixelRatio || 1;
  const zoom = Math.max(1, Math.round((hero.clientWidth < 768 ? 2 : 2.5) * ratio));
  scale = zoom / ratio;
  return [Math.ceil(hero.clientWidth / scale), Math.ceil(hero.clientHeight / scale)];
}

function fit() {
  const next = measure();
  if (next[0] === size[0] && next[1] === size[1]) return false;
  size = next;
  [canvas.width, canvas.height] = size;
  canvas.style.width = `${size[0] * scale}px`;
  canvas.style.height = `${size[1] * scale}px`;
  return true;
}

function draw(seconds) {
  if (scene.scene_tick(seconds)) {
    const pixels = new Uint8ClampedArray(scene.memory.buffer, scene.scene_pixels(), size[0] * size[1] * 4);
    pen.putImageData(new ImageData(pixels, size[0], size[1]), 0, 0);
  }
  const home = scene.scene_home(), total = scene.scene_total();
  if (home === shown) return;
  shown = home;
  count.textContent = `${home} / ${total}`;
  hint.textContent = home === total ? DONE : HINT;
}

function loop(now) {
  frame = requestAnimationFrame(loop);
  draw(last ? (now - last) / 1000 : 0);
  last = now;
}

function run() {
  const go = seen && !paused && !document.hidden;
  if (go && !frame) { last = 0; frame = requestAnimationFrame(loop); }
  if (!go && frame) { cancelAnimationFrame(frame); frame = 0; }
  pause.textContent = paused ? pause.dataset.resume : PAUSE;
}

const at = (e) => { const box = canvas.getBoundingClientRect(); return [(e.clientX - box.left) / scale, (e.clientY - box.top) / scale]; };
const wake = () => { if (paused) { paused = false; run(); } };

fit();
if (!scene.scene_start(size[0], size[1], (Date.now() & 0x7fffffff) | 1, SEASON, night())) throw new Error("scene failed to start");
draw(0);
play.hidden = false;

canvas.addEventListener("touchstart", (e) => { if (scene.scene_grips(...at(e.touches[0]))) e.preventDefault(); }, { passive: false });
canvas.addEventListener("pointerdown", (e) => {
  skip = false;
  if (held !== null || e.button !== 0 || !scene.scene_grips(...at(e))) return;
  wake();
  held = e.pointerId;
  skip = true;
  canvas.setPointerCapture(held);
  scene.scene_touch(0, ...at(e));
});
canvas.addEventListener("pointermove", (e) => {
  if (e.pointerId === held) scene.scene_touch(1, ...at(e));
  else if (e.pointerType === "mouse") canvas.style.cursor = scene.scene_grips(...at(e)) ? "grab" : scene.scene_reacts(...at(e)) ? "pointer" : "";
});
for (const [name, phase] of [["pointerup", 2], ["pointercancel", 3]]) {
  canvas.addEventListener(name, (e) => { if (e.pointerId === held) { held = null; scene.scene_touch(phase, ...at(e)); } });
}
canvas.addEventListener("click", (e) => {
  if (skip || !scene.scene_reacts(...at(e))) return;
  wake();
  scene.scene_touch(0, ...at(e));
  scene.scene_touch(2, ...at(e));
});
pause.addEventListener("click", () => { paused = !paused; run(); });
document.addEventListener("visibilitychange", run);
document.addEventListener("themechange", () => { scene.scene_night(night()); draw(0); });
calm.addEventListener("change", () => { paused = calm.matches; run(); });
new ResizeObserver(() => { if (fit()) { held = null; scene.scene_resize(size[0], size[1]); draw(0); } }).observe(hero);
new IntersectionObserver(([e]) => { seen = e.isIntersecting; run(); }).observe(hero);
run();
