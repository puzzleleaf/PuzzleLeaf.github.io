// 화면 모드와 언어. 고르기 전에는 브라우저 설정을 따르고, 고른 값은 쿠키가 아니라 localStorage에 남겨요.
(() => {
  const root = document.documentElement;
  const system = matchMedia("(prefers-color-scheme: dark)");
  const button = document.getElementById("theme");
  const keep = {
    get(key) { try { return localStorage.getItem(key); } catch { return null; } },
    set(key, value) { try { if (value) localStorage.setItem(key, value); else localStorage.removeItem(key); } catch {} },
  };
  const wanted = () => keep.get("theme") || (system.matches ? "dark" : "light");

  function paint() {
    const theme = wanted();
    const changed = root.dataset.theme !== theme;
    root.dataset.theme = theme;
    document.querySelector('meta[name="theme-color"]').content = theme === "dark" ? "#17394a" : "#b5dfea";
    button.setAttribute("aria-label", theme === "dark" ? button.dataset.light : button.dataset.dark);
    button.title = button.getAttribute("aria-label");
    if (!changed) return;
    document.dispatchEvent(new Event("themechange"));
    const frame = document.querySelector("iframe.giscus-frame");
    if (frame) frame.contentWindow.postMessage({ giscus: { setConfig: { theme } } }, "https://giscus.app");
  }

  button.hidden = false;
  button.addEventListener("click", () => {
    const next = root.dataset.theme === "dark" ? "light" : "dark";
    keep.set("theme", next === (system.matches ? "dark" : "light") ? null : next);
    paint();
  });
  system.addEventListener("change", paint);
  addEventListener("storage", paint);
  addEventListener("pageshow", paint);
  paint();

  for (const name of ["click", "auxclick"]) {
    document.addEventListener(name, (e) => { const link = e.target.closest("a[data-lang]"); if (link) keep.set("lang", link.dataset.lang); });
  }
  const offer = document.querySelector("[data-offer]");
  const lang = keep.get("lang") || (/^ko/i.test(navigator.language) ? "ko" : "en");
  if (offer && offer.dataset.offer === lang) offer.hidden = false;

  const comments = document.getElementById("comments");
  if (comments) {
    const script = document.createElement("script");
    Object.assign(script.dataset, comments.dataset, { theme: root.dataset.theme });
    Object.assign(script, { src: "https://giscus.app/client.js", async: true, crossOrigin: "anonymous" });
    comments.append(script);
  }
})();
