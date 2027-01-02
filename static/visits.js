// GoatCounter가 센 방문 수를 보여 줘요. 쿠키를 쓰지 않고, 받지 못하면 숫자 자리를 숨겨 둬요.
const code = document.currentScript.dataset.code;
for (const spot of document.querySelectorAll("[data-visits]")) {
  fetch(`https://${code}.goatcounter.com/counter/${encodeURIComponent(spot.dataset.visits)}.json`)
    .then((r) => (r.ok ? r.json() : Promise.reject(r.status)))
    .then(({ count }) => { spot.querySelector("b").textContent = count; spot.hidden = false; })
    .catch(() => {});
}
