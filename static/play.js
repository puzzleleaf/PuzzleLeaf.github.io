const stage = document.getElementById("stage");
document.getElementById("start").addEventListener("click", () => {
  const game = document.createElement("iframe");
  game.src = stage.dataset.play;
  game.title = stage.dataset.title;
  game.allow = "autoplay; fullscreen";
  stage.classList.add("on");
  stage.replaceChildren(game);
  game.focus();
});
