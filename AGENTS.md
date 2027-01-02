# 블로그 작업 규칙

- 글은 미리 만든 HTML로 나와야 해요. 본문을 캔버스나 자바스크립트로 그리지 않아요.
- 폰(390px)에서 먼저 확인해요. 가로로 넘치지 않고, 글이 편하게 읽혀야 해요.
- 쿠키를 쓰는 도구(Google Analytics 등)를 넣지 않아요.
- 화면 글은 `site/src/lang.rs`에 한국어와 영어를 같이 적어요. 언어마다 주소가 따로 있어요 (`/`, `/en/`).
- `site`는 `engine`이나 `scene`에 기대지 않아요. 자동 배포는 비공개 엔진을 받지 못해요.
- 장면을 고치면 `./tools/build-scene.sh`로 `static/scene.wasm`을 다시 만들어요. 경로 검사를 빼지 않아요.
- `static/CNAME`과 `static/naver*.html`은 지우지 않아요.
- 푸시와 배포는 사용자가 말할 때만 해요.
