# puzzleleaf 블로그

[blog.puzzleleaf.dev](https://blog.puzzleleaf.dev)의 글과 코드예요. 글은 Rust로 만든 생성기가 HTML로 바꾸고, 첫 화면의 퍼즐 나무는 `puzzle_engine`으로 그려요.

## 글 쓰기

`content/posts/<영어-주소>.md`를 만들어요.

```markdown
+++
title = "제목"
description = "검색 결과와 목록에 나올 한두 문장"
date = "2027-01-02"
tags = ["Rust"]
draft = true
+++

본문
```

영어 글은 같은 이름에 `.en`을 붙여요 (`<영어-주소>.en.md`). 번역이 없는 글은 영어 목록에 "In Korean"으로 나와요.

`draft = true`인 글은 미리보기에만 나와요. `updated`(고친 날)와 `image`(공유 그림)도 적을 수 있어요.

```bash
cargo run -p site -- serve
```

`http://localhost:4321`에서 보고, 글을 고친 뒤 새로고침해요. `main`에 올리면 GitHub Actions가 배포해요.

## 폴더

| 폴더 | 내용 |
|---|---|
| `content/` | 글(`posts`)과 게임 소개(`games`) |
| `site/` | HTML 생성기. 엔진을 쓰지 않아요 |
| `scene/` | 첫 화면 장면. 고친 뒤 `./tools/build-scene.sh` |
| `engine/` | 엔진 서브모듈 (비공개) |
| `static/` | 그대로 올라가는 파일. `scene.wasm`도 여기 있어요 |

## 게임 올리기

지금은 올린 게임이 없어요. 브라우저에서 실행되는 게임은 게임물관리위원회 등급 분류 문제를 먼저 확인하고 올려요.

1. 게임 저장소에서 웹으로 빌드해요. 엔진 버전은 블로그와 달라도 돼요.
2. `./tools/add-game.sh <주소 이름> <웹 빌드 폴더>`
3. 그림은 `static/games/<주소 이름>/`에 넣어요.
4. `content/games/<주소 이름>.md`에 `title`, `description`, `cover`와 소개 글을 적어요. 영어 소개는 `<주소 이름>.en.md`예요.
   `poster`(실행 전 큰 그림), `status`, `updated`, `genres`, `controls`, `facts`, `[[shots]]`도 적을 수 있어요.

맥의 경로가 남은 빌드는 2번에서 막혀요.

## 방문자 수와 댓글

- 방문자 수: GoatCounter 코드를 `site.toml`의 `goatcounter`에 적으면 켜져요. 숫자를 화면에 보이려면 GoatCounter 설정에서 방문 수 공개를 켜야 해요.
- 댓글: GitHub Discussions를 쓰는 giscus예요.
