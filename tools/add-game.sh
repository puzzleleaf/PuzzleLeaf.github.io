#!/bin/sh
# 웹으로 빌드한 게임을 블로그에 넣어요: tools/add-game.sh <주소 이름> <웹 빌드 폴더>
# 게임마다 자기 엔진 버전으로 빌드한 결과물을 그대로 받아요. 이 맥의 경로가 남아 있으면 넣지 않아요.
set -eu
[ $# -eq 2 ] || { echo "tools/add-game.sh <주소 이름> <웹 빌드 폴더>" >&2; exit 1; }
name=$1
from=$2
case $name in *[!a-z0-9-]* | "") echo "이름은 영어 소문자, 숫자, -만 써요." >&2; exit 1 ;; esac
[ -f "$from/index.html" ] || { echo "$from/index.html이 없어요." >&2; exit 1; }
if grep -rlaE "/Users/|/home/[a-z]|$HOME" "$from"; then
  echo "위 파일에 이 컴퓨터의 경로가 남아 있어요. --remap-path-prefix를 넣어 다시 빌드해요 (tools/build-scene.sh 참고)." >&2
  exit 1
fi
to="$(dirname "$0")/../static/games/$name/play"
if [ -d "$to" ]; then rm -r "$to"; fi
mkdir -p "$to"
cp -R "$from/." "$to/"
echo "넣었어요. 소개 글은 content/games/$name.md에 적어요."
