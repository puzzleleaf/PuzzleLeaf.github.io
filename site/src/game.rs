use std::fs;
use std::path::Path;

use serde::Deserialize;

use crate::date::Date;
use crate::lang::Lang;
use crate::markdown::{self, Rendered};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Front {
    title: String,
    description: String,
    cover: String,
    poster: Option<String>,
    status: Option<String>,
    updated: Option<String>,
    #[serde(default)]
    genres: Vec<String>,
    #[serde(default)]
    shots: Vec<Shot>,
    #[serde(default)]
    controls: Vec<[String; 2]>,
    #[serde(default)]
    facts: Vec<[String; 2]>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Shot {
    pub image: String,
    pub text: String,
}

pub struct Game {
    pub lang: Lang,
    pub slug: String,
    pub title: String,
    pub description: String,
    pub cover: String,
    pub poster: Option<String>,
    pub status: Option<String>,
    pub updated: Option<Date>,
    pub genres: Vec<String>,
    pub shots: Vec<Shot>,
    pub controls: Vec<[String; 2]>,
    pub facts: Vec<[String; 2]>,
    pub body: Rendered,
}

impl Game {
    pub fn path(&self) -> String {
        self.lang.path(&format!("/games/{}/", self.slug))
    }

    pub fn play(&self) -> String {
        format!("/games/{}/play/", self.slug)
    }
}

pub fn load(root: &Path) -> Result<Vec<Game>, String> {
    let dir = root.join("content/games");
    let mut games = Vec::new();
    for entry in fs::read_dir(&dir).into_iter().flatten().flatten() {
        let path = entry.path();
        if path.extension().is_none_or(|e| e != "md") {
            continue;
        }
        let fail = |e: String| format!("{}: {e}", path.display());
        let stem = path.file_stem().unwrap_or_default().to_string_lossy().into_owned();
        let (slug, lang) = Lang::split(&stem);
        let text = fs::read_to_string(&path).map_err(|e| fail(e.to_string()))?;
        let (front, source) = text.strip_prefix("+++\n").and_then(|t| t.split_once("\n+++\n")).ok_or_else(|| fail("맨 위에 +++ 로 감싼 정보가 없어요".into()))?;
        let front: Front = toml::from_str(front).map_err(|e| fail(e.to_string()))?;
        if !root.join("static/games").join(slug).join("play/index.html").is_file() {
            return Err(fail(format!("게임 파일이 없어요. tools/add-game.sh {slug} <웹 빌드 폴더> 를 먼저 실행해요")));
        }
        for image in front.shots.iter().map(|s| &s.image).chain([&front.cover]).chain(&front.poster) {
            if !root.join("static").join(image.trim_start_matches('/')).is_file() {
                return Err(fail(format!("static{image} 그림이 없어요")));
            }
        }
        games.push(Game {
            lang,
            slug: slug.into(),
            title: front.title,
            description: front.description,
            cover: front.cover,
            poster: front.poster,
            status: front.status,
            updated: front.updated.map(|d| d.parse()).transpose().map_err(fail)?,
            genres: front.genres,
            shots: front.shots,
            controls: front.controls,
            facts: front.facts,
            body: markdown::render(source),
        });
    }
    games.sort_by(|a, b| a.slug.cmp(&b.slug));
    Ok(games)
}
