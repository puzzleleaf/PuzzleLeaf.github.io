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
    date: String,
    updated: Option<String>,
    #[serde(default)]
    tags: Vec<String>,
    image: Option<String>,
    #[serde(default)]
    draft: bool,
}

pub struct Post {
    pub lang: Lang,
    pub slug: String,
    pub title: String,
    pub description: String,
    pub date: Date,
    pub updated: Option<Date>,
    pub tags: Vec<String>,
    pub image: Option<String>,
    pub draft: bool,
    pub source: String,
    pub body: Rendered,
}

impl Post {
    pub fn path(&self) -> String {
        self.lang.path(&format!("/posts/{}/", self.slug))
    }

    pub fn thread(&self) -> String {
        format!("/posts/{}/", self.slug)
    }

    pub fn raw(&self) -> String {
        self.lang.path(&format!("/posts/{}.md", self.slug))
    }

    pub fn touched(&self) -> Date {
        self.updated.unwrap_or(self.date)
    }

    pub fn parse(stem: &str, text: &str) -> Result<Self, String> {
        let text = text.replace("\r\n", "\n");
        let (front, source) = text.strip_prefix("+++\n").and_then(|t| t.split_once("\n+++\n")).ok_or("글 맨 위에 +++ 로 감싼 정보가 없어요")?;
        let front: Front = toml::from_str(front).map_err(|e| e.to_string())?;
        let (slug, lang) = Lang::split(stem);
        if slug.is_empty() || !slug.bytes().all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-') {
            return Err("파일 이름은 주소가 돼요. 영어 소문자, 숫자, -만 쓰고, 영어 글은 끝에 .en을 붙여요".into());
        }
        if let Some(tag) = front.tags.iter().find(|t| t.trim().is_empty() || t.starts_with('.') || t.contains(['/', '\\'])) {
            return Err(format!("태그로 쓸 수 없어요: {tag:?}"));
        }
        Ok(Self {
            lang,
            slug: slug.into(),
            date: front.date.parse()?,
            updated: front.updated.map(|d| d.parse()).transpose()?,
            title: front.title,
            description: front.description,
            tags: front.tags,
            image: front.image,
            draft: front.draft,
            body: markdown::render(source),
            source: source.trim().into(),
        })
    }
}

pub fn load(dir: &Path, drafts: bool) -> Result<Vec<Post>, String> {
    let mut posts = Vec::new();
    for entry in fs::read_dir(dir).map_err(|e| format!("{}: {e}", dir.display()))? {
        let path = entry.map_err(|e| e.to_string())?.path();
        if path.extension().is_none_or(|e| e != "md") {
            continue;
        }
        let stem = path.file_stem().unwrap_or_default().to_string_lossy();
        let text = fs::read_to_string(&path).map_err(|e| e.to_string())?;
        let post = Post::parse(&stem, &text).map_err(|e| format!("{}: {e}", path.display()))?;
        if drafts || !post.draft {
            posts.push(post);
        }
    }
    posts.sort_by(|a, b| b.date.cmp(&a.date).then_with(|| a.slug.cmp(&b.slug)));
    Ok(posts)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mistakes_in_a_post_stop_the_build() {
        let text = |extra: &str| format!("+++\ntitle = \"글\"\ndescription = \"설명\"\ndate = \"2027-01-02\"\n{extra}\n+++\n본문");
        assert!(Post::parse("hello-1", &text("tags = [\"Rust\"]")).is_ok());
        let english = Post::parse("hello-1.en", &text("")).unwrap();
        assert_eq!((english.path().as_str(), english.thread().as_str()), ("/en/posts/hello-1/", "/posts/hello-1/"));
        assert!(Post::parse("hello.fr", &text("")).is_err());
        assert!(Post::parse("한글", &text("")).is_err());
        assert!(Post::parse("a", &text("tags = [\"../x\"]")).is_err());
        assert!(Post::parse("a", &text("tag = [\"오타\"]")).is_err());
        assert!(Post::parse("a", "본문만").is_err());
    }
}
