use serde::Deserialize;

use crate::lang::Lang;

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Config {
    pub title: String,
    pub author: String,
    pub url: String,
    pub github: String,
    pub ko: About,
    pub en: About,
    #[serde(default)]
    pub goatcounter: String,
    pub comments: Option<Comments>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct About {
    pub tagline: String,
    pub description: String,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Comments {
    pub repo: String,
    pub repo_id: String,
    pub category: String,
    pub category_id: String,
}

impl Config {
    pub fn about(&self, lang: Lang) -> &About {
        match lang {
            Lang::Ko => &self.ko,
            Lang::En => &self.en,
        }
    }

    pub fn link(&self, path: &str) -> String {
        format!("{}{}", self.url.trim_end_matches('/'), encode(path))
    }
}

pub fn encode(path: &str) -> String {
    path.bytes().fold(String::new(), |mut out, b| {
        if b.is_ascii_alphanumeric() || b"/-_.~".contains(&b) { out.push(b as char) } else { out.push_str(&format!("%{b:02X}")) }
        out
    })
}
