use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use crate::config::Config;
use crate::game::{self, Game};
use crate::lang::Lang;
use crate::post::{self, Post};
use crate::{feeds, pages};

fn write(path: &Path, text: &str) -> Result<(), String> {
    let fail = |e: std::io::Error| format!("{}: {e}", path.display());
    fs::create_dir_all(path.parent().unwrap_or(path)).map_err(fail)?;
    fs::write(path, text).map_err(fail)
}

fn copy(from: &Path, to: &Path) -> Result<(), String> {
    fs::create_dir_all(to).map_err(|e| e.to_string())?;
    for entry in fs::read_dir(from).map_err(|e| format!("{}: {e}", from.display()))? {
        let path = entry.map_err(|e| e.to_string())?.path();
        let target = to.join(path.file_name().unwrap_or_default());
        if path.is_dir() {
            copy(&path, &target)?;
        } else if path.file_name().is_some_and(|n| n != ".DS_Store") {
            fs::copy(&path, &target).map_err(|e| e.to_string())?;
        }
    }
    Ok(())
}

pub fn build(root: &Path, out: &Path, drafts: bool) -> Result<usize, String> {
    let config = fs::read_to_string(root.join("site.toml")).map_err(|e| e.to_string())?;
    let config: Config = toml::from_str(&config).map_err(|e| format!("site.toml: {e}"))?;
    let posts = post::load(&root.join("content/posts"), drafts)?;
    let games = game::load(root)?;
    if out.exists() {
        fs::remove_dir_all(out).map_err(|e| e.to_string())?;
    }
    copy(&root.join("static"), out)?;
    let page = |path: &str| out.join(path.trim_start_matches('/')).join("index.html");
    let mut map: Vec<feeds::Entry> = Vec::new();

    for lang in Lang::ALL {
        let site = pages::Site { config: &config, lang, games: !games.is_empty() };
        let here = |rest: &str| lang.path(rest);
        let there = |rest: &str| lang.other().path(rest);
        let own: Vec<&Post> = posts.iter().filter(|p| p.lang == lang).collect();
        let listed: Vec<&Post> = posts.iter().filter(|p| p.lang == lang || !own.iter().any(|o| o.slug == p.slug)).collect();

        write(&page(&here("/")), &pages::home(&site, &listed))?;
        let newest = listed.iter().map(|p| p.touched()).max().map(|d| d.to_string());
        map.push(feeds::Entry { lang, path: here("/"), twin: Some(there("/")), day: newest });

        let tags = by_tag(&own);
        let theirs = by_tag(&posts.iter().filter(|p| p.lang != lang).collect::<Vec<_>>());
        write(&page(&here("/tags/")), &pages::tags(&site, &tags))?;
        map.push(feeds::Entry { lang, path: here("/tags/"), twin: Some(there("/tags/")), day: None });
        for (tag, tagged) in &tags {
            let rest = format!("/tags/{tag}/");
            let shared = theirs.iter().any(|(t, _)| t == tag);
            write(&page(&here(&rest)), &pages::tag(&site, tag, tagged, shared))?;
            map.push(feeds::Entry { lang, path: here(&rest), twin: shared.then(|| there(&rest)), day: None });
        }
        for (i, p) in own.iter().enumerate() {
            let twin = posts.iter().find(|t| t.slug == p.slug && t.lang != lang);
            write(&page(&p.path()), &pages::post(&site, &own, i, twin))?;
            write(&out.join(p.raw().trim_start_matches('/')), &feeds::raw(&config, p))?;
            if !p.draft {
                map.push(feeds::Entry { lang, path: p.path(), twin: twin.map(Post::path), day: Some(p.touched().to_string()) });
            }
        }
        if !games.is_empty() {
            let own: Vec<&Game> = games.iter().filter(|g| g.lang == lang).collect();
            let listed: Vec<&Game> = games.iter().filter(|g| g.lang == lang || !own.iter().any(|o| o.slug == g.slug)).collect();
            write(&page(&here("/games/")), &pages::games(&site, &listed))?;
            map.push(feeds::Entry { lang, path: here("/games/"), twin: Some(there("/games/")), day: None });
            for g in &own {
                let twin = games.iter().find(|t| t.slug == g.slug && t.lang != lang);
                write(&page(&g.path()), &pages::game(&site, g, twin))?;
                map.push(feeds::Entry { lang, path: g.path(), twin: twin.map(Game::path), day: g.updated.map(|d| d.to_string()) });
            }
        }
        write(&out.join(here("/rss.xml").trim_start_matches('/')), &feeds::rss(&config, lang, &own))?;
        if lang == Lang::Ko {
            write(&out.join("404.html"), &pages::missing(&site))?;
        }
    }
    write(&out.join("sitemap.xml"), &feeds::sitemap(&config, &map))?;
    write(&out.join("robots.txt"), &feeds::robots(&config))?;
    write(&out.join("llms.txt"), &feeds::llms(&config, &posts))?;
    Ok(posts.len())
}

fn by_tag<'a>(posts: &[&'a Post]) -> Vec<(String, Vec<&'a Post>)> {
    let mut tags: BTreeMap<String, Vec<&Post>> = BTreeMap::new();
    for p in posts {
        p.tags.iter().for_each(|t| tags.entry(t.clone()).or_default().push(p));
    }
    tags.into_iter().collect()
}
