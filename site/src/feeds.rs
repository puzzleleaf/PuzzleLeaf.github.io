use maud::html;
use std::fmt::Write;

use crate::config::Config;
use crate::lang::Lang;
use crate::post::Post;

const XML: &str = "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n";

pub fn rss(config: &Config, lang: Lang, posts: &[&Post]) -> String {
    let mut body = String::new();
    for p in posts {
        let link = config.link(&p.path());
        let item = html! { item { title { (p.title) } guid { (link) } pubDate { (p.date.rfc822()) } description { (p.description) } @for t in &p.tags { category { (t) } } } };
        body.push_str(&item.into_string().replace("<guid>", &format!("<link>{link}</link><guid>")));
    }
    let head = html! { title { (config.title) } description { (config.about(lang).description) } language { (lang.code()) } }.into_string();
    format!(
        "{XML}<rss version=\"2.0\" xmlns:atom=\"http://www.w3.org/2005/Atom\"><channel>{head}<link>{}</link><atom:link href=\"{}\" rel=\"self\" type=\"application/rss+xml\"/>{body}</channel></rss>\n",
        config.link(&lang.path("/")),
        config.link(&lang.path("/rss.xml"))
    )
}

pub struct Entry {
    pub lang: Lang,
    pub path: String,
    pub twin: Option<String>,
    pub day: Option<String>,
}

pub fn sitemap(config: &Config, pages: &[Entry]) -> String {
    let mut urls = String::new();
    for e in pages {
        let link = config.link(&e.path);
        write!(urls, "<url><loc>{link}</loc>").expect("writing to a string");
        if let Some(twin) = &e.twin {
            for (lang, href) in [(e.lang, &link), (e.lang.other(), &config.link(twin))] {
                write!(urls, "<xhtml:link rel=\"alternate\" hreflang=\"{}\" href=\"{href}\"/>", lang.code()).expect("writing to a string");
            }
        }
        if let Some(day) = &e.day {
            write!(urls, "<lastmod>{day}</lastmod>").expect("writing to a string");
        }
        urls.push_str("</url>");
    }
    format!("{XML}<urlset xmlns=\"http://www.sitemaps.org/schemas/sitemap/0.9\" xmlns:xhtml=\"http://www.w3.org/1999/xhtml\">{urls}</urlset>\n")
}

pub fn robots(config: &Config) -> String {
    format!("User-agent: *\nAllow: /\nDisallow: /games/*/play/\n\nSitemap: {}\n", config.link("/sitemap.xml"))
}

pub fn llms(config: &Config, posts: &[Post]) -> String {
    let mut out = format!("# {}\n\n> {}\n> {}\n", config.title, config.ko.description, config.en.description);
    for (lang, name) in [(Lang::Ko, "한국어"), (Lang::En, "English")] {
        write!(out, "\n## {name}\n\n").expect("writing to a string");
        for p in posts.iter().filter(|p| p.lang == lang) {
            writeln!(out, "- [{}]({}): {}", p.title, config.link(&p.raw()), p.description).expect("writing to a string");
        }
    }
    out
}

pub fn raw(config: &Config, p: &Post) -> String {
    format!("# {}\n\n> {}\n\n- Date: {}\n- URL: {}\n\n{}\n", p.title, p.description, p.date, config.link(&p.path()), p.source)
}
