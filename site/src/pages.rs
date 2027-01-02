use maud::{DOCTYPE, Markup, PreEscaped, html};
use serde_json::json;

use crate::config::{Config, encode};
use crate::game::Game;
use crate::lang::{Lang, Words};
use crate::post::Post;

const PIECE: &str = "M5 5h4.2a2.9 2.9 0 1 1 5.6 0H19v4.2a2.9 2.9 0 1 1 0 5.6V19H5v-4.2a2.9 2.9 0 1 0 0-5.6z";
const THEME: &str = r#"(()=>{let t;try{t=localStorage.getItem("theme")}catch{}document.documentElement.dataset.theme=t||(matchMedia("(prefers-color-scheme: dark)").matches?"dark":"light")})()"#;
const GREET: &str = r#"(()=>{if(/bot|crawl|spider|yeti|slurp|lighthouse/i.test(navigator.userAgent))return;let l;try{l=localStorage.getItem("lang")}catch{}if((l||(/^ko/i.test(navigator.language)?"ko":"en"))==="en")location.replace("/en/"+location.hash)})()"#;

pub struct Site<'a> {
    pub config: &'a Config,
    pub lang: Lang,
    pub games: bool,
}

impl Site<'_> {
    fn words(&self) -> &'static Words {
        self.lang.words()
    }

    fn tag(&self, tag: &str) -> String {
        encode(&self.lang.path(&format!("/tags/{tag}/")))
    }
}

struct Head<'a> {
    title: String,
    description: &'a str,
    path: String,
    twin: Option<String>,
    image: Option<&'a str>,
    post: Option<&'a Post>,
    game: Option<&'a Game>,
    index: bool,
    home: bool,
}

impl<'a> Head<'a> {
    fn new(title: String, description: &'a str, path: String) -> Self {
        Self { title, description, path, twin: None, image: None, post: None, game: None, index: true, home: false }
    }
}

fn structured(site: &Site, head: &Head, url: &str, image: &str) -> String {
    let config = site.config;
    let person = json!({ "@type": "Person", "name": config.author, "url": config.github });
    let data = match (head.post, head.game) {
        (_, Some(g)) => json!({
            "@context": "https://schema.org", "@type": "VideoGame", "name": g.title, "description": g.description, "url": url, "image": image,
            "genre": g.genres, "author": person, "inLanguage": site.lang.code(), "gamePlatform": "Web browser", "applicationCategory": "Game",
            "screenshot": g.shots.iter().map(|s| config.link(&s.image)).collect::<Vec<_>>(),
        }),
        (Some(p), None) => json!({
            "@context": "https://schema.org", "@type": "BlogPosting", "headline": p.title, "description": p.description,
            "datePublished": p.date.iso(), "dateModified": p.touched().iso(), "image": image, "author": person,
            "mainEntityOfPage": url, "keywords": p.tags, "inLanguage": site.lang.code(),
        }),
        (None, None) => json!({
            "@context": "https://schema.org", "@type": "Blog", "name": config.title, "description": config.about(site.lang).description,
            "url": config.link(&site.lang.path("/")), "author": person, "inLanguage": site.lang.code(),
        }),
    };
    data.to_string().replace('<', "\\u003c")
}

fn layout(site: &Site, head: &Head, body: Markup) -> String {
    let (config, words, other) = (site.config, site.words(), site.lang.other());
    let url = config.link(&head.path);
    let image = head.image.map_or_else(|| config.link("/og.png"), |i| if i.starts_with("http") { i.into() } else { config.link(i) });
    let default = match &head.twin {
        _ if head.home => config.link("/"),
        Some(twin) if site.lang == Lang::Ko => config.link(twin),
        _ => url.clone(),
    };
    let page = html! {
        (DOCTYPE)
        html lang=(site.lang.code()) {
            head {
                meta charset="utf-8";
                script { (PreEscaped(THEME)) }
                @if head.home && site.lang == Lang::Ko { script { (PreEscaped(GREET)) } }
                meta name="viewport" content="width=device-width, initial-scale=1";
                title { (head.title) }
                meta name="description" content=(head.description);
                meta name="robots" content=(if head.index { "index, follow, max-image-preview:large" } else { "noindex, follow" });
                meta name="author" content=(config.author);
                @if head.index { link rel="canonical" href=(url); }
                @if let Some(twin) = &head.twin {
                    link rel="alternate" hreflang=(site.lang.code()) href=(url);
                    link rel="alternate" hreflang=(other.code()) href=(config.link(twin));
                    link rel="alternate" hreflang="x-default" href=(default);
                    meta property="og:locale:alternate" content=(other.region());
                }
                meta property="og:type" content=(if head.post.is_some() { "article" } else { "website" });
                meta property="og:site_name" content=(config.title);
                meta property="og:title" content=(head.post.map_or(&head.title, |p| &p.title));
                meta property="og:description" content=(head.description);
                meta property="og:url" content=(url);
                meta property="og:image" content=(image);
                meta property="og:locale" content=(site.lang.region());
                meta name="twitter:card" content="summary_large_image";
                @if let Some(p) = head.post {
                    meta property="article:published_time" content=(p.date.iso());
                    meta property="article:modified_time" content=(p.touched().iso());
                    @for tag in &p.tags { meta property="article:tag" content=(tag); }
                }
                meta name="theme-color" content="#b5dfea";
                link rel="icon" href="/favicon.svg" type="image/svg+xml";
                link rel="icon" href="/favicon-32.png" sizes="32x32" type="image/png";
                link rel="apple-touch-icon" href="/apple-touch-icon.png";
                link rel="alternate" type="application/rss+xml" title=(config.title) href=(site.lang.path("/rss.xml"));
                link rel="preconnect" href="https://fonts.googleapis.com";
                link rel="preconnect" href="https://fonts.gstatic.com" crossorigin;
                link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Bagel+Fat+One&family=IBM+Plex+Mono:wght@400;600&family=IBM+Plex+Sans+KR:wght@400;600;700&display=swap";
                link rel="stylesheet" href="/style.css";
                script type="application/ld+json" { (PreEscaped(structured(site, head, &url, &image))) }
                script defer src="/ui.js" {}
                @if head.home { script type="module" src="/scene.js" {} }
                @if !config.goatcounter.is_empty() {
                    script defer src="/visits.js" data-code=(config.goatcounter) {}
                    script async src="https://gc.zgo.at/count.js" data-goatcounter={ "https://" (config.goatcounter) ".goatcounter.com/count" } {}
                }
            }
            body class=(if head.home { "home" } else { "inner" }) {
                a.skip href="#main" { (words.skip) }
                header.top {
                    @if !head.home { a.brand href=(site.lang.path("/")) { img src="/logo.webp" alt="" width="32" height="32"; span { (config.title) } } }
                    nav aria-label=(words.menu) {
                        @if site.games { a href=(site.lang.path("/games/")) { (words.games) } }
                        a href=(site.lang.path("/tags/")) { (words.tags) }
                        a href=(encode(head.twin.as_deref().unwrap_or(&other.path("/")))) hreflang=(other.code()) lang=(other.code()) data-lang=(other.code()) aria-label=(words.switch_name) title=(words.switch_name) { (words.switch) }
                        button #theme type="button" hidden data-dark=(words.to_dark) data-light=(words.to_light) {
                            svg viewBox="0 0 24 24" width="22" height="22" aria-hidden="true" { circle cx="12" cy="12" r="8.5" fill="none" stroke="currentColor" stroke-width="2" {} path d="M12 3.5a8.5 8.5 0 0 1 0 17z" fill="currentColor" {} }
                        }
                    }
                }
                (body)
                footer.foot {
                    span { "© " (config.author) }
                    @if !config.goatcounter.is_empty() { span data-visits="TOTAL" hidden { (words.visits) " " b {} } }
                    a href=(config.github) { "GitHub" }
                }
            }
        }
    };
    page.into_string()
}

fn offer(site: &Site, twin: Option<&String>) -> Markup {
    let other = site.lang.other();
    html! { @if let Some(twin) = twin { p.offer hidden data-offer=(other.code()) { a href=(encode(twin)) lang=(other.code()) hreflang=(other.code()) data-lang=(other.code()) { (site.words().offer) } } } }
}

fn list(site: &Site, posts: &[&Post]) -> Markup {
    html! {
        ol.posts {
            @for (i, p) in posts.iter().enumerate() {
                @let foreign = p.lang != site.lang;
                li {
                    svg.piece data-hue=(i % 5) viewBox="0 0 24 24" aria-hidden="true" { path d=(PIECE) {} }
                    div {
                        h2 lang=[foreign.then_some(p.lang.code())] { a href=(p.path()) { (p.title) } }
                        p lang=[foreign.then_some(p.lang.code())] { (p.description) }
                        div.meta {
                            time datetime=(p.date) { (site.lang.day(p.date)) }
                            @if foreign { span { (site.words().foreign) } } @else { @for tag in &p.tags { a href=(site.tag(tag)) { (tag) } } }
                        }
                    }
                }
            }
        }
    }
}

pub fn home(site: &Site, posts: &[&Post]) -> String {
    let (config, words) = (site.config, site.words());
    let about = config.about(site.lang);
    let mut head = Head::new(format!("{} | {}", config.title, words.blog), &about.description, site.lang.path("/"));
    (head.home, head.twin) = (true, Some(site.lang.other().path("/")));
    layout(site, &head, html! {
        section.hero {
            canvas #scene aria-hidden="true" {}
            div.hello { h1 { (config.title) } p { (about.tagline) } }
            div.play #play hidden {
                p { span #hint data-done=(words.done) { (words.hint) } " " b #count {} }
                button #pause type="button" data-resume=(words.resume) { (words.pause) }
            }
        }
        main #main { @if posts.is_empty() { p.empty { (words.empty) } } @else { (list(site, posts)) } }
    })
}

pub fn post(site: &Site, posts: &[&Post], at: usize, twin: Option<&Post>) -> String {
    let (config, words, p) = (site.config, site.words(), posts[at]);
    let mut head = Head::new(format!("{} | {}", p.title, config.title), &p.description, p.path());
    (head.image, head.post, head.index, head.twin) = (p.image.as_deref(), Some(p), !p.draft, twin.map(Post::path));
    let tops = p.body.headings.iter().filter(|h| !h.deep).count();
    layout(site, &head, html! {
        main #main {
            (offer(site, head.twin.as_ref()))
            article {
                header.title {
                    h1 { (p.title) }
                    p.lead { (p.description) }
                    div.meta {
                        time datetime=(p.date) { (site.lang.day(p.date)) }
                        @if let Some(u) = p.updated { span { (site.lang.updated(u)) } }
                        span { (site.lang.minutes(p.body.letters)) }
                        @if !config.goatcounter.is_empty() { span data-visits=(p.path()) hidden { (words.views) " " b {} } }
                        @for tag in &p.tags { a href=(site.tag(tag)) { (tag) } }
                    }
                }
                @if tops >= 3 {
                    details.toc { summary { (words.contents) } ol { @for h in &p.body.headings { li.deep[h.deep] { a href={ "#" (encode(&h.id)) } { (h.text) } } } } }
                }
                div.prose { (PreEscaped(&p.body.html)) }
            }
            nav.around aria-label=(words.around) {
                @if let Some(older) = posts.get(at + 1) { a href=(older.path()) { small { (words.older) } (older.title) } }
                @if at > 0 { a.next href=(posts[at - 1].path()) { small { (words.newer) } (posts[at - 1].title) } }
            }
            @if let Some(c) = &config.comments {
                section.comments #comments data-repo=(c.repo) data-repo-id=(c.repo_id) data-category=(c.category) data-category-id=(c.category_id)
                    data-mapping="specific" data-term=(p.thread()) data-strict="1" data-reactions-enabled="1" data-emit-metadata="0"
                    data-input-position="top" data-lang=(site.lang.code()) data-loading="lazy" {
                    h2 { (words.comments) }
                    noscript { p { a href={ "https://github.com/" (c.repo) "/discussions" } { (words.comments_link) } } }
                }
            }
        }
    })
}

pub fn tags(site: &Site, tags: &[(String, Vec<&Post>)]) -> String {
    let words = site.words();
    let mut head = Head::new(format!("{} | {}", words.tags, site.config.title), words.tags_about, site.lang.path("/tags/"));
    head.twin = Some(site.lang.other().path("/tags/"));
    layout(site, &head, html! {
        main #main { h1 { (words.tags) } ul.tags { @for (tag, posts) in tags { li { a href=(site.tag(tag)) { (tag) " " small { (posts.len()) } } } } } }
    })
}

pub fn tag(site: &Site, tag: &str, posts: &[&Post], twin: bool) -> String {
    let description = site.lang.tagged(tag, posts.len());
    let rest = format!("/tags/{tag}/");
    let mut head = Head::new(format!("{tag} | {}", site.config.title), &description, site.lang.path(&rest));
    head.twin = twin.then(|| site.lang.other().path(&rest));
    layout(site, &head, html! { main #main { h1 { (tag) } (list(site, posts)) } })
}

pub fn missing(site: &Site) -> String {
    let mut head = Head::new(format!("404 | {}", site.config.title), "찾는 페이지가 없습니다. This page does not exist.", "/404.html".into());
    head.index = false;
    layout(site, &head, html! {
        main #main {
            h1 { "여기 맞는 조각이 없어요" }
            p { "주소가 바뀌었거나 지워진 글이에요. " a href="/" { "글 목록에서 찾아보기" } }
            p lang="en" { "No piece fits here. The page may have moved or been removed. " a href="/en/" { "Browse the posts" } }
        }
    })
}

fn labels(g: &Game) -> Markup {
    html! { ul.genres { @for t in &g.genres { li { (t) } } } }
}

pub fn games(site: &Site, games: &[&Game]) -> String {
    let words = site.words();
    let mut head = Head::new(format!("{} | {}", words.games, site.config.title), words.games_about, site.lang.path("/games/"));
    head.twin = Some(site.lang.other().path("/games/"));
    head.image = games.first().map(|g| g.cover.as_str());
    layout(site, &head, html! {
        main.shop #main {
            h1 { (words.games) }
            p.lead { (words.games_about) }
            @for g in games {
                article.feature lang=(g.lang.code()) {
                    a.cover href=(g.path()) tabindex="-1" aria-hidden="true" { (picture(&g.cover, "", false)) }
                    div {
                        h2 { a href=(g.path()) { (g.title) } }
                        p { (g.description) }
                        (labels(g))
                        p.go { a.button href={ (g.path()) "#play" } { (words.play) } a href=(g.path()) { (words.more) } }
                    }
                    @if !g.shots.is_empty() { ul.strip { @for s in g.shots.iter().take(4) { li { (picture(&s.image, &s.text, true)) } } } }
                }
            }
        }
    })
}

fn picture(image: &str, text: &str, wait: bool) -> Markup {
    let size = crate::picture::size(image);
    html! { img src=(image) alt=(text) width=[size.map(|s| s.0)] height=[size.map(|s| s.1)] loading=[wait.then_some("lazy")] decoding="async"; }
}

pub fn game(site: &Site, g: &Game, twin: Option<&Game>) -> String {
    let words = site.words();
    let mut head = Head::new(format!("{} | {}", g.title, site.config.title), &g.description, g.path());
    (head.image, head.twin, head.game) = (Some(g.cover.as_str()), twin.map(Game::path), Some(g));
    layout(site, &head, html! {
        main.shop #main {
            (offer(site, head.twin.as_ref()))
            header.title { h1 { (g.title) } p.lead { (g.description) } }
            div.counter {
                div #play {
                    div.stage #stage data-play=(g.play()) data-title=(g.title) { (picture(g.poster.as_ref().unwrap_or(&g.cover), "", false)) button #start type="button" { (words.play) } }
                    p.beside { a href=(g.play()) { (words.full) } }
                }
                aside {
                    (labels(g))
                    dl {
                        @if let Some(s) = &g.status { div { dt { (words.status) } dd { (s) } } }
                        @if let Some(d) = g.updated { div { dt { (words.changed) } dd { time datetime=(d) { (site.lang.day(d)) } } } }
                        @for [name, text] in &g.facts { div { dt { (name) } dd { (text) } } }
                    }
                }
            }
            @if !g.shots.is_empty() {
                section { h2 { (words.shots) } ul.shots tabindex="0" aria-label=(words.shots) { @for s in &g.shots { li { figure { a href=(s.image) { (picture(&s.image, &s.text, true)) } figcaption { (s.text) } } } } } }
            }
            div.prose { (PreEscaped(&g.body.html)) }
            @if !g.controls.is_empty() {
                section.prose { h2 { (words.controls) } div.table tabindex="0" { table { tbody { @for [what, how] in &g.controls { tr { th scope="row" { (what) } td { (how) } } } } } } }
            }
            script type="module" src="/play.js" {}
        }
    })
}
