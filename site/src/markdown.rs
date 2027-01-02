use std::collections::HashMap;
use std::sync::LazyLock;

use maud::{Escaper, html};
use pulldown_cmark::{CodeBlockKind, CowStr, Event, HeadingLevel, Options, Parser, Tag, TagEnd};
use std::fmt::Write;
use syntect::html::{ClassStyle, ClassedHTMLGenerator};
use syntect::parsing::SyntaxSet;
use syntect::util::LinesWithEndings;

use crate::picture;

static SYNTAXES: LazyLock<SyntaxSet> = LazyLock::new(SyntaxSet::load_defaults_newlines);

pub struct Heading {
    pub id: String,
    pub text: String,
    pub deep: bool,
}

pub struct Rendered {
    pub html: String,
    pub headings: Vec<Heading>,
    pub letters: usize,
}

fn escape(text: &str) -> String {
    let mut out = String::new();
    write!(Escaper::new(&mut out), "{text}").expect("writing to a string");
    out
}

fn slug(text: &str, seen: &mut HashMap<String, usize>) -> String {
    let words: Vec<String> = text.split(|c: char| !c.is_alphanumeric()).filter(|w| !w.is_empty()).map(str::to_lowercase).collect();
    let base = if words.is_empty() { "section".into() } else { words.join("-") };
    let count = seen.entry(base.clone()).or_default();
    *count += 1;
    if *count == 1 { base } else { format!("{base}-{count}") }
}

fn code_block(lang: &str, code: &str) -> String {
    let syntax = SYNTAXES.find_syntax_by_token(lang).unwrap_or_else(|| SYNTAXES.find_syntax_plain_text());
    let mut lines = ClassedHTMLGenerator::new_with_class_style(syntax, &SYNTAXES, ClassStyle::SpacedPrefixed { prefix: "c-" });
    let colored = LinesWithEndings::from(code).try_for_each(|line| lines.parse_html_for_line_which_includes_newline(line));
    let body = if colored.is_ok() { lines.finalize() } else { escape(code) };
    let label = (!lang.is_empty()).then(|| format!(" data-lang=\"{}\"", escape(lang))).unwrap_or_default();
    format!("<pre tabindex=\"0\"{label}><code>{body}</code></pre>\n")
}

pub fn render(source: &str) -> Rendered {
    let options = Options::ENABLE_TABLES | Options::ENABLE_FOOTNOTES | Options::ENABLE_STRIKETHROUGH | Options::ENABLE_TASKLISTS;
    let (mut events, mut headings, mut seen) = (Vec::new(), Vec::new(), HashMap::new());
    let mut letters = 0;
    let mut parser = Parser::new_ext(source, options);
    while let Some(event) = parser.next() {
        match event {
            Event::Start(Tag::CodeBlock(kind)) => {
                let lang = match &kind {
                    CodeBlockKind::Fenced(info) => info.split_whitespace().next().unwrap_or_default().to_string(),
                    CodeBlockKind::Indented => String::new(),
                };
                let mut code = String::new();
                for inner in parser.by_ref() {
                    match inner {
                        Event::Text(t) => code.push_str(&t),
                        Event::End(TagEnd::CodeBlock) => break,
                        _ => {}
                    }
                }
                events.push(Event::Html(CowStr::from(code_block(&lang, &code))));
            }
            Event::Start(Tag::Heading { level, .. }) => {
                let inner: Vec<Event> = parser.by_ref().take_while(|e| !matches!(e, Event::End(TagEnd::Heading(_)))).collect();
                let text: String = inner.iter().filter_map(|e| if let Event::Text(t) | Event::Code(t) = e { Some(t.as_ref()) } else { None }).collect();
                let id = slug(&text, &mut seen);
                let level = level.max(HeadingLevel::H2);
                events.push(Event::Html(CowStr::from(format!("<{level} id=\"{id}\">"))));
                events.extend(inner);
                events.push(Event::Html(CowStr::from(format!("</{level}>\n"))));
                if level <= HeadingLevel::H3 {
                    headings.push(Heading { id, text, deep: level == HeadingLevel::H3 });
                }
            }
            Event::Start(Tag::Image { dest_url, title, .. }) => {
                let inner = parser.by_ref().take_while(|e| !matches!(e, Event::End(TagEnd::Image)));
                let alt: String = inner.filter_map(|e| if let Event::Text(t) | Event::Code(t) = e { Some(t.to_string()) } else { None }).collect();
                let size = picture::size(&dest_url);
                let tag = html! { img src=(dest_url) alt=(alt) width=[size.map(|s| s.0)] height=[size.map(|s| s.1)] title=[(!title.is_empty()).then_some(&title)] loading="lazy" decoding="async"; };
                events.push(Event::InlineHtml(CowStr::from(tag.into_string())));
            }
            Event::Start(Tag::Table(columns)) => {
                events.push(Event::Html(CowStr::from("<div class=\"table\" tabindex=\"0\">")));
                events.push(Event::Start(Tag::Table(columns)));
            }
            Event::End(TagEnd::Table) => {
                events.push(Event::End(TagEnd::Table));
                events.push(Event::Html(CowStr::from("</div>\n")));
            }
            other => {
                if let Event::Text(t) = &other {
                    letters += t.chars().filter(|c| !c.is_whitespace()).count();
                }
                events.push(other);
            }
        }
    }
    let mut html = String::new();
    pulldown_cmark::html::push_html(&mut html, events.into_iter());
    Rendered { html, headings, letters }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn headings_get_unique_korean_ids_and_never_compete_with_the_title() {
        let out = render("# 왜 Rust?\n\n## 왜 Rust?\n\n### `cargo` 쓰기");
        let ids: Vec<&str> = out.headings.iter().map(|h| h.id.as_str()).collect();
        assert_eq!(ids, ["왜-rust", "왜-rust-2", "cargo-쓰기"]);
        assert!(!out.html.contains("<h1"));
        assert!(out.html.contains("<h3 id=\"cargo-쓰기\"><code>cargo</code> 쓰기</h3>"));
    }

    #[test]
    fn code_is_escaped_and_colored_and_images_wait() {
        let out = render("```rust\nlet a = \"<b>\";\n```\n\n```이상한말\n<script>\n```\n\n![\"나무\"](/a.png)");
        assert!(out.html.contains("data-lang=\"rust\"") && out.html.contains("c-storage"));
        assert!(!out.html.contains("<b>") && !out.html.contains("<script>"));
        assert!(out.html.contains("alt=\"&quot;나무&quot;\"") && out.html.contains("loading=\"lazy\""));
    }
}
