use crate::date::Date;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Lang {
    Ko,
    En,
}

pub struct Words {
    pub blog: &'static str,
    pub skip: &'static str,
    pub menu: &'static str,
    pub games: &'static str,
    pub games_about: &'static str,
    pub tags: &'static str,
    pub tags_about: &'static str,
    pub to_dark: &'static str,
    pub to_light: &'static str,
    pub switch: &'static str,
    pub switch_name: &'static str,
    pub offer: &'static str,
    pub foreign: &'static str,
    pub empty: &'static str,
    pub hint: &'static str,
    pub done: &'static str,
    pub pause: &'static str,
    pub resume: &'static str,
    pub contents: &'static str,
    pub around: &'static str,
    pub older: &'static str,
    pub newer: &'static str,
    pub comments: &'static str,
    pub comments_link: &'static str,
    pub visits: &'static str,
    pub views: &'static str,
    pub play: &'static str,
    pub full: &'static str,
    pub shots: &'static str,
    pub controls: &'static str,
    pub more: &'static str,
    pub status: &'static str,
    pub changed: &'static str,
}

const KO: Words = Words {
    blog: "개발 블로그",
    skip: "본문으로 바로 가기",
    menu: "주 메뉴",
    games: "게임",
    games_about: "직접 만든 게임을 브라우저에서 바로 해볼 수 있습니다.",
    tags: "태그",
    tags_about: "글을 주제별로 모았습니다.",
    to_dark: "어두운 화면으로 바꾸기",
    to_light: "밝은 화면으로 바꾸기",
    switch: "EN",
    switch_name: "English",
    offer: "Read this in English",
    foreign: "영어 글",
    empty: "첫 글을 준비하고 있어요.",
    hint: "떨어진 조각을 눌러 나무를 채워 보세요",
    done: "다 맞췄어요! 계절이 바뀌어요",
    pause: "멈춤",
    resume: "움직이기",
    contents: "목차",
    around: "다른 글",
    older: "이전 글",
    newer: "다음 글",
    comments: "댓글",
    comments_link: "GitHub에서 댓글 보기",
    visits: "방문",
    views: "조회",
    play: "지금 해보기",
    full: "새 화면에서 크게 열기",
    shots: "게임 화면",
    controls: "조작",
    more: "자세히 보기",
    status: "상태",
    changed: "고친 날",
};

const EN: Words = Words {
    blog: "Dev blog",
    skip: "Skip to content",
    menu: "Main menu",
    games: "Games",
    games_about: "Games I made, playable right in the browser.",
    tags: "Tags",
    tags_about: "Posts grouped by topic.",
    to_dark: "Switch to dark mode",
    to_light: "Switch to light mode",
    switch: "KO",
    switch_name: "한국어",
    offer: "한국어로 읽기",
    foreign: "In Korean",
    empty: "The first post is on its way.",
    hint: "Tap the fallen pieces to fill the tree",
    done: "All done! The season is changing",
    pause: "Pause",
    resume: "Play",
    contents: "Contents",
    around: "More posts",
    older: "Older post",
    newer: "Newer post",
    comments: "Comments",
    comments_link: "Read the comments on GitHub",
    visits: "Visits",
    views: "Views",
    play: "Play now",
    full: "Open on its own page",
    shots: "Screenshots",
    controls: "Controls",
    more: "See more",
    status: "Status",
    changed: "Updated",
};

impl Lang {
    pub const ALL: [Lang; 2] = [Lang::Ko, Lang::En];

    pub fn code(self) -> &'static str {
        match self {
            Lang::Ko => "ko",
            Lang::En => "en",
        }
    }

    pub fn region(self) -> &'static str {
        match self {
            Lang::Ko => "ko_KR",
            Lang::En => "en_US",
        }
    }

    pub fn other(self) -> Lang {
        match self {
            Lang::Ko => Lang::En,
            Lang::En => Lang::Ko,
        }
    }

    pub fn words(self) -> &'static Words {
        match self {
            Lang::Ko => &KO,
            Lang::En => &EN,
        }
    }

    pub fn path(self, rest: &str) -> String {
        match self {
            Lang::Ko => rest.into(),
            Lang::En => format!("/en{rest}"),
        }
    }

    pub fn split(stem: &str) -> (&str, Lang) {
        stem.strip_suffix(".en").map_or((stem, Lang::Ko), |slug| (slug, Lang::En))
    }

    pub fn day(self, date: Date) -> String {
        match self {
            Lang::Ko => date.korean(),
            Lang::En => date.english(),
        }
    }

    pub fn updated(self, date: Date) -> String {
        match self {
            Lang::Ko => format!("{} 고침", date.korean()),
            Lang::En => format!("Updated {}", date.english()),
        }
    }

    pub fn minutes(self, letters: usize) -> String {
        match self {
            Lang::Ko => format!("{}분", letters.div_ceil(500).max(1)),
            Lang::En => format!("{} min read", letters.div_ceil(1100).max(1)),
        }
    }

    pub fn tagged(self, tag: &str, count: usize) -> String {
        match self {
            Lang::Ko => format!("{tag}에 관한 글 {count}개를 모았습니다."),
            Lang::En => format!("{count} post{} about {tag}.", if count == 1 { "" } else { "s" }),
        }
    }
}
