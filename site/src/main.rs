mod build;
mod config;
mod date;
mod feeds;
mod game;
mod lang;
mod markdown;
mod pages;
mod picture;
mod post;
mod serve;

use std::path::Path;
use std::process::ExitCode;

const PORT: u16 = 4321;

fn main() -> ExitCode {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).parent().expect("the repository folder");
    let out = root.join("dist");
    let done = match std::env::args().nth(1).as_deref() {
        Some("build") => build::build(root, &out, false).map(|count| println!("글 {count}개를 dist에 만들었어요.")),
        Some("serve") => serve::serve(root, &out, PORT),
        _ => Err("cargo run -p site -- build 또는 serve".into()),
    };
    match done {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("{e}");
            ExitCode::FAILURE
        }
    }
}
