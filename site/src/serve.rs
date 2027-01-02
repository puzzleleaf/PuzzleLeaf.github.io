use std::fs;
use std::io::{BufRead, BufReader, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Component, Path, PathBuf};
use std::time::SystemTime;

use crate::build::build;

fn newest(path: &Path) -> SystemTime {
    let own = fs::metadata(path).and_then(|m| m.modified()).unwrap_or(SystemTime::UNIX_EPOCH);
    let inner = fs::read_dir(path).into_iter().flatten().flatten().map(|e| newest(&e.path())).max();
    inner.map_or(own, |t| t.max(own))
}

fn decode(path: &str) -> String {
    let (bytes, mut out, mut i) = (path.as_bytes(), Vec::new(), 0);
    while i < bytes.len() {
        let hex = (bytes[i] == b'%').then(|| path.get(i + 1..i + 3)).flatten().and_then(|h| u8::from_str_radix(h, 16).ok());
        out.push(hex.unwrap_or(bytes[i]));
        i += if hex.is_some() { 3 } else { 1 };
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn kind(path: &Path) -> &'static str {
    match path.extension().and_then(|e| e.to_str()).unwrap_or_default() {
        "html" => "text/html; charset=utf-8",
        "css" => "text/css; charset=utf-8",
        "js" => "text/javascript; charset=utf-8",
        "xml" => "application/xml; charset=utf-8",
        "txt" | "md" => "text/plain; charset=utf-8",
        "svg" => "image/svg+xml",
        "png" => "image/png",
        "jpg" | "jpeg" => "image/jpeg",
        "webp" => "image/webp",
        "wasm" => "application/wasm",
        _ => "application/octet-stream",
    }
}

fn answer(mut stream: TcpStream, out: &Path) -> std::io::Result<()> {
    let mut lines = BufReader::new(stream.try_clone()?).lines();
    let first = lines.next().transpose()?.unwrap_or_default();
    for line in lines {
        if line?.is_empty() {
            break;
        }
    }
    let asked = first.split_whitespace().nth(1).unwrap_or("/").split('?').next().unwrap_or("/");
    let asked = decode(asked);
    let inside = PathBuf::from(asked.trim_start_matches('/'));
    let safe = inside.components().all(|c| matches!(c, Component::Normal(_)));
    let mut path = out.join(&inside);
    if path.is_dir() {
        path.push("index.html");
    }
    let (status, path) = if safe && path.is_file() { ("200 OK", path) } else { ("404 Not Found", out.join("404.html")) };
    let body = fs::read(&path)?;
    write!(stream, "HTTP/1.1 {status}\r\nContent-Type: {}\r\nContent-Length: {}\r\nCache-Control: no-store\r\nConnection: close\r\n\r\n", kind(&path), body.len())?;
    stream.write_all(&body)
}

pub fn serve(root: &Path, out: &Path, port: u16) -> Result<(), String> {
    let listener = TcpListener::bind(("127.0.0.1", port)).map_err(|e| format!("포트 {port}: {e}"))?;
    println!("http://localhost:{port} 에서 보세요. 글을 고치고 새로고침하면 바뀌어요.");
    let sources = ["content", "static", "site.toml"].map(|p| root.join(p));
    let mut built = None;
    for stream in listener.incoming().flatten() {
        let now = sources.iter().map(|p| newest(p)).max();
        if now != built {
            match build(root, out, true) {
                Ok(count) => println!("글 {count}개를 다시 만들었어요."),
                Err(e) => eprintln!("{e}"),
            }
            built = now;
        }
        let out = out.to_path_buf();
        std::thread::spawn(move || answer(stream, &out));
    }
    Ok(())
}
