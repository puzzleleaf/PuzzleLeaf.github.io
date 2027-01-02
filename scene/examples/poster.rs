use puzzle_engine::assets::encode_png_rgba;
use puzzle_engine::runner::{Runner, RunnerOptions};
use scene::Tree;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [out, width, height, zoom, season, night] = args.as_slice() else {
        panic!("poster <file> <width> <height> <zoom> <season 0-3> <night 0|1>");
    };
    let number = |s: &String| s.parse::<u32>().expect("a number");
    let (w, h, zoom) = (number(width), number(height), number(zoom));
    let (small_w, small_h) = (w.div_ceil(zoom), h.div_ceil(zoom));
    let mut runner = Runner::new(Tree::new(11, number(season) as usize, night == "1"), RunnerOptions::default());
    runner.attach_software(small_w, small_h).expect("the scene draws");
    runner.tick(0.0);
    let (bgra, _, _) = runner.software_frame().expect("a frame");
    let mut rgba = Vec::with_capacity((w * h * 4) as usize);
    for y in 0..h {
        for x in 0..w {
            let at = ((y / zoom) * small_w + x / zoom) as usize * 4;
            rgba.extend([bgra[at + 2], bgra[at + 1], bgra[at], 255]);
        }
    }
    std::fs::write(out, encode_png_rgba(w, h, &rgba).expect("a png")).expect("the file is written");
}
