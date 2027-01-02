use puzzle_engine::rng::Rng;
use puzzle_engine::assets::encode_png_rgba;

pub const CELL: f32 = 16.0;
pub const MARGIN: i32 = 6;
pub const TILE: i32 = CELL as i32 + MARGIN * 2;
pub const COLS: usize = 7;
pub const ROWS: usize = 5;
const SHAPE: [&str; ROWS] = ["..XXX..", ".XXXXX.", "XXXXXXX", "XXXXXX.", "..XX.X."];
const KNOB_AWAY: f32 = 2.2;
const KNOB_RADIUS: f32 = 3.3;

pub const KEEPER_W: i32 = 16;
pub const KEEPER_H: i32 = 17;
const KEEPER: [[&str; KEEPER_H as usize]; 2] = [
    [
        ".......gg.gg....",
        "......gggGgg....",
        "........G.......",
        "......oooo......",
        ".....owwwwo.....",
        ".....owwwwo.....",
        "..oooowwwwoooo..",
        "..owwwwwwwwwwo..",
        "..owwwwwwwwwwo..",
        "..oowwewwwewwwoo",
        "...owwewwwewwwwo",
        "..oowpwwewwpwwoo",
        "..owwwwwwwwwwo..",
        "..osssssssssso..",
        "..oooooooooooo..",
        "....oo....oo....",
        "....oo....oo....",
    ],
    [
        "................",
        "......gg.gg.....",
        "......ggGggg....",
        "........G.......",
        "......oooo......",
        ".....owwwwo.....",
        ".....owwwwo.....",
        "..oooowwwwoooo..",
        "..owwwwwwwwwwo..",
        "..owwwwwwwwwwo..",
        "..oowwewwwewwwoo",
        "...owwewwwewwwwo",
        "..oowpwwewwpwwoo",
        "..owwwwwwwwwwo..",
        "..osssssssssso..",
        "..oooooooooooo..",
        "...oo......oo...",
    ],
];

pub fn cells() -> Vec<(usize, usize)> {
    let filled = |row: &'static str| row.bytes().enumerate().filter(|(_, c)| *c == b'X').map(|(x, _)| x);
    SHAPE.iter().enumerate().flat_map(|(y, row)| filled(row).map(move |x| (x, y))).collect()
}

fn filled(x: i32, y: i32) -> bool {
    x >= 0 && y >= 0 && SHAPE.get(y as usize).and_then(|r| r.as_bytes().get(x as usize)) == Some(&b'X')
}

struct Edges {
    across: Vec<i32>,
    down: Vec<i32>,
}

impl Edges {
    fn new() -> Self {
        let mut rng = Rng::new(29);
        let mut signs = |n: usize| (0..n).map(|_| if rng.next_f32() < 0.5 { -1 } else { 1 }).collect::<Vec<_>>();
        Self { across: signs((COLS + 1) * ROWS), down: signs(COLS * (ROWS + 1)) }
    }

    fn around(&self, x: usize, y: usize) -> [i32; 4] {
        [self.across[y * (COLS + 1) + x], self.across[y * (COLS + 1) + x + 1], self.down[y * COLS + x], self.down[(y + 1) * COLS + x]]
    }
}

fn covers(signs: [i32; 4], x: f32, y: f32) -> bool {
    let mid = CELL / 2.0;
    let body = (0.0..CELL).contains(&x) && (0.0..CELL).contains(&y);
    let knobs = [
        ([signs[0] as f32 * KNOB_AWAY, mid], signs[0] < 0),
        ([CELL + signs[1] as f32 * KNOB_AWAY, mid], signs[1] > 0),
        ([mid, signs[2] as f32 * KNOB_AWAY], signs[2] < 0),
        ([mid, CELL + signs[3] as f32 * KNOB_AWAY], signs[3] > 0),
    ];
    let near = |c: [f32; 2]| (x - c[0]).hypot(y - c[1]) < KNOB_RADIUS;
    let gained = knobs.iter().any(|(c, mine)| *mine && near(*c));
    let lost = knobs.iter().any(|(c, mine)| !*mine && near(*c));
    (body && !lost) || gained
}

pub fn pieces_png() -> Vec<u8> {
    let (w, h) = (COLS as i32 * TILE, ROWS as i32 * TILE * 2);
    let mut rgba = vec![0u8; (w * h * 4) as usize];
    let edges = Edges::new();
    for (cx, cy) in cells() {
        let signs = edges.around(cx, cy);
        let on = |x: i32, y: i32| covers(signs, (x - MARGIN) as f32 + 0.5, (y - MARGIN) as f32 + 0.5);
        for y in 0..TILE {
            for x in (0..TILE).filter(|x| on(*x, y)) {
                let low = !on(x, y + 1) || !on(x + 1, y);
                let high = !on(x, y - 1) || !on(x - 1, y);
                let shade = if low { 200 } else if high { 255 } else { 236 };
                let mut put = |row: i32, px: [u8; 4]| {
                    let at = (((cy as i32 + row) * TILE + y) * w + cx as i32 * TILE + x) as usize * 4;
                    rgba[at..at + 4].copy_from_slice(&px);
                };
                put(0, [shade, shade, shade, 255]);
                put(ROWS as i32, [255, 255, 255, if low || high { 150 } else { 46 }]);
            }
        }
    }
    encode_png_rgba(w as u32, h as u32, &rgba).expect("the piece sheet encodes")
}

pub fn keeper_png() -> Vec<u8> {
    let (w, h) = (KEEPER_W * 2, KEEPER_H);
    let mut rgba = vec![0u8; (w * h * 4) as usize];
    for (f, frame) in KEEPER.iter().enumerate() {
        for (y, row) in frame.iter().enumerate() {
            for (x, c) in row.bytes().enumerate() {
                let rgb = match c {
                    b'o' | b'e' => [0x16, 0x30, 0x3B],
                    b'w' => [0xFF, 0xFF, 0xFF],
                    b's' => [0xD6, 0xEA, 0xF0],
                    b'p' => [0xF5, 0xA8, 0xB4],
                    b'g' => [0x3D, 0xA8, 0x74],
                    b'G' => [0x24, 0x7A, 0x56],
                    _ => continue,
                };
                let at = (y * w as usize + f * KEEPER_W as usize + x) * 4;
                rgba[at..at + 4].copy_from_slice(&[rgb[0], rgb[1], rgb[2], 255]);
            }
        }
    }
    encode_png_rgba(w as u32, h as u32, &rgba).expect("the keeper sheet encodes")
}

pub fn rim(x: usize, y: usize) -> bool {
    let (x, y) = (x as i32, y as i32);
    !(filled(x - 1, y) && filled(x + 1, y) && filled(x, y + 1) && filled(x, y - 1))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_row_of_the_keeper_is_as_wide_as_the_sheet_says() {
        assert!(KEEPER.iter().flatten().all(|row| row.len() == KEEPER_W as usize));
    }

    #[test]
    fn neighbouring_pieces_share_every_pixel_without_gaps_or_overlaps() {
        let edges = Edges::new();
        let cells = cells();
        for y in 0..ROWS as i32 * CELL as i32 {
            for x in 0..COLS as i32 * CELL as i32 {
                let (cx, cy) = (x / CELL as i32, y / CELL as i32);
                let inner = (-1..=1).all(|dy| (-1..=1).all(|dx| filled(cx + dx, cy + dy)));
                let owners = cells
                    .iter()
                    .filter(|(px, py)| covers(edges.around(*px, *py), x as f32 + 0.5 - *px as f32 * CELL, y as f32 + 0.5 - *py as f32 * CELL))
                    .count();
                assert!(owners <= 1, "{x},{y} is covered {owners} times");
                assert!(!inner || owners == 1, "{x},{y} is a hole");
            }
        }
    }
}
