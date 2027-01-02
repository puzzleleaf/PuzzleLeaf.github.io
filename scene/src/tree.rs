use std::f32::consts::{PI, TAU};
use std::sync::OnceLock;

use puzzle_engine::rng::Rng;
use puzzle_engine::runner::App;
use puzzle_engine::{Blend, Frame, Sprite, Tex, TouchEvent, TouchPhase};

use crate::art::{self, CELL, COLS, KEEPER_H, KEEPER_W, MARGIN, ROWS, TILE};

const GROUND: f32 = 32.0;
const TRUNK: f32 = 38.0;
const START_LOOSE: usize = 7;
const MOST_LOOSE: usize = 9;
const WALK: f32 = 24.0;
const FLY_SECS: f32 = 0.55;
const PARTY_SECS: f32 = 3.2;
const WAVE: f32 = 0.09;
const SNAP: f32 = 15.0;
const TAP: f32 = 4.0;

const SEASONS: [[u32; 5]; 4] = [
    [0xEF86A2, 0xF9B9C8, 0x7CC58A, 0xE56A8C, 0xB4DB8C],
    [0x2F9E6E, 0x57B98A, 0x1F7F63, 0x93CF7C, 0xF2C14E],
    [0xE8793A, 0xF2B33D, 0xC9483B, 0xF7D06A, 0x9C5A3C],
    [0x2F6690, 0xFFFFFF, 0x5B9BBD, 0xE2574C, 0x1F4C68],
];

#[derive(Debug, Clone, Copy, PartialEq)]
enum Place {
    Home,
    Falling { from: f32, time: f32, to: f32 },
    Lying,
    Held,
    Carried,
    Flying { from: [f32; 2], time: f32 },
}

#[derive(Debug, Clone)]
struct Piece {
    cell: (usize, usize),
    place: Place,
    pos: [f32; 2],
    turn: f32,
    pop: f32,
    hue: usize,
    season: usize,
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum Chore {
    Rest(f32),
    Fetch(usize),
    Bring(usize),
}

struct Keeper {
    x: f32,
    chore: Chore,
    left: bool,
    step: f32,
    hop: f32,
}

struct Spark {
    pos: [f32; 2],
    vel: [f32; 2],
    life: f32,
    color: [f32; 4],
}

pub struct Tree {
    size: [f32; 2],
    pieces: Vec<Piece>,
    keeper: Keeper,
    sparks: Vec<Spark>,
    rng: Rng,
    clock: f32,
    wind: f32,
    gust: usize,
    party: Option<f32>,
    season: usize,
    held: Option<(usize, [f32; 2], bool)>,
    pub night: bool,
}

fn light(hex: u32) -> [f32; 4] {
    let part = |shift: u32| {
        let v = ((hex >> shift) & 255) as f32 / 255.0;
        if v <= 0.04045 { v / 12.92 } else { ((v + 0.055) / 1.055).powf(2.4) }
    };
    [part(16), part(8), part(0), 1.0]
}

fn faded(c: [f32; 4], a: f32) -> [f32; 4] {
    [c[0], c[1], c[2], a]
}

impl Tree {
    pub fn new(seed: u64, season: usize, night: bool) -> Self {
        let mut rng = Rng::new(seed);
        let season = season % SEASONS.len();
        let pieces = art::cells()
            .into_iter()
            .map(|cell| Piece { cell, place: Place::Home, pos: [0.0; 2], turn: 0.0, pop: 0.0, hue: (rng.next_u64() >> 33) as usize % 5, season })
            .collect();
        let keeper = Keeper { x: 0.0, chore: Chore::Rest(2.5), left: false, step: 0.0, hop: 0.0 };
        Self { size: [0.0; 2], pieces, keeper, sparks: Vec::new(), rng, clock: 0.0, wind: 9.0, gust: 0, party: None, season, held: None, night }
    }

    pub fn total(&self) -> usize {
        self.pieces.len()
    }

    pub fn home(&self) -> usize {
        self.pieces.iter().filter(|p| p.place == Place::Home).count()
    }

    fn middle(&self) -> f32 {
        let [w, h] = self.size;
        if w > h * 1.5 { (w * 0.71).min(w - 90.0).round() } else { (w / 2.0).round() }
    }

    fn ground(&self, x: f32) -> f32 {
        let d = x - self.middle();
        (self.size[1] - GROUND + 9.0 - 9.0 * (-(d / 95.0).powi(2)).exp() + 2.0 * (x / 47.0).sin()).round()
    }

    fn base(&self) -> f32 {
        self.ground(self.middle())
    }

    fn slot(&self, cell: (usize, usize)) -> [f32; 2] {
        let left = self.middle() - COLS as f32 * CELL / 2.0;
        let top = self.base() - TRUNK - ROWS as f32 * CELL;
        [left + (cell.0 as f32 + 0.5) * CELL, top + (cell.1 as f32 + 0.5) * CELL]
    }

    fn landing(&mut self) -> f32 {
        let reach = (self.size[0].min(300.0) / 2.0 - 12.0).max(24.0);
        let (middle, edge) = (self.middle(), (self.size[0] - 12.0).max(12.0));
        let taken: Vec<f32> = self
            .pieces
            .iter()
            .filter_map(|p| match p.place {
                Place::Falling { to, .. } => Some(to),
                Place::Lying => Some(p.pos[0]),
                _ => None,
            })
            .collect();
        let room = |x: f32| taken.iter().map(|t| (t - x).abs()).fold(40.0, f32::min);
        let spots: Vec<f32> = (0..16).map(|k| (middle + if k % 2 == 0 { 1.0 } else { -1.0 } * (18.0 + self.rng.next_f32() * (reach - 18.0))).clamp(12.0, edge)).collect();
        spots.into_iter().max_by(|a, b| room(*a).total_cmp(&room(*b))).unwrap_or(middle)
    }

    fn loosen(&mut self, i: usize) {
        let pos = self.slot(self.pieces[i].cell);
        let to = self.landing();
        self.pieces[i].pos = pos;
        self.pieces[i].place = Place::Falling { from: pos[0], time: 0.0, to };
    }

    fn loosen_any(&mut self) {
        let free: Vec<usize> = (0..self.pieces.len()).filter(|i| self.pieces[*i].place == Place::Home).collect();
        let rim: Vec<usize> = free.iter().copied().filter(|i| art::rim(self.pieces[*i].cell.0, self.pieces[*i].cell.1)).collect();
        let from = if rim.is_empty() { free } else { rim };
        if !from.is_empty() {
            let pick = (self.rng.next_u64() >> 33) as usize % from.len();
            self.loosen(from[pick]);
        }
    }

    fn scatter(&mut self) {
        for _ in 0..START_LOOSE {
            self.loosen_any();
        }
        for i in 0..self.pieces.len() {
            if let Place::Falling { to, .. } = self.pieces[i].place {
                let turn = (self.rng.next_f32() - 0.5) * 2.4;
                let y = self.ground(to) - CELL * 0.35;
                let p = &mut self.pieces[i];
                (p.place, p.pos, p.turn) = (Place::Lying, [to, y], turn);
            }
        }
        self.keeper.x = self.landing();
    }

    fn send_home(&mut self, i: usize) {
        self.pieces[i].place = Place::Flying { from: self.pieces[i].pos, time: 0.0 };
    }

    fn settle(&mut self, i: usize) {
        let pos = self.slot(self.pieces[i].cell);
        let p = &mut self.pieces[i];
        (p.place, p.pos, p.turn, p.pop) = (Place::Home, pos, 0.0, 1.0);
        let color = light(SEASONS[p.season][p.hue]);
        self.burst(pos, color, 7);
        if self.home() == self.total() && self.party.is_none() {
            self.party = Some(0.0);
            self.season = (self.season + 1) % SEASONS.len();
        }
    }

    fn burst(&mut self, pos: [f32; 2], color: [f32; 4], count: usize) {
        for _ in 0..count {
            let angle = self.rng.next_f32() * TAU;
            let speed = 20.0 + self.rng.next_f32() * 30.0;
            self.sparks.push(Spark { pos, vel: [angle.cos() * speed, angle.sin() * speed - 12.0], life: 0.6, color });
        }
    }

    fn piece_at(&self, x: f32, y: f32) -> Option<usize> {
        let close = |p: &Piece, reach: f32| (p.pos[0] - x).abs() < reach && (p.pos[1] - y).abs() < reach;
        let loose = |p: &Piece| matches!(p.place, Place::Lying | Place::Falling { .. });
        let apart = |p: &Piece| (p.pos[0] - x).hypot(p.pos[1] - y);
        (0..self.pieces.len())
            .filter(|i| loose(&self.pieces[*i]) && close(&self.pieces[*i], 13.0))
            .min_by(|a, b| apart(&self.pieces[*a]).total_cmp(&apart(&self.pieces[*b])))
            .or_else(|| self.pieces.iter().position(|p| p.place == Place::Home && close(p, CELL / 2.0)))
    }

    pub fn grips(&self, x: f32, y: f32) -> bool {
        self.piece_at(x, y).is_some_and(|i| self.pieces[i].place != Place::Home)
    }

    fn keeper_at(&self, x: f32, y: f32) -> bool {
        (x - self.keeper.x).abs() < 9.0 && (0.0..18.0).contains(&(self.ground(self.keeper.x) - y))
    }

    pub fn reacts(&self, x: f32, y: f32) -> bool {
        self.piece_at(x, y).is_some() || self.keeper_at(x, y)
    }

    fn move_pieces(&mut self, dt: f32) {
        for i in 0..self.pieces.len() {
            let home = self.slot(self.pieces[i].cell);
            self.pieces[i].pop = (self.pieces[i].pop - dt * 3.0).max(0.0);
            match self.pieces[i].place {
                Place::Home => self.pieces[i].pos = home,
                Place::Falling { from, time, to } => {
                    let time = time + dt;
                    let floor = self.ground(to) - CELL * 0.35;
                    let p = &mut self.pieces[i];
                    p.pos[1] += (14.0 + 30.0 * time.min(1.0)) * dt;
                    let way = (time / 2.6).min(1.0);
                    p.pos[0] = from + (to - from) * way + (time * 3.4).sin() * 5.0 * (1.0 - way);
                    p.turn = (time * 2.1).sin() * 0.8 * time.min(1.0);
                    p.place = Place::Falling { from, time, to };
                    if p.pos[1] >= floor {
                        p.pos[1] = floor;
                        p.place = Place::Lying;
                    }
                }
                Place::Flying { from, time } => {
                    let time = time + dt;
                    let t = (time / FLY_SECS).min(1.0);
                    let eased = 1.0 - (1.0 - t).powi(3);
                    let p = &mut self.pieces[i];
                    p.pos = [from[0] + (home[0] - from[0]) * eased, from[1] + (home[1] - from[1]) * eased - (t * PI).sin() * 14.0];
                    p.turn *= 1.0 - t;
                    p.place = Place::Flying { from, time };
                    if t >= 1.0 {
                        self.settle(i);
                    }
                }
                Place::Lying | Place::Held | Place::Carried => {}
            }
        }
    }

    fn move_keeper(&mut self, dt: f32) {
        self.keeper.hop = (self.keeper.hop - dt).max(0.0);
        let goal = match self.keeper.chore {
            Chore::Rest(left) if left > 0.0 || self.party.is_some() => {
                self.keeper.chore = Chore::Rest(left - dt);
                return;
            }
            Chore::Rest(_) => {
                let x = self.keeper.x;
                let lying = (0..self.pieces.len()).filter(|i| self.pieces[*i].place == Place::Lying);
                let near = lying.min_by(|a, b| (self.pieces[*a].pos[0] - x).abs().total_cmp(&(self.pieces[*b].pos[0] - x).abs()));
                self.keeper.chore = near.map_or(Chore::Rest(1.0), Chore::Fetch);
                return;
            }
            Chore::Fetch(i) if self.pieces[i].place != Place::Lying => {
                self.keeper.chore = Chore::Rest(0.8);
                return;
            }
            Chore::Fetch(i) => self.pieces[i].pos[0],
            Chore::Bring(i) => {
                let side = if self.keeper.x < self.middle() { -18.0 } else { 18.0 };
                self.pieces[i].pos = [self.keeper.x, self.ground(self.keeper.x) - KEEPER_H as f32 - 5.0];
                self.middle() + side
            }
        };
        let gap = goal - self.keeper.x;
        if gap.abs() > 1.0 {
            self.keeper.left = gap < 0.0;
            self.keeper.x += gap.signum() * (WALK * dt).min(gap.abs());
            self.keeper.step += dt * 7.0;
            return;
        }
        match self.keeper.chore {
            Chore::Fetch(i) => {
                self.pieces[i].place = Place::Carried;
                self.pieces[i].turn = 0.0;
                self.keeper.chore = Chore::Bring(i);
            }
            Chore::Bring(i) => {
                self.keeper.hop = 0.35;
                self.keeper.chore = Chore::Rest(3.5);
                self.send_home(i);
            }
            Chore::Rest(_) => {}
        }
    }

    fn blow(&mut self, dt: f32) {
        if let Some(time) = self.party {
            let time = time + dt;
            for i in 0..self.pieces.len() {
                let due = 0.4 + (self.pieces[i].cell.0 + ROWS - self.pieces[i].cell.1) as f32 * WAVE;
                if time >= due && self.pieces[i].season != self.season {
                    (self.pieces[i].season, self.pieces[i].pop) = (self.season, 1.0);
                    let (pos, color) = (self.pieces[i].pos, light(SEASONS[self.season][self.pieces[i].hue]));
                    self.burst(pos, color, 3);
                }
            }
            if self.keeper.hop == 0.0 {
                self.keeper.hop = 0.35;
            }
            self.party = (time < PARTY_SECS).then_some(time);
            if self.party.is_none() {
                (self.gust, self.wind) = (START_LOOSE, 0.0);
            }
            return;
        }
        self.wind -= dt;
        if self.wind > 0.0 {
            return;
        }
        if self.gust > 0 {
            self.gust -= 1;
            self.wind = if self.gust == 0 { 12.0 } else { 0.35 };
            self.loosen_any();
        } else {
            self.wind = 7.0 + self.rng.next_f32() * 4.0;
            if self.total() - self.home() < START_LOOSE {
                self.loosen_any();
            }
        }
    }

    fn piece_sprite(&self, p: &Piece, slot: bool) -> Sprite {
        let tile = TILE as f32;
        let row = p.cell.1 as i32 + if slot { ROWS as i32 } else { 0 };
        let src = [(p.cell.0 as i32 * TILE) as f32, (row * TILE) as f32, tile, tile];
        let sway = if p.place == Place::Home && !slot { ((self.clock * 1.1 + p.cell.0 as f32 * 0.5).sin() * 0.6).round() * (ROWS - p.cell.1) as f32 / ROWS as f32 } else { 0.0 };
        let at = if slot { self.slot(p.cell) } else { p.pos };
        let corner = [(at[0] + sway - CELL / 2.0).round() - MARGIN as f32, (at[1] - CELL / 2.0).round() - MARGIN as f32];
        let grow = 1.0 + 0.28 * (p.pop * PI).sin();
        Sprite::new(Tex::Image(0), [corner[0], corner[1], tile, tile], src).rotated(if slot { 0.0 } else { p.turn }).scaled(grow, grow)
    }

    fn draw_ground(&self, f: &mut Frame, color: [f32; 4], lift: f32, slide: f32) {
        let [w, h] = self.size;
        let height = |x: f32| if lift == 0.0 { self.ground(x) } else { (self.size[1] - GROUND - lift + 7.0 * ((x + slide) / 41.0).sin() + 4.0 * ((x + slide) / 17.0).sin()).round() };
        let (mut start, mut y) = (0.0, height(0.0));
        let mut x = 0.0;
        while x <= w {
            let next = if x < w { height(x) } else { f32::NAN };
            if next != y {
                f.push(Sprite::solid([start, y, x - start, h - y], color));
                (start, y) = (x, next);
            }
            x += 1.0;
        }
    }

    fn limb(&self, f: &mut Frame, from: [f32; 2], to: [f32; 2], wide: [f32; 2], colors: [[f32; 4]; 2]) {
        let rows = (from[1] - to[1]) as i32;
        for r in 0..rows {
            let t = r as f32 / rows as f32;
            let w = (wide[0] + (wide[1] - wide[0]) * t).round();
            let x = (from[0] + (to[0] - from[0]) * t - w / 2.0).round();
            let y = from[1] - r as f32 - 1.0;
            f.push(Sprite::solid([x, y, w, 1.0], colors[0]));
            let dark = (w * 0.34).ceil();
            f.push(Sprite::solid([x + w - dark, y, dark, 1.0], colors[1]));
        }
    }

    fn draw_sky(&self, f: &mut Frame) {
        let [w, h] = self.size;
        if self.night {
            let mut rng = Rng::new(5);
            for _ in 0..(w * h / 900.0) as usize {
                let at = [(rng.next_f32() * w).floor(), (rng.next_f32() * (h - GROUND - 20.0)).floor()];
                let shine = 0.35 + 0.35 * (self.clock * (0.5 + rng.next_f32()) + rng.next_f32() * TAU).sin();
                f.push(Sprite::solid([at[0], at[1], 1.0, 1.0], faded(light(0xDDEFF5), (shine * 8.0).round() / 8.0)));
            }
            return;
        }
        for (k, (y, size)) in [(16.0, 1.0), (52.0, 0.7), (34.0, 1.3)].into_iter().enumerate() {
            let span = w + 80.0;
            let x = ((k as f32 * 0.37 + 0.12) * span + self.clock * (1.2 + k as f32 * 0.5)).rem_euclid(span) - 50.0;
            for [dx, dy, cw, ch] in [[6.0, 0.0, 16.0, 5.0], [0.0, 5.0, 34.0, 5.0], [18.0, -4.0, 9.0, 5.0]] {
                let rect = [x + dx * size, y + dy * size, cw * size, ch * size].map(f32::round);
                f.push(Sprite::solid(rect, light(0xD3ECF3)));
            }
        }
    }
}

impl App for Tree {
    fn images(&self) -> &'static [&'static [u8]] {
        static SHEETS: OnceLock<Vec<&'static [u8]>> = OnceLock::new();
        SHEETS.get_or_init(|| vec![art::pieces_png().leak(), art::keeper_png().leak()])
    }

    fn resize(&mut self, width: f32, height: f32) {
        let (before, first) = (self.middle(), self.size == [0.0; 2]);
        self.size = [width, height];
        if first {
            self.scatter();
            self.move_pieces(0.0);
            return;
        }
        let shift = self.middle() - before;
        let edge = (width - 12.0).max(12.0);
        self.keeper.x = (self.keeper.x + shift).clamp(12.0, edge);
        for i in 0..self.pieces.len() {
            let x = (self.pieces[i].pos[0] + shift).clamp(12.0, edge);
            let floor = self.ground(x) - CELL * 0.35;
            let p = &mut self.pieces[i];
            match &mut p.place {
                Place::Falling { .. } | Place::Lying | Place::Held => (p.place, p.pos) = (Place::Lying, [x, floor]),
                Place::Flying { from, .. } => from[0] += shift,
                Place::Home | Place::Carried => {}
            }
        }
        self.held = None;
        self.move_pieces(0.0);
    }

    fn update(&mut self, dt: f32) {
        self.clock += dt;
        self.blow(dt);
        self.move_keeper(dt);
        self.move_pieces(dt);
        for s in &mut self.sparks {
            s.life -= dt;
            s.vel[1] += 70.0 * dt;
            s.pos = [s.pos[0] + s.vel[0] * dt, s.pos[1] + s.vel[1] * dt];
        }
        self.sparks.retain(|s| s.life > 0.0);
    }

    fn frame(&self) -> Frame {
        let (sky, far, land, bark, shade) = if self.night {
            (0x17394A, 0x122C39, 0x0F1D24, 0xC4D8E0, 0x8FADBA)
        } else {
            (0xB5DFEA, 0xCDE9F1, 0xFFFFFF, 0xFFFFFF, 0xD6EAF0)
        };
        let mut f = Frame::new(light(sky).map(f64::from), self.size);
        self.draw_sky(&mut f);
        self.draw_ground(&mut f, light(far), 8.0, 30.0);
        self.draw_ground(&mut f, light(land), 0.0, 0.0);

        let (x, y) = (self.middle(), self.base());
        let colors = [light(bark), light(shade)];
        self.limb(&mut f, [x - 1.0, y - 42.0], [x - 32.0, y - 82.0], [5.0, 2.0], colors);
        self.limb(&mut f, [x + 1.0, y - 46.0], [x + 33.0, y - 80.0], [5.0, 2.0], colors);
        self.limb(&mut f, [x - 6.0, y + 1.0], [x + 2.0, y - 104.0], [11.0, 3.0], colors);

        for p in self.pieces.iter().filter(|p| p.place != Place::Home) {
            let ghost = self.piece_sprite(&Piece { pop: 0.0, ..p.clone() }, true);
            f.push(ghost.tinted(if self.night { [0.5, 0.75, 0.85, 0.5] } else { [1.0; 4] }));
        }
        let color = |p: &Piece| light(SEASONS[p.season][p.hue]);
        for p in self.pieces.iter().filter(|p| p.place == Place::Home) {
            f.push(self.piece_sprite(p, false).tinted(color(p)));
        }
        let shadow = if self.night { [0.0, 0.0, 0.0, 0.35] } else { faded(light(0x9CC3D0), 0.55) };
        for p in self.pieces.iter().filter(|p| p.place == Place::Lying) {
            f.push(Sprite::solid([p.pos[0].round() - 8.0, (p.pos[1] + 7.0).round(), 16.0, 2.0], shadow));
        }
        for p in self.pieces.iter().filter(|p| p.place == Place::Lying) {
            f.push(self.piece_sprite(p, false).tinted(color(p)));
        }

        let k = &self.keeper;
        let busy = !matches!(k.chore, Chore::Rest(_));
        let pose = if busy { k.step as i32 % 2 } else { (self.clock * 1.6) as i32 % 2 };
        let hop = ((k.hop / 0.35) * PI).sin().max(0.0) * 8.0;
        let (kw, kh) = (KEEPER_W as f32, KEEPER_H as f32);
        let floor = self.ground(k.x);
        f.push(Sprite::solid([k.x.round() - 5.0, floor - 1.0, 10.0, 2.0], shadow));
        f.push(Sprite::new(Tex::Image(1), [(k.x - kw / 2.0).round(), (floor - kh - hop).round(), kw, kh], [(pose * KEEPER_W) as f32, 0.0, kw, kh]).flipped(k.left));

        for p in self.pieces.iter().filter(|p| matches!(p.place, Place::Falling { .. } | Place::Flying { .. } | Place::Carried | Place::Held)) {
            f.push(self.piece_sprite(p, false).tinted(color(p)));
        }
        for s in &self.sparks {
            let side = if s.life > 0.3 { 2.0 } else { 1.0 };
            f.push(Sprite::solid([s.pos[0].round(), s.pos[1].round(), side, side], s.color).blended(Blend::Alpha));
        }
        f
    }

    fn touch(&mut self, event: TouchEvent) {
        let at = [event.x, event.y];
        match event.phase {
            TouchPhase::Began => {
                if let Some(i) = self.piece_at(at[0], at[1]) {
                    if self.pieces[i].place != Place::Home {
                        self.pieces[i].place = Place::Held;
                        self.held = Some((i, at, false));
                    } else if self.party.is_none() && self.total() - self.home() < MOST_LOOSE {
                        self.loosen(i);
                    } else {
                        self.pieces[i].pop = 1.0;
                    }
                } else if self.keeper_at(at[0], at[1]) {
                    self.keeper.hop = 0.35;
                }
            }
            TouchPhase::Moved => {
                if let Some((i, start, dragged)) = &mut self.held {
                    *dragged |= (at[0] - start[0]).hypot(at[1] - start[1]) > TAP;
                    if *dragged {
                        self.pieces[*i].pos = at;
                        self.pieces[*i].turn = 0.0;
                    }
                }
            }
            TouchPhase::Ended | TouchPhase::Cancelled => {
                let Some((i, _, dragged)) = self.held.take() else { return };
                self.wind = self.wind.max(8.0);
                let home = self.slot(self.pieces[i].cell);
                let pos = self.pieces[i].pos;
                let near = (pos[0] - home[0]).hypot(pos[1] - home[1]) < SNAP;
                if event.phase == TouchPhase::Ended && (near || !dragged) {
                    self.send_home(i);
                } else {
                    let to = pos[0].clamp(12.0, (self.size[0] - 12.0).max(12.0));
                    self.pieces[i].place = Place::Falling { from: to, time: 0.0, to };
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tree(size: [f32; 2]) -> Tree {
        let mut tree = Tree::new(7, 1, false);
        tree.resize(size[0], size[1]);
        tree
    }

    fn tap(tree: &mut Tree, at: [f32; 2]) {
        for phase in [TouchPhase::Began, TouchPhase::Ended] {
            tree.touch(TouchEvent { id: 0, phase, x: at[0], y: at[1] });
        }
    }

    fn run(tree: &mut Tree, secs: f32) {
        (0..(secs * 60.0) as usize).for_each(|_| tree.update(1.0 / 60.0));
    }

    #[test]
    fn tapping_loose_pieces_fills_the_tree_and_turns_the_season() {
        for size in [[195.0, 250.0], [576.0, 184.0]] {
            let mut t = tree(size);
            assert_eq!(t.home(), t.total() - START_LOOSE);
            for _ in 0..40 {
                if t.party.is_some() {
                    break;
                }
                if let Some(p) = t.pieces.iter().find(|p| p.place == Place::Lying) {
                    let at = p.pos;
                    tap(&mut t, at);
                }
                run(&mut t, 0.7);
            }
            assert!(t.party.is_some(), "the tree never filled at {size:?}");
            run(&mut t, PARTY_SECS);
            assert!(t.pieces.iter().all(|p| p.season == 2));
            run(&mut t, 6.0);
            assert!(t.home() < t.total(), "the next round starts");
        }
    }

    #[test]
    fn a_dragged_piece_snaps_near_its_slot_and_falls_elsewhere() {
        let mut t = tree([576.0, 184.0]);
        let i = t.pieces.iter().position(|p| p.place == Place::Lying).unwrap();
        let drag = |t: &mut Tree, to: [f32; 2]| {
            let i = i;
            let from = t.pieces[i].pos;
            t.pieces.iter_mut().enumerate().filter(|(k, p)| *k != i && p.place == Place::Lying).for_each(|(_, p)| p.pos[0] = 20.0);
            for (phase, at) in [(TouchPhase::Began, from), (TouchPhase::Moved, to), (TouchPhase::Ended, to)] {
                t.touch(TouchEvent { id: 0, phase, x: at[0], y: at[1] });
            }
        };
        drag(&mut t, [60.0, 40.0]);
        assert!(matches!(t.pieces[i].place, Place::Falling { .. }));
        run(&mut t, 0.1);
        let home = t.slot(t.pieces[i].cell);
        drag(&mut t, [home[0] + 6.0, home[1] - 5.0]);
        run(&mut t, 0.7);
        assert_eq!(t.pieces[i].place, Place::Home);
    }

    #[test]
    fn everything_stays_on_screen_for_ten_minutes_and_through_resizes() {
        let mut t = tree([576.0, 184.0]);
        for round in 0..20 {
            run(&mut t, 30.0);
            let w = if round % 2 == 0 { 180.0 } else { 700.0 };
            t.resize(w, 220.0);
            run(&mut t, 0.1);
            assert!(t.pieces.iter().all(|p| p.pos[0] > 0.0 && p.pos[0] < w && p.pos[1] < 220.0));
            assert!(t.keeper.x > 0.0 && t.keeper.x < w);
            assert!(t.total() - t.home() <= MOST_LOOSE);
        }
    }
}
