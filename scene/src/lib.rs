mod art;
mod tree;

use std::cell::RefCell;

use puzzle_engine::runner::{Runner, RunnerOptions};
use puzzle_engine::{TouchEvent, TouchPhase};

pub use tree::Tree;

struct Scene {
    runner: Runner<Tree>,
    rgba: Vec<u8>,
}

thread_local! {
    static SCENE: RefCell<Option<Scene>> = const { RefCell::new(None) };
}

fn with<R: Default>(f: impl FnOnce(&mut Scene) -> R) -> R {
    SCENE.with_borrow_mut(|s| s.as_mut().map(f).unwrap_or_default())
}

#[unsafe(no_mangle)]
pub extern "C" fn scene_start(width: u32, height: u32, seed: u32, season: u32, night: u32) -> u32 {
    let mut runner = Runner::new(Tree::new(u64::from(seed), season as usize, night != 0), RunnerOptions::default());
    if runner.attach_software(width, height).is_err() {
        return 0;
    }
    SCENE.set(Some(Scene { runner, rgba: Vec::new() }));
    1
}

#[unsafe(no_mangle)]
pub extern "C" fn scene_resize(width: u32, height: u32) {
    with(|s| s.runner.resize(width, height));
}

#[unsafe(no_mangle)]
pub extern "C" fn scene_night(night: u32) {
    with(|s| s.runner.app.night = night != 0);
}

#[unsafe(no_mangle)]
pub extern "C" fn scene_tick(seconds: f64) -> u32 {
    with(|s| {
        s.runner.tick(seconds);
        if !s.runner.software_redrawn() {
            return 0;
        }
        let Some((bgra, _, _)) = s.runner.software_frame() else { return 0 };
        s.rgba.resize(bgra.len(), 0);
        for (out, px) in s.rgba.as_chunks_mut::<4>().0.iter_mut().zip(bgra.as_chunks::<4>().0) {
            *out = [px[2], px[1], px[0], 255];
        }
        1
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn scene_pixels() -> *const u8 {
    SCENE.with_borrow(|s| s.as_ref().map_or(std::ptr::null(), |s| s.rgba.as_ptr()))
}

#[unsafe(no_mangle)]
pub extern "C" fn scene_touch(phase: u32, x: f32, y: f32) {
    let phase = match phase {
        0 => TouchPhase::Began,
        1 => TouchPhase::Moved,
        2 => TouchPhase::Ended,
        _ => TouchPhase::Cancelled,
    };
    with(|s| s.runner.touch(TouchEvent { id: 0, phase, x, y }));
}

#[unsafe(no_mangle)]
pub extern "C" fn scene_reacts(x: f32, y: f32) -> u32 {
    with(|s| u32::from(s.runner.app.reacts(x, y)))
}

#[unsafe(no_mangle)]
pub extern "C" fn scene_grips(x: f32, y: f32) -> u32 {
    with(|s| u32::from(s.runner.app.grips(x, y)))
}

#[unsafe(no_mangle)]
pub extern "C" fn scene_home() -> u32 {
    with(|s| s.runner.app.home() as u32)
}

#[unsafe(no_mangle)]
pub extern "C" fn scene_total() -> u32 {
    with(|s| s.runner.app.total() as u32)
}
