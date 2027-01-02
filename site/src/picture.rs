use std::path::Path;

pub fn size(address: &str) -> Option<(u32, u32)> {
    let inside = address.strip_prefix('/')?;
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).parent()?;
    measure(&std::fs::read(root.join("static").join(inside)).ok()?)
}

fn measure(file: &[u8]) -> Option<(u32, u32)> {
    if file.starts_with(b"\x89PNG\r\n\x1a\n") {
        let side = |at: usize| Some(u32::from_be_bytes(file.get(at..at + 4)?.try_into().ok()?));
        return Some((side(16)?, side(20)?));
    }
    if !file.starts_with(&[0xff, 0xd8]) {
        return None;
    }
    let short = |at: usize| Some(u32::from(u16::from_be_bytes(file.get(at..at + 2)?.try_into().ok()?)));
    let mut at = 2;
    loop {
        let (mark, kind) = (*file.get(at)?, *file.get(at + 1)?);
        if mark != 0xff {
            return None;
        }
        if matches!(kind, 0xc0..=0xcf) && !matches!(kind, 0xc4 | 0xc8 | 0xcc) {
            return Some((short(at + 7)?, short(at + 5)?));
        }
        at += 2 + short(at + 2)? as usize;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn png_and_jpeg_tell_their_size_and_anything_else_is_skipped() {
        assert_eq!(size("/og.png"), Some((1200, 630)));
        let jpeg = [0xff, 0xd8, 0xff, 0xe0, 0, 4, 1, 2, 0xff, 0xc2, 0, 11, 8, 2, 163, 4, 176, 3];
        assert_eq!(measure(&jpeg), Some((1200, 675)));
        assert_eq!(measure(&jpeg[..12]), None);
        assert_eq!(size("/none.png"), None);
        assert_eq!(size("https://example.com/a.png"), None);
    }
}
