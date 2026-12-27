//! What's decoded, by small files of each kind.

use super::*;
use crate::num::usize_of;

#[cfg(all(
    feature = "tga",
    feature = "bmp",
    feature = "gif",
    feature = "tiff",
    feature = "psd",
    feature = "dds"
))]
mod against;
#[cfg(feature = "bmp")]
mod bmp;
#[cfg(feature = "dds")]
mod dds;
#[cfg(feature = "gif")]
mod gif;
#[cfg(feature = "psd")]
mod psd;
#[cfg(feature = "tga")]
mod tga;
#[cfg(feature = "tiff")]
mod tiff;
#[cfg(feature = "webp")]
mod webp;

/// A PNG's pixels as RGBA.
fn rgba(png: &[u8]) -> (u32, u32, Vec<u8>) {
    let img = image::load_from_memory_with_format(png, image::ImageFormat::Png).unwrap();
    (img.width(), img.height(), img.to_rgba8().into_raw())
}

/// An image's pixels as RGBA, decoded through [`decode`].
fn decoded(bytes: &[u8], name: &str) -> Option<(u32, u32, Vec<u8>)> {
    let img = decode(bytes, Path::new(name))?;
    assert_eq!(img.mime, "image/png");
    Some(rgba(&img.bytes))
}

#[test]
fn nothing_else_decodes() {
    for bytes in [
        &b""[..],
        b"BM",
        b"GIF89a",
        b"II*\0",
        b"8BPS",
        b"DDS ",
        b"\x89PNG\r\n\x1a\n",
    ] {
        assert!(decode(bytes, Path::new("x.png")).is_none());
        assert!(decode(bytes, Path::new("x.tga")).is_none());
    }
}

/// Every prefix and some bit flips of `bytes` decode or don't, without a panic.
fn survives_damage(bytes: &[u8], name: &str) {
    let name = Path::new(name);
    let step = (bytes.len() / 200).max(1);
    for cut in (0..bytes.len()).step_by(step) {
        let _ = decode(&bytes[..cut], name);
    }
    let mut rng = crate::test_rng::Pcg32::new(11);
    for _ in 0..300 {
        let mut b = bytes.to_vec();
        for _ in 0..4 {
            let i = usize_of(u64::from(rng.next_u32())) % b.len();
            b[i] ^= 1 << (rng.next_u32() % 8);
        }
        let _ = decode(&b, name);
    }
}
