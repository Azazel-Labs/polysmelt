//! Bitmaps, built here and read back.

use super::{decoded, survives_damage};
use crate::raster::decode;

/// A bitmap: a 40-byte (or `header`-byte) info header, then `palette`, `extra` and the pixels.
fn bmp(header: u32, w: i32, h: i32, bpp: u16, compression: u32, extra: &[u8], data: &[u8]) -> Vec<u8> {
    let mut b = b"BM".to_vec();
    b.extend([0; 12]);
    b.extend(header.to_le_bytes());
    b.extend(w.to_le_bytes());
    b.extend(h.to_le_bytes());
    b.extend(1u16.to_le_bytes());
    b.extend(bpp.to_le_bytes());
    b.extend(compression.to_le_bytes());
    b.resize(14 + usize::try_from(header).unwrap(), 0);
    b.extend(extra);
    let offset = u32::try_from(b.len()).unwrap();
    b[10..14].copy_from_slice(&offset.to_le_bytes());
    b.extend(data);
    b
}

#[test]
fn true_color_rows_are_padded_and_bottom_up() {
    // 1 × 2 at 24 bits: each row 3 bytes and a pad byte; bottom row blue.
    let b = bmp(40, 1, 2, 24, 0, &[], &[255, 0, 0, 0, 0, 0, 255, 0]);
    assert_eq!(decoded(&b, "a.bmp").unwrap().2, [255, 0, 0, 255, 0, 0, 255, 255]);
    // Top-down, as a negative height.
    let b = bmp(40, 1, -2, 24, 0, &[], &[255, 0, 0, 0, 0, 0, 255, 0]);
    assert_eq!(decoded(&b, "a.bmp").unwrap().2, [0, 0, 255, 255, 255, 0, 0, 255]);
    // 16 bits: 5-5-5 by default.
    let b = bmp(40, 2, 1, 16, 0, &[], &[0x00, 0x7C, 0x1F, 0x00]);
    assert_eq!(decoded(&b, "a.bmp").unwrap().2, [255, 0, 0, 255, 0, 0, 255, 255]);
    // 32 bits: the fourth byte is alpha, unless it's zero throughout.
    let b = bmp(40, 2, 1, 32, 0, &[], &[1, 2, 3, 0, 4, 5, 6, 0]);
    assert_eq!(decoded(&b, "a.bmp").unwrap().2, [3, 2, 1, 255, 6, 5, 4, 255]);
    let b = bmp(40, 2, 1, 32, 0, &[], &[1, 2, 3, 10, 4, 5, 6, 255]);
    assert_eq!(decoded(&b, "a.bmp").unwrap().2, [3, 2, 1, 10, 6, 5, 4, 255]);
    // Rows the file cuts short are padded with black.
    let b = bmp(40, 1, -2, 24, 0, &[], &[255, 0, 0, 0, 0]);
    assert_eq!(decoded(&b, "a.bmp").unwrap().2, [0, 0, 255, 255, 0, 0, 0, 255]);
}

#[test]
fn masks_and_alpha() {
    // 5-6-5 through bit fields after a 40-byte header.
    let masks: Vec<u8> = [0xF800u32, 0x07E0, 0x001F]
        .iter()
        .flat_map(|m| m.to_le_bytes())
        .collect();
    let b = bmp(40, 1, 1, 16, 3, &masks, &[0xE0, 0x07, 0, 0]);
    assert_eq!(decoded(&b, "a.bmp").unwrap().2, [0, 255, 0, 255]);
    // A version 5 header's alpha mask; 32-bit pixels.
    let mut v5 = vec![0u8; 0];
    for m in [0xFF_0000u32, 0xFF00, 0xFF, 0xFF00_0000] {
        v5.extend(m.to_le_bytes());
    }
    let mut b = bmp(124, 1, 1, 32, 3, &[], &[1, 2, 3, 128]);
    b[54..70].copy_from_slice(&v5);
    assert_eq!(decoded(&b, "a.bmp").unwrap().2, [3, 2, 1, 128]);
    // Plain 32-bit pixels with the fourth byte zero are opaque.
    let b = bmp(40, 1, 1, 32, 0, &[], &[1, 2, 3, 0]);
    assert_eq!(decoded(&b, "a.bmp").unwrap().2, [3, 2, 1, 255]);
}

#[test]
fn palettes() {
    // 1 bit, 9 pixels wide: two bytes and padding a row.
    let pal = [0, 0, 0, 0, 255, 255, 255, 0];
    let b = bmp(40, 9, 1, 1, 0, &pal, &[0b1000_0001, 0b1000_0000, 0, 0]);
    let px = decoded(&b, "a.bmp").unwrap().2;
    let white: Vec<bool> = px.chunks(4).map(|p| p[0] == 255).collect();
    assert_eq!(white, [true, false, false, false, false, false, false, true, true]);
    // 4 bits through an OS/2 core header, whose entries take 3 bytes.
    let mut b = b"BM".to_vec();
    b.extend([0; 12]);
    b.extend(12u32.to_le_bytes());
    b.extend(2u16.to_le_bytes());
    b.extend(1u16.to_le_bytes());
    b.extend(1u16.to_le_bytes());
    b.extend(4u16.to_le_bytes());
    b.extend([0, 0, 200, 0, 100, 0]);
    b[10] = u8::try_from(b.len()).unwrap();
    b.extend([0x10, 0, 0, 0]);
    assert_eq!(decoded(&b, "a.bmp").unwrap().2, [0, 100, 0, 255, 200, 0, 0, 255]);
}

#[test]
fn run_lengths() {
    let pal = [0, 0, 255, 0, 0, 255, 0, 0, 255, 0, 0, 0];
    // RLE8, 4 × 2: a run of 3 red, end of line; a delta past one pixel, 3 literal pixels and a pad byte, end.
    let data = [3, 0, 0, 0, 0, 2, 1, 0, 0, 3, 1, 2, 0, 0, 0, 1];
    let b = bmp(40, 4, 2, 8, 1, &pal, &data);
    let px = decoded(&b, "a.bmp").unwrap().2;
    // Top row (the second coded) first: skipped, then green, blue and red.
    assert_eq!(px[..16], [0, 0, 0, 0, 0, 255, 0, 255, 0, 0, 255, 255, 255, 0, 0, 255]);
    assert_eq!(px[16..], [255, 0, 0, 255, 255, 0, 0, 255, 255, 0, 0, 255, 0, 0, 0, 0]);
    // RLE4: a run alternating two indices.
    let b = bmp(40, 3, 1, 4, 2, &pal, &[3, 0x12, 0, 1]);
    let px = decoded(&b, "a.bmp").unwrap().2;
    assert_eq!(px, [0, 255, 0, 255, 0, 0, 255, 255, 0, 255, 0, 255]);
    // A delta far out over a huge image makes nothing.
    let b = bmp(40, 16000, 16000, 8, 1, &pal, &[0, 2, 255, 255, 1, 0]);
    assert!(decoded(&b, "a.bmp").is_none());
}

#[test]
fn wrapped_png_and_damage() {
    let png = crate::png::encode(1, 1, 3, &[1, 2, 3]).unwrap();
    let mut b = bmp(40, 1, 1, 0, 5, &[], &png);
    b[34..38].copy_from_slice(&u32::try_from(png.len()).unwrap().to_le_bytes());
    let img = decode(&b, std::path::Path::new("a.bmp")).unwrap();
    assert_eq!(img.bytes, png);
    let huge = bmp(40, 16000, 16000, 24, 0, &[], &[1; 100]);
    assert!(decoded(&huge, "a.bmp").is_none());
    // At 1 bit a pixel 16000 x 2000 packs into 4 MB, which alone would pass as small.
    let pal = [0u8, 0, 0, 0, 255, 255, 255, 0];
    assert!(decoded(&bmp(40, 16000, 2000, 1, 0, &pal, &[0xAA; 8]), "a.bmp").is_none());
    // A small one still pads.
    assert!(decoded(&bmp(40, 64, 64, 1, 0, &pal, &[0xAA; 8]), "a.bmp").is_some());
    let pal = [9u8; 64];
    survives_damage(
        &bmp(
            40,
            7,
            5,
            8,
            1,
            &pal,
            &[3, 1, 0, 2, 1, 1, 0, 4, 1, 2, 3, 4, 0, 0, 5, 9, 0, 1],
        ),
        "a.bmp",
    );
    survives_damage(&bmp(40, 5, 3, 4, 0, &pal, &[0x12; 12]), "a.bmp");
    let masks: Vec<u8> = [0xF800u32, 0x07E0, 0x001F]
        .iter()
        .flat_map(|m| m.to_le_bytes())
        .collect();
    survives_damage(&bmp(40, 3, 3, 16, 3, &masks, &[0x55; 24]), "a.bmp");
}
