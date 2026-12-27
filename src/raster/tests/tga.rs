//! Truevision TGA, built here and read back.

use super::{decoded, survives_damage};

/// The end of a version 2 file.
const FOOTER: &[u8] = b"TRUEVISION-XFILE.\0";

fn header(kind: u8, w: u16, h: u16, depth: u8, descriptor: u8, cmap: Option<(u16, u16, u8)>) -> Vec<u8> {
    let mut b = vec![0u8; 18];
    b[2] = kind;
    if let Some((first, len, bits)) = cmap {
        b[1] = 1;
        b[3..5].copy_from_slice(&first.to_le_bytes());
        b[5..7].copy_from_slice(&len.to_le_bytes());
        b[7] = bits;
    }
    b[12..14].copy_from_slice(&w.to_le_bytes());
    b[14..16].copy_from_slice(&h.to_le_bytes());
    b[16] = depth;
    b[17] = descriptor;
    b
}

#[test]
fn true_color_bottom_up() {
    // 2 × 2, bottom row first: blue, green; then red, white.
    let mut b = header(2, 2, 2, 24, 0, None);
    b.extend([255, 0, 0, 0, 255, 0, 0, 0, 255, 255, 255, 255]);
    let (w, h, px) = decoded(&b, "a.tga").unwrap();
    assert_eq!((w, h), (2, 2));
    assert_eq!(px, [255, 0, 0, 255, 255, 255, 255, 255, 0, 0, 255, 255, 0, 255, 0, 255]);
    // Without the extension it isn't taken for TGA, unless the footer says so.
    assert!(decoded(&b, "a.bin").is_none());
    b.extend([0; 8]);
    b.extend(FOOTER);
    assert_eq!(decoded(&b, "a.bin").unwrap().2[..4], [255, 0, 0, 255]);
}

#[test]
fn alpha_rle_and_right_to_left() {
    // 32-bit, top-down, right to left; one run of 3 and a literal.
    let mut b = header(10, 2, 2, 32, 0x38, None);
    b.extend([0x82, 10, 20, 30, 128, 0x00, 1, 2, 3, 4]);
    let (_, _, px) = decoded(&b, "a.TGA").unwrap();
    assert_eq!(px[..8], [30, 20, 10, 128, 30, 20, 10, 128]);
    assert_eq!(px[8..], [3, 2, 1, 4, 30, 20, 10, 128]);
    // Alpha that's zero everywhere is a writer that didn't fill it: opaque.
    let mut b = header(2, 1, 1, 32, 0x20, None);
    b.extend([1, 2, 3, 0]);
    assert_eq!(decoded(&b, "a.tga").unwrap().2, [3, 2, 1, 255]);
}

#[test]
fn sixteen_bit_gray_and_color_mapped() {
    // 16-bit: alpha only with attribute bits.
    let mut b = header(2, 2, 1, 16, 0x21, None);
    b.extend((0x7C00u16 | 0x8000).to_le_bytes());
    b.extend(0x001Fu16.to_le_bytes());
    assert_eq!(decoded(&b, "a.tga").unwrap().2, [255, 0, 0, 255, 0, 0, 255, 0]);
    b[17] = 0x20;
    assert_eq!(decoded(&b, "a.tga").unwrap().2[4..], [0, 0, 255, 255]);
    // Gray and alpha.
    let mut b = header(3, 1, 1, 16, 0x28, None);
    b.extend([90, 200]);
    assert_eq!(decoded(&b, "a.tga").unwrap().2, [90, 90, 90, 200]);
    // A color map starting at entry 4, with an ID before it; an index outside it is black.
    let mut b = header(1, 3, 1, 8, 0x20, Some((4, 2, 24)));
    b[0] = 3;
    b.extend(b"abc");
    b.extend([0, 0, 200, 0, 100, 0]);
    b.extend([4, 5, 9]);
    assert_eq!(
        decoded(&b, "a.tga").unwrap().2,
        [200, 0, 0, 255, 0, 100, 0, 255, 0, 0, 0, 255]
    );
}

#[test]
fn short_and_damaged_files() {
    // A huge image over a few bytes makes nothing; a small one pads.
    let mut b = header(2, 16000, 16000, 24, 0, None);
    b.extend([1; 64]);
    assert!(decoded(&b, "a.tga").is_none());
    let mut b = header(2, 4, 4, 24, 0x20, None);
    b.extend([7; 3]);
    assert_eq!(decoded(&b, "a.tga").unwrap().2[..8], [7, 7, 7, 255, 0, 0, 0, 255]);
    for bad in [
        header(2, 0, 4, 24, 0, None),
        header(2, 4, 4, 12, 0, None),
        header(1, 4, 4, 8, 0, None),
    ] {
        assert!(decoded(&bad, "a.tga").is_none());
    }
    let mut b = header(9, 8, 8, 16, 0, Some((0, 3, 32)));
    b.extend([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]);
    b.extend([0x83, 1, 0, 2, 0, 0x7F, 2, 0, 0x01]);
    survives_damage(&b, "a.tga");
}
