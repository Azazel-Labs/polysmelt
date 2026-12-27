//! Photoshop documents, built here and read back.

use super::{decoded, survives_damage};

/// A document of `channels` planes, `w` × `h`, of `depth` bits in color `mode`, with the merged image `data`
/// coded as `compression` says.
fn psd(
    channels: u16,
    w: u32,
    h: u32,
    (depth, mode): (u16, u16),
    cmap: &[u8],
    compression: u16,
    data: &[u8],
) -> Vec<u8> {
    let mut b = b"8BPS".to_vec();
    b.extend(1u16.to_be_bytes());
    b.extend([0; 6]);
    b.extend(channels.to_be_bytes());
    b.extend(h.to_be_bytes());
    b.extend(w.to_be_bytes());
    b.extend(depth.to_be_bytes());
    b.extend(mode.to_be_bytes());
    b.extend(u32::try_from(cmap.len()).unwrap().to_be_bytes());
    b.extend(cmap);
    // Resources and layers, skipped.
    b.extend(4u32.to_be_bytes());
    b.extend(b"8BIM");
    b.extend(6u32.to_be_bytes());
    b.extend(2u32.to_be_bytes());
    b.extend([0, 0]);
    b.extend(compression.to_be_bytes());
    b.extend(data);
    b
}

#[test]
fn rgb_and_alpha() {
    // 2 × 1 RGB planes, raw.
    let b = psd(3, 2, 1, (8, 3), &[], 0, &[10, 20, 30, 40, 50, 60]);
    assert_eq!(decoded(&b, "a.psd").unwrap().2, [10, 30, 50, 255, 20, 40, 60, 255]);
    // A channel that's kept beside the colors is alpha, and leaves them as they are.
    let mut b = psd(4, 1, 1, (8, 3), &[], 0, &[255, 127, 191, 128]);
    assert_eq!(decoded(&b, "a.psd").unwrap().2, [255, 127, 191, 128]);
    // With a count of layers below zero it's how clear the picture is, and its colors come off the white they're on.
    let layers = b.len() - 4 - 2 - 2;
    assert_eq!(b[layers..layers + 2], [0, 0]);
    b[layers..layers + 2].copy_from_slice(&(-1i16).to_be_bytes());
    assert_eq!(decoded(&b, "a.psd").unwrap().2, [255, 0, 128, 128]);
    // 16 bits keep the high byte.
    let b = psd(1, 2, 1, (16, 1), &[], 0, &[0x12, 0x34, 0xAB, 0xCD]);
    assert_eq!(
        decoded(&b, "a.psd").unwrap().2,
        [0x12, 0x12, 0x12, 255, 0xAB, 0xAB, 0xAB, 255]
    );
}

#[test]
fn rle_cmyk_indexed_and_bitmap() {
    // RLE, 3 × 2 gray: row lengths, then each row a run or literals.
    let mut data = Vec::new();
    for len in [2u16, 4] {
        data.extend(len.to_be_bytes());
    }
    data.extend([0xFE, 7, 2, 1, 2, 3]);
    let b = psd(1, 3, 2, (8, 1), &[], 1, &data);
    let gray: Vec<u8> = decoded(&b, "a.psd").unwrap().2.chunks(4).map(|p| p[0]).collect();
    assert_eq!(gray, [7, 7, 7, 1, 2, 3]);
    // CMYK, stored inverted: full cyan and no other ink.
    let b = psd(4, 1, 1, (8, 4), &[], 0, &[0, 255, 255, 255]);
    assert_eq!(decoded(&b, "a.psd").unwrap().2, [0, 255, 255, 255]);
    // Indexed: 256 reds, then greens, then blues.
    let mut pal = vec![0u8; 768];
    (pal[3], pal[256 + 3], pal[512 + 3]) = (10, 20, 30);
    let b = psd(1, 1, 1, (8, 2), &pal, 0, &[3]);
    assert_eq!(decoded(&b, "a.psd").unwrap().2, [10, 20, 30, 255]);
    // Bitmap: a set bit is black.
    let b = psd(1, 3, 1, (1, 0), &[], 0, &[0b0100_0000]);
    let gray: Vec<u8> = decoded(&b, "a.psd").unwrap().2.chunks(4).map(|p| p[0]).collect();
    assert_eq!(gray, [255, 0, 255]);
}

#[test]
fn unsupported_and_damaged() {
    assert!(decoded(&psd(3, 1, 1, (8, 3), &[], 2, &[0; 12]), "a.psd").is_none());
    assert!(decoded(&psd(3, 1, 1, (8, 9), &[], 0, &[0; 12]), "a.psd").is_none());
    assert!(decoded(&psd(3, 16000, 16000, (8, 3), &[], 0, &[0; 100]), "a.psd").is_none());
    let mut data = Vec::new();
    for _ in 0..4 * 6 {
        data.extend(3u16.to_be_bytes());
    }
    for _ in 0..4 * 6 {
        data.extend([0xFB, 9, 0x00]);
    }
    survives_damage(&psd(4, 6, 6, (8, 3), &[], 1, &data), "a.psd");
}
