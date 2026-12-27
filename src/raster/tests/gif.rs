//! GIF's first frame, built here and read back.

use super::{decoded, survives_damage};

/// A GIF of one frame at (`x`, `y`) on a `screen`, with a 4-color global table (black, red, green, blue).
fn gif(
    screen: (u16, u16),
    frame: (u16, u16, u16, u16),
    interlaced: bool,
    transparent: Option<u8>,
    idx: &[u8],
) -> Vec<u8> {
    let mut b = b"GIF89a".to_vec();
    b.extend(screen.0.to_le_bytes());
    b.extend(screen.1.to_le_bytes());
    b.extend([0x81, 0, 0]);
    b.extend([0, 0, 0, 255, 0, 0, 0, 255, 0, 0, 0, 255]);
    if let Some(t) = transparent {
        b.extend([0x21, 0xF9, 4, 1, 0, 0, t, 0]);
    }
    // A comment, skipped.
    b.extend([0x21, 0xFE, 3, b'h', b'i', b'!', 0]);
    b.push(0x2C);
    for v in [frame.0, frame.1, frame.2, frame.3] {
        b.extend(v.to_le_bytes());
    }
    b.push(if interlaced { 0x40 } else { 0 });
    b.push(2);
    let coded = weezl::encode::Encoder::new(weezl::BitOrder::Lsb, 2)
        .encode(idx)
        .unwrap();
    for chunk in coded.chunks(255) {
        b.push(u8::try_from(chunk.len()).unwrap());
        b.extend(chunk);
    }
    b.extend([0, 0x3B]);
    b
}

#[test]
fn first_frame_with_transparency() {
    let (w, h, px) = decoded(&gif((2, 2), (0, 0, 2, 2), false, Some(0), &[1, 2, 3, 0]), "a.gif").unwrap();
    assert_eq!((w, h), (2, 2));
    assert_eq!(px, [255, 0, 0, 255, 0, 255, 0, 255, 0, 0, 255, 255, 0, 0, 0, 0]);
    // A frame smaller than the screen sits at its place, the rest clear.
    let px = decoded(&gif((3, 1), (2, 0, 1, 1), false, None, &[2]), "a.gif")
        .unwrap()
        .2;
    assert_eq!(px, [0, 0, 0, 0, 0, 0, 0, 0, 0, 255, 0, 255]);
    // A huge screen around a small frame makes nothing.
    assert!(decoded(&gif((16000, 16000), (5, 5, 2, 1), false, None, &[1, 1]), "a.gif").is_none());
}

#[test]
fn interlaced_rows() {
    // Rows 0..5 coded in the order 0, 4, 2, 1, 3: each row's index names its place.
    let idx = [0, 0, 1, 1, 2, 2, 3, 3, 1, 1];
    let px = decoded(&gif((2, 5), (0, 0, 2, 5), true, None, &idx), "a.gif")
        .unwrap()
        .2;
    let rows: Vec<u8> = px.chunks(8).map(|r| r[0]).collect();
    // Row 0 black, 4 red, 2 green, 1 blue, 3 red: the red channel of each row.
    assert_eq!(rows, [0, 0, 0, 255, 255]);
    assert_eq!(px[8..12], [0, 0, 255, 255]);
}

#[test]
fn damage() {
    let idx: Vec<u8> = (0..400u32).map(|i| u8::try_from(i * 7 % 4).unwrap()).collect();
    let b = gif((20, 20), (0, 0, 20, 20), true, Some(3), &idx);
    survives_damage(&b, "a.gif");
    // Cut short, the rest is padded.
    assert!(decoded(&b[..b.len() - 8], "a.gif").is_some());
    assert!(decoded(b"GIF89a\x01\x00\x01\x00\x00\x00\x00\x3B", "a.gif").is_none());
}
