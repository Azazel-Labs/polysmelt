//! TIFF, built here and read back.

use super::{decoded, survives_damage};

/// A TIFF: `entries` (tag, type, values) in an IFD, values too long for an entry stored after it. Little-endian
/// unless `big`. Strip data goes at the offsets `data` places, given as tag 273's values of 0, 1, ...
fn tiff(big: bool, entries: &[(u16, u16, Vec<u32>)], strips: &[Vec<u8>]) -> Vec<u8> {
    let u16b = |v: u16| if big { v.to_be_bytes() } else { v.to_le_bytes() };
    let u32b = |v: u32| if big { v.to_be_bytes() } else { v.to_le_bytes() };
    let mut b = if big { b"MM\0*".to_vec() } else { b"II*\0".to_vec() };
    b.extend(u32b(8));
    let mut entries = entries.to_vec();
    entries.push((273, 4, vec![0; strips.len()]));
    entries.push((279, 4, strips.iter().map(|s| u32::try_from(s.len()).unwrap()).collect()));
    entries.sort_by_key(|e| e.0);
    let ifd_end = 8 + 2 + entries.len() * 12 + 4;
    let mut extra = Vec::new();
    let mut strip_at = Vec::new();
    let mut data: Vec<u8> = Vec::new();
    for s in strips {
        strip_at.push(u32::try_from(ifd_end + 4096 + data.len()).unwrap());
        data.extend(s);
    }
    b.extend(u16b(u16::try_from(entries.len()).unwrap()));
    for (tag, kind, values) in &entries {
        let values = if *tag == 273 { &strip_at } else { values };
        let bytes: Vec<u8> = values
            .iter()
            .flat_map(|&v| {
                if *kind == 3 {
                    u16b(u16::try_from(v).unwrap()).to_vec()
                } else {
                    u32b(v).to_vec()
                }
            })
            .collect();
        b.extend(u16b(*tag));
        b.extend(u16b(*kind));
        b.extend(u32b(u32::try_from(values.len()).unwrap()));
        if bytes.len() <= 4 {
            let mut v = bytes.clone();
            v.resize(4, 0);
            b.extend(v);
        } else {
            b.extend(u32b(u32::try_from(ifd_end + extra.len()).unwrap()));
            extra.extend(bytes);
        }
    }
    b.extend([0; 4]);
    assert!(extra.len() <= 4096);
    extra.resize(4096, 0);
    b.extend(extra);
    b.extend(data);
    b
}

fn rgb_tags(w: u32, h: u32, compression: u32) -> Vec<(u16, u16, Vec<u32>)> {
    vec![
        (256, 4, vec![w]),
        (257, 4, vec![h]),
        (258, 3, vec![8, 8, 8]),
        (259, 3, vec![compression]),
        (262, 3, vec![2]),
        (277, 3, vec![3]),
    ]
}

#[test]
fn rgb_strips_every_compression() {
    let px: Vec<u8> = (0..4 * 3 * 3).map(|i| u8::try_from(i * 7).unwrap()).collect();
    let lzw = weezl::encode::Encoder::with_tiff_size_switch(weezl::BitOrder::Msb, 8)
        .encode(&px)
        .unwrap();
    let mut zlib = flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::default());
    std::io::Write::write_all(&mut zlib, &px).unwrap();
    let zlib = zlib.finish().unwrap();
    let pack: Vec<u8> = std::iter::once(35).chain(px.iter().copied()).collect();
    for (compression, data) in [(1, px.clone()), (5, lzw), (8, zlib), (32773, pack)] {
        for big in [false, true] {
            let b = tiff(big, &rgb_tags(4, 3, compression), std::slice::from_ref(&data));
            let (w, h, out) = decoded(&b, "a.tif").unwrap();
            assert_eq!((w, h), (4, 3));
            let rgb: Vec<u8> = out.chunks(4).flat_map(|p| p[..3].to_vec()).collect();
            assert_eq!(rgb, px, "{compression} {big}");
        }
    }
    // Two strips of rows, the second cut short and padded.
    let mut tags = rgb_tags(4, 3, 1);
    tags.push((278, 3, vec![2]));
    let b = tiff(false, &tags, &[px[..24].to_vec(), px[24..30].to_vec()]);
    let out = decoded(&b, "a.tif").unwrap().2;
    assert_eq!(out[32..40], [px[24], px[25], px[26], 255, px[27], px[28], px[29], 255]);
    assert_eq!(out[40..], [0, 0, 0, 255, 0, 0, 0, 255]);
}

#[test]
fn a_photo_on_its_side_stays_there() {
    let px: Vec<u8> = (0..18).collect();
    let mut tags = rgb_tags(3, 2, 1);
    tags.push((274, 3, vec![6]));
    let (w, h, got) = decoded(&tiff(false, &tags, &[px]), "a.tiff").unwrap();
    assert_eq!((w, h, &got[..8]), (3, 2, &[0, 1, 2, 255, 3, 4, 5, 255][..]));
}

#[test]
fn gray_palette_and_bits() {
    // 1-bit, white is zero.
    let tags = vec![(256, 3, vec![10]), (257, 3, vec![1]), (262, 3, vec![0])];
    let out = decoded(&tiff(false, &tags, &[vec![0b1000_0000, 0b0100_0000]]), "a.tif")
        .unwrap()
        .2;
    let gray: Vec<u8> = out.chunks(4).map(|p| p[0]).collect();
    assert_eq!(gray, [0, 255, 255, 255, 255, 255, 255, 255, 255, 0]);
    // 4-bit palette: 16 entries a channel, 16 bits each.
    let mut map = vec![0u32; 48];
    (map[1], map[16 + 2], map[32 + 3]) = (0xFFFF, 0x8000, 0x4000);
    let tags = vec![
        (256, 3, vec![3]),
        (257, 3, vec![1]),
        (258, 3, vec![4]),
        (262, 3, vec![3]),
        (320, 3, map),
    ];
    let out = decoded(&tiff(true, &tags, &[vec![0x12, 0x30]]), "a.tif").unwrap().2;
    assert_eq!(out, [255, 0, 0, 255, 0, 128, 0, 255, 0, 0, 64, 255]);
    // 16-bit gray keeps the high byte, in either order; a predictor undone.
    let tags = vec![
        (256, 3, vec![2]),
        (257, 3, vec![1]),
        (258, 3, vec![16]),
        (262, 3, vec![1]),
        (317, 3, vec![2]),
    ];
    let out = decoded(&tiff(false, &tags, &[vec![0x00, 0x40, 0x00, 0x20]]), "a.tif")
        .unwrap()
        .2;
    assert_eq!([out[0], out[4]], [0x40, 0x60]);
    let out = decoded(&tiff(true, &tags, &[vec![0x40, 0x00, 0x20, 0x00]]), "a.tif")
        .unwrap()
        .2;
    assert_eq!([out[0], out[4]], [0x40, 0x60]);
}

#[test]
fn alpha_cmyk_planes_and_tiles() {
    // Associated alpha is unpremultiplied.
    let mut tags = rgb_tags(1, 1, 1);
    tags[5].2 = vec![4];
    tags[2].2 = vec![8; 4];
    tags.push((338, 3, vec![1]));
    assert_eq!(
        decoded(&tiff(false, &tags, &[vec![50, 100, 0, 128]]), "a.tif")
            .unwrap()
            .2,
        [100, 199, 0, 128]
    );
    // An extra sample of unspecified meaning isn't alpha.
    tags.last_mut().unwrap().2 = vec![0];
    let out = decoded(&tiff(false, &tags, &[vec![50, 100, 0, 128]]), "a.tif")
        .unwrap()
        .2;
    assert_eq!(out, [50, 100, 0, 255]);
    // CMYK.
    let tags = vec![
        (256, 3, vec![1]),
        (257, 3, vec![1]),
        (258, 3, vec![8; 4]),
        (262, 3, vec![5]),
        (277, 3, vec![4]),
    ];
    assert_eq!(
        decoded(&tiff(false, &tags, &[vec![255, 0, 0, 0]]), "a.tif").unwrap().2,
        [0, 255, 255, 255]
    );
    // Planes apart: all red, then all green, then all blue.
    let mut tags = rgb_tags(2, 1, 1);
    tags.push((284, 3, vec![2]));
    let out = decoded(&tiff(false, &tags, &[vec![1, 2], vec![3, 4], vec![5, 6]]), "a.tif")
        .unwrap()
        .2;
    assert_eq!(out, [1, 3, 5, 255, 2, 4, 6, 255]);
    // 3 × 3 in 2 × 2 tiles, which run past the image's edges.
    let tags = vec![
        (256, 3, vec![3]),
        (257, 3, vec![3]),
        (258, 3, vec![8]),
        (262, 3, vec![1]),
        (322, 3, vec![2]),
        (323, 3, vec![2]),
    ];
    let tiles = vec![vec![1, 2, 4, 5], vec![3, 0, 6, 0], vec![7, 8, 0, 0], vec![9, 0, 0, 0]];
    let mut b = tiff(false, &tags, &tiles);
    // The helper wrote strip tags; make them tile tags.
    for i in (10..b.len() - 12).step_by(12).take(9) {
        if b[i..i + 2] == 273u16.to_le_bytes() {
            b[i..i + 2].copy_from_slice(&324u16.to_le_bytes());
        } else if b[i..i + 2] == 279u16.to_le_bytes() {
            b[i..i + 2].copy_from_slice(&325u16.to_le_bytes());
        }
    }
    let out = decoded(&b, "a.tif").unwrap().2;
    let gray: Vec<u8> = out.chunks(4).map(|p| p[0]).collect();
    assert_eq!(gray, [1, 2, 3, 4, 5, 6, 7, 8, 9]);
}

#[test]
fn unsupported_and_damaged() {
    let mut tags = rgb_tags(2, 2, 7);
    assert!(decoded(&tiff(false, &tags, &[vec![0; 12]]), "a.tif").is_none());
    tags[3].2 = vec![1];
    tags.push((339, 3, vec![3, 3, 3]));
    assert!(decoded(&tiff(false, &tags, &[vec![0; 12]]), "a.tif").is_none());
    let huge = tiff(false, &rgb_tags(16000, 16000, 1), &[vec![0; 100]]);
    assert!(decoded(&huge, "a.tif").is_none());
    let px: Vec<u8> = (0..300u32).map(|i| u8::try_from(i * 13 % 251).unwrap()).collect();
    let mut tags = rgb_tags(10, 10, 5);
    tags.push((278, 3, vec![4]));
    let strips: Vec<Vec<u8>> = px
        .chunks(120)
        .map(|s| {
            weezl::encode::Encoder::with_tiff_size_switch(weezl::BitOrder::Msb, 8)
                .encode(s)
                .unwrap()
        })
        .collect();
    survives_damage(&tiff(true, &tags, &strips), "a.tif");
}
