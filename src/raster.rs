//! Texture formats glTF can't embed, decoded and re-encoded as PNG for the mesh writer: WebP, TGA, BMP, GIF, TIFF, PSD
//! and DDS, each behind a feature of its name.
//!
//! [pixelsmelt](https://docs.rs/pixelsmelt) reads them all, and this is what polysmelt makes of what it gives: the
//! first picture in the file (an animation's first frame, an array's first layer, the largest mipmap), as 8-bit gray or
//! color, with straight alpha where any of it shows. A file cut short gives what it has, if that's most of it. Images are
//! capped at [`MAX_PIXELS`].

use std::path::Path;

use pixelsmelt::{Channels, Format, Info, Keep, Loader, Sample, Transparency};

use crate::images::MAX_PIXELS;
use crate::mesh::Image;

/// `bytes`, a texture file named `name`, as a PNG (or the PNG or JPEG a BMP wraps), when it's a format a feature
/// decodes. The format comes from the bytes; TGA, which has no signature, from its name (or its version 2 footer).
pub(crate) fn decode(bytes: &[u8], name: &Path) -> Option<Image> {
    #[cfg(feature = "bmp")]
    if let Some(inner) = wrapped(bytes) {
        return Image::png_or_jpeg(inner);
    }
    let name = name.to_string_lossy();
    probe(bytes, &name)?;
    let image = loader().read(bytes, &name).ok()?;
    Image::from_png_or_jpeg(png(image)?)
}

/// Whether `bytes`, which start as a WebP file does, have a header that reads.
#[cfg(feature = "webp")]
pub(crate) fn header_reads(bytes: &[u8]) -> bool {
    probe(bytes, "").is_some()
}

/// Reads one picture out of a file that may have several. A photo on its side stays there: a model's texture coordinates
/// are of the pixels as they're stored.
fn loader() -> Loader {
    Loader::new().keep(Keep::FIRST).upright(false)
}

/// What an image is, when it's one that's decoded here.
fn probe(bytes: &[u8], name: &str) -> Option<Info> {
    let info = loader().probe(bytes, name).ok()?;
    let pixels = u64::from(info.shape.width) * u64::from(info.shape.height);
    (pixels <= MAX_PIXELS as u64).then_some(info)
}

/// An image as a PNG of 8 bits a channel; alpha that's opaque everywhere is left out.
fn png(image: pixelsmelt::Image) -> Option<Vec<u8>> {
    let image = image.unpremultiply().decompress();
    let Format::Plain(channels, sample) = image.format() else {
        return None;
    };
    let transparent = image.transparency() != Transparency::Opaque;
    let (w, h) = (image.width(), image.height());
    // The channels to keep of each pixel, and how many there are.
    let (image, stored, kept) = match channels {
        // Two channels are a normal map's stored axes. The third is rebuilt, pointing out of the surface.
        Channels::Rg => {
            let mut image = image.to_rgba8();
            for p in image.data_mut().as_chunks_mut::<4>().0 {
                p[2] = up(p[0], p[1]);
            }
            (image, 4, 3)
        }
        // Light, or signed values, to look at.
        _ if !matches!(sample, Sample::U8 | Sample::U16) => (image.to_rgba8(), 4, if transparent { 4 } else { 3 }),
        _ => {
            let stored = channels.count();
            let kept = stored - usize::from(channels.has_alpha() && !transparent);
            (image.convert(Format::Plain(channels, Sample::U8)).ok()?, stored, kept)
        }
    };
    if stored == kept {
        return crate::png::encode(w, h, kept, image.data());
    }
    let data: Vec<u8> = image
        .data()
        .chunks_exact(stored)
        .flat_map(|p| &p[..kept])
        .copied()
        .collect();
    crate::png::encode(w, h, kept, &data)
}

/// The z of a unit normal whose x and y are these, all three as a normal map stores them.
fn up(x: u8, y: u8) -> u8 {
    let (nx, ny) = (2 * i32::from(x) - 255, 2 * i32::from(y) - 255);
    let zz = (255 * 255 - nx * nx - ny * ny).max(0).cast_unsigned();
    u8::try_from(zz.isqrt().midpoint(255)).unwrap_or(u8::MAX)
}

/// The PNG or JPEG a bitmap wraps (compression 4 or 5), which embeds as it is.
#[cfg(feature = "bmp")]
fn wrapped(b: &[u8]) -> Option<&[u8]> {
    let word = |at: usize| Some(u32::from_le_bytes(*b.get(at..)?.first_chunk()?));
    if !b.starts_with(b"BM") || !(40..64).contains(&word(14)?) || !matches!(word(30)?, 4 | 5) {
        return None;
    }
    let data = b.get(crate::num::usize_of(u64::from(word(10)?))..)?;
    let size = crate::num::usize_of(u64::from(word(34)?));
    Some(if size > 0 {
        data.get(..size).unwrap_or(data)
    } else {
        data
    })
}

#[cfg(test)]
mod tests;
