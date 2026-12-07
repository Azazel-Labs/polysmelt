//! Quantizing and encoding one stream (one accessor's data) for the meshopt extensions, with
//! gltfpack's filters and bit depths: [`Quantization`] holds the bits per kind of data,
//! [`quantize_stream`] makes the bytes a codec takes (filter input, or narrower integers), and
//! [`encode_stream`] encodes them, with the accessor that decodes them and [`StreamStats`].
//!
//! Every step uses integer arithmetic and IEEE single-precision addition, multiplication and
//! division, in a fixed order, with no library math: the same input gives the same bytes on
//! every platform and thread count. [`ENCODER_VERSION`] changes when the bytes do.

use super::{
    ExpMode, Filter, apply_filter, encode_filter_color, encode_filter_exp, encode_filter_oct, encode_filter_quat,
    encode_index_buffer, encode_index_sequence, encode_vertex_buffer_level, unorm,
};
use crate::{Error, ErrorKind, Result};

/// The version of what the encoders write: every quantizer, filter encoder, codec, reorderer
/// and the glTF compressor. Two runs with the same input, options and `ENCODER_VERSION` give
/// the same bytes on any platform and thread count, so it belongs in the key of any cache of
/// encoded output. It changes whenever any of them writes different bytes for the same input,
/// even when the result decodes the same.
pub const ENCODER_VERSION: u32 = 2;

/// Bits of precision per kind of data, for [`quantize_stream`], [`encode_stream`] and
/// [`gltf::CompressOptions::quantize`](crate::gltf::CompressOptions::quantize). 0 keeps that
/// kind as the floats it is (encoded losslessly). Only floats are quantized: integer data stays
/// as it is, except that unsigned short joint indices that all fit a byte become bytes.
///
/// The bits mean what gltfpack's flags mean (the defaults are gltfpack's defaults):
///
/// - `position` (`-vp`), `texcoord` (`-vt`) and `morph`: floats with the `EXPONENTIAL` filter, one
///   more mantissa bit than given (the sign's), with exponents picked by the matching mode. Their
///   accessors stay floats, so no node or texture transform changes, and skinning and morphing
///   work unchanged. [`ExpMode::SharedComponent`] keeps `bits` across each component's whole
///   range from the origin, as integer quantization would; [`ExpMode::Clamped`] for texture
///   coordinates gives 2^bits steps across 0 to 1.
/// - `normal` (`-vn`) and `tangent`: the `OCTAHEDRAL` filter, in bytes up to 8 bits and shorts
///   above. Morph target normal and tangent deltas use the `EXPONENTIAL` filter at one bit more,
///   [`ExpMode::Clamped`].
/// - `color` (`-vc`): the `COLOR` filter with `KHR_meshopt_compression`, otherwise normalized
///   integers with the low bits filled from the high ones; bytes up to 8 bits, shorts above.
///   Colors outside 0 to 1 (HDR) stay floats.
/// - `weights`: normalized bytes up to 8, shorts above, each element's sum kept to the step.
/// - `rotation` (`-ar`): the `QUATERNION` filter. Cubic spline keys stay floats.
/// - `translation` (`-at`) and `scale` (`-as`): the `EXPONENTIAL` filter at the bits given.
///
/// ```
/// use polysmelt::meshopt::Quantization;
///
/// let small = Quantization { position: 12, rotation: 10, translation: 14, scale: 14, ..Quantization::DEFAULT };
/// assert!(small.check().is_ok());
/// assert!(Quantization { normal: 1, ..small }.check().is_err());
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize), serde(default))]
pub struct Quantization {
    /// Vertex positions: 1 to 23 bits.
    pub position: u8,
    /// How position exponents are picked.
    pub position_mode: ExpMode,
    /// Texture coordinates: 1 to 23 bits.
    pub texcoord: u8,
    /// How texture coordinate exponents are picked.
    pub texcoord_mode: ExpMode,
    /// Normals, and morph target normal deltas: 2 to 16 bits.
    pub normal: u8,
    /// Tangents, and morph target tangent deltas: 2 to 16 bits.
    pub tangent: u8,
    /// Vertex colors: 2 to 16 bits.
    pub color: u8,
    /// Joint weights: 1 to 16 bits, stored at 8 bits up to 8 and at 16 above.
    pub weights: u8,
    /// Morph target position deltas: 1 to 23 bits.
    pub morph: u8,
    /// How morph target position delta exponents are picked.
    pub morph_mode: ExpMode,
    /// Rotation keys: 4 to 16 bits.
    pub rotation: u8,
    /// Translation keys: 1 to 24 bits.
    pub translation: u8,
    /// How translation key exponents are picked.
    pub translation_mode: ExpMode,
    /// Scale keys: 1 to 24 bits.
    pub scale: u8,
    /// How scale key exponents are picked.
    pub scale_mode: ExpMode,
}

impl Quantization {
    /// gltfpack's default bits (`-vp 14 -vt 12 -vn 8 -vc 8 -ar 12 -at 16 -as 16`), with its
    /// `-cc` exponent modes.
    pub const DEFAULT: Quantization = Quantization {
        position: 14,
        position_mode: ExpMode::SharedComponent,
        texcoord: 12,
        texcoord_mode: ExpMode::Clamped,
        normal: 8,
        tangent: 8,
        color: 8,
        weights: 8,
        morph: 14,
        morph_mode: ExpMode::SharedComponent,
        rotation: 12,
        translation: 16,
        translation_mode: ExpMode::SharedVector,
        scale: 16,
        scale_mode: ExpMode::SharedVector,
    };

    /// Nothing quantized: every stream encoded losslessly.
    pub const NONE: Quantization = Quantization {
        position: 0,
        texcoord: 0,
        normal: 0,
        tangent: 0,
        color: 0,
        weights: 0,
        morph: 0,
        rotation: 0,
        translation: 0,
        scale: 0,
        ..Quantization::DEFAULT
    };

    /// Whether every depth is 0 or in its range (see each field).
    ///
    /// # Errors
    ///
    /// [`ErrorKind::Invalid`], naming the first depth out of range.
    pub fn check(&self) -> Result<()> {
        let depths = [
            ("position", self.position, 1, 23),
            ("texcoord", self.texcoord, 1, 23),
            ("normal", self.normal, 2, 16),
            ("tangent", self.tangent, 2, 16),
            ("color", self.color, 2, 16),
            ("weights", self.weights, 1, 16),
            ("morph", self.morph, 1, 23),
            ("rotation", self.rotation, 4, 16),
            ("translation", self.translation, 1, 24),
            ("scale", self.scale, 1, 24),
        ];
        for (name, bits, lo, hi) in depths {
            if bits != 0 && !(lo..=hi).contains(&bits) {
                return Err(Error::new(
                    ErrorKind::Invalid,
                    format!("{name} quantization of {bits} bits: it takes 0 (none) or {lo} to {hi}"),
                ));
            }
        }
        Ok(())
    }
}

impl Default for Quantization {
    /// [`Quantization::DEFAULT`].
    fn default() -> Self {
        Quantization::DEFAULT
    }
}

/// What a stream holds, which decides how [`quantize_stream`] treats it.
///
/// Non-exhaustive: kinds may be added.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub enum Semantic {
    /// `POSITION`.
    Position,
    /// `NORMAL`, `VEC3`.
    Normal,
    /// `TANGENT`, `VEC4` with the handedness in w.
    Tangent,
    /// `TEXCOORD_n`.
    TexCoord,
    /// `COLOR_n`, `VEC3` or `VEC4`.
    Color,
    /// `JOINTS_n`: never quantized.
    Joints,
    /// `WEIGHTS_n`, `VEC4`.
    Weights,
    /// A morph target's `POSITION` deltas.
    MorphPosition,
    /// A morph target's `NORMAL` deltas.
    MorphNormal,
    /// A morph target's `TANGENT` deltas (`VEC3`).
    MorphTangent,
    /// Rotation keys (`VEC4` quaternions) of a linear or step sampler.
    Rotation,
    /// Translation keys of a linear or step sampler.
    Translation,
    /// Scale keys of a linear or step sampler.
    Scale,
    /// Triangle list indices (unsigned scalars): the triangle codec.
    Triangles,
    /// Other indices (strips, lines, points): the index sequence codec.
    Indices,
    /// Anything else (key times, matrices, custom attributes, morph weights, cubic spline
    /// keys): encoded losslessly.
    Other,
}

impl Semantic {
    /// Whether the stream is indices, encoded with an index codec.
    #[must_use]
    pub const fn is_index(self) -> bool {
        matches!(self, Semantic::Triangles | Semantic::Indices)
    }
}

/// A glTF accessor component type.
///
/// Non-exhaustive: glTF may add types.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub enum ComponentType {
    /// `BYTE`, 5120.
    I8,
    /// `UNSIGNED_BYTE`, 5121.
    U8,
    /// `SHORT`, 5122.
    I16,
    /// `UNSIGNED_SHORT`, 5123.
    U16,
    /// `UNSIGNED_INT`, 5125.
    U32,
    /// `FLOAT`, 5126.
    F32,
}

impl ComponentType {
    /// Bytes per component.
    #[must_use]
    pub const fn size(self) -> usize {
        match self {
            ComponentType::I8 | ComponentType::U8 => 1,
            ComponentType::I16 | ComponentType::U16 => 2,
            ComponentType::U32 | ComponentType::F32 => 4,
        }
    }

    /// The glTF `componentType` code: 5120 for `BYTE`.
    #[must_use]
    pub const fn code(self) -> u32 {
        match self {
            ComponentType::I8 => 5120,
            ComponentType::U8 => 5121,
            ComponentType::I16 => 5122,
            ComponentType::U16 => 5123,
            ComponentType::U32 => 5125,
            ComponentType::F32 => 5126,
        }
    }

    /// The type of a glTF `componentType` code, if it is one.
    #[must_use]
    pub const fn from_code(code: u64) -> Option<Self> {
        Some(match code {
            5120 => ComponentType::I8,
            5121 => ComponentType::U8,
            5122 => ComponentType::I16,
            5123 => ComponentType::U16,
            5125 => ComponentType::U32,
            5126 => ComponentType::F32,
            _ => return None,
        })
    }
}

/// A stream's elements, tightly packed: `components` values of `component` each, little-endian.
#[derive(Clone, Copy, Debug)]
pub struct Elements<'a> {
    /// The elements' bytes.
    pub data: &'a [u8],
    /// Each value's type.
    pub component: ComponentType,
    /// Whether integer values are normalized (as the accessor says).
    pub normalized: bool,
    /// Values per element: 3 for `VEC3`, 16 for `MAT4`.
    pub components: usize,
}

impl<'a> Elements<'a> {
    /// `data` as elements of `components` values of `component`, not normalized.
    #[must_use]
    pub const fn new(data: &'a [u8], component: ComponentType, components: usize) -> Self {
        Elements {
            data,
            component,
            normalized: false,
            components,
        }
    }

    /// Floats, `components` per element.
    #[must_use]
    pub fn floats(data: &'a [f32], components: usize) -> Self {
        Elements::new(bytemuck::cast_slice(data), ComponentType::F32, components)
    }

    /// These elements, normalized or not.
    #[must_use]
    pub const fn normalized(mut self, normalized: bool) -> Self {
        self.normalized = normalized;
        self
    }

    /// Bytes per element.
    #[must_use]
    pub const fn size(&self) -> usize {
        self.component.size() * self.components
    }

    /// How many elements there are.
    #[must_use]
    pub const fn count(&self) -> usize {
        if self.size() == 0 {
            0
        } else {
            self.data.len() / self.size()
        }
    }
}

/// A stream ready for a codec, from [`quantize_stream`]: the bytes the codec takes and the
/// accessor that reads them once decoded (and unfiltered).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Quantized {
    /// The codec's input: the filter's input when there's a filter, otherwise the elements as
    /// stored, each padded to `stride`.
    pub data: Vec<u8>,
    /// The filter the decoder applies.
    pub filter: Filter,
    /// Bytes per element (the buffer view's `byteStride` when it isn't the accessor's element
    /// size).
    pub stride: usize,
    /// The accessor's component type.
    pub component: ComponentType,
    /// Whether the accessor is normalized.
    pub normalized: bool,
    /// The accessor's components per element.
    pub components: usize,
    /// The bits of precision kept, 0 when nothing was quantized.
    pub bits: u8,
    /// The exponent mode, with the `EXPONENTIAL` filter.
    pub exp_mode: Option<ExpMode>,
}

/// Quantizes `elements`, which hold `semantic`, per `quantization` (see [`Quantization`] for
/// what each kind becomes); `color_filter` allows the `COLOR` filter, which only
/// `KHR_meshopt_compression` has. Unsigned short joint indices that all fit a byte become bytes
/// (unless `quantization` is [`Quantization::NONE`]). Other integer data, data with a non-finite value, kinds with 0 bits
/// and shapes a filter doesn't take (a `VEC2` normal, say) come back as they are: index
/// streams as unsigned shorts or ints, every other stream with its elements padded to a
/// multiple of 4 bytes for the attribute codec.
///
/// ```
/// use polysmelt::meshopt::{Elements, Filter, Quantization, Semantic, quantize_stream};
///
/// let normals = [0.0, 0.0, 1.0, 0.6, 0.8, 0.0];
/// let q = quantize_stream(Elements::floats(&normals, 3), Semantic::Normal, &Quantization::DEFAULT, false);
/// assert_eq!((q.filter, q.stride, q.data.len()), (Filter::Octahedral, 4, 8));
/// ```
///
/// # Panics
///
/// When `quantization` fails [`Quantization::check`], `elements.data` isn't whole elements, or
/// an index stream isn't unsigned scalars.
#[must_use]
pub fn quantize_stream(
    elements: Elements<'_>,
    semantic: Semantic,
    quantization: &Quantization,
    color_filter: bool,
) -> Quantized {
    if let Err(e) = quantization.check() {
        panic!("{e}");
    }
    let size = elements.size();
    assert!(
        size > 0 && elements.data.len().is_multiple_of(size),
        "stream data isn't whole elements"
    );
    if semantic.is_index() {
        return index_stream(elements);
    }
    if elements.component == ComponentType::F32 {
        let floats: Vec<f32> = elements
            .data
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        if floats.iter().all(|v| v.is_finite())
            && let Some(q) = quantize_floats(&floats, elements.components, semantic, quantization, color_filter)
        {
            return q;
        }
    }
    // Joint indices that all fit a byte are stored as bytes (losslessly), as gltfpack does.
    if semantic == Semantic::Joints
        && elements.component == ComponentType::U16
        && !elements.normalized
        && *quantization != Quantization::NONE
    {
        let joints: Vec<u16> = elements
            .data
            .chunks_exact(2)
            .map(|c| u16::from_le_bytes([c[0], c[1]]))
            .collect();
        if let Ok(data) = joints.iter().map(|&j| u8::try_from(j)).collect::<Result<Vec<u8>, _>>() {
            let stride = elements.components.next_multiple_of(4);
            let mut out = Vec::with_capacity(elements.count() * stride);
            for e in data.chunks_exact(elements.components) {
                out.extend_from_slice(e);
                out.resize(out.len() + stride - e.len(), 0);
            }
            return Quantized {
                data: out,
                filter: Filter::None,
                stride,
                component: ComponentType::U8,
                normalized: false,
                components: elements.components,
                bits: 8,
                exp_mode: None,
            };
        }
    }
    let stride = size.next_multiple_of(4);
    let data = if stride == size {
        elements.data.to_vec()
    } else {
        let mut out = Vec::with_capacity(elements.count() * stride);
        for e in elements.data.chunks_exact(size) {
            out.extend_from_slice(e);
            out.resize(out.len() + stride - size, 0);
        }
        out
    };
    Quantized {
        data,
        filter: Filter::None,
        stride,
        component: elements.component,
        normalized: elements.normalized,
        components: elements.components,
        bits: 0,
        exp_mode: None,
    }
}

/// Index elements as unsigned shorts (bytes widened) or ints.
fn index_stream(elements: Elements<'_>) -> Quantized {
    assert!(
        elements.components == 1
            && matches!(
                elements.component,
                ComponentType::U8 | ComponentType::U16 | ComponentType::U32
            ),
        "indices must be unsigned scalars"
    );
    let (data, component) = match elements.component {
        ComponentType::U8 => (
            elements.data.iter().flat_map(|&i| u16::from(i).to_le_bytes()).collect(),
            ComponentType::U16,
        ),
        c => (elements.data.to_vec(), c),
    };
    Quantized {
        data,
        filter: Filter::None,
        stride: component.size(),
        component,
        normalized: false,
        components: 1,
        bits: 0,
        exp_mode: None,
    }
}

fn quantize_floats(f: &[f32], n: usize, semantic: Semantic, q: &Quantization, color_filter: bool) -> Option<Quantized> {
    let exp = |bits: u8, extra: u8, mode: ExpMode| {
        (bits != 0 && n <= 64).then(|| Quantized {
            data: encode_filter_exp(f, n * 4, u32::from(bits + extra), mode),
            filter: Filter::Exponential,
            stride: n * 4,
            component: ComponentType::F32,
            normalized: false,
            components: n,
            bits,
            exp_mode: Some(mode),
        })
    };
    let unit = || f.iter().all(|v| (0.0..=1.0).contains(v));
    let wide = |bits: u8| bits > 8;
    match semantic {
        Semantic::Position => exp(q.position, 1, q.position_mode),
        Semantic::TexCoord => exp(q.texcoord, 1, q.texcoord_mode),
        Semantic::MorphPosition => exp(q.morph, 1, q.morph_mode),
        Semantic::MorphNormal => exp(q.normal, 1, ExpMode::Clamped),
        Semantic::MorphTangent => exp(q.tangent, 1, ExpMode::Clamped),
        Semantic::Translation => exp(q.translation, 0, q.translation_mode),
        Semantic::Scale => exp(q.scale, 0, q.scale_mode),
        Semantic::Normal | Semantic::Tangent => {
            let bits = if semantic == Semantic::Normal {
                q.normal
            } else {
                q.tangent
            };
            let width = if semantic == Semantic::Normal { 3 } else { 4 };
            if bits == 0 || n != width {
                return None;
            }
            let v: Vec<[f32; 4]> = f
                .chunks_exact(n)
                .map(|c| [c[0], c[1], c[2], if n == 4 { c[3] } else { 0.0 }])
                .collect();
            let stride = if wide(bits) { 8 } else { 4 };
            Some(Quantized {
                data: encode_filter_oct(&v, stride, u32::from(bits)),
                filter: Filter::Octahedral,
                stride,
                component: if wide(bits) {
                    ComponentType::I16
                } else {
                    ComponentType::I8
                },
                normalized: true,
                components: n,
                bits,
                exp_mode: None,
            })
        }
        Semantic::Color if q.color != 0 && (n == 3 || n == 4) && unit() => {
            let bits = q.color;
            let rgba: Vec<[f32; 4]> = f
                .chunks_exact(n)
                .map(|c| [c[0], c[1], c[2], if n == 4 { c[3] } else { 1.0 }])
                .collect();
            let stride = if wide(bits) { 8 } else { 4 };
            let (data, filter) = if color_filter {
                (encode_filter_color(&rgba, stride, u32::from(bits)), Filter::Color)
            } else {
                (replicated_colors(&rgba, stride, u32::from(bits)), Filter::None)
            };
            Some(Quantized {
                data,
                filter,
                stride,
                component: if wide(bits) {
                    ComponentType::U16
                } else {
                    ComponentType::U8
                },
                normalized: true,
                components: n,
                bits,
                exp_mode: None,
            })
        }
        Semantic::Weights if q.weights != 0 && n == 4 && unit() => {
            let bits = if wide(q.weights) { 16 } else { 8 };
            Some(Quantized {
                data: weights(f, bits),
                filter: Filter::None,
                stride: 4 * bits as usize / 8,
                component: if bits == 16 {
                    ComponentType::U16
                } else {
                    ComponentType::U8
                },
                normalized: true,
                components: 4,
                bits: bits as u8,
                exp_mode: None,
            })
        }
        Semantic::Rotation if q.rotation != 0 && n == 4 => {
            let v: Vec<[f32; 4]> = f.chunks_exact(4).map(|c| [c[0], c[1], c[2], c[3]]).collect();
            Some(Quantized {
                data: encode_filter_quat(&v, u32::from(q.rotation)),
                filter: Filter::Quaternion,
                stride: 8,
                component: ComponentType::I16,
                normalized: true,
                components: 4,
                bits: q.rotation,
                exp_mode: None,
            })
        }
        _ => None,
    }
}

/// Colors in 0 to 1 as normalized bytes (stride 4) or shorts (stride 8) holding `bits` of
/// precision, the low bits copies of the top one, as gltfpack stores them without the `COLOR`
/// filter.
fn replicated_colors(rgba: &[[f32; 4]], stride: usize, bits: u32) -> Vec<u8> {
    let width = if stride == 4 { 8 } else { 16 };
    let mask = (1 << (width - bits)) - 1;
    let mut out = Vec::with_capacity(rgba.len() * stride);
    for c in rgba {
        for &v in c {
            let q = unorm(v, width);
            let q = (q & !mask) | (mask & -(q >> (width - 1)));
            if stride == 4 {
                out.push(q as u8);
            } else {
                out.extend_from_slice(&(q as u16).to_le_bytes());
            }
        }
    }
    out
}

/// Joint weights in 0 to 1 as normalized integers `bits` wide (8 or 16), each element's
/// largest weight nudged so the element's sum is its float sum to the nearest step (255 for
/// weights that sum to 1). An element split across `WEIGHTS_0` and `WEIGHTS_1` keeps each
/// part's sum, so the whole still sums to 1 within a step or two.
fn weights(f: &[f32], bits: u32) -> Vec<u8> {
    let max = (1 << bits) - 1;
    let mut out = Vec::with_capacity(f.len() * bits as usize / 8);
    for w in f.chunks_exact(4) {
        let mut q = [0, 1, 2, 3].map(|k| unorm(w[k], bits));
        let target = unorm(w[0] + w[1] + w[2] + w[3], bits);
        let sum: i32 = q.iter().sum();
        if sum != target && sum != 0 {
            let mut big = 0;
            for k in 1..4 {
                if q[k] > q[big] {
                    big = k;
                }
            }
            q[big] = (q[big] + target - sum).clamp(0, max);
        }
        for v in q {
            if bits == 8 {
                out.push(v as u8);
            } else {
                out.extend_from_slice(&(v as u16).to_le_bytes());
            }
        }
    }
    out
}

/// How a stream is encoded: the meshopt extensions' `mode`.
///
/// Non-exhaustive: the extensions may add modes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub enum Mode {
    /// `ATTRIBUTES`: the attribute codec.
    Attributes,
    /// `TRIANGLES`: the triangle codec.
    Triangles,
    /// `INDICES`: the index sequence codec.
    Indices,
}

impl Mode {
    /// The mode's name in the glTF extensions: `"ATTRIBUTES"`.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Mode::Attributes => "ATTRIBUTES",
            Mode::Triangles => "TRIANGLES",
            Mode::Indices => "INDICES",
        }
    }
}

impl std::fmt::Display for Mode {
    /// [`Mode::as_str`].
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// What encoding a stream did: sizes before and after, and how.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct StreamStats {
    /// What the stream holds.
    pub semantic: Semantic,
    /// Its elements.
    pub count: usize,
    /// Bytes of its data as given.
    pub bytes_before: usize,
    /// Bytes once quantized: the decoded buffer view's length.
    pub bytes_quantized: usize,
    /// Bytes once encoded.
    pub bytes_after: usize,
    /// Bits of precision kept, 0 when nothing was quantized.
    pub bits: u8,
    /// The filter.
    pub filter: Filter,
    /// The exponent mode, with the `EXPONENTIAL` filter.
    pub exp_mode: Option<ExpMode>,
    /// The codec.
    pub mode: Mode,
}

/// One stream, quantized and encoded by [`encode_stream`]: a meshopt buffer view's data and
/// extension fields, and the accessor that reads it.
#[derive(Clone, Debug, PartialEq)]
pub struct EncodedStream {
    /// The encoded bytes: the extension's buffer data.
    pub data: Vec<u8>,
    /// The extension's `mode`.
    pub mode: Mode,
    /// The extension's `filter`.
    pub filter: Filter,
    /// The extension's `byteStride`: bytes per decoded element.
    pub stride: usize,
    /// The extension's `count`: elements.
    pub count: usize,
    /// The accessor's component type.
    pub component: ComponentType,
    /// Whether the accessor is normalized.
    pub normalized: bool,
    /// The accessor's components per element.
    pub components: usize,
    /// For float streams, each component's least decoded value (what an accessor's `min`
    /// holds); empty otherwise.
    pub min: Vec<f32>,
    /// For float streams, each component's greatest decoded value; empty otherwise.
    pub max: Vec<f32>,
    /// What encoding did.
    pub stats: StreamStats,
}

/// Quantizes `elements` with [`quantize_stream`] and encodes the result: index streams with
/// the triangle codec ([`Semantic::Triangles`] with whole triangles) or the index sequence
/// codec, everything else with the attribute codec at `version` (0 for
/// `EXT_meshopt_compression`, 1 for `KHR_meshopt_compression`, which also allows the `COLOR`
/// filter) and `level` (0 to 3, version 1 only).
///
/// ```
/// use polysmelt::meshopt::{self, Elements, Filter, Mode, Quantization, Semantic, encode_stream};
///
/// let positions = [0.0, 0.0, 0.0, 1.0, 0.5, -2.0, 3.0, 1.0, 0.25];
/// let s = encode_stream(Elements::floats(&positions, 3), Semantic::Position, &Quantization::DEFAULT, 1, 2)?;
/// assert_eq!((s.mode, s.filter, s.stride, s.count), (Mode::Attributes, Filter::Exponential, 12, 3));
/// assert_eq!(s.max, [3.0, 1.0, 0.25]);
///
/// // What a reader does: decode, then undo the filter.
/// let mut decoded = meshopt::decode_vertex_buffer(&s.data, s.count, s.stride)?;
/// meshopt::apply_filter(s.filter, &mut decoded, s.stride)?;
/// assert_eq!(f32::from_le_bytes(decoded[20..24].try_into().unwrap()), -2.0);
/// # Ok::<(), polysmelt::Error>(())
/// ```
///
/// # Errors
///
/// When an index sequence has a jump of 2^30 or more, which the index sequence codec can't
/// hold.
///
/// # Panics
///
/// As [`quantize_stream`].
pub fn encode_stream(
    elements: Elements<'_>,
    semantic: Semantic,
    quantization: &Quantization,
    version: u8,
    level: u8,
) -> Result<EncodedStream> {
    let q = quantize_stream(elements, semantic, quantization, version >= 1);
    let count = q.data.len() / q.stride;
    let (data, mode) = if semantic.is_index() {
        let indices: Vec<u32> = if q.stride == 2 {
            q.data
                .chunks_exact(2)
                .map(|c| u32::from(u16::from_le_bytes([c[0], c[1]])))
                .collect()
        } else {
            q.data
                .chunks_exact(4)
                .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect()
        };
        if semantic == Semantic::Triangles && count.is_multiple_of(3) {
            (encode_index_buffer(&indices), Mode::Triangles)
        } else {
            (encode_index_sequence(&indices)?, Mode::Indices)
        }
    } else {
        (
            encode_vertex_buffer_level(&q.data, q.stride, level, version),
            Mode::Attributes,
        )
    };
    let (min, max) = if q.component == ComponentType::F32 {
        let mut decoded = q.data.clone();
        apply_filter(q.filter, &mut decoded, q.stride)?;
        float_bounds(&decoded, q.components)
    } else {
        (Vec::new(), Vec::new())
    };
    Ok(EncodedStream {
        stats: StreamStats {
            semantic,
            count,
            bytes_before: elements.data.len(),
            bytes_quantized: q.data.len(),
            bytes_after: data.len(),
            bits: q.bits,
            filter: q.filter,
            exp_mode: q.exp_mode,
            mode,
        },
        data,
        mode,
        filter: q.filter,
        stride: q.stride,
        count,
        component: q.component,
        normalized: q.normalized,
        components: q.components,
        min,
        max,
    })
}

/// Each component's least and greatest value in tightly packed float elements.
pub(crate) fn float_bounds(data: &[u8], components: usize) -> (Vec<f32>, Vec<f32>) {
    let mut min = vec![f32::INFINITY; components];
    let mut max = vec![f32::NEG_INFINITY; components];
    for e in data.chunks_exact(components * 4) {
        for (k, c) in e.chunks_exact(4).enumerate() {
            let v = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
            min[k] = min[k].min(v);
            max[k] = max[k].max(v);
        }
    }
    if data.is_empty() {
        (Vec::new(), Vec::new())
    } else {
        (min, max)
    }
}

#[cfg(test)]
#[allow(clippy::cast_precision_loss, reason = "test values are small")]
mod tests {
    use super::*;
    use crate::meshopt::decode_vertex_buffer;
    use crate::test_rng::Pcg32;

    /// `s` decoded and unfiltered, as a reader gets it.
    fn decoded(s: &EncodedStream) -> Vec<u8> {
        let mut d = decode_vertex_buffer(&s.data, s.count, s.stride).unwrap();
        apply_filter(s.filter, &mut d, s.stride).unwrap();
        d
    }

    fn f32s(d: &[u8], stride: usize, n: usize) -> Vec<f32> {
        d.chunks_exact(stride)
            .flat_map(|e| {
                e[..n * 4]
                    .chunks_exact(4)
                    .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            })
            .collect()
    }

    fn random(r: &mut Pcg32, count: usize, scale: f32) -> Vec<f32> {
        (0..count).map(|_| (r.f32() * 2.0 - 1.0) * scale).collect()
    }

    #[test]
    fn positions_keep_their_bits_across_the_range() {
        let mut r = Pcg32::new(5);
        let p = random(&mut r, 3000, 40.0);
        let q = Quantization {
            position: 12,
            ..Quantization::DEFAULT
        };
        let s = encode_stream(Elements::floats(&p, 3), Semantic::Position, &q, 1, 2).unwrap();
        assert_eq!(
            (s.component, s.filter, s.stats.bits),
            (ComponentType::F32, Filter::Exponential, 12)
        );
        let back = f32s(&decoded(&s), 12, 3);
        // SharedComponent: each component's step is its largest magnitude over 2^12.
        for k in 0..3 {
            let range = p.iter().skip(k).step_by(3).fold(0f32, |m, v| m.max(v.abs()));
            let step = range.next_up().max(1e-30) / 4096.0;
            for (a, b) in p.iter().zip(&back).skip(k).step_by(3) {
                assert!((a - b).abs() <= step, "{a} vs {b}");
            }
        }
        let (min, max) = float_bounds(&decoded(&s), 3);
        assert_eq!((s.min.clone(), s.max.clone()), (min, max));
        // Noise at 12 bits a component: about 40% of the floats it came from.
        assert!(s.stats.bytes_after * 10 < s.stats.bytes_before * 6);
    }

    #[test]
    fn texcoords_get_two_to_the_bits_steps_across_zero_to_one() {
        let mut r = Pcg32::new(9);
        let uv: Vec<f32> = (0..2000).map(|_| r.f32()).collect();
        let q = Quantization {
            texcoord: 10,
            ..Quantization::DEFAULT
        };
        let s = encode_stream(Elements::floats(&uv, 2), Semantic::TexCoord, &q, 0, 0).unwrap();
        for (a, b) in uv.iter().zip(f32s(&decoded(&s), 8, 2)) {
            assert!((a - b).abs() <= 0.5 / 1024.0 + 1e-7);
            assert_eq!((b * 1024.0).fract(), 0.0, "{b} isn't on the 1/1024 grid");
        }
    }

    #[test]
    fn normals_and_tangents_go_octahedral() {
        let mut r = Pcg32::new(3);
        let mut n = Vec::new();
        let mut t = Vec::new();
        for _ in 0..500 {
            let v = [r.f32() - 0.5, r.f32() - 0.5, r.f32() - 0.5];
            let l = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
            n.extend(v.map(|c| c / l));
            t.extend(v.map(|c| c / l));
            t.push(if r.f32() < 0.5 { -1.0 } else { 1.0 });
        }
        for (bits, stride, component) in [(8, 4, ComponentType::I8), (12, 8, ComponentType::I16)] {
            let q = Quantization {
                normal: bits,
                tangent: bits,
                ..Quantization::DEFAULT
            };
            let s = encode_stream(Elements::floats(&n, 3), Semantic::Normal, &q, 0, 0).unwrap();
            assert_eq!(
                (s.stride, s.component, s.components, s.normalized),
                (stride, component, 3, true)
            );
            let d = decoded(&s);
            let scale = if stride == 4 { 127.0 } else { 32767.0 };
            let get = |e: &[u8], k: usize| {
                if stride == 4 {
                    f32::from(e[k] as i8) / scale
                } else {
                    f32::from(i16::from_le_bytes([e[2 * k], e[2 * k + 1]])) / scale
                }
            };
            let tol = if bits == 8 { 0.02 } else { 0.002 };
            for (e, v) in d.chunks_exact(stride).zip(n.chunks_exact(3)) {
                for (k, c) in v.iter().enumerate() {
                    assert!((get(e, k) - c).abs() < tol);
                }
            }
            let s = encode_stream(Elements::floats(&t, 4), Semantic::Tangent, &q, 0, 0).unwrap();
            assert_eq!(s.components, 4);
            for (e, v) in decoded(&s).chunks_exact(stride).zip(t.chunks_exact(4)) {
                assert_eq!(get(e, 3), v[3]);
            }
        }
    }

    #[test]
    fn colors_filter_with_khr_and_replicate_bits_without() {
        let c = [1.0, 0.5, 0.0, 1.0, 0.2, 0.4, 0.6, 0.0];
        let q = Quantization {
            color: 6,
            ..Quantization::DEFAULT
        };
        let khr = encode_stream(Elements::floats(&c, 4), Semantic::Color, &q, 1, 2).unwrap();
        assert_eq!((khr.filter, khr.component), (Filter::Color, ComponentType::U8));
        let ext = encode_stream(Elements::floats(&c, 4), Semantic::Color, &q, 0, 2).unwrap();
        assert_eq!(ext.filter, Filter::None);
        let d = decoded(&ext);
        // 6 bits, the low 2 copied from the top: 1.0 stays 255, 0.0 stays 0.
        assert_eq!(&d[..4], &[255, 0x83, 0, 255]);
        for d in [decoded(&khr), d] {
            for (a, b) in d.iter().zip(&c) {
                assert!((f32::from(*a) / 255.0 - b).abs() <= 1.5 / 63.0);
            }
        }
        // HDR colors stay floats.
        let hdr = encode_stream(Elements::floats(&[2.0, 0.5, 0.0], 3), Semantic::Color, &q, 1, 2).unwrap();
        assert_eq!((hdr.component, hdr.filter), (ComponentType::F32, Filter::None));
    }

    #[test]
    fn weights_keep_their_sum() {
        let mut r = Pcg32::new(1);
        let mut w = Vec::new();
        for _ in 0..1000 {
            let v = [r.f32(), r.f32() * 0.5, r.f32() * 0.2, 0.0];
            let s = v[0] + v[1] + v[2];
            w.extend(v.map(|x| x / s));
        }
        let s = encode_stream(Elements::floats(&w, 4), Semantic::Weights, &Quantization::DEFAULT, 0, 0).unwrap();
        assert_eq!((s.component, s.stride, s.normalized), (ComponentType::U8, 4, true));
        for e in decoded(&s).chunks_exact(4) {
            assert_eq!(e.iter().map(|&b| u32::from(b)).sum::<u32>(), 255);
        }
        let q = Quantization {
            weights: 16,
            ..Quantization::DEFAULT
        };
        let s = encode_stream(Elements::floats(&w, 4), Semantic::Weights, &q, 0, 0).unwrap();
        for e in decoded(&s).chunks_exact(8) {
            let sum: u32 = e
                .chunks_exact(2)
                .map(|c| u32::from(u16::from_le_bytes([c[0], c[1]])))
                .sum();
            assert_eq!(sum, 65535);
        }
    }

    #[test]
    fn rotations_and_translations() {
        let mut r = Pcg32::new(8);
        let mut rot = Vec::new();
        for _ in 0..300 {
            let v = [r.f32() - 0.5, r.f32() - 0.5, r.f32() - 0.5, r.f32() - 0.5];
            let l = (v.iter().map(|c| c * c).sum::<f32>()).sqrt();
            rot.extend(v.map(|c| c / l));
        }
        let q = Quantization {
            rotation: 10,
            translation: 14,
            ..Quantization::DEFAULT
        };
        let s = encode_stream(Elements::floats(&rot, 4), Semantic::Rotation, &q, 1, 2).unwrap();
        assert_eq!(
            (s.filter, s.stride, s.component),
            (Filter::Quaternion, 8, ComponentType::I16)
        );
        for (e, v) in decoded(&s).chunks_exact(8).zip(rot.chunks_exact(4)) {
            let d: Vec<f32> = e
                .chunks_exact(2)
                .map(|c| f32::from(i16::from_le_bytes([c[0], c[1]])) / 32767.0)
                .collect();
            let dot: f32 = d.iter().zip(v).map(|(a, b)| a * b).sum();
            assert!(dot.abs() > 0.999, "{dot}");
        }
        let t = random(&mut r, 900, 3.0);
        let s = encode_stream(Elements::floats(&t, 3), Semantic::Translation, &q, 1, 2).unwrap();
        assert_eq!(
            (s.filter, s.stats.exp_mode),
            (Filter::Exponential, Some(ExpMode::SharedVector))
        );
        for (a, b) in t.iter().zip(f32s(&decoded(&s), 12, 3)) {
            assert!((a - b).abs() <= 3.0 / 8192.0);
        }
    }

    #[test]
    fn unquantized_streams_round_trip_exactly() {
        let mut r = Pcg32::new(4);
        let p = random(&mut r, 300, 10.0);
        let s = encode_stream(Elements::floats(&p, 3), Semantic::Position, &Quantization::NONE, 1, 3).unwrap();
        assert_eq!(s.filter, Filter::None);
        assert_eq!(decoded(&s), bytemuck::cast_slice::<f32, u8>(&p));
        // Non-finite values aren't quantized.
        let s = encode_stream(
            Elements::floats(&[f32::NAN, 0.0, 1.0], 3),
            Semantic::Position,
            &Quantization::DEFAULT,
            1,
            2,
        )
        .unwrap();
        assert_eq!(s.filter, Filter::None);
        // VEC3 bytes are padded to 4.
        let s = encode_stream(
            Elements::new(&[1, 2, 3, 4, 5, 6], ComponentType::U8, 3),
            Semantic::Joints,
            &Quantization::DEFAULT,
            0,
            0,
        )
        .unwrap();
        assert_eq!((s.stride, decoded(&s)), (4, vec![1, 2, 3, 0, 4, 5, 6, 0]));
    }

    #[test]
    fn indices_pick_their_codec() {
        let tri: Vec<u8> = [0u16, 1, 2, 2, 1, 3].iter().flat_map(|i| i.to_le_bytes()).collect();
        let s = encode_stream(
            Elements::new(&tri, ComponentType::U16, 1),
            Semantic::Triangles,
            &Quantization::DEFAULT,
            1,
            2,
        )
        .unwrap();
        assert_eq!((s.mode, s.stride, s.count), (Mode::Triangles, 2, 6));
        let s = encode_stream(
            Elements::new(&[0, 1, 2, 3], ComponentType::U8, 1),
            Semantic::Indices,
            &Quantization::DEFAULT,
            1,
            2,
        )
        .unwrap();
        assert_eq!((s.mode, s.component), (Mode::Indices, ComponentType::U16));
        assert_eq!(crate::meshopt::decode_index_sequence(&s.data, 4).unwrap(), [0, 1, 2, 3]);
    }

    #[test]
    fn bad_depths_are_refused() {
        for q in [
            Quantization {
                position: 24,
                ..Quantization::DEFAULT
            },
            Quantization {
                rotation: 3,
                ..Quantization::DEFAULT
            },
            Quantization {
                color: 17,
                ..Quantization::DEFAULT
            },
        ] {
            assert_eq!(q.check().unwrap_err().kind(), ErrorKind::Invalid);
        }
        assert!(Quantization::NONE.check().is_ok());
    }
}
