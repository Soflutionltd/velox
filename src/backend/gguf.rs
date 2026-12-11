//! GGUF reader: metadata, tensor directory and quantized blocks, in plain Rust.
//!
//! Every quantized type handled here stores groups of 32 weights, each `scale * code + bias`
//! with codes of 4, 5 or 8 bits. That is also what the MLX matrix kernels read, so a tensor
//! only changes layout: no weight is quantized a second time.

use std::collections::HashMap;
use std::fs::File;
use std::path::{Path, PathBuf};

use anyhow::{anyhow, bail, ensure, Context, Result};
use half::{bf16, f16};
use memmap2::{Advice, Mmap};

/// Weights sharing one scale and one bias.
pub const GROUP: usize = 32;

const MAGIC: &[u8; 4] = b"GGUF";
const DEFAULT_ALIGNMENT: u64 = 32;
/// Values of the IQ4 codes, in code order (ggml `kvalues_iq4nl`).
const IQ4_VALUES: [i8; 16] = [
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
];

#[derive(Debug, Clone, PartialEq)]
pub enum Value {
    Int(i64),
    Float(f64),
    Bool(bool),
    Text(String),
    List(Vec<Value>),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TensorKind {
    F32,
    F16,
    Bf16,
    Q4_1,
    Q8_0,
    Q4K,
    Q5K,
    Iq4Xs,
}

impl TensorKind {
    fn from_id(id: u32) -> Option<Self> {
        Some(match id {
            0 => Self::F32,
            1 => Self::F16,
            3 => Self::Q4_1,
            8 => Self::Q8_0,
            12 => Self::Q4K,
            13 => Self::Q5K,
            23 => Self::Iq4Xs,
            30 => Self::Bf16,
            _ => return None,
        })
    }

    /// `(weights, bytes)` of one block.
    fn block(self) -> (usize, usize) {
        match self {
            Self::F32 => (1, 4),
            Self::F16 | Self::Bf16 => (1, 2),
            Self::Q4_1 => (32, 20),
            Self::Q8_0 => (32, 34),
            Self::Q4K => (256, 144),
            Self::Q5K => (256, 176),
            Self::Iq4Xs => (256, 136),
        }
    }

    /// Bits of the affine codes a quantized type turns into, `None` for plain floats.
    pub fn affine_bits(self) -> Option<usize> {
        match self {
            Self::F32 | Self::F16 | Self::Bf16 => None,
            Self::Q4_1 | Self::Q4K => Some(4),
            Self::Q5K => Some(5),
            // The 16 values of IQ4 are unevenly spaced, so each becomes its own 8-bit code.
            Self::Q8_0 | Self::Iq4Xs => Some(8),
        }
    }

    fn bytes_for(self, weights: usize) -> Result<usize> {
        let (per_block, bytes) = self.block();
        ensure!(
            weights % per_block == 0,
            "{weights} weights do not fill whole {self:?} blocks"
        );
        Ok(weights / per_block * bytes)
    }
}

#[derive(Debug, Clone)]
struct TensorInfo {
    part: usize,
    start: usize,
    /// Row length first, as in the file.
    dims: Vec<usize>,
    kind: TensorKind,
}

/// A GGUF model, with all its parts mapped in memory.
pub struct GgufFile {
    parts: Vec<Mmap>,
    metadata: HashMap<String, Value>,
    tensors: HashMap<String, TensorInfo>,
}

/// Rows of a quantized tensor as MLX reads them: packed codes, scales and biases.
pub struct AffineRows {
    pub bits: usize,
    pub weight: Vec<u32>,
    pub scales: Vec<bf16>,
    pub biases: Vec<bf16>,
}

struct Reader<'a> {
    bytes: &'a [u8],
    at: usize,
}

impl<'a> Reader<'a> {
    fn take(&mut self, len: usize) -> Result<&'a [u8]> {
        let end = self.at.checked_add(len).filter(|&end| end <= self.bytes.len());
        let end = end.ok_or_else(|| anyhow!("the GGUF header is cut short"))?;
        let slice = &self.bytes[self.at..end];
        self.at = end;
        Ok(slice)
    }

    fn array<const N: usize>(&mut self) -> Result<[u8; N]> {
        Ok(self.take(N)?.try_into()?)
    }

    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.array()?))
    }

    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.array()?))
    }

    fn len(&mut self) -> Result<usize> {
        Ok(usize::try_from(self.u64()?)?)
    }

    fn text(&mut self) -> Result<String> {
        let len = self.len()?;
        Ok(String::from_utf8_lossy(self.take(len)?).into_owned())
    }

    fn value(&mut self, type_id: u32) -> Result<Value> {
        Ok(match type_id {
            0 => Value::Int(i64::from(self.array::<1>()?[0])),
            1 => Value::Int(i64::from(i8::from_le_bytes(self.array()?))),
            2 => Value::Int(i64::from(u16::from_le_bytes(self.array()?))),
            3 => Value::Int(i64::from(i16::from_le_bytes(self.array()?))),
            4 => Value::Int(i64::from(self.u32()?)),
            5 => Value::Int(i64::from(i32::from_le_bytes(self.array()?))),
            6 => Value::Float(f64::from(f32::from_le_bytes(self.array()?))),
            7 => Value::Bool(self.array::<1>()?[0] != 0),
            8 => Value::Text(self.text()?),
            9 => {
                let item_type = self.u32()?;
                ensure!(item_type != 9, "nested lists are not valid GGUF metadata");
                let len = self.len()?;
                // Each item takes at least one byte: a longer list is a damaged header.
                ensure!(len <= self.bytes.len() - self.at, "the GGUF header is cut short");
                Value::List((0..len).map(|_| self.value(item_type)).collect::<Result<_>>()?)
            }
            10 | 11 => Value::Int(i64::from_le_bytes(self.array()?)),
            12 => Value::Float(f64::from_le_bytes(self.array()?)),
            other => bail!("unknown GGUF metadata type {other}"),
        })
    }
}

/// The files of a model split as `name-00001-of-0000N.gguf`, or the file alone.
pub fn part_paths(first: &Path) -> Result<Vec<PathBuf>> {
    let name = first
        .file_name()
        .and_then(|name| name.to_str())
        .ok_or_else(|| anyhow!("invalid GGUF file name {first:?}"))?;
    let split = name.strip_suffix(".gguf").and_then(|stem| {
        let (stem, count) = stem.rsplit_once("-of-")?;
        let (stem, index) = stem.rsplit_once('-')?;
        let digits = |text: &str| text.len() == 5 && text.bytes().all(|b| b.is_ascii_digit());
        (digits(count) && digits(index)).then_some((stem, count))
    });
    let Some((stem, count)) = split else {
        return Ok(vec![first.to_path_buf()]);
    };
    (1..=count.parse::<usize>()?)
        .map(|index| {
            let part = first.with_file_name(format!("{stem}-{index:05}-of-{count}.gguf"));
            ensure!(part.is_file(), "missing part of the model: {part:?}");
            Ok(part)
        })
        .collect()
}

impl GgufFile {
    /// Open a model from its only file or any of its parts.
    pub fn open(path: &Path) -> Result<Self> {
        let mut file = Self {
            parts: Vec::new(),
            metadata: HashMap::new(),
            tensors: HashMap::new(),
        };
        for part in part_paths(path)? {
            let handle = File::open(&part).with_context(|| format!("open {part:?}"))?;
            // SAFETY: the mapping is read-only; model files are not edited while in use.
            let map = unsafe { Mmap::map(&handle) }.with_context(|| format!("map {part:?}"))?;
            file.read_header(&map).with_context(|| format!("read {part:?}"))?;
            // The weights are read once from start to end: large reads ahead keep the disk at
            // full speed instead of one page fault at a time.
            map.advise(Advice::Sequential).with_context(|| format!("map {part:?}"))?;
            map.advise(Advice::WillNeed).with_context(|| format!("map {part:?}"))?;
            file.parts.push(map);
        }
        Ok(file)
    }

    fn read_header(&mut self, bytes: &[u8]) -> Result<()> {
        let mut reader = Reader { bytes, at: 0 };
        ensure!(reader.take(4)? == MAGIC, "not a GGUF file");
        let version = reader.u32()?;
        ensure!(matches!(version, 2 | 3), "unsupported GGUF version {version}");
        let (tensor_count, value_count) = (reader.len()?, reader.len()?);
        for _ in 0..value_count {
            let key = reader.text()?;
            let type_id = reader.u32()?;
            let value = reader.value(type_id)?;
            // Later parts repeat only the `split.*` keys: the first part wins.
            self.metadata.entry(key).or_insert(value);
        }
        let mut infos = Vec::new();
        for _ in 0..tensor_count {
            let name = reader.text()?;
            let dims = (0..reader.u32()?)
                .map(|_| reader.len())
                .collect::<Result<Vec<_>>>()?;
            let type_id = reader.u32()?;
            let offset = reader.len()?;
            let kind = TensorKind::from_id(type_id).ok_or_else(|| {
                anyhow!("`{name}` uses GGUF compression type {type_id}, which Velox cannot read yet")
            })?;
            infos.push((name, dims, kind, offset));
        }
        let alignment = match self.metadata.get("general.alignment") {
            Some(Value::Int(value)) if *value > 0 => *value as u64,
            _ => DEFAULT_ALIGNMENT,
        };
        let data_start = usize::try_from((reader.at as u64).next_multiple_of(alignment))?;
        for (name, dims, kind, offset) in infos {
            let weights = dims
                .iter()
                .try_fold(1usize, |total, &dim| total.checked_mul(dim))
                .ok_or_else(|| anyhow!("invalid size of `{name}`"))?;
            let row = dims.first().copied().unwrap_or(1);
            ensure!(
                row > 0 && row % kind.block().0 == 0,
                "`{name}` has rows of {row} weights, not a multiple of its block"
            );
            let start = data_start
                .checked_add(offset)
                .ok_or_else(|| anyhow!("invalid offset of `{name}`"))?;
            let end = start.checked_add(kind.bytes_for(weights)?);
            ensure!(
                end.is_some_and(|end| end <= bytes.len()),
                "`{name}` ends after the file: the download is incomplete"
            );
            self.tensors.insert(
                name,
                TensorInfo { part: self.parts.len(), start, dims, kind },
            );
        }
        Ok(())
    }

    pub fn value(&self, key: &str) -> Result<&Value> {
        self.metadata
            .get(key)
            .ok_or_else(|| anyhow!("missing GGUF metadata `{key}`"))
    }

    pub fn text(&self, key: &str) -> Result<&str> {
        match self.value(key)? {
            Value::Text(text) => Ok(text),
            other => bail!("GGUF metadata `{key}` is not a text: {other:?}"),
        }
    }

    pub fn int(&self, key: &str) -> Result<i64> {
        match self.value(key)? {
            Value::Int(value) => Ok(*value),
            other => bail!("GGUF metadata `{key}` is not an integer: {other:?}"),
        }
    }

    pub fn size(&self, key: &str) -> Result<usize> {
        usize::try_from(self.int(key)?).with_context(|| format!("GGUF metadata `{key}`"))
    }

    pub fn float(&self, key: &str) -> Result<f64> {
        match self.value(key)? {
            Value::Float(value) => Ok(*value),
            other => bail!("GGUF metadata `{key}` is not a number: {other:?}"),
        }
    }

    pub fn list(&self, key: &str) -> Result<&[Value]> {
        match self.value(key)? {
            Value::List(values) => Ok(values),
            other => bail!("GGUF metadata `{key}` is not a list: {other:?}"),
        }
    }

    pub fn ints(&self, key: &str) -> Result<Vec<i64>> {
        self.list(key)?
            .iter()
            .map(|value| match value {
                Value::Int(value) => Ok(*value),
                Value::Bool(value) => Ok(i64::from(*value)),
                other => bail!("GGUF metadata `{key}` holds {other:?}, not an integer"),
            })
            .collect()
    }

    pub fn tensor(&self, name: &str) -> Result<Tensor<'_>> {
        let info = self
            .tensors
            .get(name)
            .ok_or_else(|| anyhow!("missing GGUF tensor `{name}`"))?;
        let weights: usize = info.dims.iter().product();
        let len = info.kind.bytes_for(weights)?;
        Ok(Tensor {
            bytes: &self.parts[info.part][info.start..info.start + len],
            row_len: info.dims.first().copied().unwrap_or(1),
            rows: info.dims.iter().skip(1).product(),
            kind: info.kind,
        })
    }

    pub fn has_tensor(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }

    /// Ask macOS to read a tensor ahead, in memory it can take back at any time.
    pub fn read_ahead(&self, name: &str) -> Result<()> {
        let info = self
            .tensors
            .get(name)
            .ok_or_else(|| anyhow!("missing GGUF tensor `{name}`"))?;
        let len = info.kind.bytes_for(info.dims.iter().product())?;
        self.parts[info.part]
            .advise_range(Advice::WillNeed, info.start, len)
            .with_context(|| format!("read `{name}` ahead"))
    }
}

/// One tensor, seen as rows of `row_len` weights.
#[derive(Clone, Copy)]
pub struct Tensor<'a> {
    bytes: &'a [u8],
    pub row_len: usize,
    pub rows: usize,
    pub kind: TensorKind,
}

impl<'a> Tensor<'a> {
    fn row(&self, row: usize) -> &'a [u8] {
        let len = self.bytes.len() / self.rows;
        &self.bytes[row * len..(row + 1) * len]
    }

    /// The chosen rows as floats.
    pub fn floats(&self, rows: impl IntoIterator<Item = usize>) -> Result<Vec<f32>> {
        let mut out = Vec::new();
        for row in rows {
            let bytes = self.row(row);
            let pairs = || bytes.chunks_exact(2).map(|b| [b[0], b[1]]);
            match self.kind {
                TensorKind::F32 => out.extend(
                    bytes
                        .chunks_exact(4)
                        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])),
                ),
                TensorKind::F16 => {
                    out.extend(pairs().map(|b| f16::from_le_bytes(b).to_f32()));
                }
                TensorKind::Bf16 => {
                    out.extend(pairs().map(|b| bf16::from_le_bytes(b).to_f32()));
                }
                _ => {
                    for group in 0..self.row_len / GROUP {
                        let (codes, scale, bias) = read_group(self.kind, bytes, group);
                        out.extend(codes.map(|code| scale * f32::from(code) + bias));
                    }
                }
            }
        }
        Ok(out)
    }

    /// The chosen rows of a quantized tensor in the MLX layout. `groups` lists, in order, the
    /// groups of [`GROUP`] columns to keep in each row.
    pub fn affine(&self, rows: &[usize], groups: &[usize]) -> Result<AffineRows> {
        let bits = self
            .kind
            .affine_bits()
            .ok_or_else(|| anyhow!("{:?} is not a quantized type", self.kind))?;
        ensure!(
            rows.iter().all(|&row| row < self.rows)
                && groups.iter().all(|&group| group < self.row_len / GROUP),
            "rows or columns outside of the tensor"
        );
        let total = rows.len() * groups.len();
        let mut out = AffineRows {
            bits,
            weight: vec![0; total * bits],
            scales: vec![bf16::ZERO; total],
            biases: vec![bf16::ZERO; total],
        };
        if total == 0 {
            return Ok(out);
        }
        let threads = std::thread::available_parallelism().map_or(1, usize::from);
        let rows_per_thread = rows.len().div_ceil(threads);
        let groups_per_thread = rows_per_thread * groups.len();
        std::thread::scope(|scope| {
            let parts = rows
                .chunks(rows_per_thread)
                .zip(out.weight.chunks_mut(groups_per_thread * bits))
                .zip(out.scales.chunks_mut(groups_per_thread))
                .zip(out.biases.chunks_mut(groups_per_thread));
            for (((rows, weight), scales), biases) in parts {
                // One copy of the loop per type: the compiler then turns it into SIMD code.
                let run = match self.kind {
                    TensorKind::Q8_0 => convert::<{ TensorKind::Q8_0 as u8 }>,
                    TensorKind::Q4_1 => convert::<{ TensorKind::Q4_1 as u8 }>,
                    TensorKind::Q4K => convert::<{ TensorKind::Q4K as u8 }>,
                    TensorKind::Q5K => convert::<{ TensorKind::Q5K as u8 }>,
                    _ => convert::<{ TensorKind::Iq4Xs as u8 }>,
                };
                scope.spawn(move || run(self, rows, groups, weight, scales, biases));
            }
        });
        Ok(out)
    }
}

/// Convert `rows` of a tensor of type `KIND`, see [`Tensor::affine`].
fn convert<const KIND: u8>(
    tensor: &Tensor,
    rows: &[usize],
    groups: &[usize],
    weight: &mut [u32],
    scales: &mut [bf16],
    biases: &mut [bf16],
) {
    let (kind, bits) = match KIND {
        kind if kind == TensorKind::Q8_0 as u8 => (TensorKind::Q8_0, 8),
        kind if kind == TensorKind::Q4_1 as u8 => (TensorKind::Q4_1, 4),
        kind if kind == TensorKind::Q4K as u8 => (TensorKind::Q4K, 4),
        kind if kind == TensorKind::Q5K as u8 => (TensorKind::Q5K, 5),
        _ => (TensorKind::Iq4Xs, 8),
    };
    let mut slots = weight
        .chunks_exact_mut(bits)
        .zip(scales.iter_mut().zip(biases.iter_mut()));
    for &row in rows {
        let bytes = tensor.row(row);
        for (&group, (words, (scale_out, bias_out))) in groups.iter().zip(&mut slots) {
            let (codes, scale, bias) = read_group(kind, bytes, group);
            pack(&codes, bits, words);
            *scale_out = bf16::from_f32(scale);
            *bias_out = bf16::from_f32(bias);
        }
    }
}

/// Codes packed from the lowest bit of the first word, as MLX stores them.
#[inline(always)]
fn pack(codes: &[u8; GROUP], bits: usize, words: &mut [u32]) {
    match bits {
        8 => {
            for (word, four) in words.iter_mut().zip(codes.chunks_exact(4)) {
                *word = u32::from_le_bytes([four[0], four[1], four[2], four[3]]);
            }
        }
        4 => {
            let mut bytes = [0u8; GROUP / 2];
            for (byte, pair) in bytes.iter_mut().zip(codes.chunks_exact(2)) {
                *byte = pair[0] | pair[1] << 4;
            }
            for (word, four) in words.iter_mut().zip(bytes.chunks_exact(4)) {
                *word = u32::from_le_bytes([four[0], four[1], four[2], four[3]]);
            }
        }
        _ => {
            // The whole group fits in 160 bits: 5-bit codes are the only ones left.
            let half = |codes: &[u8]| {
                codes
                    .iter()
                    .rev()
                    .fold(0u128, |packed, &code| packed << bits | u128::from(code))
            };
            let (low, high) = (half(&codes[..GROUP / 2]), half(&codes[GROUP / 2..]));
            let seam = GROUP / 2 * bits;
            let first = low | high << seam;
            let second = high >> (128 - seam);
            for (at, word) in words.iter_mut().enumerate() {
                *word = if at < 4 {
                    (first >> (32 * at)) as u32
                } else {
                    (second >> (32 * (at - 4))) as u32
                };
            }
        }
    }
}

fn half_at(bytes: &[u8], at: usize) -> f32 {
    f16::from_le_bytes([bytes[at], bytes[at + 1]]).to_f32()
}

/// 6-bit `(scale, min)` of sub-block `index` of a K-quant (ggml `get_scale_min_k4`).
fn k_scale_min(packed: &[u8], index: usize) -> (u8, u8) {
    if index < 4 {
        return (packed[index] & 63, packed[index + 4] & 63);
    }
    (
        (packed[index + 4] & 15) | ((packed[index - 4] >> 6) << 4),
        (packed[index + 4] >> 4) | ((packed[index] >> 6) << 4),
    )
}

/// `(codes, scale, bias)` of one group of 32 weights in a row of `kind` blocks.
#[inline(always)]
fn read_group(kind: TensorKind, row: &[u8], group: usize) -> ([u8; GROUP], f32, f32) {
    let (weights, size) = kind.block();
    let groups_per_block = weights / GROUP;
    let block = &row[group / groups_per_block * size..][..size];
    let index = group % groups_per_block;
    let nibble = |byte: u8, high: bool| if high { byte >> 4 } else { byte & 15 };
    let mut codes = [0u8; GROUP];
    match kind {
        TensorKind::Q8_0 => {
            let scale = half_at(block, 0);
            for (code, &byte) in codes.iter_mut().zip(&block[2..]) {
                *code = byte ^ 0x80;
            }
            (codes, scale, -128.0 * scale)
        }
        TensorKind::Q4_1 => {
            for (at, code) in codes.iter_mut().enumerate() {
                *code = nibble(block[4 + at % 16], at >= 16);
            }
            (codes, half_at(block, 0), half_at(block, 2))
        }
        TensorKind::Q4K | TensorKind::Q5K => {
            let (scale, min) = k_scale_min(&block[4..16], index);
            let five_bits = kind == TensorKind::Q5K;
            let low_start = if five_bits { 48 } else { 16 };
            let low = &block[low_start + index / 2 * 32..][..32];
            for (at, code) in codes.iter_mut().enumerate() {
                *code = nibble(low[at], index % 2 == 1);
                if five_bits {
                    *code |= (block[16 + at] >> index & 1) << 4;
                }
            }
            (
                codes,
                half_at(block, 0) * f32::from(scale),
                -half_at(block, 2) * f32::from(min),
            )
        }
        TensorKind::Iq4Xs => {
            let high = u16::from_le_bytes([block[2], block[3]]);
            let low = nibble(block[4 + index / 2], index % 2 == 1);
            let level = i32::from(low) | i32::from(high >> (2 * index) & 3) << 4;
            let scale = half_at(block, 0) * (level - 32) as f32;
            let data = &block[8 + index * 16..][..16];
            for (at, code) in codes.iter_mut().enumerate() {
                let value = IQ4_VALUES[usize::from(nibble(data[at % 16], at >= 16))];
                *code = value as u8 ^ 0x80;
            }
            (codes, scale, -128.0 * scale)
        }
        TensorKind::F32 | TensorKind::F16 | TensorKind::Bf16 => (codes, 0.0, 0.0),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn unpack(words: &[u32], bits: usize) -> Vec<u8> {
        (0..words.len() * 32 / bits)
            .map(|at| {
                (0..bits).fold(0u8, |code, bit| {
                    let place = at * bits + bit;
                    code | ((words[place / 32] >> (place % 32) & 1) as u8) << bit
                })
            })
            .collect()
    }

    fn half(value: f32) -> [u8; 2] {
        f16::from_f32(value).to_le_bytes()
    }

    fn affine_values(kind: TensorKind, bytes: &[u8], row_len: usize) -> Vec<f32> {
        let tensor = Tensor { bytes, row_len, rows: 1, kind };
        let groups: Vec<usize> = (0..row_len / GROUP).collect();
        let rows = tensor.affine(&[0], &groups).unwrap();
        let packed: Vec<f32> = unpack(&rows.weight, rows.bits)
            .iter()
            .enumerate()
            .map(|(at, &code)| {
                rows.scales[at / GROUP].to_f32() * f32::from(code)
                    + rows.biases[at / GROUP].to_f32()
            })
            .collect();
        assert_eq!(packed, tensor.floats([0]).unwrap());
        packed
    }

    #[test]
    fn q8_0_keeps_every_signed_code() {
        let mut block = half(0.5).to_vec();
        block.extend((0..32).map(|at| (at * 8 - 128) as i8 as u8));
        let expected: Vec<f32> = (0..32).map(|at| 0.5 * (at * 8 - 128) as f32).collect();
        assert_eq!(affine_values(TensorKind::Q8_0, &block, 32), expected);
    }

    #[test]
    fn q4_1_reads_low_nibbles_before_high_ones() {
        let mut block = [half(0.25), half(-1.0)].concat();
        block.extend((0..16u8).map(|at| at | (15 - at) << 4));
        let expected: Vec<f32> = (0..16)
            .chain((0..16).rev())
            .map(|code| 0.25 * code as f32 - 1.0)
            .collect();
        assert_eq!(affine_values(TensorKind::Q4_1, &block, 32), expected);
    }

    /// Scales `1..=8` with 6-bit high parts, as ggml packs them.
    fn k_header(scales: [u8; 8], mins: [u8; 8]) -> Vec<u8> {
        let mut packed = [half(1.0), half(2.0)].concat();
        packed.extend((0..4).map(|at| scales[at] | (scales[at + 4] >> 4) << 6));
        packed.extend((0..4).map(|at| mins[at] | (mins[at + 4] >> 4) << 6));
        packed.extend((0..4).map(|at| (scales[at + 4] & 15) | (mins[at + 4] & 15) << 4));
        packed
    }

    const SCALES: [u8; 8] = [1, 2, 4, 8, 16, 32, 48, 1];
    const MINS: [u8; 8] = [0, 1, 2, 4, 8, 16, 32, 48];

    #[test]
    fn k_quants_split_their_scales_and_high_bits() {
        let code = |at: usize, limit: usize| (at * 7 + at / 32) % limit;
        for (kind, limit) in [(TensorKind::Q4K, 16), (TensorKind::Q5K, 32)] {
            let mut block = k_header(SCALES, MINS);
            if kind == TensorKind::Q5K {
                block.extend((0..32).map(|at| {
                    (0..8).fold(0u8, |bits, sub| {
                        bits | ((code(sub * 32 + at, limit) >> 4) as u8) << sub
                    })
                }));
            }
            for pair in 0..4 {
                block.extend((0..32).map(|at| {
                    let low = code(pair * 64 + at, limit) & 15;
                    let high = code(pair * 64 + 32 + at, limit) & 15;
                    (low | high << 4) as u8
                }));
            }
            assert_eq!(block.len(), kind.block().1);
            let expected: Vec<f32> = (0..256)
                .map(|at| {
                    f32::from(SCALES[at / 32]) * code(at, limit) as f32
                        - 2.0 * f32::from(MINS[at / 32])
                })
                .collect();
            assert_eq!(affine_values(kind, &block, 256), expected);
        }
    }

    #[test]
    fn iq4_xs_maps_its_codes_and_signed_scales() {
        let levels = [33u16, 31, 34, 0, 48, 16, 63 - 15, 32];
        let high = levels
            .iter()
            .enumerate()
            .fold(0u16, |bits, (at, level)| bits | (level >> 4) << (2 * at));
        let mut block = [half(0.5), high.to_le_bytes()].concat();
        block.extend(levels.chunks(2).map(|pair| ((pair[0] & 15) | (pair[1] & 15) << 4) as u8));
        block.extend((0..128).map(|at| (at % 16 | (15 - at % 16) << 4) as u8));
        let expected: Vec<f32> = (0..256)
            .map(|at| {
                let place = at % 32;
                let code = if place < 16 { place } else { 31 - place };
                0.5 * (f32::from(levels[at / 32]) - 32.0) * f32::from(IQ4_VALUES[code])
            })
            .collect();
        assert_eq!(affine_values(TensorKind::Iq4Xs, &block, 256), expected);
    }

    #[test]
    fn rows_and_column_groups_can_be_reordered() {
        let mut bytes = Vec::new();
        for block in 0..4u8 {
            bytes.extend(half(1.0));
            bytes.extend([block; 32]);
        }
        let tensor = Tensor { bytes: &bytes, row_len: 64, rows: 2, kind: TensorKind::Q8_0 };
        let rows = tensor.affine(&[1, 0], &[1]).unwrap();
        let codes = unpack(&rows.weight, 8);
        assert_eq!((codes.len(), codes[0], codes[32]), (64, 3 | 0x80, 1 | 0x80));
        assert!(tensor.affine(&[2], &[0]).is_err());
    }

    #[test]
    fn a_cut_header_is_an_error() {
        let mut file = GgufFile {
            parts: Vec::new(),
            metadata: HashMap::new(),
            tensors: HashMap::new(),
        };
        let mut bytes = MAGIC.to_vec();
        bytes.extend(3u32.to_le_bytes());
        bytes.extend(1u64.to_le_bytes());
        bytes.extend(u64::MAX.to_le_bytes());
        assert!(file.read_header(&bytes).is_err());
        assert!(file.read_header(b"PK\x03\x04").is_err());
    }

    #[test]
    fn split_models_need_every_part() {
        let whole = Path::new("/nowhere/model-Q4.gguf");
        assert_eq!(part_paths(whole).unwrap(), [whole]);
        assert!(part_paths(Path::new("/nowhere/model-00001-of-00002.gguf")).is_err());
    }
}
