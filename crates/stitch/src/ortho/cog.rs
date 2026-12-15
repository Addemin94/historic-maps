//! Just enough of a Cloud-Optimized GeoTIFF reader for Lantmäteriet's orthophotos: tiled,
//! 8-bit, DEFLATE (optionally with the horizontal predictor), grey or pixel-interleaved RGB.
//!
//! Only one resolution level of each file is fetched: the coarsest one still at least as
//! fine as the target zoom needs. A COG stores each level's tiles contiguously, so the level
//! is one HTTP range (a "slab") plus the header, which is ~1/4 of the file for a 0.5 m
//! photo rendered to z16 (1 m level) and ~1/16 for z15.

use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use std::{io::Read, path::Path};

/// One resolution level, as needed to decode it from its slab.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Level {
    pub width: u32,
    pub height: u32,
    pub tile_w: u32,
    pub tile_h: u32,
    pub samples: u16,
    pub predictor: u16,
    /// Tile offsets relative to the start of the slab, and their byte counts.
    pub offsets: Vec<u64>,
    pub counts: Vec<u64>,
    /// Absolute byte range of the slab in the file.
    pub slab: (u64, u64),
    /// RT90 of the top-left corner and the pixel size (metres) at this level.
    pub origin: (f64, f64),
    pub pixel: f64,
}

/// The levels of a COG, finest first, parsed from its first bytes.
pub struct Header {
    pub levels: Vec<Level>,
}

/// Parses the IFDs from the start of the file. Fails with `NeedMore(n)` if the IFDs reach
/// beyond `bytes` (fetch at least `n` bytes and try again).
pub fn parse(bytes: &[u8]) -> std::result::Result<Header, ParseError> {
    let le = match bytes.get(..2) {
        Some(b"II") => true,
        Some(b"MM") => false,
        _ => return Err(ParseError::Invalid("not a TIFF".into())),
    };
    let r = Reader { b: bytes, le };
    let magic = r.u16(2)?;
    let big = match magic {
        42 => false,
        43 => true,
        _ => return Err(ParseError::Invalid(format!("TIFF magic {magic}"))),
    };
    let mut next = if big { r.u64(8)? } else { r.u32(4)? as u64 };
    let mut ifds = Vec::new();
    while next != 0 {
        let (tags, after) = r.ifd(next as usize, big)?;
        ifds.push(tags);
        next = after;
        if ifds.len() > 32 {
            return Err(ParseError::Invalid("too many IFDs".into()));
        }
    }
    let first = ifds.first().ok_or(ParseError::Invalid("no IFD".into()))?;
    let scale = first.get(33550).ok_or(ParseError::Invalid("no ModelPixelScale".into()))?;
    let tie = first.get(33922).ok_or(ParseError::Invalid("no ModelTiepoint".into()))?;
    let (sx, tx, ty) = (r.double(scale, 0)?, r.double(tie, 3)?, r.double(tie, 4)?);
    let full_w = r.int(first.get(256).ok_or(ParseError::Invalid("no width".into()))?, 0)? as f64;
    let mut levels = Vec::new();
    for t in &ifds {
        let need = |tag: u16| t.get(tag).ok_or_else(|| ParseError::Invalid(format!("tag {tag} missing")));
        // Skip masks (SubfileType bit 2).
        if t.get(254).map(|v| r.int(v, 0)).transpose()?.unwrap_or(0) & 4 != 0 {
            continue;
        }
        let compression = r.int(need(259)?, 0)?;
        if compression != 8 && compression != 32946 {
            return Err(ParseError::Invalid(format!("compression {compression} (only DEFLATE)")));
        }
        if let Some(bits) = t.get(258)
            && r.int(bits, 0)? != 8
        {
            return Err(ParseError::Invalid("not 8-bit".into()));
        }
        if t.get(284).map(|v| r.int(v, 0)).transpose()?.unwrap_or(1) != 1 {
            return Err(ParseError::Invalid("planar (band-separate) layout".into()));
        }
        let (width, height) = (r.int(need(256)?, 0)? as u32, r.int(need(257)?, 0)? as u32);
        let offsets = r.ints(need(324)?)?;
        let counts = r.ints(need(325)?)?;
        let start = offsets.iter().zip(&counts).filter(|(_, c)| **c > 0).map(|(o, _)| *o).min().unwrap_or(0);
        let end = offsets.iter().zip(&counts).map(|(o, c)| o + c).max().unwrap_or(0);
        levels.push(Level {
            width,
            height,
            tile_w: r.int(need(322)?, 0)? as u32,
            tile_h: r.int(need(323)?, 0)? as u32,
            samples: t.get(277).map(|v| r.int(v, 0)).transpose()?.unwrap_or(1) as u16,
            predictor: t.get(317).map(|v| r.int(v, 0)).transpose()?.unwrap_or(1) as u16,
            offsets: offsets.iter().zip(&counts).map(|(o, c)| if *c > 0 { o - start } else { 0 }).collect(),
            counts,
            slab: (start, end),
            origin: (tx, ty),
            pixel: sx * full_w / width as f64,
        });
    }
    Ok(Header { levels })
}

#[derive(Debug)]
pub enum ParseError {
    NeedMore(usize),
    Invalid(String),
}

impl std::fmt::Display for ParseError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ParseError::NeedMore(n) => write!(f, "header needs {n} bytes"),
            ParseError::Invalid(s) => f.write_str(s),
        }
    }
}

/// A tag's type, count and where its values are (offset into the file).
#[derive(Clone, Copy)]
struct Field {
    typ: u16,
    count: u64,
    at: usize,
}

struct Tags(Vec<(u16, Field)>);

impl Tags {
    fn get(&self, tag: u16) -> Option<Field> {
        self.0.iter().find(|(t, _)| *t == tag).map(|(_, f)| *f)
    }
}

struct Reader<'a> {
    b: &'a [u8],
    le: bool,
}

impl Reader<'_> {
    fn bytes<const N: usize>(&self, at: usize) -> std::result::Result<[u8; N], ParseError> {
        let s = self.b.get(at..at + N).ok_or(ParseError::NeedMore((at + N).max(self.b.len() * 2)))?;
        let mut a: [u8; N] = s.try_into().unwrap();
        if !self.le {
            a.reverse();
        }
        Ok(a)
    }
    fn u16(&self, at: usize) -> std::result::Result<u16, ParseError> {
        Ok(u16::from_le_bytes(self.bytes(at)?))
    }
    fn u32(&self, at: usize) -> std::result::Result<u32, ParseError> {
        Ok(u32::from_le_bytes(self.bytes(at)?))
    }
    fn u64(&self, at: usize) -> std::result::Result<u64, ParseError> {
        Ok(u64::from_le_bytes(self.bytes(at)?))
    }

    fn ifd(&self, at: usize, big: bool) -> std::result::Result<(Tags, u64), ParseError> {
        let (n, mut p, entry) = if big { (self.u64(at)? as usize, at + 8, 20) } else { (self.u16(at)? as usize, at + 2, 12) };
        let mut tags = Vec::with_capacity(n);
        for _ in 0..n {
            let tag = self.u16(p)?;
            let typ = self.u16(p + 2)?;
            let count = if big { self.u64(p + 4)? } else { self.u32(p + 4)? as u64 };
            let size = count * type_size(typ) as u64;
            let inline = if big { 8 } else { 4 };
            let value_at = if big { p + 12 } else { p + 8 };
            let at = if size <= inline { value_at } else if big { self.u64(value_at)? as usize } else { self.u32(value_at)? as usize };
            tags.push((tag, Field { typ, count, at }));
            p += entry;
        }
        let next = if big { self.u64(p)? } else { self.u32(p)? as u64 };
        Ok((Tags(tags), next))
    }

    fn int(&self, f: Field, i: usize) -> std::result::Result<u64, ParseError> {
        let at = f.at + i * type_size(f.typ);
        Ok(match f.typ {
            1 | 7 => *self.b.get(at).ok_or(ParseError::NeedMore(at + 1))? as u64,
            3 => self.u16(at)? as u64,
            4 => self.u32(at)? as u64,
            16 => self.u64(at)?,
            t => return Err(ParseError::Invalid(format!("integer tag of type {t}"))),
        })
    }

    fn ints(&self, f: Field) -> std::result::Result<Vec<u64>, ParseError> {
        // Touch the end first so a short buffer reports the size it needs at once.
        let end = f.at + f.count as usize * type_size(f.typ);
        if end > self.b.len() {
            return Err(ParseError::NeedMore(end));
        }
        (0..f.count as usize).map(|i| self.int(f, i)).collect()
    }

    fn double(&self, f: Field, i: usize) -> std::result::Result<f64, ParseError> {
        if f.typ != 12 {
            return Err(ParseError::Invalid("expected DOUBLE".into()));
        }
        Ok(f64::from_bits(self.u64(f.at + i * 8)?))
    }
}

fn type_size(typ: u16) -> usize {
    match typ {
        1 | 2 | 6 | 7 => 1,
        3 | 8 => 2,
        4 | 9 | 11 | 13 => 4,
        5 | 10 | 12 | 16 | 17 | 18 => 8,
        _ => 1,
    }
}

/// A decoded level: 8-bit samples, `samples` per pixel, row-major.
pub struct Raster {
    pub width: usize,
    pub height: usize,
    pub samples: usize,
    pub px: Vec<u8>,
    pub origin: (f64, f64),
    pub pixel: f64,
}

/// Decodes a whole level from its slab file.
pub fn decode(level: &Level, slab: &Path) -> Result<Raster> {
    let data = std::fs::read(slab).with_context(|| slab.display().to_string())?;
    if (data.len() as u64) < level.slab.1 - level.slab.0 {
        bail!("{}: truncated slab", slab.display());
    }
    let (w, h, s) = (level.width as usize, level.height as usize, level.samples as usize);
    let (tw, th) = (level.tile_w as usize, level.tile_h as usize);
    let across = w.div_ceil(tw);
    let mut px = vec![0u8; w * h * s];
    let mut tile = Vec::with_capacity(tw * th * s);
    for (k, (&off, &count)) in level.offsets.iter().zip(&level.counts).enumerate() {
        if count == 0 {
            continue;
        }
        let (tx, ty) = (k % across, k / across);
        tile.clear();
        flate2::read::ZlibDecoder::new(&data[off as usize..(off + count) as usize]).read_to_end(&mut tile).with_context(|| format!("tile {k}"))?;
        if tile.len() < tw * th * s {
            bail!("tile {k}: {} bytes, expected {}", tile.len(), tw * th * s);
        }
        if level.predictor == 2 {
            for row in tile.chunks_exact_mut(tw * s).take(th) {
                for i in s..tw * s {
                    row[i] = row[i].wrapping_add(row[i - s]);
                }
            }
        }
        for row in 0..th.min(h.saturating_sub(ty * th)) {
            let y = ty * th + row;
            let cols = tw.min(w - tx * tw);
            let dst = (y * w + tx * tw) * s;
            px[dst..dst + cols * s].copy_from_slice(&tile[row * tw * s..(row * tw + cols) * s]);
        }
    }
    Ok(Raster { width: w, height: h, samples: s, px, origin: level.origin, pixel: level.pixel })
}

impl Raster {
    /// Bilinear sample at RT90 (e, n); `None` outside.
    #[inline]
    pub fn sample(&self, e: f64, n: f64, out: &mut [f32; 3]) -> bool {
        let x = (e - self.origin.0) / self.pixel - 0.5;
        let y = (self.origin.1 - n) / self.pixel - 0.5;
        if x < -0.5 || y < -0.5 || x > self.width as f64 - 0.5 || y > self.height as f64 - 0.5 {
            return false;
        }
        let (x, y) = (x.clamp(0.0, (self.width - 1) as f64), y.clamp(0.0, (self.height - 1) as f64));
        let (x0, y0) = (x as usize, y as usize);
        let (x1, y1) = ((x0 + 1).min(self.width - 1), (y0 + 1).min(self.height - 1));
        let (fx, fy) = ((x - x0 as f64) as f32, (y - y0 as f64) as f32);
        let s = self.samples;
        let at = |xx: usize, yy: usize, c: usize| self.px[(yy * self.width + xx) * s + c] as f32;
        for (c, o) in out.iter_mut().enumerate() {
            let cc = c.min(s - 1);
            let top = at(x0, y0, cc) * (1.0 - fx) + at(x1, y0, cc) * fx;
            let bot = at(x0, y1, cc) * (1.0 - fx) + at(x1, y1, cc) * fx;
            *o = top * (1.0 - fy) + bot * fy;
        }
        true
    }
}
