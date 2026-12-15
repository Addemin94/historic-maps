//! A PMTiles v3 writer (https://github.com/protomaps/PMTiles/blob/main/spec/v3/spec.md):
//! one file holding a whole tile pyramid, read over HTTP by byte ranges. Tiles are spooled
//! to a temporary file as they come and laid out in tile-id (Hilbert) order at the end, so
//! the archive is "clustered". Directories and metadata are gzipped (what every reader
//! expects); leaf directories are used once the root would outgrow the first 16 KiB.

use anyhow::{Context, Result, bail};
use std::{
    fs::File,
    io::{BufWriter, Read, Seek, SeekFrom, Write},
    path::{Path, PathBuf},
};

const HEADER: usize = 127;
/// Header plus root directory must fit in the first 16 KiB, which readers fetch first.
const FIRST_FETCH: usize = 16_384;
/// Tile compression: none (WebP already is); directories and metadata: gzip.
const COMPRESSION_NONE: u8 = 1;
const COMPRESSION_GZIP: u8 = 2;
pub const TILE_WEBP: u8 = 4;

pub struct Writer {
    spool: BufWriter<File>,
    spool_path: PathBuf,
    spooled: u64,
    /// (tile id, offset in the spool, length).
    entries: Vec<(u64, u64, u32)>,
}

/// What goes into the header besides the directories.
pub struct Info {
    pub min_zoom: u8,
    pub max_zoom: u8,
    /// West, south, east, north.
    pub bounds: [f64; 4],
    pub tile_type: u8,
    /// JSON metadata (name, attribution, ...).
    pub metadata: serde_json::Value,
}

impl Writer {
    pub fn new(spool_path: PathBuf) -> Result<Self> {
        let spool = BufWriter::new(File::create(&spool_path).with_context(|| spool_path.display().to_string())?);
        Ok(Self { spool, spool_path, spooled: 0, entries: Vec::new() })
    }

    pub fn add(&mut self, z: u8, x: u32, y: u32, data: &[u8]) -> Result<()> {
        self.spool.write_all(data)?;
        self.entries.push((tile_id(z, x, y), self.spooled, data.len() as u32));
        self.spooled += data.len() as u64;
        Ok(())
    }

    pub fn tiles(&self) -> usize {
        self.entries.len()
    }

    /// Writes the archive to `path` and removes the spool; returns its size.
    pub fn finish(mut self, path: &Path, info: &Info) -> Result<u64> {
        self.spool.flush()?;
        let mut spool = File::open(&self.spool_path)?;
        let mut entries = std::mem::take(&mut self.entries);
        entries.sort_by_key(|e| e.0);
        if entries.windows(2).any(|w| w[0].0 == w[1].0) {
            bail!("duplicate tile");
        }
        // Final layout of the tile data: in id order, back to back.
        let mut dir = Vec::with_capacity(entries.len());
        let mut at = 0u64;
        for &(id, _, len) in &entries {
            dir.push(Entry { id, offset: at, length: len, run: 1 });
            at += u64::from(len);
        }
        let tile_bytes = at;
        let metadata = gzip(&serde_json::to_vec(&info.metadata)?);
        let (root, leaves) = directories(&dir);

        let root_at = HEADER as u64;
        let meta_at = root_at + root.len() as u64;
        let leaves_at = meta_at + metadata.len() as u64;
        let data_at = leaves_at + leaves.len() as u64;
        let mut h = Vec::with_capacity(HEADER);
        h.extend_from_slice(b"PMTiles");
        h.push(3);
        for v in [root_at, root.len() as u64, meta_at, metadata.len() as u64, leaves_at, leaves.len() as u64, data_at, tile_bytes] {
            h.extend_from_slice(&v.to_le_bytes());
        }
        let n = dir.len() as u64;
        for v in [n, n, n] {
            // addressed tiles, tile entries, tile contents
            h.extend_from_slice(&v.to_le_bytes());
        }
        h.extend_from_slice(&[1, COMPRESSION_GZIP, COMPRESSION_NONE, info.tile_type, info.min_zoom, info.max_zoom]);
        let e7 = |v: f64| ((v * 1e7).round() as i32).to_le_bytes();
        for v in info.bounds {
            h.extend_from_slice(&e7(v));
        }
        h.push(info.min_zoom.max(info.max_zoom.saturating_sub(4)));
        h.extend_from_slice(&e7((info.bounds[0] + info.bounds[2]) / 2.0));
        h.extend_from_slice(&e7((info.bounds[1] + info.bounds[3]) / 2.0));
        assert_eq!(h.len(), HEADER);

        let tmp = path.with_extension("pmtiles.tmp");
        let mut out = BufWriter::new(File::create(&tmp)?);
        out.write_all(&h)?;
        out.write_all(&root)?;
        out.write_all(&metadata)?;
        out.write_all(&leaves)?;
        let mut buf = Vec::new();
        for &(_, offset, len) in &entries {
            buf.resize(len as usize, 0);
            spool.seek(SeekFrom::Start(offset))?;
            spool.read_exact(&mut buf)?;
            out.write_all(&buf)?;
        }
        out.flush()?;
        drop(out);
        std::fs::rename(&tmp, path)?;
        drop(spool);
        std::fs::remove_file(&self.spool_path)?;
        Ok(data_at + tile_bytes)
    }
}

struct Entry {
    id: u64,
    offset: u64,
    length: u32,
    /// 0 marks a pointer to a leaf directory.
    run: u32,
}

/// Root and leaf directories (leaves concatenated); the root fits the first fetch.
fn directories(entries: &[Entry]) -> (Vec<u8>, Vec<u8>) {
    let root = serialize(entries);
    if root.len() + HEADER <= FIRST_FETCH {
        return (root, Vec::new());
    }
    let mut per_leaf = 4096;
    loop {
        let mut leaves = Vec::new();
        let mut pointers = Vec::new();
        for chunk in entries.chunks(per_leaf) {
            let leaf = serialize(chunk);
            pointers.push(Entry { id: chunk[0].id, offset: leaves.len() as u64, length: leaf.len() as u32, run: 0 });
            leaves.extend_from_slice(&leaf);
        }
        let root = serialize(&pointers);
        if root.len() + HEADER <= FIRST_FETCH {
            return (root, leaves);
        }
        per_leaf *= 2;
    }
}

fn gzip(b: &[u8]) -> Vec<u8> {
    let mut e = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::default());
    e.write_all(b).expect("in-memory write");
    e.finish().expect("in-memory write")
}

/// A gzipped directory.
fn serialize(entries: &[Entry]) -> Vec<u8> {
    gzip(&serialize_raw(entries))
}

fn serialize_raw(entries: &[Entry]) -> Vec<u8> {
    let mut b = Vec::new();
    varint(&mut b, entries.len() as u64);
    let mut last = 0;
    for e in entries {
        varint(&mut b, e.id - last);
        last = e.id;
    }
    for e in entries {
        varint(&mut b, u64::from(e.run));
    }
    for e in entries {
        varint(&mut b, u64::from(e.length));
    }
    for (i, e) in entries.iter().enumerate() {
        let contiguous = i > 0 && e.offset == entries[i - 1].offset + u64::from(entries[i - 1].length);
        varint(&mut b, if contiguous { 0 } else { e.offset + 1 });
    }
    b
}

fn varint(b: &mut Vec<u8>, mut v: u64) {
    while v >= 0x80 {
        b.push((v as u8 & 0x7f) | 0x80);
        v >>= 7;
    }
    b.push(v as u8);
}

/// Tile id: tiles of all lower zooms, then the position along the Hilbert curve.
pub fn tile_id(z: u8, x: u32, y: u32) -> u64 {
    let base = ((1u64 << (2 * u32::from(z))) - 1) / 3;
    let (mut x, mut y) = (u64::from(x), u64::from(y));
    let mut d = 0u64;
    let mut s = (1u64 << z) / 2;
    while s > 0 {
        let rx = u64::from(x & s > 0);
        let ry = u64::from(y & s > 0);
        d += s * s * ((3 * rx) ^ ry);
        (x, y) = (x & (s - 1), y & (s - 1));
        if ry == 0 {
            if rx == 1 {
                (x, y) = (s - 1 - x, s - 1 - y);
            }
            (x, y) = (y, x);
        }
        s /= 2;
    }
    base + d
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ids_match_the_spec() {
        // Values from the PMTiles reference implementation's tests.
        assert_eq!(tile_id(0, 0, 0), 0);
        assert_eq!(tile_id(1, 0, 0), 1);
        assert_eq!(tile_id(1, 0, 1), 2);
        assert_eq!(tile_id(1, 1, 1), 3);
        assert_eq!(tile_id(1, 1, 0), 4);
        assert_eq!(tile_id(2, 0, 0), 5);
        assert_eq!(tile_id(12, 3423, 1763), 19_078_479);
    }
}
