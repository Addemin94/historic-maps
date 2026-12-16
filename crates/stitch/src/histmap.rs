//! Printed historical map series from Lantmäteriet's "Historiska kartor" archive as a map
//! layer: the 1930s economic map (Ekonomisk karta över Sverige, Göteborgs och Bohus län,
//! 1:10 000), whose base is a rectified aerial photo with names, fields and property lines
//! printed on top.
//!
//! - `histmap-fetch`: downloads the sheets' PDFs, several at once (`--concurrency`), backing
//!   off when the server is busy,
//!   and pulls their scans out as JPEGs (`<dir>/pdf/<sheet>/`, `<dir>/sheets/<sheet>/`).
//! - `histmap-georef`: finds each sheet's neatline, places its corners from the printed
//!   graticule (longitude from Stockholm's old observatory, RT 90's Bessel lon/lat), then
//!   corrects the whole layer with one smooth field fitted to block matches against the
//!   1960s orthophotos (the local COGs `ortho-fetch` keeps). Sheets join seamlessly: every
//!   point belongs to exactly one sheet's graticule cell, and the field is shared.
//! - `histmap-tiles`: colour WebP XYZ tiles, transparent outside the sheets.
//! - `histmap-check`: how far the layer is from the 1960s orthophotos and the stitched
//!   1929–35 map at a set of points.
//!
//! Work files live in `<cache>/histmaps/<key>/` (`--dir` to override). Downloads are
//! untrusted: the PDF is only scanned for its JPEG streams, which are decoded by the
//! `image` crate.
//!
//! Licence: Lantmäteriet has waived copyright on the Rikets allmänna kartverk archive;
//! credited as "Ekonomisk karta 1932–38 © Lantmäteriet (Historiska kartor)".

use anyhow::{Context, Result, bail};
use futures::StreamExt;
use serde::{Deserialize, Serialize};
use std::{
    path::{Path, PathBuf},
    time::Duration,
};

pub mod georef;
pub mod neatline;
pub mod render;

const DOCUMENT_URL: &str = "https://historiskakartor.lantmateriet.se/data/image-service/document.pdf";
pub(crate) const USER_AGENT: &str = concat!("historic-maps/", env!("CARGO_PKG_VERSION"), " (histmap-fetch; github.com/Addemin94/historic-maps)");
const FETCH_ATTEMPTS: u32 = 3;

/// Longitude of Stockholm's old observatory, which the series' graticule counts from.
pub const STOCKHOLM_LON: f64 = 18.0 + 3.0 / 60.0 + 29.8 / 3600.0;

/// One map series.
pub struct Series {
    /// Layer key (`maps/<key>/`, `s:<key>` in maps.json).
    pub key: &'static str,
    /// Archive (`base`) and sheet id prefix in Lantmäteriet's archive.
    pub archive: &'static str,
    pub prefix: &'static str,
    pub label: &'static str,
    pub years: &'static str,
    pub attribution: &'static str,
    /// Whole sheets: number, west edge (arc minutes west of Stockholm's observatory) and
    /// south edge (arc minutes of latitude). Each is 10′ × 5′, in quarters of 5′ × 2.5′.
    pub sheets: &'static [(u16, u32, u32)],
}

/// Most sheets a series' grid may have.
const MAX_SHEETS: usize = 128;

/// The sheet table of a series numbered row by row: rows of 5′ of latitude from 57°30′,
/// each `(first, last, west edge of first)`, columns 10′ wide going east.
const fn grid(rows: &[(u16, u16, u32)]) -> [(u16, u32, u32); MAX_SHEETS] {
    let mut out = [(0, 0, 0); MAX_SHEETS];
    let mut r = 0;
    while r < rows.len() {
        let (first, last, west) = rows[r];
        let mut n = first;
        while n <= last {
            out[n as usize] = (n, west - 10 * (n - first) as u32, 3450 + 5 * r as u32);
            n += 1;
        }
        r += 1;
    }
    out
}

pub const SERIES: &[Series] = &[Series {
    key: "ekokarta-1935",
    archive: "rak2",
    prefix: "J131",
    label: "Karta 1932–38",
    years: "1932–38",
    attribution: "Ekonomisk karta 1932–38 © Lantmäteriet (Historiska kartor)",
    // The sheets are numbered row by row (rows of 5′ from 57°30′), west to east in columns
    // of 10′, each row starting at its westernmost sheet with land; numbers of sheets without
    // land are skipped. Rows are (first, last, west edge of the first). Checked against the
    // printed corner labels and by `histmap-georef` against the orthophotos.
    sheets: &grid(&[
        (1, 2, 380),
        (3, 7, 390),
        (8, 14, 400),
        (15, 19, 400),
        (20, 23, 400),
        (24, 29, 400),
        (30, 34, 400),
        (35, 40, 410),
        (41, 46, 410),
        (47, 52, 410),
        (53, 59, 420),
        (60, 66, 420),
        (67, 73, 430),
        (74, 79, 420),
        (80, 85, 420),
    ]),
}];

pub fn series(key: &str) -> Result<&'static Series> {
    SERIES.iter().find(|s| s.key == key).with_context(|| format!("unknown map {key}; known: {}", SERIES.iter().map(|s| s.key).collect::<Vec<_>>().join(",")))
}

/// Quarter sheet size in arc minutes: longitude, latitude.
pub const QUARTER_MIN: (f64, f64) = (5.0, 2.5);

/// A quarter sheet, e.g. `9NV` (north-west quarter of sheet 9).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SheetId {
    pub number: u16,
    /// 0 NV, 1 NO, 2 SV, 3 SO (bit 0: east, bit 1: south).
    pub quarter: u8,
}

const QUARTERS: [&str; 4] = ["NV", "NO", "SV", "SO"];

impl SheetId {
    pub fn parse(s: &str) -> Result<Self> {
        let s = s.trim().to_ascii_uppercase();
        let split = s.find(|c: char| !c.is_ascii_digit()).context("sheet ids look like 9NV")?;
        let number = s[..split].parse().context("sheet number")?;
        let quarter = QUARTERS.iter().position(|q| *q == &s[split..]).with_context(|| format!("{s}: quarter must be NV, NO, SV or SO"))? as u8;
        Ok(Self { number, quarter })
    }

    pub fn name(&self) -> String {
        format!("{}{}", self.number, QUARTERS[self.quarter as usize])
    }

    /// Graticule cell: (arc minutes west of Stockholm of its west edge / 5, arc minutes of
    /// latitude of its south edge / 2.5).
    pub fn cell(&self, series: &Series) -> Result<(i32, i32)> {
        let &(_, west, south) = series.sheets.iter().find(|s| s.0 == self.number && s.0 != 0).with_context(|| format!("sheet {} isn't in {}'s table", self.number, series.key))?;
        let col = west as i32 / 5 - (self.quarter & 1) as i32;
        let row = (south as f64 / 2.5) as i32 + 1 - (self.quarter >> 1) as i32;
        Ok((col, row))
    }
}

/// Bessel (RT 90) lon/lat bounds of a graticule cell: west, south, east, north (degrees).
pub fn cell_bounds((col, row): (i32, i32)) -> [f64; 4] {
    let west = STOCKHOLM_LON - col as f64 * QUARTER_MIN.0 / 60.0;
    let south = row as f64 * QUARTER_MIN.1 / 60.0;
    [west, south, west + QUARTER_MIN.0 / 60.0, south + QUARTER_MIN.1 / 60.0]
}

/// The graticule cell a Bessel lon/lat lies in.
pub fn cell_of(lon: f64, lat: f64) -> (i32, i32) {
    (((STOCKHOLM_LON - lon) * 60.0 / QUARTER_MIN.0).ceil() as i32, (lat * 60.0 / QUARTER_MIN.1).floor() as i32)
}

#[derive(clap::Args)]
pub struct MapArgs {
    /// Map series key.
    #[arg(long, default_value = "ekokarta-1935")]
    pub map: String,
    /// Work directory (default `<cache>/histmaps/<map>`).
    #[arg(long)]
    pub dir: Option<PathBuf>,
}

impl MapArgs {
    pub fn dir(&self, cache: &Path) -> PathBuf {
        self.dir.clone().unwrap_or_else(|| cache.join("histmaps").join(&self.map))
    }
}

#[derive(clap::Args)]
pub struct FetchArgs {
    #[command(flatten)]
    pub map: MapArgs,
    /// Quarter sheets, comma separated, e.g. 9NV,9NO,16SV.
    #[arg(long, value_delimiter = ',', required = true)]
    pub sheets: Vec<String>,
    /// Downloads at a time (each retried with growing pauses on 429/5xx).
    #[arg(long, default_value_t = 8)]
    pub concurrency: usize,
}

/// One scan pulled out of a sheet's PDF.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Page {
    pub file: String,
    pub width: u32,
    pub height: u32,
}

pub fn pdf_dir(dir: &Path, series: &Series, id: SheetId) -> PathBuf {
    dir.join("pdf").join(format!("{}-{}", series.prefix, id.name()))
}

pub fn sheet_dir(dir: &Path, series: &Series, id: SheetId) -> PathBuf {
    dir.join("sheets").join(format!("{}-{}", series.prefix, id.name()))
}

pub fn parse_sheets(series: &Series, list: &[String]) -> Result<Vec<SheetId>> {
    let mut out = Vec::new();
    for s in list {
        let id = SheetId::parse(s)?;
        id.cell(series)?;
        if !out.contains(&id) {
            out.push(id);
        }
    }
    Ok(out)
}

pub async fn fetch(cache: &Path, args: &FetchArgs) -> Result<()> {
    let series = series(&args.map.map)?;
    let dir = args.map.dir(cache);
    let ids = parse_sheets(series, &args.sheets)?;
    let client = reqwest::Client::builder().user_agent(USER_AGENT).timeout(Duration::from_secs(300)).build()?;
    let throttled = std::sync::atomic::AtomicUsize::new(0);
    let total = ids.len();
    let done = std::sync::atomic::AtomicUsize::new(0);
    let failures: Vec<anyhow::Error> = futures::stream::iter(ids)
        .map(|id| {
            let (client, dir, throttled, done) = (&client, &dir, &throttled, &done);
            async move {
                let r = fetch_sheet(client, dir, series, id, throttled).await;
                let n = done.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
                if n % 20 == 0 || n == total {
                    tracing::info!("{n}/{total} sheets");
                }
                r
            }
        })
        .buffer_unordered(args.concurrency.max(1))
        .filter_map(|r| async move { r.err() })
        .collect()
        .await;
    let throttled = throttled.load(std::sync::atomic::Ordering::Relaxed);
    if throttled > 0 {
        tracing::warn!("{throttled} responses were 429 or 5xx (retried after a pause); consider a lower --concurrency");
    }
    for e in &failures {
        tracing::warn!("{e:#}");
    }
    if !failures.is_empty() {
        bail!("{} of {total} sheets failed", failures.len());
    }
    Ok(())
}

/// Downloads one sheet's PDF unless cached and pulls its scans out; a cached PDF whose scans
/// don't decode is downloaded again.
async fn fetch_sheet(
    client: &reqwest::Client,
    dir: &Path,
    series: &Series,
    id: SheetId,
    throttled: &std::sync::atomic::AtomicUsize,
) -> Result<()> {
    let name = format!("{}-{}", series.prefix, id.name());
    let pdf = pdf_dir(dir, series, id).join(format!("{name}.pdf"));
    let out = sheet_dir(dir, series, id);
    if out.join("pages.json").exists() {
        return Ok(());
    }
    for fresh in [false, true] {
        if fresh || !pdf.exists() {
            download(client, series, &name, &pdf, throttled).await?;
        }
        let bytes = std::fs::read(&pdf)?;
        let out2 = out.clone();
        match tokio::task::spawn_blocking(move || extract_pages(&bytes, &out2)).await? {
            Ok(pages) => {
                tracing::info!("{name}: {}", pages.iter().map(|p| format!("{}x{}", p.width, p.height)).collect::<Vec<_>>().join(", "));
                return crate::write_json(&out.join("pages.json"), &pages);
            }
            Err(e) if !fresh => tracing::warn!("{name}: cached PDF unusable ({e:#}); downloading again"),
            Err(e) => return Err(e).with_context(|| format!("{name}: extracting scans")),
        }
    }
    unreachable!()
}

async fn download(
    client: &reqwest::Client,
    series: &Series,
    name: &str,
    pdf: &Path,
    throttled: &std::sync::atomic::AtomicUsize,
) -> Result<()> {
    std::fs::create_dir_all(pdf.parent().unwrap())?;
    let url = format!("{DOCUMENT_URL}?archive={}&id={name}", series.archive);
    let mut wait = Duration::from_secs(5);
    let mut result = Err(anyhow::anyhow!("not tried"));
    for _ in 0..FETCH_ATTEMPTS {
        result = async {
            let r = client.get(&url).send().await?;
            let status = r.status();
            if status.as_u16() == 429 || status.is_server_error() {
                throttled.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
            let bytes = r.bytes().await?;
            if !status.is_success() || !bytes.starts_with(b"%PDF-") {
                bail!("HTTP {status}, {} bytes, not a PDF", bytes.len());
            }
            anyhow::Ok(bytes)
        }
        .await;
        if result.is_ok() {
            break;
        }
        // Back off before trying again (also when rate limited).
        tokio::time::sleep(wait).await;
        wait *= 2;
    }
    let bytes = result.with_context(|| format!("{name}: {url}"))?;
    let tmp = pdf.with_extension("part");
    std::fs::write(&tmp, &bytes)?;
    std::fs::rename(&tmp, pdf)?;
    tracing::info!("{name}: {:.1} MB", bytes.len() as f64 / 1e6);
    Ok(())
}

/// Writes every JPEG image of a PDF (in file order: page 1 first) as `page<k>.jpg`, checking
/// each decodes, to the size its dictionary states.
fn extract_pages(pdf: &[u8], out: &Path) -> Result<Vec<Page>> {
    std::fs::create_dir_all(out)?;
    let mut pages = Vec::new();
    let mut from = 0;
    while let Some(at) = find(pdf, b"/DCTDecode", from) {
        from = at + 1;
        // The image's dictionary: from the object header before it to `stream`.
        let start = rfind(&pdf[..at], b" obj").context("no object header")?;
        let stream = find(pdf, b"stream", at).context("no stream")?;
        let dict = std::str::from_utf8(&pdf[start..stream]).unwrap_or("");
        if !dict.contains("/Subtype /Image") && !dict.contains("/Subtype/Image") {
            continue;
        }
        let number = |key: &str| -> Option<u32> {
            let rest = &dict[dict.find(key)? + key.len()..];
            rest.split(|c: char| !c.is_ascii_digit() && c != ' ').find(|s| !s.trim().is_empty())?.trim().parse().ok()
        };
        let (Some(width), Some(height)) = (number("/Width"), number("/Height")) else { continue };
        // The data: after the end of line, up to the last end-of-image marker before `endstream`.
        let mut data = stream + b"stream".len();
        while matches!(pdf.get(data), Some(b'\r' | b'\n')) {
            data += 1;
        }
        let end = find(pdf, b"endstream", data).context("no endstream")?;
        let eoi = rfind(&pdf[data..end], &[0xff, 0xd9]).context("no JPEG end marker")? + 2;
        let jpeg = &pdf[data..data + eoi];
        if !jpeg.starts_with(&[0xff, 0xd8]) {
            bail!("image stream isn't a JPEG");
        }
        // Decoded in full, so a damaged download is caught here.
        let img = image::load_from_memory_with_format(jpeg, image::ImageFormat::Jpeg)?;
        let (w, h) = (img.width(), img.height());
        if (w, h) != (width, height) {
            bail!("JPEG is {w}x{h}, its dictionary says {width}x{height}");
        }
        let file = format!("page{}.jpg", pages.len() + 1);
        std::fs::write(out.join(&file), jpeg)?;
        pages.push(Page { file, width, height });
        from = data + eoi;
    }
    if pages.is_empty() {
        bail!("no JPEG images in the PDF");
    }
    Ok(pages)
}

fn find(hay: &[u8], needle: &[u8], from: usize) -> Option<usize> {
    hay.get(from..)?.windows(needle.len()).position(|w| w == needle).map(|i| i + from)
}

fn rfind(hay: &[u8], needle: &[u8]) -> Option<usize> {
    hay.windows(needle.len()).rposition(|w| w == needle)
}

/// Loads `pages.json` of a fetched sheet.
pub fn load_pages(dir: &Path, series: &Series, id: SheetId) -> Result<Vec<Page>> {
    crate::read_json(&sheet_dir(dir, series, id).join("pages.json")).with_context(|| format!("sheet {} (run histmap-fetch first)", id.name()))
}

/// Every sheet with `pages.json` under the work directory.
pub fn fetched_sheets(dir: &Path, series: &Series) -> Vec<SheetId> {
    let mut out: Vec<SheetId> = std::fs::read_dir(dir.join("sheets"))
        .into_iter()
        .flatten()
        .flatten()
        .filter(|e| e.path().join("pages.json").exists())
        .filter_map(|e| SheetId::parse(e.file_name().to_str()?.strip_prefix(series.prefix)?.strip_prefix('-')?).ok())
        .filter(|id| id.cell(series).is_ok())
        .collect();
    out.sort();
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sheet_cells() {
        let s = series("ekokarta-1935").unwrap();
        // 9NV: 6°30′–6°25′ west of Stockholm, 57°42.5′–57°45′ (its printed corner labels).
        let b = cell_bounds(SheetId::parse("9nv").unwrap().cell(s).unwrap());
        assert!((b[0] - (STOCKHOLM_LON - 6.5)).abs() < 1e-9 && (b[2] - (STOCKHOLM_LON - 25.0 / 60.0 - 6.0)).abs() < 1e-9);
        assert!((b[1] - (57.0 + 42.5 / 60.0)).abs() < 1e-9 && (b[3] - 57.75).abs() < 1e-9);
        // 31SV: 6°30′–6°25′, 58°0′–58°2.5′.
        let b = cell_bounds(SheetId::parse("31SV").unwrap().cell(s).unwrap());
        assert!((b[0] - (STOCKHOLM_LON - 6.5)).abs() < 1e-9 && (b[1] - 58.0).abs() < 1e-9);
        // A point inside a cell maps back to it.
        for id in ["9NV", "9NO", "9SV", "9SO", "16SO", "15SO"] {
            let c = SheetId::parse(id).unwrap().cell(s).unwrap();
            let b = cell_bounds(c);
            assert_eq!(cell_of(b[0] + 0.01, b[1] + 0.01), c, "{id}");
        }
        assert_eq!(SheetId::parse("16SO").unwrap().name(), "16SO");
    }
}
