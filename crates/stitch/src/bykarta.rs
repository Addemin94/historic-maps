//! Old village survey maps (storskifte / laga skifte, 1760s–1870s) from Lantmäteriet's
//! "Historiska kartor" cadastral archive (REG, `lm14`) as one map layer.
//!
//! Each act (förrättningsakt, e.g. `14-ÖCK-15`) is one village's survey: a few coloured map
//! sheets plus text pages. The maps have no grid, so each is placed by hand-checked control
//! points against the 1930s economic map and the 1929–35 aerial map.
//!
//! - `bykarta-fetch`: downloads the acts' PDFs (8 at a time, backing off when the server is
//!   busy) and pulls their colour scans out as JPEGs (`<dir>/acts/<act>/page<k>.jpg`; the
//!   black-and-white text pages stay in the PDF).
//! - `bykarta-georef`: fits each village's control points (`assets/bykartor/<village>.json`):
//!   a robust similarity, then an affine, then a regularised thin-plate spline; reports
//!   leave-one-out residuals and those of held-out points; writes `<dir>/georef/<village>.json`.
//! - `bykarta-tiles`: colour WebP XYZ tiles of all villages, transparent outside each map's
//!   drawn area (`<dir>/tiles`, `<dir>/meta.json`).
//!
//! Downloads are untrusted: the PDF is only scanned for its JPEG streams, which are decoded by
//! the `image` crate.
//!
//! Licence: maps older than 70 years are free to publish (Lantmäteriet's "Villkor och
//! avgifter"); credited as "Lantmäteriet, Historiska kartor".

use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use std::{
    path::{Path, PathBuf},
    time::Duration,
};

pub mod fit;
pub mod index;
pub mod tiles;

const DOCUMENT_URL: &str = "https://historiskakartor.lantmateriet.se/data/image-service/document.pdf";
const ARCHIVE: &str = "lm14";
const USER_AGENT: &str = concat!("historic-maps/", env!("CARGO_PKG_VERSION"), " (bykarta-fetch; github.com/Addemin94/historic-maps)");
const FETCH_ATTEMPTS: u32 = 5;

/// The layer's key, label and credit.
pub const KEY: &str = "bykartor";
/// Followed by the villages' years, e.g. "Bykartor 1833–64".
pub const LABEL: &str = "Bykartor";
pub const ATTRIBUTION: &str = "Skifteskartor © Lantmäteriet, Historiska kartor";

#[derive(clap::Args)]
pub struct DirArgs {
    /// Work directory (default `<cache>/bykartor`).
    #[arg(long)]
    pub dir: Option<PathBuf>,
    /// The villages' control points and masks.
    #[arg(long, default_value_os_t = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../assets/bykartor"))]
    pub villages: PathBuf,
}

impl DirArgs {
    pub fn dir(&self, cache: &Path) -> PathBuf {
        self.dir.clone().unwrap_or_else(|| cache.join(KEY))
    }
}

#[derive(clap::Args)]
pub struct FetchArgs {
    #[command(flatten)]
    pub dirs: DirArgs,
    /// Acts, comma separated, e.g. 14-ÖCK-15,14-RÖN-32 (default: every village's act).
    #[arg(long, value_delimiter = ',')]
    pub acts: Vec<String>,
    /// Downloads at a time.
    #[arg(long, default_value_t = 8)]
    pub concurrency: usize,
}

/// One colour scan pulled out of an act's PDF.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Page {
    pub file: String,
    pub width: u32,
    pub height: u32,
}

/// One village map: what `assets/bykartor/<village>.json` holds.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Village {
    /// File stem, e.g. "roro".
    #[serde(skip)]
    pub slug: String,
    pub name: String,
    pub year: u16,
    /// e.g. "LAGA SKIFTE".
    pub kind: String,
    /// The act, e.g. "14-ÖCK-15", its archive (`lm14`) and record key (`ktun`, for the
    /// archive viewer link).
    pub act: String,
    #[serde(default)]
    pub archive: Option<String>,
    #[serde(default)]
    pub ktun: Option<String>,
    /// The colour scan used (`page<k>.jpg`, 1-based among the act's colour scans).
    pub page: u32,
    /// The title cartouche (x0, y0, x1, y1 in scan pixels), saved as its own image.
    #[serde(default)]
    pub cartouche: Option<[f64; 4]>,
    /// Separately placed parts of the sheet. Surveyors often drew outlying islands closer
    /// to the main map than they are, to fit the sheet, so each such island is its own part.
    pub parts: Vec<Part>,
    #[serde(default)]
    pub notes: Vec<String>,
}

/// One separately placed part of a village map.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Part {
    /// e.g. "main", "Rammen".
    pub name: String,
    /// The drawn area in scan pixels (outer ring); everything else is left out.
    #[serde(default)]
    pub mask: Vec<[f64; 2]>,
    /// Or (and) the drawn area as an image beside the village's file, white inside, at any
    /// fraction of the scan's size (e.g. made from the map's coloured wash).
    #[serde(default)]
    pub mask_image: Option<String>,
    /// Areas inside `mask` to leave out too (cartouche, tables, other drawings).
    #[serde(default)]
    pub holes: Vec<Vec<[f64; 2]>>,
    /// Control points.
    pub points: Vec<Control>,
    /// Smoothing of the thin-plate spline (see `fit`); larger is stiffer. Default: chosen by
    /// leave-one-out.
    #[serde(default)]
    pub smooth: Option<f64>,
}

/// A point on the scan and where it is on the ground.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Control {
    /// Scan pixel (x right, y down).
    pub px: [f64; 2],
    /// WGS 84 lon, lat.
    pub ll: [f64; 2],
    /// What it is ("church", "SW tip of Ingeskär", ...).
    #[serde(default)]
    pub what: String,
    /// Left out of the fit, only checked.
    #[serde(default)]
    pub check: bool,
}

/// All villages, sorted by file name.
pub fn villages(dir: &Path) -> Result<Vec<Village>> {
    let mut out = Vec::new();
    let mut files: Vec<_> = std::fs::read_dir(dir).with_context(|| dir.display().to_string())?.filter_map(|e| e.ok().map(|e| e.path())).collect();
    files.sort();
    for f in files.iter().filter(|f| f.extension().is_some_and(|e| e == "json")) {
        let mut v: Village = crate::read_json(f)?;
        v.slug = f.file_stem().unwrap().to_string_lossy().into_owned();
        out.push(v);
    }
    Ok(out)
}

pub fn act_dir(dir: &Path, act: &str) -> PathBuf {
    dir.join("acts").join(act)
}

pub fn page_path(dir: &Path, v: &Village) -> PathBuf {
    act_dir(dir, &v.act).join(format!("page{}.jpg", v.page))
}

pub async fn fetch(cache: &Path, args: &FetchArgs) -> Result<()> {
    use futures::StreamExt;
    let dir = args.dirs.dir(cache);
    let mut acts = args.acts.clone();
    if acts.is_empty() {
        acts = villages(&args.dirs.villages)?.into_iter().map(|v| v.act).collect();
    }
    acts.sort();
    acts.dedup();
    let client = reqwest::Client::builder().user_agent(USER_AGENT).timeout(Duration::from_secs(600)).build()?;
    let failures: Vec<anyhow::Error> = futures::stream::iter(&acts)
        .map(|act| {
            let (client, dir) = (&client, &dir);
            async move {
                let out = act_dir(dir, act);
                if out.join("pages.json").exists() {
                    return Ok(());
                }
                let pdf = dir.join("pdf").join(format!("{act}.pdf"));
                if !pdf.exists() {
                    download(client, act, &pdf).await?;
                }
                let bytes = std::fs::read(&pdf)?;
                let out2 = out.clone();
                let pages = tokio::task::spawn_blocking(move || extract_pages(&bytes, &out2)).await?.with_context(|| format!("{act}: extracting scans"))?;
                tracing::info!("{act}: {}", pages.iter().map(|p| format!("{}x{}", p.width, p.height)).collect::<Vec<_>>().join(", "));
                crate::write_json(&out.join("pages.json"), &pages)
            }
        })
        .buffer_unordered(args.concurrency.max(1))
        .filter_map(|r: Result<()>| async move { r.err() })
        .collect()
        .await;
    for e in &failures {
        tracing::warn!("{e:#}");
    }
    if !failures.is_empty() {
        bail!("{} of {} acts failed", failures.len(), acts.len());
    }
    Ok(())
}

/// Downloads one act's PDF, retrying with a growing pause when the server is busy (429, 5xx)
/// or the transfer fails.
async fn download(client: &reqwest::Client, act: &str, pdf: &Path) -> Result<()> {
    std::fs::create_dir_all(pdf.parent().unwrap())?;
    let url = reqwest::Url::parse_with_params(DOCUMENT_URL, &[("archive", ARCHIVE), ("id", act)])?;
    let mut wait = Duration::from_secs(5);
    let mut result = Err(anyhow::anyhow!("not tried"));
    for _ in 0..FETCH_ATTEMPTS {
        result = async {
            let r = client.get(url.clone()).send().await?;
            let status = r.status();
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
        tokio::time::sleep(wait).await;
        wait *= 2;
    }
    let bytes = result.with_context(|| format!("{act}: {url}"))?;
    let tmp = pdf.with_extension("part");
    std::fs::write(&tmp, &bytes)?;
    std::fs::rename(&tmp, pdf)?;
    tracing::info!("{act}: {:.1} MB", bytes.len() as f64 / 1e6);
    Ok(())
}

/// Writes every JPEG image of a PDF (in file order) as `page<k>.jpg`, checking each decodes
/// to the size its dictionary states. The act's text pages are CCITT fax images and skipped.
fn extract_pages(pdf: &[u8], out: &Path) -> Result<Vec<Page>> {
    std::fs::create_dir_all(out)?;
    let mut pages = Vec::new();
    let mut from = 0;
    while let Some(at) = find(pdf, b"/DCTDecode", from) {
        from = at + 1;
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
        let img = image::load_from_memory_with_format(jpeg, image::ImageFormat::Jpeg)?;
        if (img.width(), img.height()) != (width, height) {
            bail!("JPEG is {}x{}, its dictionary says {width}x{height}", img.width(), img.height());
        }
        let file = format!("page{}.jpg", pages.len() + 1);
        std::fs::write(out.join(&file), jpeg)?;
        pages.push(Page { file, width, height });
        from = data + eoi;
    }
    if pages.is_empty() {
        bail!("no colour scans in the PDF");
    }
    Ok(pages)
}

fn find(hay: &[u8], needle: &[u8], from: usize) -> Option<usize> {
    hay.get(from..)?.windows(needle.len()).position(|w| w == needle).map(|i| i + from)
}

fn rfind(hay: &[u8], needle: &[u8]) -> Option<usize> {
    hay.windows(needle.len()).rposition(|w| w == needle)
}
