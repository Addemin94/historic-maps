//! `stitch pois`: the viewer's points of interest (stories, old photos, landmarks).
//!
//! Reads the hand-curated `assets/pois/pois.json` and writes into the site root:
//! - `pois/<id>.webp` (at most `--max-px` on the long side) and `pois/<id>-thumb.webp`;
//! - `pois.json`, the pins as the viewer reads them.
//!
//! It also writes `fornsok.json`, every RAÄ remain in the kommuner (see `fornsok`).
//!
//! Photos come from DigitaltMuseum (`ems.dimu.org`, by media id) or Wikimedia Commons (by
//! file name). Only freely licensed ones are hosted (public domain, CC0, CC BY, CC BY-SA),
//! each with a note on why it surely shows the pin's subject. They are downloaded once,
//! several at a time, into `--photos` and re-encoded from there on later runs.

use anyhow::{Context, Result, bail};
use futures::{StreamExt, stream};
use serde::{Deserialize, Serialize};
use std::{
    collections::{HashMap, HashSet},
    path::{Path, PathBuf},
    time::Duration,
};

/// Categories the viewer knows (see `crates/web/src/pois.rs`).
const CATEGORIES: [&str; 4] = ["berattelser", "bilder", "landmarken", "farjor"];
const MEDIA_URL: &str = "https://ems.dimu.org/image/{id}?dimension=1200x1200";
const COMMONS_API: &str = "https://commons.wikimedia.org/w/api.php";
/// Photos downloaded at the same time.
const DOWNLOADS: usize = 8;
/// Rough box around the published maps; a pin outside is a typo in its coordinates.
const AREA: [f64; 4] = [10.9, 57.3, 12.8, 58.9];

#[derive(clap::Args)]
pub struct PoisArgs {
    /// The curated pins.
    #[arg(long, default_value_os_t = default_source())]
    source: PathBuf,
    /// Where downloaded originals are kept between runs.
    #[arg(long, default_value_os_t = default_photos())]
    photos: PathBuf,
    /// Site root to write into.
    #[arg(long, default_value_os_t = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../site"))]
    out: PathBuf,
    /// Long side of the photos shown in a pin's card.
    #[arg(long, default_value_t = 1200)]
    max_px: u32,
    /// Long side of the thumbnails.
    #[arg(long, default_value_t = 320)]
    thumb_px: u32,
    /// WebP quality.
    #[arg(long, default_value_t = 78.0)]
    quality: f32,
    /// Where RAÄ's kommun GeoPackages are kept between runs.
    #[arg(long, default_value_os_t = default_raa())]
    raa: PathBuf,
    /// Leave out `fornsok.json` (all RAÄ remains).
    #[arg(long)]
    no_fornsok: bool,
}

fn default_source() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../assets/pois/pois.json")
}

fn home() -> PathBuf {
    std::env::var_os("HOME").map(PathBuf::from).unwrap_or_default()
}

fn default_raa() -> PathBuf {
    home().join(".cache/hm-pois/raa")
}

fn default_photos() -> PathBuf {
    home().join(".cache/hm-pois/photos")
}

impl PoisArgs {
    /// Defaults, writing into `out` (for `stitch publish`).
    pub fn into_site(out: &Path) -> Self {
        Self {
            source: default_source(),
            photos: default_photos(),
            out: out.to_path_buf(),
            max_px: 1200,
            thumb_px: 320,
            quality: 78.0,
            raa: default_raa(),
            no_fornsok: false,
        }
    }
}

#[derive(Deserialize)]
struct SourceFile {
    pois: Vec<Poi>,
}

#[derive(Deserialize, Serialize, Clone)]
struct Link {
    name: String,
    url: String,
}

#[derive(Deserialize)]
struct Poi {
    id: String,
    category: String,
    title: String,
    lon: f64,
    lat: f64,
    /// When: a year or period ("1920", "1700-talet", "Upptecknad 1926"); empty if unknown.
    #[serde(default)]
    year: String,
    /// "sägen" for legends (the card shows a badge).
    #[serde(default)]
    kind: String,
    /// Paragraphs are separated by a blank line.
    text: String,
    sources: Vec<Link>,
    #[serde(default)]
    photo: Option<SourcePhoto>,
    /// A photo we may not copy (e.g. CC BY-NC-ND): only a link to it.
    #[serde(default)]
    photo_link: Option<Link>,
    /// The position is only roughly known (to be checked).
    #[serde(default)]
    approx: bool,
}

#[derive(Deserialize)]
struct SourcePhoto {
    /// DigitaltMuseum media id (the part after `/image/`)...
    #[serde(default)]
    media: Option<String>,
    /// ...or a Wikimedia Commons file name ("File:….jpg")...
    #[serde(default)]
    commons: Option<String>,
    /// ...or an image of our own in `img/` next to the pins file (a drawing, or a crop of an
    /// old map).
    #[serde(default)]
    file: Option<String>,
    /// `pdmark`, `cc0`, `cc-by-<version>`, `cc-by-sa-<version>`, or `private` for a photo the
    /// site's owner gave us (no credit line).
    licence: String,
    /// e.g. "Foto: Dan Samuelsson, Bohusläns museum".
    credit: String,
    /// The photo's page at the museum or on Commons (may be left empty for our own `file`).
    #[serde(default)]
    url: String,
    /// Why we are sure the photo shows this pin's subject (its title, description, place).
    photo_match: String,
}

impl SourcePhoto {
    /// Where the original is cached.
    fn cache_name(&self) -> String {
        match (&self.media, &self.commons) {
            (Some(m), _) => format!("{m}.img"),
            (None, Some(f)) => format!("commons-{}.img", f.chars().map(|c| if c.is_ascii_alphanumeric() || c == '.' { c } else { '_' }).collect::<String>()),
            (None, None) => String::new(),
        }
    }

    /// The original: our own file in `img/` next to the pins file, or the downloaded copy.
    fn original(&self, photos: &Path, source: &Path) -> PathBuf {
        match &self.file {
            Some(f) => source.parent().unwrap_or(Path::new(".")).join("img").join(f),
            None => photos.join(self.cache_name()),
        }
    }
}

/// The licence's name and page, and a note for share-alike ones; `None` if we may not host it.
fn licence(key: &str) -> Option<(String, String, &'static str)> {
    let cc = |kind: &str, v: &str| format!("https://creativecommons.org/licenses/{kind}/{v}/deed.sv");
    match key {
        // A photo the user gave us for their own site, shown without a credit line.
        "private" => Some((String::new(), String::new(), "")),
        "pdmark" => Some(("Public domain".into(), "https://creativecommons.org/publicdomain/mark/1.0/deed.sv".into(), "")),
        "cc0" => Some(("CC0 1.0".into(), "https://creativecommons.org/publicdomain/zero/1.0/deed.sv".into(), "")),
        k => {
            if let Some(v) = k.strip_prefix("cc-by-sa-") {
                Some((format!("CC BY-SA {v}"), cc("by-sa", v), "vår förminskade kopia har samma licens"))
            } else {
                k.strip_prefix("cc-by-").map(|v| (format!("CC BY {v}"), cc("by", v), ""))
            }
        }
    }
}

/// One pin as the viewer reads it.
#[derive(Serialize)]
struct SitePoi<'a> {
    id: &'a str,
    category: &'a str,
    title: &'a str,
    lon: f64,
    lat: f64,
    #[serde(skip_serializing_if = "str::is_empty")]
    year: &'a str,
    #[serde(skip_serializing_if = "str::is_empty")]
    kind: &'a str,
    text: &'a str,
    sources: &'a [Link],
    #[serde(skip_serializing_if = "Option::is_none")]
    photo: Option<SitePhoto<'a>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    photo_link: Option<&'a Link>,
}

#[derive(Serialize)]
struct SitePhoto<'a> {
    /// Relative to the site root.
    src: String,
    thumb: String,
    width: u32,
    height: u32,
    credit: &'a str,
    url: &'a str,
    licence: String,
    licence_url: String,
    #[serde(skip_serializing_if = "str::is_empty")]
    note: &'static str,
}

fn check(p: &Poi, ids: &mut HashSet<String>) -> Result<()> {
    let what = format!("pin \"{}\"", p.id);
    if p.id.is_empty() || !p.id.chars().all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '-') {
        bail!("{what}: ids are lowercase a-z, 0-9 and '-'");
    }
    if !ids.insert(p.id.clone()) {
        bail!("{what}: used twice");
    }
    if !CATEGORIES.contains(&p.category.as_str()) {
        bail!("{what}: unknown category {:?} (one of {CATEGORIES:?})", p.category);
    }
    if !(AREA[0]..AREA[2]).contains(&p.lon) || !(AREA[1]..AREA[3]).contains(&p.lat) {
        bail!("{what}: {}, {} is outside the map", p.lon, p.lat);
    }
    if p.title.trim().is_empty() || p.text.trim().is_empty() {
        bail!("{what}: needs a title and a text");
    }
    // "När" is for times only; legends are marked with `kind`.
    let year = p.year.to_lowercase();
    if ["sägen", "okänd", "berättat", "tradition"].iter().any(|w| year.contains(w)) {
        bail!("{what}: year {:?} is not a time (use \"kind\": \"sägen\" for legends, or leave it empty)", p.year);
    }
    if !["", "sägen"].contains(&p.kind.as_str()) {
        bail!("{what}: unknown kind {:?}", p.kind);
    }
    let links = p.sources.iter().chain(&p.photo_link);
    if p.sources.is_empty() || links.clone().any(|s| !s.url.starts_with("https://")) {
        bail!("{what}: needs at least one source, and https links");
    }
    if let Some(ph) = &p.photo {
        if licence(&ph.licence).is_none() {
            bail!("{what}: photo licence {:?} doesn't allow hosting it (public domain, CC0, CC BY, CC BY-SA only)", ph.licence);
        }
        match (&ph.media, &ph.commons, &ph.file) {
            (Some(m), None, None) if m.chars().all(|c| c.is_ascii_alphanumeric()) => {}
            (None, Some(f), None) if f.starts_with("File:") => {}
            (None, None, Some(f)) if !f.is_empty() && f.chars().all(|c| c.is_ascii_alphanumeric() || "._-".contains(c)) && !f.starts_with('.') => {}
            _ => bail!("{what}: a photo needs one of a media id, a Commons \"File:…\" name or a file in img/"),
        }
        let page_ok = ph.url.starts_with("https://") || (ph.file.is_some() && ph.url.is_empty());
        if ph.photo_match.trim().is_empty() || !page_ok {
            bail!("{what}: say why the photo surely shows the subject (photo_match), and link its page");
        }
    }
    Ok(())
}

/// GET with retries on rate limits and server errors.
async fn fetch(client: &reqwest::Client, url: &str) -> Result<Vec<u8>> {
    let mut wait = Duration::from_secs(2);
    loop {
        let r = client.get(url).send().await.with_context(|| url.to_string())?;
        let status = r.status();
        if status.is_success() {
            return Ok(r.bytes().await?.to_vec());
        }
        if (status.as_u16() == 429 || status.is_server_error()) && wait < Duration::from_secs(300) {
            tokio::time::sleep(wait).await;
            wait *= 2;
            continue;
        }
        bail!("{url}: HTTP {status}");
    }
}

/// Downloads the original of a photo into `dir` unless it is there already.
async fn download(client: &reqwest::Client, dir: &Path, ph: &SourcePhoto, commons: &tokio::sync::Semaphore) -> Result<()> {
    if ph.file.is_some() {
        return Ok(());
    }
    let path = dir.join(ph.cache_name());
    if path.exists() {
        return Ok(());
    }
    // Wikimedia asks for one request at a time; DigitaltMuseum copes with several.
    let _turn = match ph.commons {
        Some(_) => Some(commons.acquire().await?),
        None => None,
    };
    let url = match (&ph.media, &ph.commons) {
        (Some(m), _) => MEDIA_URL.replace("{id}", m),
        (None, Some(file)) => {
            // Commons serves a scaled copy at a URL its API tells.
            let api = format!(
                "{COMMONS_API}?action=query&format=json&prop=imageinfo&iiprop=url&iiurlwidth=1100&titles={}",
                urlencode(file)
            );
            let v: serde_json::Value = serde_json::from_slice(&fetch(client, &api).await?)?;
            let page = v["query"]["pages"].as_object().and_then(|p| p.values().next()).context("Commons: no page")?;
            let info = &page["imageinfo"][0];
            info["thumburl"].as_str().or(info["url"].as_str()).with_context(|| format!("Commons: no file {file}"))?.to_string()
        }
        (None, None) => bail!("no photo source"),
    };
    let bytes = fetch(client, &url).await?;
    image::load_from_memory(&bytes).with_context(|| format!("{url}: not an image"))?;
    std::fs::create_dir_all(dir)?;
    let tmp = path.with_extension("part");
    std::fs::write(&tmp, &bytes)?;
    std::fs::rename(&tmp, &path)?;
    tracing::info!("downloaded {url} ({} kB)", bytes.len() / 1024);
    if ph.commons.is_some() {
        tokio::time::sleep(Duration::from_secs(2)).await;
    }
    Ok(())
}

fn urlencode(s: &str) -> String {
    s.bytes()
        .map(|b| match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' | b':' => (b as char).to_string(),
            _ => format!("%{b:02X}"),
        })
        .collect()
}

/// Resized lossy WebP (never enlarged) and its size.
fn webp(img: &image::DynamicImage, max_px: u32, quality: f32) -> (Vec<u8>, u32, u32) {
    let img = if img.width().max(img.height()) > max_px { img.resize(max_px, max_px, image::imageops::FilterType::Lanczos3) } else { img.clone() };
    let rgb = img.to_rgb8();
    let bytes = webp::Encoder::from_rgb(&rgb, rgb.width(), rgb.height()).encode(quality).to_vec();
    (bytes, rgb.width(), rgb.height())
}

pub async fn publish(args: &PoisArgs) -> Result<()> {
    let src: SourceFile =
        serde_json::from_slice(&std::fs::read(&args.source).with_context(|| format!("reading {}", args.source.display()))?)
            .with_context(|| format!("{} is not valid", args.source.display()))?;
    let mut ids = HashSet::new();
    for p in &src.pois {
        check(p, &mut ids)?;
    }
    let client = reqwest::Client::builder().user_agent("historic-maps (static site build; personal map viewer)").timeout(Duration::from_secs(120)).build()?;
    let commons = tokio::sync::Semaphore::new(1);
    let failed: Vec<String> = stream::iter(src.pois.iter().filter_map(|p| p.photo.as_ref().map(|ph| (p, ph))))
        .map(|(p, ph)| {
            let (client, commons) = (&client, &commons);
            async move { download(client, &args.photos, ph, commons).await.err().map(|e| format!("photo of \"{}\": {e:#}", p.id)) }
        })
        .buffer_unordered(DOWNLOADS)
        .filter_map(|r| async move { r })
        .collect()
        .await;
    if !failed.is_empty() {
        bail!("{} photos could not be downloaded:\n{}", failed.len(), failed.join("\n"));
    }

    let dir = args.out.join("pois");
    if dir.exists() {
        std::fs::remove_dir_all(&dir)?;
    }
    std::fs::create_dir_all(&dir)?;
    let encoded: HashMap<&str, (Vec<u8>, Vec<u8>, u32, u32)> = tokio::task::block_in_place(|| {
        use rayon::prelude::*;
        src.pois
            .par_iter()
            .filter_map(|p| p.photo.as_ref().map(|ph| (p, ph)))
            .map(|(p, ph)| -> Result<_> {
                let original = ph.original(&args.photos, &args.source);
                let bytes = std::fs::read(&original).with_context(|| format!("photo of \"{}\": {}", p.id, original.display()))?;
                let img = image::load_from_memory(&bytes).with_context(|| format!("photo of \"{}\"", p.id))?;
                let (big, w, h) = webp(&img, args.max_px, args.quality);
                let (thumb, _, _) = webp(&img, args.thumb_px, args.quality);
                Ok((p.id.as_str(), (big, thumb, w, h)))
            })
            .collect::<Result<_>>()
    })?;
    let mut bytes = 0u64;
    let mut out = Vec::new();
    for p in &src.pois {
        let photo = match (&p.photo, encoded.get(p.id.as_str())) {
            (Some(ph), Some((big, thumb, width, height))) => {
                let (src, thumb_src) = (format!("pois/{}.webp", p.id), format!("pois/{}-thumb.webp", p.id));
                std::fs::write(args.out.join(&src), big)?;
                std::fs::write(args.out.join(&thumb_src), thumb)?;
                bytes += (big.len() + thumb.len()) as u64;
                let (licence, licence_url, note) = licence(&ph.licence).context("licence")?;
                Some(SitePhoto { src, thumb: thumb_src, width: *width, height: *height, credit: &ph.credit, url: &ph.url, licence, licence_url, note })
            }
            _ => None,
        };
        out.push(SitePoi {
            id: &p.id,
            category: &p.category,
            title: &p.title,
            lon: p.lon,
            lat: p.lat,
            year: &p.year,
            kind: &p.kind,
            text: &p.text,
            sources: &p.sources,
            photo,
            photo_link: p.photo_link.as_ref(),
        });
    }
    let fornsok_count = if args.no_fornsok {
        let _ = std::fs::remove_file(args.out.join("fornsok.json"));
        0
    } else {
        // Remains with a curated pin get no dot of their own.
        let skip: HashSet<String> = src
            .pois
            .iter()
            .flat_map(|p| &p.sources)
            .filter_map(|s| s.url.rsplit_once("/lamning/").map(|(_, uuid)| uuid.to_string()))
            .collect();
        crate::fornsok::publish(&args.raa, &args.out, &skip).await?
    };
    let json = serde_json::to_vec(&serde_json::json!({ "pois": out, "fornsok_count": fornsok_count }))?;
    std::fs::write(args.out.join("pois.json"), &json)?;
    let per_cat: Vec<String> = CATEGORIES.iter().map(|c| format!("{c} {}", src.pois.iter().filter(|p| p.category == *c).count())).collect();
    tracing::info!(
        "points of interest: {} pins ({}; {} placed roughly), {} photos, {:.1} MB images + {} kB pois.json",
        out.len(),
        per_cat.join(", "),
        src.pois.iter().filter(|p| p.approx).count(),
        encoded.len(),
        bytes as f64 / 1e6,
        json.len() / 1024
    );
    Ok(())
}
