//! Client for Lantmäteriet's image metadata and thumbnail APIs, authenticated
//! with the anonymous token GeoLex hands every visitor via its `/settings` endpoint.

use anyhow::{Context, Result, bail};
use common::CameraInfo;
use reqwest::StatusCode;
use serde::Deserialize;
use serde_json::{Value, json};
use tokio::sync::{RwLock, Semaphore};

const SETTINGS_URL: &str = "https://geolex.lantmateriet.se/settings";
/// The geometry search silently truncates at this many hits.
pub const RESULT_CAP: usize = 1000;

#[derive(Clone, Debug)]
struct Config {
    token: String,
    flygbild_url: String,
    preview_url: String,
}

pub struct Upstream {
    http: reqwest::Client,
    config: RwLock<Option<Config>>,
    /// Keeps us from hammering their API when many tiles/strips are cold.
    permits: Semaphore,
    /// The thumbnail service answers 503 quickly under load, so it gets its own, smaller limit.
    preview_permits: Semaphore,
}

/// Bare search hit; the geometry search only returns a handful of properties.
#[derive(Clone, Debug, serde::Serialize, Deserialize)]
pub struct Hit {
    pub id: String,
    pub bild_id: String,
    pub year: u16,
    pub e: f64,
    pub n: f64,
}

pub enum Search {
    Hits(Vec<Hit>),
    /// Hit the result cap or the API's area limit; caller should split the area.
    TooMany,
}

fn with_slash(mut s: String) -> String {
    if !s.ends_with('/') {
        s.push('/');
    }
    s
}

impl Upstream {
    pub fn new() -> Self {
        Self {
            http: reqwest::Client::builder()
                .user_agent("historic-maps (personal viewer)")
                .build()
                .expect("http client"),
            config: RwLock::new(None),
            permits: Semaphore::new(6),
            preview_permits: Semaphore::new(3),
        }
    }

    async fn config(&self) -> Result<Config> {
        if let Some(c) = self.config.read().await.clone() {
            return Ok(c);
        }
        let v: Value = self.http.get(SETTINGS_URL).send().await?.error_for_status()?.json().await?;
        let s = |k: &str| v.pointer(k).and_then(Value::as_str).map(str::to_string).with_context(|| format!("settings missing {k}"));
        let c = Config {
            token: s("/metadata/token")?,
            flygbild_url: with_slash(s("/flygbildServiceUrl")?),
            preview_url: with_slash(s("/previewServiceUrl")?),
        };
        tracing::info!("fetched GeoLex settings");
        *self.config.write().await = Some(c.clone());
        Ok(c)
    }

    /// Sends an authenticated request, refreshing the token once on 401.
    async fn authed(&self, build: impl Fn(&Config) -> reqwest::RequestBuilder) -> Result<reqwest::Response> {
        let _permit = self.permits.acquire().await?;
        for attempt in 0..2 {
            let c = self.config().await?;
            let resp = build(&c).bearer_auth(&c.token).send().await?;
            if resp.status() == StatusCode::UNAUTHORIZED && attempt == 0 {
                tracing::warn!("token rejected, refreshing");
                *self.config.write().await = None;
                continue;
            }
            return Ok(resp);
        }
        unreachable!()
    }

    /// Photos whose exposure point lies in the SWEREF 99 TM rectangle.
    pub async fn search(&self, (min_e, min_n, max_e, max_n): (f64, f64, f64, f64), years: (u16, u16)) -> Result<Search> {
        // The API wants [northing, easting] pairs.
        let ring = [[min_n, min_e], [max_n, min_e], [max_n, max_e], [min_n, max_e], [min_n, min_e]];
        let body = json!({
            "geometri": { "type": "Polygon", "coordinates": [ring] },
            "arsintervall": [years.0, years.1],
        });
        let resp = self.authed(|c| self.http.post(format!("{}geometri", c.flygbild_url)).json(&body)).await?;
        let status = resp.status();
        let v: Value = resp.json().await.unwrap_or(Value::Null);
        if status == StatusCode::BAD_REQUEST && v.to_string().contains("too large") {
            return Ok(Search::TooMany);
        }
        if !status.is_success() {
            bail!("search failed: {status} {v}");
        }
        let features = v["features"].as_array().cloned().unwrap_or_default();
        if features.len() >= RESULT_CAP {
            return Ok(Search::TooMany);
        }
        let hits = features
            .iter()
            .filter_map(|f| {
                let p = &f["properties"];
                let c = f["geometry"]["coordinates"].as_array()?;
                Some(Hit {
                    id: f["id"].as_str()?.to_string(),
                    bild_id: p["bildId"].as_str()?.to_string(),
                    year: p["flygfotoar"].as_u64()? as u16,
                    e: c.first()?.as_f64()?,
                    n: c.get(1)?.as_f64()?,
                })
            })
            .collect();
        Ok(Search::Hits(hits))
    }

    /// Full metadata for one photo; we only keep the camera part.
    pub async fn camera(&self, uuid: &str) -> Result<CameraInfo> {
        let resp = self.authed(|c| self.http.get(format!("{}{uuid}", c.flygbild_url))).await?;
        let v: Value = resp.error_for_status()?.json().await?;
        let p = &v["features"][0]["properties"];
        let s = |k: &str| p[k].as_str().map(str::to_string);
        Ok(CameraInfo {
            altitude_m: p["flyghojd"].as_f64(),
            focal_mm: p["kamerakonstant"].as_f64(),
            camera: s("kamera"),
            camera_type: s("kameratyp"),
            film: s("filmbeteckning"),
        })
    }

    /// Preview JPEG (~700 px) for a photo. The thumbnail service needs no token.
    pub async fn preview(&self, bild_id: &str) -> Result<Vec<u8>> {
        #[derive(Deserialize)]
        struct Link {
            id: String,
            #[serde(rename = "imageType")]
            image_type: String,
        }
        let base = self.config().await?.preview_url;
        let _permit = self.preview_permits.acquire().await?;
        let links: Vec<Link> = self.get_retrying(&format!("{base}{bild_id}")).await?.json().await?;
        // The list also contains the strip's flight path map; we want the photo itself.
        let link = links
            .iter()
            .find(|l| l.id == bild_id && l.image_type != "FLIGHTPATH")
            .or_else(|| links.iter().find(|l| l.image_type != "FLIGHTPATH"))
            .context("no preview for this photo")?;
        let url = format!("{base}{}/{}", link.id, link.image_type);
        Ok(self.get_retrying(&url).await?.bytes().await?.to_vec())
    }

    /// GET that backs off and retries when the server says it's overloaded.
    async fn get_retrying(&self, url: &str) -> Result<reqwest::Response> {
        let mut delay = std::time::Duration::from_millis(500);
        for _ in 0..5 {
            let resp = self.http.get(url).send().await?;
            let s = resp.status();
            if s != StatusCode::SERVICE_UNAVAILABLE && s != StatusCode::TOO_MANY_REQUESTS {
                return Ok(resp.error_for_status()?);
            }
            tokio::time::sleep(delay).await;
            delay *= 2;
        }
        bail!("{url}: still overloaded after retries")
    }
}
