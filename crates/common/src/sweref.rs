//! SWEREF 99 TM (EPSG:3006) <-> WGS84/ETRS89 lon/lat, and the same for RT90 2.5 gon V
//! (EPSG:3021, Lantmäteriet's older grid, still used by the historical orthophotos).
//!
//! Gauss-Krüger formulas as published by Lantmäteriet ("Gauss Konforma projektion").
//! Accuracy is well below a millimetre for SWEREF 99 TM. RT90 uses Lantmäteriet's "direct"
//! parameters, which go straight from SWEREF 99 lon/lat to RT90 on the GRS 80 ellipsoid
//! without a datum shift; they agree with the official transformation to about a metre.
//! `RT90_BESSEL` is the grid's own definition, from RT 90 lon/lat on the Bessel ellipsoid
//! (what older maps print, e.g. the 1930s economic map's graticule).

/// GRS 80: semi-major axis and flattening.
const GRS80: (f64, f64) = (6_378_137.0, 1.0 / 298.257_222_101);
/// Bessel 1841 (RT 90 and the triangulations before it).
const BESSEL: (f64, f64) = (6_377_397.155, 1.0 / 299.152_812_8);

/// A transverse Mercator grid.
pub struct Grid {
    pub lon0: f64,
    pub k0: f64,
    pub false_n: f64,
    pub false_e: f64,
    /// The ellipsoid's semi-major axis (m) and flattening.
    pub ellipsoid: (f64, f64),
}

pub const SWEREF99_TM: Grid = Grid { lon0: 15.0, k0: 0.9996, false_n: 0.0, false_e: 500_000.0, ellipsoid: GRS80 };

/// RT90 2.5 gon V via Lantmäteriet's direct parameters from SWEREF 99.
pub const RT90: Grid =
    Grid { lon0: 15.0 + 48.0 / 60.0 + 22.624_306 / 3600.0, k0: 1.000_005_610_24, false_n: -667.711, false_e: 1_500_064.274, ellipsoid: GRS80 };

/// RT90 2.5 gon V from RT 90's own lon/lat (Bessel 1841). Its central meridian is 2.5 gon
/// (2°15′) west of Stockholm's old observatory, which older Swedish maps count longitude from.
pub const RT90_BESSEL: Grid = Grid { lon0: 15.0 + 48.0 / 60.0 + 29.8 / 3600.0, k0: 1.0, false_n: 0.0, false_e: 1_500_000.0, ellipsoid: BESSEL };

struct Consts {
    a_roof: f64,
    e2: f64,
    beta: [f64; 4],
    delta: [f64; 4],
}

fn consts((a, f): (f64, f64)) -> Consts {
    let e2 = f * (2.0 - f);
    let n = f / (2.0 - f);
    let (n2, n3, n4) = (n * n, n * n * n, n * n * n * n);
    Consts {
        a_roof: a / (1.0 + n) * (1.0 + n2 / 4.0 + n4 / 64.0),
        e2,
        beta: [
            n / 2.0 - 2.0 * n2 / 3.0 + 5.0 * n3 / 16.0 + 41.0 * n4 / 180.0,
            13.0 * n2 / 48.0 - 3.0 * n3 / 5.0 + 557.0 * n4 / 1440.0,
            61.0 * n3 / 240.0 - 103.0 * n4 / 140.0,
            49561.0 * n4 / 161280.0,
        ],
        delta: [
            n / 2.0 - 2.0 * n2 / 3.0 + 37.0 * n3 / 96.0 - n4 / 360.0,
            n2 / 48.0 + n3 / 15.0 - 437.0 * n4 / 1440.0,
            17.0 * n3 / 480.0 - 37.0 * n4 / 840.0,
            4397.0 * n4 / 161280.0,
        ],
    }
}

/// lon/lat in degrees -> SWEREF 99 TM (easting, northing) in metres.
pub fn to_grid(lon: f64, lat: f64) -> (f64, f64) {
    SWEREF99_TM.to_grid(lon, lat)
}

/// SWEREF 99 TM (easting, northing) in metres -> (lon, lat) in degrees.
pub fn to_lonlat(e: f64, n: f64) -> (f64, f64) {
    SWEREF99_TM.to_lonlat(e, n)
}

impl Grid {
    /// lon/lat in degrees -> (easting, northing) in metres.
    pub fn to_grid(&self, lon: f64, lat: f64) -> (f64, f64) {
        let c = consts(self.ellipsoid);
        let e2 = c.e2;
        let ca = e2;
        let cb = (5.0 * e2 * e2 - e2.powi(3)) / 6.0;
        let cc = (104.0 * e2.powi(3) - 45.0 * e2.powi(4)) / 120.0;
        let cd = 1237.0 * e2.powi(4) / 1260.0;

        let phi = lat.to_radians();
        let dl = (lon - self.lon0).to_radians();
        let s2 = phi.sin().powi(2);
        let phi_star = phi - phi.sin() * phi.cos() * (ca + cb * s2 + cc * s2 * s2 + cd * s2.powi(3));
        let xi = (phi_star.tan() / dl.cos()).atan();
        let eta = (phi_star.cos() * dl.sin()).atanh();

        let mut x = xi;
        let mut y = eta;
        for (i, b) in c.beta.iter().enumerate() {
            let k = 2.0 * (i as f64 + 1.0);
            x += b * (k * xi).sin() * (k * eta).cosh();
            y += b * (k * xi).cos() * (k * eta).sinh();
        }
        (self.k0 * c.a_roof * y + self.false_e, self.k0 * c.a_roof * x + self.false_n)
    }

    /// (easting, northing) in metres -> (lon, lat) in degrees.
    pub fn to_lonlat(&self, e: f64, n: f64) -> (f64, f64) {
        let c = consts(self.ellipsoid);
        let e2 = c.e2;
        let ca = e2 + e2.powi(2) + e2.powi(3) + e2.powi(4);
        let cb = -(7.0 * e2.powi(2) + 17.0 * e2.powi(3) + 30.0 * e2.powi(4)) / 6.0;
        let cc = (224.0 * e2.powi(3) + 889.0 * e2.powi(4)) / 120.0;
        let cd = -(4279.0 * e2.powi(4)) / 1260.0;

        let xi = (n - self.false_n) / (self.k0 * c.a_roof);
        let eta = (e - self.false_e) / (self.k0 * c.a_roof);
        let mut xp = xi;
        let mut ep = eta;
        for (i, d) in c.delta.iter().enumerate() {
            let k = 2.0 * (i as f64 + 1.0);
            xp -= d * (k * xi).sin() * (k * eta).cosh();
            ep -= d * (k * xi).cos() * (k * eta).sinh();
        }
        let phi_star = (xp.sin() / ep.cosh()).asin();
        let dl = (ep.sinh() / xp.cos()).atan();
        let s2 = phi_star.sin().powi(2);
        let phi = phi_star + phi_star.sin() * phi_star.cos() * (ca + cb * s2 + cc * s2 * s2 + cd * s2.powi(3));
        (self.lon0 + dl.to_degrees(), phi.to_degrees())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trip() {
        for &(lon, lat) in &[(11.65, 58.05), (18.07, 59.33), (13.0, 55.6), (20.2, 67.85)] {
            let (e, n) = to_grid(lon, lat);
            let (lon2, lat2) = to_lonlat(e, n);
            assert!((lon - lon2).abs() < 1e-9 && (lat - lat2).abs() < 1e-9, "{lon},{lat} -> {lon2},{lat2}");
        }
    }

    #[test]
    fn rt90_matches_lantmateriet() {
        // COG o08c7c_c64 covers RT90 1310000–1315000 E, 6485000–6490000 N; Lantmäteriet's
        // STAC catalogue gives its WGS84 bbox. (The files' own TOWGS84 parameters, as gdalinfo
        // applies them, are ~150 m off: a rotation sign convention mix-up.)
        let corners = [(1_310_000.0, 6_485_000.0), (1_315_000.0, 6_485_000.0), (1_310_000.0, 6_490_000.0), (1_315_000.0, 6_490_000.0)]
            .map(|(e, n)| RT90.to_lonlat(e, n));
        let bbox = corners.iter().fold([f64::MAX, f64::MAX, f64::MIN, f64::MIN], |b, &(lo, la)| [b[0].min(lo), b[1].min(la), b[2].max(lo), b[3].max(la)]);
        let stac = [12.546_507_1, 58.446_601_0, 12.636_222_3, 58.493_603_3];
        for (got, want) in bbox.iter().zip(stac) {
            assert!((got - want).abs() < 5e-5, "{bbox:?} vs {stac:?}");
        }
        let (lon, lat) = RT90.to_lonlat(1_312_345.0, 6_487_654.0);
        let (e, n) = RT90.to_grid(lon, lat);
        assert!((e - 1_312_345.0).abs() < 1e-3 && (n - 6_487_654.0).abs() < 1e-3, "{e} {n}");
    }

    #[test]
    fn rt90_bessel() {
        for &(lon, lat) in &[(11.65, 57.7), (15.81, 62.0), (20.2, 67.85)] {
            let (e, n) = RT90_BESSEL.to_grid(lon, lat);
            let (lon2, lat2) = RT90_BESSEL.to_lonlat(e, n);
            assert!((lon - lon2).abs() < 1e-9 && (lat - lat2).abs() < 1e-9, "{lon},{lat} -> {lon2},{lat2}");
        }
        // A point printed on the 1930s economic map's graticule (6°30′ west of Stockholm,
        // 57°45′ N) lands within ~100 m of where the same lon/lat would be on GRS 80.
        let lon = 18.0 + 3.0 / 60.0 + 29.8 / 3600.0 - 6.5;
        let (e, n) = RT90_BESSEL.to_grid(lon, 57.75);
        let (e2, n2) = RT90.to_grid(lon, 57.75);
        assert!((e - e2).hypot(n - n2) < 250.0, "{e} {n} vs {e2} {n2}");
    }

    #[test]
    fn central_meridian() {
        // On the central meridian easting is exactly the false easting.
        let (e, _) = to_grid(15.0, 60.0);
        assert!((e - 500_000.0).abs() < 1e-6);
    }

    #[test]
    fn lands_on_tjorn() {
        // Exposure point of mO_30_v21_608 (1930), which is on Tjörn.
        let (lon, lat) = to_lonlat(305_210.0, 6_439_754.0);
        assert!((57.95..58.15).contains(&lat) && (11.5..11.85).contains(&lon), "{lon} {lat}");
    }
}
