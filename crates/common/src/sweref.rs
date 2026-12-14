//! SWEREF 99 TM (EPSG:3006) <-> WGS84/ETRS89 lon/lat.
//!
//! Gauss-Krüger formulas as published by Lantmäteriet ("Gauss Konforma projektion").
//! Accuracy is well below a millimetre inside Sweden, far better than we need.

const A: f64 = 6_378_137.0;
const F: f64 = 1.0 / 298.257_222_101;
const LON0: f64 = 15.0;
const K0: f64 = 0.9996;
const FALSE_N: f64 = 0.0;
const FALSE_E: f64 = 500_000.0;

struct Consts {
    a_roof: f64,
    e2: f64,
    beta: [f64; 4],
    delta: [f64; 4],
}

fn consts() -> Consts {
    let e2 = F * (2.0 - F);
    let n = F / (2.0 - F);
    let (n2, n3, n4) = (n * n, n * n * n, n * n * n * n);
    Consts {
        a_roof: A / (1.0 + n) * (1.0 + n2 / 4.0 + n4 / 64.0),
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

/// lon/lat in degrees -> (easting, northing) in metres.
pub fn to_grid(lon: f64, lat: f64) -> (f64, f64) {
    let c = consts();
    let e2 = c.e2;
    let ca = e2;
    let cb = (5.0 * e2 * e2 - e2.powi(3)) / 6.0;
    let cc = (104.0 * e2.powi(3) - 45.0 * e2.powi(4)) / 120.0;
    let cd = 1237.0 * e2.powi(4) / 1260.0;

    let phi = lat.to_radians();
    let dl = (lon - LON0).to_radians();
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
    (K0 * c.a_roof * y + FALSE_E, K0 * c.a_roof * x + FALSE_N)
}

/// (easting, northing) in metres -> (lon, lat) in degrees.
pub fn to_lonlat(e: f64, n: f64) -> (f64, f64) {
    let c = consts();
    let e2 = c.e2;
    let ca = e2 + e2.powi(2) + e2.powi(3) + e2.powi(4);
    let cb = -(7.0 * e2.powi(2) + 17.0 * e2.powi(3) + 30.0 * e2.powi(4)) / 6.0;
    let cc = (224.0 * e2.powi(3) + 889.0 * e2.powi(4)) / 120.0;
    let cd = -(4279.0 * e2.powi(4)) / 1260.0;

    let xi = (n - FALSE_N) / (K0 * c.a_roof);
    let eta = (e - FALSE_E) / (K0 * c.a_roof);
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
    (LON0 + dl.to_degrees(), phi.to_degrees())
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
