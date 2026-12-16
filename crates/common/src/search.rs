//! The viewer's place search, as pure Rust (unit tested on the host, run in the browser):
//! reading typed coordinates, normalising names, and matching a query against the place
//! index that `stitch places` builds.

use std::cmp::Reverse;

// ---------------------------------------------------------------------------------------------
// Coordinates

/// Coordinates read from the search box.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Coords {
    pub lon: f64,
    pub lat: f64,
    /// Typed as SWEREF 99 TM (metres) rather than degrees.
    pub grid: bool,
}

/// Rough box around Sweden: degrees typed without N/E letters must fall inside it, which
/// also tells latitude from longitude (their ranges don't overlap here).
const LAT_SWEDEN: (f64, f64) = (54.0, 70.0);
const LON_SWEDEN: (f64, f64) = (9.0, 25.0);
/// SWEREF 99 TM northings and eastings that can be in Sweden.
const N_SWEDEN: (f64, f64) = (6_050_000.0, 7_750_000.0);
const E_SWEDEN: (f64, f64) = (150_000.0, 1_000_000.0);

#[derive(Clone, Copy, Debug, PartialEq)]
enum Tok {
    /// A number and whether it had a decimal part.
    Num(f64, bool),
    /// N, S, E or W (Swedish Ö/O and V too).
    Hemi(char),
    Deg,
    Min,
    Sec,
}

fn in_range(v: f64, (lo, hi): (f64, f64)) -> bool {
    (lo..=hi).contains(&v)
}

fn hemisphere(word: &str) -> Option<char> {
    Some(match word {
        "N" | "NORR" | "NORD" | "NORTH" => 'N',
        "S" | "SYD" | "SÖDER" | "SOUTH" => 'S',
        "E" | "Ö" | "O" | "ÖST" | "OST" | "ÖSTER" | "EAST" => 'E',
        "W" | "V" | "VÄST" | "VÄSTER" | "WEST" => 'W',
        _ => return None,
    })
}

/// Splits the text into numbers, hemisphere letters and degree/minute/second marks; `None`
/// if it holds anything else (a word, so it's a name).
fn tokens(s: &str) -> Option<Vec<Tok>> {
    let chars: Vec<char> = s.chars().collect();
    let has_dot = s.contains('.');
    let has_space = s.chars().any(|c| c.is_whitespace() || c == ';');
    // A comma between digits is a decimal comma when no number uses a point and the
    // numbers are kept apart by spaces ("57,69427 11,64639"); in "57,69427,11,64639" the
    // first and third are.
    let between_digits = |i: usize| i > 0 && i + 1 < chars.len() && chars[i - 1].is_ascii_digit() && chars[i + 1].is_ascii_digit();
    let digit_commas: Vec<usize> = (0..chars.len()).filter(|&i| chars[i] == ',' && between_digits(i)).collect();
    let decimal_comma = |i: usize| {
        if has_dot || !between_digits(i) {
            return false;
        }
        if has_space {
            return true;
        }
        digit_commas.len() == 3 && (digit_commas[0] == i || digit_commas[2] == i)
    };

    let mut out = Vec::new();
    let mut i = 0;
    while i < chars.len() {
        let c = chars[i];
        let starts_number = c.is_ascii_digit()
            || ((c == '-' || c == '+' || c == '−') && chars.get(i + 1).is_some_and(|d| d.is_ascii_digit()));
        if starts_number {
            let mut text = String::new();
            if c == '-' || c == '−' {
                text.push('-');
                i += 1;
            } else if c == '+' {
                i += 1;
            }
            let mut fraction = false;
            while i < chars.len() {
                let d = chars[i];
                if d.is_ascii_digit() {
                    text.push(d);
                } else if !fraction && (d == '.' || (d == ',' && decimal_comma(i))) && chars.get(i + 1).is_some_and(|n| n.is_ascii_digit()) {
                    text.push('.');
                    fraction = true;
                } else {
                    break;
                }
                i += 1;
            }
            out.push(Tok::Num(text.parse().ok()?, fraction));
            continue;
        }
        if c.is_alphabetic() {
            let start = i;
            while i < chars.len() && chars[i].is_alphabetic() {
                i += 1;
            }
            let word: String = chars[start..i].iter().flat_map(|c| c.to_uppercase()).collect();
            out.push(Tok::Hemi(hemisphere(&word)?));
            continue;
        }
        match c {
            '°' | 'º' | '˚' => out.push(Tok::Deg),
            '\'' | '′' | '’' | '‘' | '`' | '´' => {
                // Two apostrophes are a seconds mark.
                if matches!(chars.get(i + 1), Some('\'' | '′' | '’')) {
                    out.push(Tok::Sec);
                    i += 1;
                } else {
                    out.push(Tok::Min);
                }
            }
            '"' | '″' | '”' | '“' => out.push(Tok::Sec),
            c if c.is_whitespace() || matches!(c, ',' | ';' | '/' | ':') => {}
            _ => return None,
        }
        i += 1;
    }
    Some(out)
}

/// One coordinate: its numbers with their marks, and its hemisphere letter.
#[derive(Default, Debug)]
struct Part {
    nums: Vec<(f64, bool, Option<Tok>)>,
    hemi: Option<char>,
}

impl Part {
    /// Degrees from degrees, minutes and seconds (by mark, else by position).
    fn degrees(&self) -> Option<f64> {
        let n = self.nums.len();
        if n == 0 || n > 3 {
            return None;
        }
        let mut parts = [None; 3];
        for (k, &(v, fraction, mark)) in self.nums.iter().enumerate() {
            let slot = match mark {
                Some(Tok::Deg) => 0,
                Some(Tok::Min) => 1,
                Some(Tok::Sec) => 2,
                _ => k,
            };
            // Only the last number may have a decimal part.
            if slot > 2 || parts[slot].is_some() || (fraction && k + 1 < n) {
                return None;
            }
            parts[slot] = Some(v);
        }
        let d = parts[0]?;
        let (m, s) = (parts[1].unwrap_or(0.0), parts[2].unwrap_or(0.0));
        if parts[2].is_some() && parts[1].is_none() || !(0.0..60.0).contains(&m) || !(0.0..60.0).contains(&s) {
            return None;
        }
        let v = d.abs() + m / 60.0 + s / 3600.0;
        Some(if d < 0.0 { -v } else { v })
    }
}

/// Reads coordinates typed in the search box: decimal degrees ("57.69427, 11.64639", also
/// with decimal commas or longitude first), degrees and minutes (and seconds) with or
/// without marks and N/E letters ("57°41'39"N 11°38'47"E", "57 41.65 N 11 38.78 E"), or
/// SWEREF 99 TM metres ("N 6399619, E 300133", "6399619 300133").
pub fn parse_coords(text: &str) -> Option<Coords> {
    let toks = tokens(text.trim())?;
    let hemis: Vec<usize> = (0..toks.len()).filter(|&i| matches!(toks[i], Tok::Hemi(_))).collect();
    let nums: Vec<usize> = (0..toks.len()).filter(|&i| matches!(toks[i], Tok::Num(..))).collect();
    if nums.len() < 2 || hemis.len() > 2 {
        return None;
    }
    // Where the second coordinate starts (a token index).
    let split = if hemis.len() == 2 {
        if hemis[0] == 0 { hemis[1] } else { hemis[0] + 1 }
    } else {
        let degs: Vec<usize> = (0..toks.len()).filter(|&i| toks[i] == Tok::Deg).collect();
        if degs.len() == 2 && degs[1] > 0 && matches!(toks[degs[1] - 1], Tok::Num(..)) {
            degs[1] - 1
        } else if nums.len() % 2 == 0 {
            // Half the numbers each.
            nums[nums.len() / 2]
        } else {
            return None;
        }
    };
    let mut parts = [Part::default(), Part::default()];
    for (i, t) in toks.iter().enumerate() {
        let p = &mut parts[usize::from(i >= split)];
        match *t {
            Tok::Num(v, f) => p.nums.push((v, f, None)),
            Tok::Hemi(h) => {
                if p.hemi.replace(h).is_some() {
                    return None;
                }
            }
            mark => {
                let last = p.nums.last_mut()?;
                if last.2.replace(mark).is_some() {
                    return None;
                }
            }
        }
    }
    let lat_letter = |h: Option<char>| matches!(h, Some('N' | 'S'));
    let lon_letter = |h: Option<char>| matches!(h, Some('E' | 'W'));
    let [a, b] = &parts;

    // SWEREF 99 TM: one big number each.
    if a.nums.len() == 1 && b.nums.len() == 1 && a.nums[0].2.is_none() && b.nums[0].2.is_none() && a.nums[0].0.abs() > 1000.0 && b.nums[0].0.abs() > 1000.0 {
        let (x, y) = (a.nums[0].0, b.nums[0].0);
        let (n, e) = if lat_letter(a.hemi) || lon_letter(b.hemi) {
            (x, y)
        } else if lon_letter(a.hemi) || lat_letter(b.hemi) {
            (y, x)
        } else if in_range(x, N_SWEDEN) && in_range(y, E_SWEDEN) {
            (x, y)
        } else {
            (y, x)
        };
        if !in_range(n, N_SWEDEN) || !in_range(e, E_SWEDEN) {
            return None;
        }
        let (lon, lat) = crate::sweref::to_lonlat(e, n);
        return Some(Coords { lon, lat, grid: true });
    }

    let (x, y) = (a.degrees()?, b.degrees()?);
    let sign = |v: f64, h: Option<char>| if matches!(h, Some('S' | 'W')) { -v } else { v };
    let (lat, lon) = if a.hemi.is_some() || b.hemi.is_some() {
        let (x, y) = (sign(x, a.hemi), sign(y, b.hemi));
        if lat_letter(a.hemi) || lon_letter(b.hemi) {
            (x, y)
        } else {
            (y, x)
        }
    } else if in_range(x, LAT_SWEDEN) && in_range(y, LON_SWEDEN) {
        (x, y)
    } else if in_range(y, LAT_SWEDEN) && in_range(x, LON_SWEDEN) {
        (y, x)
    } else {
        return None;
    };
    if (a.hemi.is_some() && b.hemi.is_some() && lat_letter(a.hemi) == lat_letter(b.hemi)) || lat.abs() > 90.0 || lon.abs() > 180.0 {
        return None;
    }
    Some(Coords { lon, lat, grid: false })
}

// ---------------------------------------------------------------------------------------------
// Names

/// Lower case without diacritics, punctuation as spaces, single spaces: "Säby Ö" and
/// "saby o" are the same.
pub fn normalize(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut space = false;
    let push = |out: &mut String, t: &str, space: &mut bool| {
        if *space && !out.is_empty() {
            out.push(' ');
        }
        *space = false;
        out.push_str(t);
    };
    for c in s.chars().flat_map(char::to_lowercase) {
        let folded = match c {
            'å' | 'ä' | 'à' | 'á' | 'â' | 'ã' | 'ā' => "a",
            'ö' | 'ø' | 'ó' | 'ò' | 'ô' | 'õ' => "o",
            'é' | 'è' | 'ê' | 'ë' => "e",
            'ü' | 'ú' | 'ù' | 'û' => "u",
            'í' | 'ì' | 'î' | 'ï' => "i",
            'ý' | 'ÿ' => "y",
            'æ' => "ae",
            'ß' => "ss",
            'ç' => "c",
            'ñ' => "n",
            // Dropped without a gap: "S:t", "Matt's", "St.".
            '\'' | '’' | ':' | '.' => continue,
            c if c.is_alphanumeric() => {
                let mut b = [0u8; 4];
                push(&mut out, c.encode_utf8(&mut b), &mut space);
                continue;
            }
            _ => {
                space = true;
                continue;
            }
        };
        push(&mut out, folded, &mut space);
    }
    out
}

/// Fewest edits (insert, delete, substitute, swap two neighbours) that turn `q` into some
/// prefix of `w`, if at most `max`.
pub fn prefix_distance(q: &[u8], w: &[u8], max: usize) -> Option<usize> {
    let (n, m) = (q.len(), w.len());
    // rows[i][j]: q[..i] vs w[..j]; three rows for the swap.
    let mut prev2 = vec![0usize; m + 1];
    let mut prev: Vec<usize> = (0..=m).collect();
    let mut cur = vec![0usize; m + 1];
    for i in 1..=n {
        cur[0] = i;
        let mut row_min = cur[0];
        for j in 1..=m {
            let cost = usize::from(q[i - 1] != w[j - 1]);
            let mut v = (prev[j] + 1).min(cur[j - 1] + 1).min(prev[j - 1] + cost);
            if i > 1 && j > 1 && q[i - 1] == w[j - 2] && q[i - 2] == w[j - 1] {
                v = v.min(prev2[j - 2] + 1);
            }
            cur[j] = v;
            row_min = row_min.min(v);
        }
        if row_min > max {
            return None;
        }
        std::mem::swap(&mut prev2, &mut prev);
        std::mem::swap(&mut prev, &mut cur);
    }
    // `prev` is the last row: q against every prefix of w.
    prev.iter().copied().min().filter(|&d| d <= max)
}

// ---------------------------------------------------------------------------------------------
// The index

/// A house number of a street.
#[derive(Clone, Debug)]
pub struct HouseNumber {
    pub label: String,
    pub lon: f64,
    pub lat: f64,
}

/// A searchable place.
#[derive(Clone, Debug)]
pub struct Entry {
    pub name: String,
    /// Index into the index's kinds ("ort", "ö", "gata", ...).
    pub kind: u8,
    /// Index into the parents (kommun or post town); `u16::MAX` for none.
    pub parent: u16,
    pub lon: f64,
    pub lat: f64,
    /// Zoom to show it at.
    pub zoom: f32,
    /// Importance, 0 (a skerry) to 9 (a city).
    pub rank: u8,
    /// A street's house numbers (empty for everything else).
    pub numbers: Vec<HouseNumber>,
}

/// One suggestion: an entry, or one house number of a street.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Hit {
    pub entry: u32,
    pub number: Option<u32>,
    /// Match quality, lower is better: 0 exact, 1 start of the name, 2 start of a word,
    /// 3 or more with typos.
    pub tier: u8,
}

/// The entries with their normalised names and a sorted word list, so a keystroke is a
/// binary search plus a check of the entries it finds.
pub struct Matcher {
    pub entries: Vec<Entry>,
    pub parents: Vec<String>,
    norm: Vec<Box<str>>,
    parent_words: Vec<Vec<Box<str>>>,
    /// Every word of every name, with its entry, sorted.
    words: Vec<(Box<str>, u32)>,
    /// Normalised house numbers per entry (same order as `numbers`).
    number_norm: Vec<Vec<Box<str>>>,
}

/// Fewest characters of the first word before typos are forgiven.
const FUZZY_MIN: usize = 4;

impl Matcher {
    pub fn new(entries: Vec<Entry>, parents: Vec<String>) -> Self {
        let norm: Vec<Box<str>> = entries.iter().map(|e| normalize(&e.name).into_boxed_str()).collect();
        let mut words: Vec<(Box<str>, u32)> = Vec::new();
        for (i, n) in norm.iter().enumerate() {
            let mut seen: Vec<&str> = Vec::new();
            for w in n.split(' ').filter(|w| !w.is_empty()) {
                if !seen.contains(&w) {
                    seen.push(w);
                    words.push((w.into(), i as u32));
                }
            }
        }
        words.sort_unstable();
        let parent_words = parents.iter().map(|p| normalize(p).split(' ').filter(|w| !w.is_empty()).map(Into::into).collect()).collect();
        let number_norm = entries.iter().map(|e| e.numbers.iter().map(|h| normalize(&h.label).replace(' ', "").into_boxed_str()).collect()).collect();
        Self { entries, parents, norm, parent_words, words, number_norm }
    }

    pub fn parent(&self, e: &Entry) -> Option<&str> {
        self.parents.get(e.parent as usize).map(String::as_str)
    }

    /// The best `limit` suggestions for `query`, nearest `near` (lon, lat) first among
    /// equally good ones.
    pub fn search(&self, query: &str, near: Option<(f64, f64)>, limit: usize) -> Vec<Hit> {
        let q = normalize(query);
        let toks: Vec<&str> = q.split(' ').filter(|t| !t.is_empty()).collect();
        let (nums, words): (Vec<&str>, Vec<&str>) = toks.iter().partition(|t| t.as_bytes()[0].is_ascii_digit());
        let Some(&key) = words.first() else { return Vec::new() };
        let rest = &words[1..];
        let phrase = words.join(" ");

        // entry -> tier
        let mut found: Vec<(u32, u8)> = Vec::new();
        let start = self.words.partition_point(|(w, _)| w.as_ref() < key);
        let mut ids: Vec<u32> = self.words[start..].iter().take_while(|(w, _)| w.starts_with(key)).map(|(_, id)| *id).collect();
        ids.sort_unstable();
        ids.dedup();
        for id in ids {
            let name = &self.norm[id as usize];
            let tier = if name.as_ref() == phrase {
                0
            } else if name.starts_with(&phrase) {
                1
            } else if rest.iter().all(|t| self.word_matches(id, t, 0)) {
                2
            } else {
                continue;
            };
            found.push((id, tier));
        }

        // Typos, only when nothing matches as typed: words starting with the same letter, a
        // letter (two in long words) off.
        if found.is_empty() && key.len() >= FUZZY_MIN {
            let first = key.as_bytes()[0];
            let lo = self.words.partition_point(|(w, _)| w.as_bytes()[0] < first);
            let hi = self.words.partition_point(|(w, _)| w.as_bytes()[0] <= first);
            let max = if key.len() >= 8 { 2 } else { 1 };
            let mut fuzzy: Vec<(u32, u8)> = Vec::new();
            for (w, id) in &self.words[lo..hi] {
                if w.starts_with(key) {
                    continue;
                }
                let Some(d) = prefix_distance(key.as_bytes(), w.as_bytes(), max) else { continue };
                if rest.iter().all(|t| self.word_matches(*id, t, 1)) {
                    fuzzy.push((*id, 2 + d as u8));
                }
            }
            fuzzy.sort_unstable();
            fuzzy.dedup_by_key(|f| f.0);
            found.extend(fuzzy.into_iter().filter(|(id, _)| !found.iter().any(|f| f.0 == *id)).collect::<Vec<_>>());
        }

        // House numbers: a street with a number typed lists its matching numbers.
        let mut hits: Vec<(Hit, u32)> = Vec::new();
        for (id, tier) in found {
            let e = &self.entries[id as usize];
            match nums.first() {
                Some(num) if !e.numbers.is_empty() => {
                    let mut matching: Vec<(bool, u32)> = self.number_norm[id as usize]
                        .iter()
                        .enumerate()
                        .filter(|(_, n)| n.starts_with(num))
                        .map(|(k, n)| (n.as_ref() != *num, k as u32))
                        .collect();
                    if matching.is_empty() {
                        // No such number: the street itself.
                        hits.push((Hit { entry: id, number: None, tier }, 0));
                        continue;
                    }
                    matching.sort_by_key(|&(inexact, k)| (inexact, house_order(&e.numbers[k as usize].label)));
                    for (order, (_, k)) in matching.into_iter().enumerate() {
                        hits.push((Hit { entry: id, number: Some(k), tier }, order as u32));
                    }
                }
                Some(_) if !nums.iter().all(|t| self.word_matches(id, t, 0)) => {}
                _ => hits.push((Hit { entry: id, number: None, tier }, 0)),
            }
        }

        let dist = |h: &Hit| {
            let e = &self.entries[h.entry as usize];
            let (lon, lat) = match h.number {
                Some(k) => (e.numbers[k as usize].lon, e.numbers[k as usize].lat),
                None => (e.lon, e.lat),
            };
            near.map_or(0.0, |(x, y)| ((lon - x) * y.to_radians().cos()).hypot(lat - y))
        };
        // A street's numbers stay together, in order.
        let mut keyed: Vec<_> = hits
            .into_iter()
            .map(|(h, order)| {
                let e = &self.entries[h.entry as usize];
                let d = dist(&Hit { number: None, ..h });
                (h.tier, Reverse(e.rank), (d * 1e6) as u64, h.entry, order, h)
            })
            .collect();
        keyed.sort_unstable_by_key(|k| (k.0, k.1, k.2, k.3, k.4));
        keyed.into_iter().take(limit).map(|k| k.5).collect()
    }

    /// Whether `t` starts a word of the entry's name or its parent's (with `typos` edits).
    fn word_matches(&self, id: u32, t: &str, typos: usize) -> bool {
        let name = &self.norm[id as usize];
        let parent = self.parent_words.get(self.entries[id as usize].parent as usize);
        let ok = |w: &str| w.starts_with(t) || (typos > 0 && t.len() >= FUZZY_MIN && prefix_distance(t.as_bytes(), w.as_bytes(), typos).is_some());
        name.split(' ').any(ok) || parent.is_some_and(|p| p.iter().any(|w| ok(w)))
    }
}

/// Sort key of a house number: "3" < "3A" < "12".
fn house_order(label: &str) -> (u32, String) {
    let digits: String = label.chars().take_while(char::is_ascii_digit).collect();
    (digits.parse().unwrap_or(u32::MAX), label[digits.len()..].to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(c: Option<Coords>, lat: f64, lon: f64) -> bool {
        c.is_some_and(|c| (c.lat - lat).abs() < 1e-4 && (c.lon - lon).abs() < 1e-4)
    }

    #[test]
    fn decimal_degrees() {
        for s in ["57.69427, 11.64639", "57.69427 11.64639", "57,69427 11,64639", "57,69427, 11,64639", "57.69427,11.64639", "57,69427,11,64639", "11.64639, 57.69427", "11,64639 57,69427", " 57.69427;11.64639 ", "57.69427N 11.64639E", "N57.69427 E11.64639", "57.69427° N, 11.64639° E", "57.69427 n 11.64639 ö"] {
            assert!(close(parse_coords(s), 57.69427, 11.64639), "{s}: {:?}", parse_coords(s));
        }
        assert!(!parse_coords("57.69427, 11.64639").unwrap().grid);
        // West and south with letters.
        assert!(close(parse_coords("40.5 N 74.25 W"), 40.5, -74.25));
        assert!(close(parse_coords("33.9 S, 18.4 E"), -33.9, 18.4));
    }

    #[test]
    fn degrees_minutes_seconds() {
        let lat = 57.0 + 41.0 / 60.0 + 39.0 / 3600.0;
        let lon = 11.0 + 38.0 / 60.0 + 47.0 / 3600.0;
        for s in ["57°41'39\"N 11°38'47\"E", "57°41′39″N 11°38′47″E", "N 57°41'39\" E 11°38'47\"", "57° 41' 39\" N, 11° 38' 47\" E", "57 41 39 N 11 38 47 E", "57 41 39 11 38 47", "57°41'39'' 11°38'47''"] {
            assert!(close(parse_coords(s), lat, lon), "{s}: {:?}", parse_coords(s));
        }
        let (lat, lon) = (57.0 + 41.65 / 60.0, 11.0 + 38.78 / 60.0);
        for s in ["57 41.65 N 11 38.78 E", "57°41.65' 11°38.78'", "N 57 41,65 E 11 38,78", "57 41.65 11 38.78", "57°41.65'N, 11°38.78'E"] {
            assert!(close(parse_coords(s), lat, lon), "{s}: {:?}", parse_coords(s));
        }
    }

    #[test]
    fn sweref() {
        let (lon, lat) = crate::sweref::to_lonlat(300133.0, 6399619.0);
        for s in ["N 6399619, E 300133", "6399619 300133", "300133 6399619", "E 300133 N 6399619", "6399619, 300133", "n6399619 e300133", "6399619,300133"] {
            let c = parse_coords(s);
            assert!(close(c, lat, lon) && c.unwrap().grid, "{s}: {c:?}");
        }
    }

    #[test]
    fn not_coordinates() {
        for s in ["Hönö", "Storgatan 3", "E6", "57", "1 2", "12 34", "57.5", "Säby 12", "N 6399619", "57°41'39\"N", "1000 2000", "57.6 11.6 12.1", "57 61 11 38", "N 57.6 N 11.6"] {
            assert_eq!(parse_coords(s), None, "{s}");
        }
    }

    #[test]
    fn normalising() {
        assert_eq!(normalize("Säby Ö"), "saby o");
        assert_eq!(normalize("  Hönö   Klåva "), "hono klava");
        assert_eq!(normalize("S:t Anna-Kyrka"), "st anna kyrka");
        assert_eq!(normalize("Café Ærø"), "cafe aero");
        assert_eq!(normalize("ÅÄÖ"), "aao");
    }

    #[test]
    fn typo_distance() {
        assert_eq!(prefix_distance(b"stenstugan", b"stenstugan", 1), Some(0));
        assert_eq!(prefix_distance(b"stensugan", b"stenstugan", 1), Some(1));
        assert_eq!(prefix_distance(b"setn", b"stenstugan", 1), Some(1));
        assert_eq!(prefix_distance(b"kyrkesnd", b"kyrkesund", 1), Some(1));
        assert_eq!(prefix_distance(b"hono", b"hamn", 1), None);
        assert_eq!(prefix_distance(b"skarhamm", b"skarhamn", 1), Some(1));
    }

    fn entry(name: &str, kind: u8, rank: u8, parent: u16, lon: f64, lat: f64) -> Entry {
        Entry { name: name.into(), kind, parent, lon, lat, zoom: 14.0, rank, numbers: Vec::new() }
    }

    fn matcher() -> Matcher {
        let mut street = entry("Storgatan", 9, 1, 1, 11.56, 58.03);
        street.numbers = ["12", "3", "3A", "30", "1"].iter().map(|l| HouseNumber { label: l.to_string(), lon: 11.56, lat: 58.03 }).collect();
        let entries = vec![
            entry("Hönö", 0, 6, 0, 11.65, 57.69),
            entry("Hönö Klåva", 1, 4, 0, 11.64, 57.69),
            entry("Säby", 1, 4, 1, 11.60, 58.03),
            entry("Säby ö", 2, 2, 1, 11.58, 58.02),
            entry("Stenstugan", 3, 1, 1, 11.55, 58.0),
            entry("Kärr", 3, 1, 2, 11.8, 58.1),
            entry("Kärr", 3, 1, 1, 11.6, 58.0),
            entry("Ångaren Sydland går på grund", 4, 3, 0, 11.59, 57.69),
            entry("Skärhamn", 0, 7, 1, 11.55, 58.02),
            street,
        ];
        Matcher::new(entries, vec!["Öckerö".into(), "Tjörn".into(), "Orust".into()])
    }

    fn names(m: &Matcher, q: &str, near: Option<(f64, f64)>) -> Vec<String> {
        m.search(q, near, 8)
            .iter()
            .map(|h| {
                let e = &m.entries[h.entry as usize];
                match h.number {
                    Some(k) => format!("{} {}", e.name, e.numbers[k as usize].label),
                    None => format!("{}/{}", e.name, m.parent(e).unwrap_or("")),
                }
            })
            .collect()
    }

    #[test]
    fn matching() {
        let m = matcher();
        assert_eq!(names(&m, "hönö", None), ["Hönö/Öckerö", "Hönö Klåva/Öckerö"]);
        assert_eq!(names(&m, "HONO", None)[0], "Hönö/Öckerö");
        assert_eq!(names(&m, "säby", None), ["Säby/Tjörn", "Säby ö/Tjörn"]);
        assert_eq!(names(&m, "saby o", None), ["Säby ö/Tjörn"]);
        // A word inside the name.
        assert_eq!(names(&m, "klåva", None), ["Hönö Klåva/Öckerö"]);
        assert_eq!(names(&m, "sydland", None), ["Ångaren Sydland går på grund/Öckerö"]);
        // Typos.
        assert_eq!(names(&m, "stensugan", None), ["Stenstugan/Tjörn"]);
        assert_eq!(names(&m, "skärhamm", None), ["Skärhamn/Tjörn"]);
        // The parent narrows it down; otherwise the nearest comes first.
        assert_eq!(names(&m, "kärr orust", None), ["Kärr/Orust"]);
        assert_eq!(names(&m, "kärr", Some((11.6, 58.0))), ["Kärr/Tjörn", "Kärr/Orust"]);
        assert_eq!(names(&m, "kärr", Some((11.8, 58.1))), ["Kärr/Orust", "Kärr/Tjörn"]);
        // More important first among equally good matches.
        assert_eq!(names(&m, "sk", None), ["Skärhamn/Tjörn"]);
        assert!(names(&m, "xyz", None).is_empty());
        assert!(names(&m, "12", None).is_empty());
    }

    #[test]
    fn house_numbers() {
        let m = matcher();
        assert_eq!(names(&m, "storgatan", None), ["Storgatan/Tjörn"]);
        assert_eq!(names(&m, "storgatan 3", None), ["Storgatan 3", "Storgatan 3A", "Storgatan 30"]);
        assert_eq!(names(&m, "storg 3a", None), ["Storgatan 3A"]);
        assert_eq!(names(&m, "storgatan 1", None), ["Storgatan 1", "Storgatan 12"]);
        // No such number: the street.
        assert_eq!(names(&m, "storgatan 99", None), ["Storgatan/Tjörn"]);
        // A number only goes with streets.
        assert!(names(&m, "säby 3", None).is_empty());
    }
}
