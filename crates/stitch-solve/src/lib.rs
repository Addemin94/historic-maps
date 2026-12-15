//! Global placement of all photos from pair matches.
//!
//! Every photo gets a pixel-to-ground [`Similarity`]. Internally a photo's unknowns are
//! `p = (a, b, ce, cn)`, with pixel coordinates measured from the image centre and ground
//! coordinates from a common origin:
//!
//! ```text
//! e = ce + a*x + b*y,  n = cn + b*x - a*y
//! ```
//!
//! Everything is linear in `p`, so the solve is sparse weighted linear least squares over
//! - pair terms `S_a(pa) - S_b(pb)` for every correspondence (2 equations per point),
//! - weak anchor terms pulling the 4 image corners of a satellite-matched photo towards
//!   where that match puts them,
//! - the root photo, whose centre is held in place (and, when no anchors can settle the
//!   map's rotation and scale, its rotation and scale too),
//!
//! solved through the normal equations with block-Jacobi preconditioned conjugate gradients.
//!
//! Robustness: the solve starts from a placement grown outwards from the root, where each
//! new photo must agree with all of its already placed neighbours, so pairs that contradict
//! the others stand out before the first solve. Then iteratively reweighted least squares
//! (Cauchy weights per pair and per anchor, with a shrinking scale) and finally hard
//! rejection of the outliers and a clean solve.
//!
//! It runs twice: first floating on the anchors alone, which judges the anchors without
//! favouring any one of them and helps pick the root; then grown from the root.
//!
//! Anchors only count where at least two others agree with them through the network
//! (`Model::credible`). Groups of photos hanging off the network by a single photo are
//! checked explicitly: if their own consistent anchors put them far from where that photo
//! attaches them, the photo is cut out (`bad_bridge`) and the group stands on its anchors;
//! without such anchors, the attachment must pin down rotation and scale
//! (`weak_attachment` otherwise). Groups cut off from the root are kept only with at least
//! three mutually consistent anchors. Finally every photo must be confirmed by several
//! agreeing links (`Model::gate`); everything left out is listed with a reason.

use common::Placement;
use engine::stitch::{Anchor, PairMatch, Similarity, Solution, StitchPhoto};
use std::collections::{BTreeMap, BinaryHeap, HashMap, HashSet};
use tracing::{debug, info, warn};

#[derive(Clone)]
pub struct SolveOptions {
    /// Bild id of the photo to grow the map from; `None` picks the best anchor.
    pub root: Option<String>,
    /// Place every group of matched photos, not just the root's and well-anchored ones: each
    /// group not otherwise placed is held at the raw estimate of its best connected photo.
    /// For solving the network before there are (enough) anchors; the usual confidence
    /// gating still applies within each group.
    pub bootstrap: bool,
    /// Weight of each satellite-anchor equation (two per image corner, scaled by the
    /// match's ncc) relative to one pair-correspondence equation. `0` ignores anchors
    /// except for picking and placing the root.
    pub anchor_weight: f64,
    /// How far (relative) an anchor's scale may be from what the matches and the group's
    /// other anchors imply before it counts as a failed registration (see
    /// `calibrate_scales`).
    pub anchor_scale_tolerance: f64,
}

impl Default for SolveOptions {
    fn default() -> Self {
        Self { root: None, bootstrap: false, anchor_weight: 0.05, anchor_scale_tolerance: ANCHOR_SCALE_TOLERANCE }
    }
}

/// Correspondences per pair that count at full weight; pairs with more share this total,
/// since their points are far from independent (they share the pair's model errors).
const PAIR_POINT_CAP: f64 = 20.0;
/// Radius (fraction of the half-diagonal) at which a point's expected residual has doubled;
/// see [`edge_weight`]. Infinite: edge down-weighting is off (0.6 fits the measurements).
const EDGE_R0: f64 = f64::INFINITY;
/// Pairs with fewer correspondences are ignored.
const MIN_PAIR_POINTS: usize = 3;
/// Pairs whose points don't fit one pixel-to-pixel similarity within this are ignored.
const MAX_PAIR_FIT_RMS_PX: f64 = 8.0;
/// Pairs whose points are bunched closer than this (RMS distance from their centroid)
/// say little about rotation and scale and are ignored.
const MIN_PAIR_SPREAD_PX: f64 = 10.0;
/// Plausible relative scale between two overlapping photos.
const PAIR_SCALE_RANGE: (f64, f64) = (0.5, 2.0);
/// Robust scale schedule for pair residuals (RMS metres per pair): starts here, halves
/// each iteration, never below `PAIR_SCALE_MIN_M` or `PAIR_SCALE_MEDIANS` x the median.
const PAIR_SCALE_START_M: f64 = 200.0;
const PAIR_SCALE_MIN_M: f64 = 5.0;
const PAIR_SCALE_MEDIANS: f64 = 3.0;
/// A pair is rejected when its RMS residual exceeds both of these.
const PAIR_REJECT_MIN_M: f64 = 25.0;
const PAIR_REJECT_MEDIANS: f64 = 5.0;
/// Same for anchors (RMS corner distance, metres). Good anchors are often 50–150 m off.
const ANCHOR_SCALE_START_M: f64 = 1000.0;
const ANCHOR_SCALE_MIN_M: f64 = 150.0;
const ANCHOR_REJECT_MIN_M: f64 = 400.0;
const ANCHOR_REJECT_MEDIANS: f64 = 4.0;
/// Anchor weights scale with `ncc / ANCHOR_NCC_REF`, clamped to `ANCHOR_NCC_CLAMP`.
const ANCHOR_NCC_REF: f64 = 0.6;
const ANCHOR_NCC_CLAMP: (f64, f64) = (0.25, 1.5);
/// When picking the root, an anchor this far (RMS corners) from where the anchored network
/// puts its photo counts half as much: the root's anchor error shifts the whole map.
const ROOT_AGREE_M: f64 = 25.0;
/// While growing the initial placement, links whose proposals for a photo lie within this
/// (largest corner distance) agree.
const INIT_AGREE_M: f64 = 100.0;
const IRLS_ITERS: i32 = 10;
const HARD_ROUNDS: usize = 4;
/// Weight of each photo's pull towards its expected scale (see `scale_targets`), per corner
/// equation like an anchor, from at least `SCALE_PRIOR_MIN_ANCHORS` anchors.
const SCALE_PRIOR_WEIGHT: f64 = 0.1;
const SCALE_PRIOR_MIN_ANCHORS: usize = 5;
/// An anchor whose scale is further than this from what the matches and the other anchors
/// of its group imply is a failed registration (often half the true scale) and is ignored.
pub const ANCHOR_SCALE_TOLERANCE: f64 = 0.2;
/// Tiny pull of every photo towards its initial estimate, so that a photo whose
/// constraints happen to be degenerate can't make the system singular.
const RIDGE: f64 = 1e-10;
const CG_TOL: f64 = 1e-12;
const CG_MAX_ITERS: usize = 20_000;
/// Metres per pixel outside this range is suspicious (logged) ...
const PLAUSIBLE_SCALE: (f64, f64) = (1.0, 4.0);
/// ... and outside this, or further than `SCALE_TOLERANCE` from the median photo, the photo
/// is left out of the solution (photos in an area are flown at similar altitudes).
const POSSIBLE_SCALE: (f64, f64) = (0.5, 8.0);
const SCALE_TOLERANCE: f64 = 0.35;
/// Solved centres further than this from Lantmäteriet's exposure point are logged.
const MAX_EXPOSURE_OFFSET_M: f64 = 3000.0;

// Confidence gating: a photo is kept only if the matches confirm it beyond doubt.
/// A link (accepted pair to another kept photo) counts as confirmation only with at least
/// this many correspondences, spread at least this far (RMS from their centroid, pixels).
const LINK_MIN_POINTS: usize = 8;
const LINK_MIN_SPREAD_PX: f64 = 30.0;
/// Confirming links a photo needs: with three, one wrong link is outvoted, not just noticed.
const MIN_LINKS: usize = 3;
/// A link agrees with the solution if its RMS residual is within `LINK_RMS_MEDIANS` x the
/// area's median pair residual, clamped to `LINK_RMS_RANGE`. Good pairs aren't perfect
/// (lens distortion, relief, film shrinkage that a similarity can't model): on Tjörn the
/// median is 4.5 m (1929) / 6 m (1930), the 99th percentile 14 / 17 m, while a misplaced
/// photo is off by tens of metres or more.
const LINK_RMS_MEDIANS: f64 = 2.5;
const LINK_RMS_RANGE: (f64, f64) = (12.0, 20.0);
/// A photo's RMS residual over its agreeing links must be within `PHOTO_RMS_MEDIANS` x
/// the median photo, clamped to `PHOTO_RMS_RANGE` (Tjörn medians: 4.6 m / 6.1 m).
const PHOTO_RMS_MEDIANS: f64 = 2.0;
const PHOTO_RMS_RANGE: (f64, f64) = (8.0, 12.0);
/// A group of kept photos cut off from the root's needs this many mutually consistent
/// anchors (see `Model::credible`).
const ISLAND_MIN_ANCHORS: usize = 3;
/// Two anchors agree if, through the network, each puts the other's photo within
/// `ANCHOR_AGREE_M` + `ANCHOR_AGREE_FRAC` x the distance between the photos of where the
/// other anchor does (good anchors are 50–150 m off, with ~2% scale and ~0.5° rotation
/// error that grow with distance). An anchor needs `ANCHOR_PARTNERS` such partners.
const ANCHOR_AGREE_M: f64 = 200.0;
const ANCHOR_AGREE_FRAC: f64 = 0.03;
const ANCHOR_PARTNERS: usize = 2;
/// A group not linked to the root's network stands on its own anchors only, so they must
/// agree closely: within 50 m + 1% of the distance (metres, fraction).
const ISLAND_AGREE: (f64, f64) = (50.0, 0.01);
/// A group hanging off the network by a single photo, without consistent anchors of its own,
/// is kept only if that photo's accepted strong links into the group have at least
/// `LINK_MIN_POINTS` points spread at least this far (RMS from their centroid, pixels of
/// the photo it hangs on). Typical pairs spread 100–130 px; a corner patch spreads ~30.
const HINGE_MIN_SPREAD_PX: f64 = 60.0;
/// A group hanging on a single photo is cut off there when its own consistent anchors would
/// move it this far (metres) relative to where the rest of the network's anchors agree.
const DETACH_M: f64 = 300.0;
/// Most single-photo attachments cut per solve.
const MAX_DETACH: usize = 20;
const GATE_ROUNDS: usize = 200;

type V4 = [f64; 4];
type M4 = [[f64; 4]; 4];

/// Global placement of all photos reachable from the root (and of separate groups of
/// photos that have satellite anchors). See the module docs.
pub fn solve(photos: &[StitchPhoto], pairs: &[PairMatch], anchors: &[Anchor], opts: &SolveOptions) -> Solution {
    let n = photos.len();
    if n == 0 {
        return Solution::default();
    }
    let origin = (
        photos.iter().map(|p| p.photo.e).sum::<f64>() / n as f64,
        photos.iter().map(|p| p.photo.n).sum::<f64>() / n as f64,
    );
    let index: HashMap<&str, usize> = photos.iter().enumerate().map(|(i, p)| (p.photo.bild_id.as_str(), i)).collect();
    let frames: Vec<Frame> = photos.iter().map(|p| Frame { cx: p.width as f64 / 2.0, cy: p.height as f64 / 2.0 }).collect();

    // Pairs that pass basic sanity checks become least-squares terms.
    let mut rejected = Vec::new();
    let mut terms = Vec::new();
    let mut seen = HashSet::new();
    for (src, pm) in pairs.iter().enumerate() {
        let (Some(&i), Some(&j)) = (index.get(pm.a.as_str()), index.get(pm.b.as_str())) else {
            debug!("pair {}/{} refers to unknown photos", pm.a, pm.b);
            continue;
        };
        if i == j || !seen.insert((i.min(j), i.max(j))) {
            continue;
        }
        match PairTerm::new(src, i, j, pm, &frames) {
            Some(t) => terms.push(t),
            None => {
                debug!("pair {}/{} fails sanity checks", pm.a, pm.b);
                rejected.push((pm.a.clone(), pm.b.clone()));
            }
        }
    }

    // One anchor per photo (the best one if there are several).
    let mut best_anchor: HashMap<usize, &Anchor> = HashMap::new();
    for a in anchors {
        if let Some(&i) = index.get(a.bild_id.as_str())
            && best_anchor.get(&i).is_none_or(|b| a.ncc > b.ncc)
        {
            best_anchor.insert(i, a);
        }
    }
    let mut anchor_terms: Vec<AnchorTerm> = best_anchor
        .into_iter()
        .map(|(i, a)| AnchorTerm::new(i, a, frames[i], origin, opts.anchor_weight))
        .collect();
    anchor_terms.sort_by_key(|a| a.photo);

    let mut model = Model::new(frames, terms, anchor_terms);
    let comp = model.components();
    // Lantmäteriet's exposure point and the camera-based size and rotation.
    let raw_estimate = |frames: &[Frame], i: usize| {
        let sp = &photos[i];
        let photo = common::Photo { aspect: Some(sp.width as f64 / sp.height as f64), ..sp.photo.clone() };
        let s = Similarity::from_placement(&Placement::new(&photo, 1.0, 0.0), sp.width, sp.height);
        frames[i].params(&s, origin)
    };
    let (scale_ok, scale_target) = calibrate_scales(&model, &comp, &|i| raw_estimate(&model.frames, i), opts.anchor_scale_tolerance);
    let bad_scale = scale_ok.iter().filter(|&&ok| !ok).count();
    if bad_scale > 0 {
        info!("{bad_scale} anchors ignored for an implausible scale");
    }
    model.scale_target = scale_target;
    let ncomp = comp.iter().max().map_or(0, |&c| c + 1);
    let mut comp_size = vec![0usize; ncomp];
    let mut comp_anchored = vec![false; ncomp];
    for i in 0..n {
        comp_size[comp[i]] += 1;
        comp_anchored[comp[i]] |= model.anchor_of[i].is_some();
    }
    let deg = |i: usize| model.adj[i].len() as f64;
    let seed_score = |k: usize| model.anchors[k].ncc * (deg(model.anchors[k].photo) + 1.0).sqrt();

    let requested = opts.root.as_deref().and_then(|r| {
        let i = index.get(r).copied();
        if i.is_none() {
            warn!("root {r} is not among the photos; picking one instead");
        }
        i
    });
    let root_comp = match requested {
        Some(i) => comp[i],
        None => (0..ncomp).max_by_key(|&c| (comp_anchored[c], comp_size[c])).unwrap(),
    };

    // Phase 1: every anchored group of photos floating on its anchors alone.
    let phase1 = (!model.anchors.is_empty() && opts.anchor_weight > 0.0).then(|| {
        let mut x0 = vec![None; n];
        for c in (0..ncomp).filter(|&c| comp_anchored[c]) {
            let Some(seed) = (0..model.anchors.len())
                .filter(|&k| scale_ok[k] && comp[model.anchors[k].photo] == c)
                .max_by(|&k, &l| seed_score(k).total_cmp(&seed_score(l)))
            else {
                continue;
            };
            let a = &model.anchors[seed];
            model.grow(a.photo, a.params, &mut x0);
        }
        let role = x0.iter().map(|p| if p.is_some() { Role::Free } else { Role::Out }).collect();
        let x = x0.into_iter().map(Option::unwrap_or_default).collect();
        model.robust(role, x, &scale_ok)
    });
    // An anchor only counts where at least two others agree with it through the network:
    // satellite matches can be kilometres off, and several bad ones near each other can
    // otherwise drag a weakly attached block of photos away.
    let credible: Vec<bool> = match &phase1 {
        Some(f) => {
            let label: Vec<usize> = (0..n).map(|i| if f.role[i] != Role::Out { comp[i] } else { usize::MAX }).collect();
            model.credible(&f.x, &label, &scale_ok)
        }
        None => scale_ok.clone(),
    };
    if phase1.is_some() {
        info!("{} of {} anchors are confirmed by other anchors", credible.iter().filter(|&&c| c).count(), credible.len());
    }
    let anchor_ok = |k: usize| credible[k] && phase1.as_ref().is_none_or(|f| f.anchor_ok[k]);

    // The root: requested, else the anchored photo the network agrees with best, weighing
    // its match score and how well connected it is.
    let root = requested.unwrap_or_else(|| {
        let score = |k: usize| {
            let r = phase1.as_ref().map_or(0.0, |f| f.anchor_rms[k]);
            seed_score(k) / (1.0 + (r / ROOT_AGREE_M).powi(2))
        };
        (0..model.anchors.len())
            .filter(|&k| anchor_ok(k) && comp[model.anchors[k].photo] == root_comp)
            .max_by(|&k, &l| score(k).total_cmp(&score(l)))
            .map(|k| model.anchors[k].photo)
            .unwrap_or_else(|| (0..n).filter(|&i| comp[i] == root_comp).max_by_key(|&i| model.adj[i].len()).unwrap())
    });
    let root_id = &photos[root].photo.bild_id;
    let raw = |i: usize| raw_estimate(&model.frames, i);
    let placed1 = phase1.as_ref().filter(|f| f.role[root] != Role::Out).map(|f| f.x[root]);
    let target = match (model.anchor_of[root], placed1) {
        (Some(k), _) if anchor_ok(k) => model.anchors[k].params,
        (anchor, Some(p)) => {
            if anchor.is_some() {
                warn!("root {root_id}: its anchor disagrees with the network; holding it where the other anchors put it");
            }
            p
        }
        (_, None) => raw(root),
    };

    // Phase 2: grown from the root, held in place; other anchored groups as in phase 1.
    let mut x0 = vec![None; n];
    model.grow(root, target, &mut x0);
    if let Some(f) = &phase1 {
        // Other groups only stand on their anchors, so they need enough that agree closely.
        let label: Vec<usize> = (0..n).map(|i| if f.role[i] != Role::Out { comp[i] } else { usize::MAX }).collect();
        let strict = model.credible_within(&f.x, &label, &credible, ISLAND_AGREE);
        let mut confirmed = vec![0usize; ncomp];
        for (k, a) in model.anchors.iter().enumerate() {
            confirmed[comp[a.photo]] += strict[k] as usize;
        }
        for i in 0..n {
            if comp[i] != root_comp && f.role[i] != Role::Out && confirmed[comp[i]] >= ISLAND_MIN_ANCHORS {
                x0[i] = Some(f.x[i]);
            }
        }
    }
    // Bootstrap: every other group that nothing places yet is grown from its own best
    // connected photo, held at its raw estimate, so the network can be solved before there
    // are anchors (the anchors are then found using this placement).
    let mut roots = vec![root];
    if opts.bootstrap {
        let mut placed = vec![false; ncomp];
        (0..n).filter(|&i| x0[i].is_some()).for_each(|i| placed[comp[i]] = true);
        for c in (0..ncomp).filter(|&c| !placed[c] && comp_size[c] > 1) {
            let r = (0..n).filter(|&i| comp[i] == c).max_by_key(|&i| model.adj[i].len()).unwrap();
            model.grow(r, raw(r), &mut x0);
            roots.push(r);
        }
        info!("bootstrap: {} groups held at their raw estimates", roots.len());
    }
    let mut enabled = credible.clone();
    let anchored_root = opts.anchor_weight > 0.0
        && (0..model.anchors.len()).any(|k| enabled[k] && comp[model.anchors[k].photo] == root_comp);
    let role: Vec<Role> = (0..n)
        .map(|i| match x0[i] {
            _ if i == root && anchored_root => Role::Pinned,
            _ if roots.contains(&i) => Role::Fixed,
            Some(_) => Role::Free,
            None => Role::Out,
        })
        .collect();
    // Groups hanging on one photo by a weak attachment, without anchors of their own to
    // place them, can't be placed with confidence: leave them out from the start.
    let mut role = role;
    let all_links = vec![true; model.pairs.len()];
    let x1 = phase1.as_ref().map(|f| f.x.clone()).unwrap_or_else(|| x0.iter().map(|p| p.unwrap_or_default()).collect());
    let early_weak: Vec<(usize, String)> =
        model.weak_groups(&role, &all_links, &roots, &x1, &credible, false).iter().flat_map(|w| w.reasons(photos)).collect();
    for (i, reason) in &early_weak {
        debug!("{}: {reason}", photos[*i].photo.bild_id);
        role[*i] = Role::Out;
    }
    if !early_weak.is_empty() {
        info!("{} photos hang on weak attachments", early_weak.len());
    }
    let in_problem: Vec<bool> = role.iter().map(|&r| r != Role::Out).collect();
    // Behind a single-photo attachment, an anchor only counts if anchors behind the same
    // attachment confirm it: there the network is too weak to judge anchors (a block hinged
    // on one overlap swings towards whatever pulls it), so the anchors must judge themselves.
    if let Some(f) = &phase1 {
        let strong: Vec<bool> = model.pairs.iter().map(PairTerm::is_strong).collect();
        for (_, group) in model.hanging_groups(&role, &strong, &roots) {
            let mut label = vec![usize::MAX; n];
            group.iter().for_each(|&i| label[i] = 0);
            let cred = model.credible(&f.x, &label, &enabled);
            for &i in &group {
                if let Some(k) = model.anchor_of[i] {
                    enabled[k] &= cred[k];
                }
            }
        }
        info!("{} anchors confirmed for the solve", enabled.iter().filter(|&&e| e).count());
    }
    let mut fit = model.robust(role, x0.into_iter().map(Option::unwrap_or_default).collect(), &enabled);

    // A group hanging off the network by a single photo whose own consistent anchors put it
    // somewhere else entirely was attached by a bad photo: cut that photo out, and let the
    // group stand on its anchors.
    let mut detached = Vec::new();
    for _ in 0..MAX_DETACH {
        let mut worst: Option<(usize, usize, usize, f64)> = None;
        let usable: Vec<bool> = model.pairs.iter().zip(&fit.pair_ok).map(|(t, &ok)| ok && t.is_strong()).collect();
        for (u, group) in model.hanging_groups(&fit.role, &usable, &roots) {
            let Some((na, m)) = model.group_offset(&fit.x, &fit.role, &group, &enabled) else { continue };
            if m > DETACH_M && worst.is_none_or(|w| m > w.3) {
                worst = Some((u, group.len(), na, m));
            }
        }
        let Some((u, size, na, m)) = worst else { break };
        let reason =
            format!("bad_bridge: only link to {size} photos whose {na} consistent anchors put them up to {m:.0} m elsewhere");
        warn!("{}: {reason}", photos[u].photo.bild_id);
        detached.push((u, reason));
        let mut role = fit.role.clone();
        role[u] = Role::Out;
        fit = model.robust(role, fit.x.clone(), &enabled);
    }

    // Checked again now that the solve has accepted or rejected links.
    let weak: Vec<(usize, String)> =
        model.weak_groups(&fit.role, &fit.pair_ok, &roots, &fit.x, &enabled, true).iter().flat_map(|w| w.reasons(photos)).collect();
    for (i, reason) in &weak {
        if fit.role[*i] != Role::Out {
            warn!("{}: {reason}", photos[*i].photo.bild_id);
        }
    }
    let gone: HashSet<usize> = weak.iter().map(|w| w.0).collect();
    let weak: Vec<(usize, String)> = early_weak.into_iter().chain(weak).collect();
    if !gone.is_empty() {
        let role = (0..n).map(|i| if gone.contains(&i) { Role::Out } else { fit.role[i] }).collect();
        fit = model.robust(role, fit.x.clone(), &enabled);
    }

    for (k, t) in model.pairs.iter().enumerate() {
        if !fit.pair_ok[k] && fit.role[t.i] != Role::Out && fit.role[t.j] != Role::Out {
            let pm = &pairs[t.src];
            debug!("rejected pair {}/{}: {:.1} m rms", pm.a, pm.b, fit.pair_rms[k]);
            rejected.push((pm.a.clone(), pm.b.clone()));
        }
    }
    let mut dropped_anchors = 0;
    for (k, a) in model.anchors.iter().enumerate() {
        if in_problem[a.photo] && a.photo != root && !fit.anchor_ok[k] {
            dropped_anchors += 1;
            debug!("dropped anchor {} (ncc {:.2}): {:.0} m from the network", photos[a.photo].photo.bild_id, a.ncc, fit.anchor_rms[k]);
        }
    }

    // Why each photo is missing; the code before ':' is stable.
    let mut excluded: Vec<Option<String>> = (0..n)
        .map(|i| {
            (fit.role[i] == Role::Out).then(|| {
                if in_problem[i] {
                    "disconnected: lost its links in the robust solve".to_string()
                } else if model.adj[i].is_empty() && model.anchor_of[i].is_none() {
                    "no_matches".to_string()
                } else if comp[i] != root_comp && !comp_anchored[comp[i]] {
                    "unanchored_island: not connected to the root and no anchors".to_string()
                } else if comp[i] != root_comp {
                    "island: not connected to the root, too few mutually consistent anchors".to_string()
                } else {
                    "disconnected: no consistent anchors".to_string()
                }
            })
        })
        .collect();

    for (u, reason) in detached.into_iter().chain(weak) {
        excluded[u] = Some(reason);
    }

    // Keep only photos the matches confirm beyond doubt.
    let gate_iters = model.gate(&mut fit, &roots, &mut excluded);

    // Sanity checks and output.
    let mut transforms = HashMap::new();
    let (mut implausible, mut far) = (0, 0);
    let scale_of = |i: usize| fit.x[i][0].hypot(fit.x[i][1]);
    let median_scale = median((0..n).filter(|&i| fit.role[i] != Role::Out).map(scale_of).collect());
    for i in (0..n).filter(|&i| fit.role[i] != Role::Out) {
        let s = model.frames[i].to_similarity(&fit.x[i], origin);
        let id = &photos[i].photo.bild_id;
        let scale = s.scale();
        if !(POSSIBLE_SCALE.0..=POSSIBLE_SCALE.1).contains(&scale) || (scale / median_scale - 1.0).abs() > SCALE_TOLERANCE {
            warn!("{id}: solved scale {scale:.2} m/px is impossible (median {median_scale:.2}); leaving it out");
            excluded[i] = Some(format!("implausible_scale: {scale:.2} m/px, median {median_scale:.2}"));
            continue;
        }
        if !(PLAUSIBLE_SCALE.0..=PLAUSIBLE_SCALE.1).contains(&scale) {
            warn!("{id}: solved scale {scale:.2} m/px is implausible");
            implausible += 1;
        }
        let (e, nn) = s.apply(model.frames[i].cx, model.frames[i].cy);
        let off = (e - photos[i].photo.e).hypot(nn - photos[i].photo.n);
        if off > MAX_EXPOSURE_OFFSET_M {
            debug!("{id}: {off:.0} m from its exposure point");
            far += 1;
        }
        transforms.insert(id.clone(), s);
    }
    let (mut sq, mut cnt) = (0.0, 0usize);
    for (k, t) in model.pairs.iter().enumerate() {
        if fit.pair_ok[k] && transforms.contains_key(&photos[t.i].photo.bild_id) && transforms.contains_key(&photos[t.j].photo.bild_id)
        {
            sq += t.sq_sum(&fit.x[t.i], &fit.x[t.j]);
            cnt += t.pts.len();
        }
    }
    let rms_m = if cnt > 0 { (sq / cnt as f64).sqrt() } else { 0.0 };
    let excluded: Vec<(String, String)> = excluded
        .into_iter()
        .enumerate()
        .filter_map(|(i, r)| Some((photos[i].photo.bild_id.clone(), r?)))
        .filter(|(id, _)| !transforms.contains_key(id))
        .collect();
    let mut by_reason: BTreeMap<&str, usize> = BTreeMap::new();
    for (_, r) in &excluded {
        *by_reason.entry(r.split(':').next().unwrap_or(r)).or_default() += 1;
    }
    info!(
        "kept {} of {n} photos from root {root_id}, excluded {} {by_reason:?}; {} pairs ({} rejected), {} anchors \
         ({dropped_anchors} dropped), rms {rms_m:.1} m, {implausible} implausible scales, {far} far from their exposure \
         point, {} CG iterations",
        transforms.len(),
        excluded.len(),
        model.pairs.len(),
        rejected.len(),
        model.anchors.len(),
        phase1.as_ref().map_or(0, |f| f.cg_iters) + fit.cg_iters + gate_iters,
    );
    rejected.sort();
    // Groups of placed photos joined by accepted links, largest first.
    let mut group = vec![usize::MAX; n];
    let mut components: Vec<Vec<String>> = Vec::new();
    for s in (0..n).filter(|&i| transforms.contains_key(&photos[i].photo.bild_id)) {
        if group[s] != usize::MAX {
            continue;
        }
        group[s] = components.len();
        let mut members = vec![s];
        let mut next = 0;
        while next < members.len() {
            let i = members[next];
            next += 1;
            for &k in &model.adj[i] {
                let j = model.pairs[k].other(i);
                if fit.pair_ok[k] && group[j] == usize::MAX && transforms.contains_key(&photos[j].photo.bild_id) {
                    group[j] = components.len();
                    members.push(j);
                }
            }
        }
        components.push(members.iter().map(|&i| photos[i].photo.bild_id.clone()).collect());
    }
    components.sort_by_key(|c| std::cmp::Reverse(c.len()));
    Solution { transforms, root: root_id.clone(), rejected_pairs: rejected, rms_m, excluded, components, relief: None, flat: Vec::new() }
}

/// Relative scales of all photos from the matches alone (each group grown from its best
/// connected photo), calibrated on the group's anchors: returns which anchors have a
/// plausible scale (within `ANCHOR_SCALE_TOLERANCE` of the group's median anchor-to-network
/// ratio; groups with fewer than 3 anchors can't judge theirs) and each photo's expected
/// metres per pixel (from at least `SCALE_PRIOR_MIN_ANCHORS` plausible anchors).
///
/// Registration sometimes locks onto half the true scale, and with residuals in metres a
/// large block of photos can then shrink almost freely: every residual, including those of
/// its bad matches, shrinks with it. On vg-1935 a 2,566-photo block collapsed to 0.1 m/px
/// that way and was lost. Rejecting such anchors and pulling every photo weakly towards its
/// expected scale (`SCALE_PRIOR_WEIGHT`) prevents that.
fn calibrate_scales(model: &Model, comp: &[usize], raw: &dyn Fn(usize) -> V4, tolerance: f64) -> (Vec<bool>, Vec<Option<f64>>) {
    let n = comp.len();
    let ncomp = comp.iter().max().map_or(0, |&c| c + 1);
    let mut anchored = vec![false; ncomp];
    model.anchors.iter().for_each(|a| anchored[comp[a.photo]] = true);
    let mut x = vec![None; n];
    let mut seen = vec![false; ncomp];
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by_key(|&i| std::cmp::Reverse(model.adj[i].len()));
    for i in order {
        if anchored[comp[i]] && !seen[comp[i]] {
            seen[comp[i]] = true;
            model.grow(i, raw(i), &mut x);
        }
    }
    let scale = |p: &V4| p[0].hypot(p[1]);
    let mut ratios: Vec<Vec<(usize, f64)>> = vec![Vec::new(); ncomp];
    for (k, a) in model.anchors.iter().enumerate() {
        if let Some(p) = x[a.photo] {
            let r = scale(&a.params) / scale(&p);
            if r.is_finite() && r > 0.0 {
                ratios[comp[a.photo]].push((k, r));
            }
        }
    }
    let mut ok = vec![true; model.anchors.len()];
    let mut factor = vec![None; ncomp];
    for (c, rs) in ratios.iter().enumerate() {
        if rs.len() < 3 {
            continue;
        }
        let m = median(rs.iter().map(|r| r.1).collect());
        for &(k, r) in rs {
            ok[k] = (r / m - 1.0).abs() <= tolerance;
        }
        let good: Vec<f64> = rs.iter().filter(|r| ok[r.0]).map(|r| r.1).collect();
        if good.len() >= SCALE_PRIOR_MIN_ANCHORS {
            factor[c] = Some(median(good));
        }
    }
    let target = (0..n).map(|i| Some(factor[comp[i]]? * scale(&x[i]?))).collect();
    (ok, target)
}

/// Image centre in pixels; parameters are relative to it.
#[derive(Clone, Copy, Debug)]
struct Frame {
    cx: f64,
    cy: f64,
}

impl Frame {
    fn to_similarity(self, p: &V4, origin: (f64, f64)) -> Similarity {
        let [a, b, ce, cn] = *p;
        Similarity { a, b, tx: origin.0 + ce - a * self.cx - b * self.cy, ty: origin.1 + cn - b * self.cx + a * self.cy }
    }

    fn params(self, s: &Similarity, origin: (f64, f64)) -> V4 {
        let (e, n) = s.apply(self.cx, self.cy);
        [s.a, s.b, e - origin.0, n - origin.1]
    }

    /// Squared distance from the centre to a corner.
    fn radius2(self) -> f64 {
        self.cx * self.cx + self.cy * self.cy
    }

    /// Distance of a centred pixel from the centre, as a fraction of the half-diagonal.
    fn radial(self, x: f64, y: f64) -> f64 {
        x.hypot(y) / self.radius2().sqrt()
    }
}

/// Weight of a correspondence at normalised radial distances `ri`, `rj` (fraction of each
/// image's half-diagonal) relative to one at both centres: the inverse of its expected
/// squared residual, `2 / (f(ri)² + f(rj)²)` with `f(r) = 1 + (r / EDGE_R0)²`.
///
/// Plate edges carry the most lens distortion, tilt and relief displacement, which a
/// similarity can't model. Measured on Tjörn (residuals of accepted pairs binned by the
/// larger of the two radii): RMS 3.1–3.5 m inside r = 0.4, rising steadily to 6.7 m (1929)
/// and 8.7 m (1930) at r = 0.8–0.9; `EDGE_R0` = 0.6 makes the weighted residuals flattest.
///
/// It is off by default: with it, interiors fit 15–25% better but edges and the residual
/// tail get worse (the edge error is systematic, not noise), and, worse, overlaps are
/// mostly at plate edges, so a block of photos hinged on one overlap loses most of its
/// stiffness and swings away (tjorn-1930's ö strips, 120 photos, were lost that way).
fn edge_weight(ri: f64, rj: f64) -> f64 {
    let f = |r: f64| 1.0 + (r / EDGE_R0).powi(2);
    2.0 / (f(ri).powi(2) + f(rj).powi(2))
}

/// Largest distance between where two parameter sets put the corners of a photo.
fn corner_distance(f: Frame, a: &V4, b: &V4) -> f64 {
    [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)]
        .iter()
        .map(|&(sx, sy)| {
            let (p, q) = (apply(a, sx * f.cx, sy * f.cy), apply(b, sx * f.cx, sy * f.cy));
            (p.0 - q.0).hypot(p.1 - q.1)
        })
        .fold(0.0, f64::max)
}

/// Ground (relative to the origin) -> centred pixel.
fn unapply(p: &V4, (e, n): (f64, f64)) -> (f64, f64) {
    let (de, dn) = (e - p[2], n - p[3]);
    let d = p[0] * p[0] + p[1] * p[1];
    ((p[0] * de + p[1] * dn) / d, (p[1] * de - p[0] * dn) / d)
}

/// Centred pixel -> ground (relative to the origin).
fn apply(p: &V4, x: f64, y: f64) -> (f64, f64) {
    (p[2] + p[0] * x + p[1] * y, p[3] + p[1] * x - p[0] * y)
}

/// Coefficients of (east, north) in `p` for a centred pixel.
fn rows(x: f64, y: f64) -> (V4, V4) {
    ([x, y, 1.0, 0.0], [-y, x, 0.0, 1.0])
}

struct SimFit {
    p: V4,
    rms: f64,
    /// RMS distance of the source points from their centroid.
    spread: f64,
}

/// Least-squares similarity taking `(x, y)` to `(e, n)` for points `(x, y, e, n)`.
fn fit_similarity(pts: &[(f64, f64, f64, f64)]) -> Option<SimFit> {
    if pts.len() < 2 {
        return None;
    }
    let k = pts.len() as f64;
    let (mut mx, mut my, mut me, mut mn) = (0.0, 0.0, 0.0, 0.0);
    for &(x, y, e, n) in pts {
        (mx, my, me, mn) = (mx + x / k, my + y / k, me + e / k, mn + n / k);
    }
    let (mut ss, mut sa, mut sb) = (0.0, 0.0, 0.0);
    for &(x, y, e, n) in pts {
        let (dx, dy, de, dn) = (x - mx, y - my, e - me, n - mn);
        ss += dx * dx + dy * dy;
        sa += dx * de - dy * dn;
        sb += dy * de + dx * dn;
    }
    if ss <= 1e-9 {
        return None;
    }
    let (a, b) = (sa / ss, sb / ss);
    let p = [a, b, me - a * mx - b * my, mn - b * mx + a * my];
    let sq: f64 = pts
        .iter()
        .map(|&(x, y, e, n)| {
            let (pe, pn) = apply(&p, x, y);
            (pe - e).powi(2) + (pn - n).powi(2)
        })
        .sum();
    Some(SimFit { p, rms: (sq / k).sqrt(), spread: (ss / k).sqrt() })
}

/// The correspondences of one pair, ready for the normal equations.
struct PairTerm {
    /// Index into the input pairs.
    src: usize,
    i: usize,
    j: usize,
    /// (xi, yi, xj, yj), centred pixels.
    pts: Vec<V4>,
    /// Per correspondence: [`edge_weight`].
    ew: Vec<f64>,
    /// Weight of the whole pair before robust reweighting (applied on top of `ew`).
    w: f64,
    /// How much to trust this pair when growing the initial placement.
    strength: f64,
    /// RMS distance of the points from their centroid, pixels.
    spread: f64,
    /// Normal-equation blocks for unit weight: the pair's squared residual is
    /// `pi'·hii·pi + 2·pi'·hij·pj + pj'·hjj·pj`.
    hii: M4,
    hij: M4,
    hjj: M4,
}

impl PairTerm {
    /// `None` if the pair fails the sanity checks.
    fn new(src: usize, i: usize, j: usize, pm: &PairMatch, frames: &[Frame]) -> Option<Self> {
        if pm.points.len() < MIN_PAIR_POINTS {
            return None;
        }
        let (fi, fj) = (frames[i], frames[j]);
        let pts: Vec<V4> = pm.points.iter().map(|q| [q[0] - fi.cx, q[1] - fi.cy, q[2] - fj.cx, q[3] - fj.cy]).collect();
        if pts.iter().flatten().any(|v| !v.is_finite()) {
            return None;
        }
        // j's pixels -> i's pixels with i's y flipped is a similarity of our form.
        let f = fit_similarity(&pts.iter().map(|q| (q[2], q[3], q[0], -q[1])).collect::<Vec<_>>())?;
        let scale = f.p[0].hypot(f.p[1]);
        if f.rms > MAX_PAIR_FIT_RMS_PX
            || f.spread < MIN_PAIR_SPREAD_PX
            || !(PAIR_SCALE_RANGE.0..=PAIR_SCALE_RANGE.1).contains(&scale)
        {
            return None;
        }
        let ew: Vec<f64> = pts.iter().map(|q| edge_weight(fi.radial(q[0], q[1]), fj.radial(q[2], q[3]))).collect();
        let (mut hii, mut hij, mut hjj) = ([[0.0; 4]; 4], [[0.0; 4]; 4], [[0.0; 4]; 4]);
        for (q, &w) in pts.iter().zip(&ew) {
            let (ie, in_) = rows(q[0], q[1]);
            let (je, jn) = rows(q[2], q[3]);
            for (ri, rj) in [(ie, je), (in_, jn)] {
                add_outer(&mut hii, &ri, &ri, w);
                add_outer(&mut hij, &ri, &rj, -w);
                add_outer(&mut hjj, &rj, &rj, w);
            }
        }
        let k = pts.len() as f64;
        Some(Self {
            src,
            i,
            j,
            w: (PAIR_POINT_CAP / ew.iter().sum::<f64>()).min(1.0),
            pts,
            ew,
            strength: k.min(PAIR_POINT_CAP),
            spread: f.spread,
            hii,
            hij,
            hjj,
        })
    }

    /// Enough well-spread correspondences to count as confirmation.
    fn is_strong(&self) -> bool {
        self.pts.len() >= LINK_MIN_POINTS && self.spread >= LINK_MIN_SPREAD_PX
    }

    fn other(&self, i: usize) -> usize {
        if i == self.i { self.j } else { self.i }
    }

    /// Sum of squared ground distances between corresponding points, m².
    fn sq_sum(&self, pi: &V4, pj: &V4) -> f64 {
        self.pts
            .iter()
            .map(|q| {
                let (ei, ni) = apply(pi, q[0], q[1]);
                let (ej, nj) = apply(pj, q[2], q[3]);
                (ei - ej).powi(2) + (ni - nj).powi(2)
            })
            .sum()
    }

    /// RMS residual, each squared distance scaled by its [`edge_weight`] (centre-equivalent
    /// metres; plain metres while edge weighting is off). Outlier rejection and gating
    /// judge this, so their thresholds must match the weighting.
    fn rms(&self, pi: &V4, pj: &V4) -> f64 {
        let sq: f64 = self
            .pts
            .iter()
            .zip(&self.ew)
            .map(|(q, w)| {
                let (ei, ni) = apply(pi, q[0], q[1]);
                let (ej, nj) = apply(pj, q[2], q[3]);
                w * ((ei - ej).powi(2) + (ni - nj).powi(2))
            })
            .sum();
        (sq / self.pts.len() as f64).sqrt()
    }
}

/// A satellite anchor: the photo's corners pulled towards where the anchor puts them.
struct AnchorTerm {
    photo: usize,
    ncc: f64,
    /// The anchor's own placement, as parameters.
    params: V4,
    /// (x, y, e, n): centred corner pixel and its anchored ground position.
    corners: [V4; 4],
    /// Weight per corner before robust reweighting.
    w: f64,
    /// Normal equations for unit weight: `h·p = g`.
    h: M4,
    g: V4,
}

impl AnchorTerm {
    fn new(photo: usize, a: &Anchor, f: Frame, origin: (f64, f64), anchor_weight: f64) -> Self {
        let params = f.params(&a.transform, origin);
        let corners = [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)].map(|(sx, sy): (f64, f64)| {
            let (x, y) = (sx * f.cx, sy * f.cy);
            let (e, n) = apply(&params, x, y);
            [x, y, e, n]
        });
        let (mut h, mut g) = ([[0.0; 4]; 4], [0.0; 4]);
        for c in &corners {
            let (re, rn) = rows(c[0], c[1]);
            for (r, t) in [(re, c[2]), (rn, c[3])] {
                add_outer(&mut h, &r, &r, 1.0);
                axpy(&mut g, t, &r);
            }
        }
        let ncc = (a.ncc / ANCHOR_NCC_REF).clamp(ANCHOR_NCC_CLAMP.0, ANCHOR_NCC_CLAMP.1);
        Self { photo, ncc: a.ncc, params, corners, w: anchor_weight * ncc, h, g }
    }

    /// RMS corner distance, metres.
    fn rms(&self, p: &V4) -> f64 {
        let sq: f64 = self
            .corners
            .iter()
            .map(|c| {
                let (e, n) = apply(p, c[0], c[1]);
                (e - c[2]).powi(2) + (n - c[3]).powi(2)
            })
            .sum();
        (sq / 4.0).sqrt()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Role {
    /// Not part of the solve.
    Out,
    /// Unknown.
    Free,
    /// Unknown except for its centre, which is held where it is: the root, when anchors
    /// can settle the map's rotation and scale (one anchor's are too rough to impose).
    Pinned,
    /// Held where it is: the root, when nothing else fixes rotation and scale.
    Fixed,
}

impl Role {
    fn solved(self) -> bool {
        matches!(self, Role::Free | Role::Pinned)
    }
}

/// Photos hanging on photo `on` by links with only `points` points spanning `spread` pixels.
struct WeakGroup {
    group: Vec<usize>,
    on: usize,
    points: usize,
    spread: f64,
}

impl WeakGroup {
    /// (photo, reason) for every photo in the group.
    fn reasons(&self, photos: &[StitchPhoto]) -> Vec<(usize, String)> {
        let reason = format!(
            "weak_attachment: one of {} photos hanging on {} by {} points spanning {:.0} px",
            self.group.len(),
            photos[self.on].photo.bild_id,
            self.points,
            self.spread
        );
        self.group.iter().map(|&i| (i, reason.clone())).collect()
    }
}

/// How well a photo's links to the other kept photos confirm its placement.
#[derive(Clone, Debug, Default)]
struct Support {
    /// Accepted links with enough well-spread correspondences.
    strong: usize,
    /// Strong links whose residual is within the agreement threshold.
    agreeing: usize,
    /// Rejected links and links beyond the agreement threshold.
    conflicts: usize,
    /// RMS residual over the agreeing links (weak ones included), metres.
    rms: f64,
    /// For ranking doubtful neighbours: RMS over all accepted links plus the conflict count.
    badness: f64,
}

/// Result of a robust solve.
struct Fit {
    role: Vec<Role>,
    x: Vec<V4>,
    pair_ok: Vec<bool>,
    pair_rms: Vec<f64>,
    anchor_ok: Vec<bool>,
    anchor_rms: Vec<f64>,
    cg_iters: usize,
}

struct Model {
    frames: Vec<Frame>,
    pairs: Vec<PairTerm>,
    anchors: Vec<AnchorTerm>,
    /// Pair indices per photo.
    adj: Vec<Vec<usize>>,
    anchor_of: Vec<Option<usize>>,
    /// Expected metres per pixel per photo, if known (see `scale_targets`).
    scale_target: Vec<Option<f64>>,
}

impl Model {
    fn new(frames: Vec<Frame>, pairs: Vec<PairTerm>, anchors: Vec<AnchorTerm>) -> Self {
        let n = frames.len();
        let mut adj = vec![Vec::new(); n];
        for (k, t) in pairs.iter().enumerate() {
            adj[t.i].push(k);
            adj[t.j].push(k);
        }
        let mut anchor_of = vec![None; n];
        for (k, a) in anchors.iter().enumerate() {
            anchor_of[a.photo] = Some(k);
        }
        Self { frames, pairs, anchors, adj, anchor_of, scale_target: vec![None; n] }
    }

    /// Anchors confirmed by at least `ANCHOR_PARTNERS` other `usable` anchors on photos with
    /// the same `label` (`usize::MAX`: none): taking the network's relative placement of the
    /// two photos as given, each anchor must put the other's photo centre within
    /// `ANCHOR_AGREE_M` + `ANCHOR_AGREE_FRAC` x their distance of where the other puts it.
    fn credible(&self, x: &[V4], label: &[usize], usable: &[bool]) -> Vec<bool> {
        self.credible_within(x, label, usable, (ANCHOR_AGREE_M, ANCHOR_AGREE_FRAC))
    }

    /// `credible` with agreement within `tolerance` = (metres, fraction of the distance).
    fn credible_within(&self, x: &[V4], label: &[usize], usable: &[bool], tolerance: (f64, f64)) -> Vec<bool> {
        let ks: Vec<usize> =
            (0..self.anchors.len()).filter(|&k| usable[k] && label[self.anchors[k].photo] != usize::MAX).collect();
        let predicts = |k: &AnchorTerm, l: &AnchorTerm| {
            let (g, own) = (apply(&x[l.photo], 0.0, 0.0), apply(&x[k.photo], 0.0, 0.0));
            let (u, v) = unapply(&x[k.photo], g);
            let (p, q) = (apply(&k.params, u, v), apply(&l.params, 0.0, 0.0));
            (p.0 - q.0).hypot(p.1 - q.1) <= tolerance.0 + tolerance.1 * (g.0 - own.0).hypot(g.1 - own.1)
        };
        let mut partners = vec![0usize; self.anchors.len()];
        for (a, &k) in ks.iter().enumerate() {
            for &l in &ks[a + 1..] {
                let (ak, al) = (&self.anchors[k], &self.anchors[l]);
                if label[ak.photo] == label[al.photo] && predicts(ak, al) && predicts(al, ak) {
                    partners[k] += 1;
                    partners[l] += 1;
                }
            }
        }
        partners.iter().map(|&p| p >= ANCHOR_PARTNERS).collect()
    }

    /// Groups hanging off the root's network by a single photo (through strong `pair_ok`
    /// links) that have neither a firm attachment nor at least
    /// `ISLAND_MIN_ANCHORS` anchors confirming each other within the group (and, once
    /// `solved`, agreeing with where the network put the group).
    fn weak_groups(
        &self,
        role: &[Role],
        pair_ok: &[bool],
        roots: &[usize],
        x: &[V4],
        enabled: &[bool],
        solved: bool,
    ) -> Vec<WeakGroup> {
        let n = role.len();
        let usable: Vec<bool> = self.pairs.iter().zip(pair_ok).map(|(t, &ok)| ok && t.is_strong()).collect();
        let mut groups = self.hanging_groups(role, &usable, roots);
        groups.sort_by_key(|(_, g)| std::cmp::Reverse(g.len()));
        let mut gone = vec![false; n];
        let mut out = Vec::new();
        for (u, group) in groups {
            if gone[u] || group.iter().any(|&i| gone[i]) {
                continue;
            }
            let mut label = vec![usize::MAX; n];
            group.iter().for_each(|&i| label[i] = 0);
            if let Some((_, m)) = self.group_offset(x, role, &group, enabled)
                && (!solved || m <= DETACH_M)
            {
                continue;
            }
            let (points, spread) = self.attachment(u, &label, &usable);
            if points >= LINK_MIN_POINTS && spread >= HINGE_MIN_SPREAD_PX {
                continue;
            }
            group.iter().for_each(|&i| gone[i] = true);
            out.push(WeakGroup { group, on: u, points, spread });
        }
        out
    }

    /// How far a group's own anchors would move it relative to the rest of the network: the
    /// similarity that best takes the group's photo centres to where its anchors (at least
    /// `ISLAND_MIN_ANCHORS`, confirming each other within the group) put them, compared with
    /// the same for the anchors elsewhere, as the largest disagreement over the group's
    /// photos (metres). `None` if the group can't judge itself.
    fn group_offset(&self, x: &[V4], role: &[Role], group: &[usize], enabled: &[bool]) -> Option<(usize, f64)> {
        let n = role.len();
        let mut label = vec![usize::MAX; n];
        group.iter().for_each(|&i| label[i] = 0);
        let inside: Vec<usize> = self.credible(x, &label, enabled).iter().enumerate().filter(|(_, c)| **c).map(|(k, _)| k).collect();
        if inside.len() < ISLAND_MIN_ANCHORS {
            return None;
        }
        // Proper ground-to-ground similarities: fit with y mirrored (see `fit_similarity`).
        let correction = |ks: &[usize]| {
            let pts: Vec<_> = ks
                .iter()
                .map(|&k| {
                    let a = &self.anchors[k];
                    let ((ge, gn), (ae, an)) = (apply(&x[a.photo], 0.0, 0.0), apply(&a.params, 0.0, 0.0));
                    (ge, -gn, ae, an)
                })
                .collect();
            fit_similarity(&pts).map(|f| f.p)
        };
        let outside: Vec<usize> = (0..self.anchors.len())
            .filter(|&k| enabled[k] && label[self.anchors[k].photo] != 0 && role[self.anchors[k].photo] != Role::Out)
            .collect();
        let own = correction(&inside)?;
        let rest = if outside.len() >= ISLAND_MIN_ANCHORS { correction(&outside)? } else { [1.0, 0.0, 0.0, 0.0] };
        let m = group
            .iter()
            .map(|&i| {
                let (ge, gn) = apply(&x[i], 0.0, 0.0);
                let ((a, b), (c, d)) = (apply(&own, ge, -gn), apply(&rest, ge, -gn));
                (a - c).hypot(b - d)
            })
            .fold(0.0, f64::max);
        Some((inside.len(), m))
    }

    /// `usable` links from photo `u` into the photos labelled 0: their total number of
    /// points, and those points' RMS distance from their centroid in `u`'s pixels.
    fn attachment(&self, u: usize, label: &[usize], usable: &[bool]) -> (usize, f64) {
        let pts: Vec<(f64, f64)> = self.adj[u]
            .iter()
            .filter(|&&k| usable[k] && label[self.pairs[k].other(u)] == 0)
            .flat_map(|&k| {
                let t = &self.pairs[k];
                t.pts.iter().map(move |q| if t.i == u { (q[0], q[1]) } else { (q[2], q[3]) })
            })
            .collect();
        if pts.is_empty() {
            return (0, 0.0);
        }
        let k = pts.len() as f64;
        let (mx, my) = (pts.iter().map(|p| p.0).sum::<f64>() / k, pts.iter().map(|p| p.1).sum::<f64>() / k);
        (pts.len(), (pts.iter().map(|p| (p.0 - mx).powi(2) + (p.1 - my).powi(2)).sum::<f64>() / k).sqrt())
    }

    /// Groups of photos that hang off a root's network by a single photo (an articulation
    /// point of the `usable` links), as (that photo, the group).
    fn hanging_groups(&self, role: &[Role], usable: &[bool], roots: &[usize]) -> Vec<(usize, Vec<usize>)> {
        let n = role.len();
        let (mut disc, mut low) = (vec![usize::MAX; n], vec![0usize; n]);
        let mut order = Vec::new();
        let mut out = Vec::new();
        for &root in roots {
        if role[root] == Role::Out || disc[root] != usize::MAX {
            continue;
        }
        disc[root] = order.len();
        order.push(root);
        // (photo, pair it was entered by, next adjacency index)
        let mut stack = vec![(root, usize::MAX, 0usize)];
        while let Some(&mut (i, via, ref mut next)) = stack.last_mut() {
            if let Some(&k) = self.adj[i].get(*next) {
                *next += 1;
                let j = self.pairs[k].other(i);
                if k == via || !usable[k] || role[j] == Role::Out {
                    continue;
                }
                if disc[j] == usize::MAX {
                    disc[j] = order.len();
                    low[j] = disc[j];
                    order.push(j);
                    stack.push((j, k, 0));
                } else {
                    low[i] = low[i].min(disc[j]);
                }
            } else {
                stack.pop();
                if let Some(&(parent, _, _)) = stack.last() {
                    low[parent] = low[parent].min(low[i]);
                    if parent != root && low[i] >= disc[parent] {
                        out.push((parent, order[disc[i]..].to_vec()));
                    }
                }
            }
        }
        }
        out
    }

    /// Connected component label per photo.
    fn components(&self) -> Vec<usize> {
        let n = self.frames.len();
        let mut comp = vec![usize::MAX; n];
        let mut next = 0;
        for s in 0..n {
            if comp[s] != usize::MAX {
                continue;
            }
            comp[s] = next;
            let mut stack = vec![s];
            while let Some(i) = stack.pop() {
                for &k in &self.adj[i] {
                    let j = self.pairs[k].other(i);
                    if comp[j] == usize::MAX {
                        comp[j] = next;
                        stack.push(j);
                    }
                }
            }
            next += 1;
        }
        comp
    }

    /// Initial placement of `seed`'s component, grown outwards from `seed`. The next photo
    /// placed is the one with the most strong (then any, then the strongest) links to photos
    /// already placed;
    /// each link proposes a placement, the proposal most links agree with wins, and the
    /// photo is fitted to all links that agree. A single wrong match can't misplace a photo
    /// that has other placed neighbours.
    fn grow(&self, seed: usize, p: V4, x: &mut [Option<V4>]) {
        let n = x.len();
        let (mut strong, mut links, mut total) = (vec![0usize; n], vec![0usize; n], vec![0.0f64; n]);
        let key = |strong: usize, links: usize, total: f64| (strong.min(3), links.min(3), (total * 1e3) as u64);
        let mut heap = BinaryHeap::new();
        let mut place = |heap: &mut BinaryHeap<_>, x: &mut [Option<V4>], i: usize, p: V4| {
            x[i] = Some(p);
            for &k in &self.adj[i] {
                let j = self.pairs[k].other(i);
                if x[j].is_none() {
                    strong[j] += self.pairs[k].is_strong() as usize;
                    links[j] += 1;
                    total[j] += self.pairs[k].strength;
                    heap.push((key(strong[j], links[j], total[j]), j));
                }
            }
        };
        place(&mut heap, x, seed, p);
        while let Some((_, to)) = heap.pop() {
            // Entries are pushed with ever higher keys, so the first one popped is current.
            if x[to].is_some() {
                continue;
            }
            let proposals: Vec<(usize, V4)> = self.adj[to]
                .iter()
                .filter(|&&e| x[self.pairs[e].other(to)].is_some())
                .filter_map(|&e| Some((e, fit_similarity(&self.link_points(e, to, x))?.p)))
                .collect();
            let f = self.frames[to];
            let agree = |a: &V4, b: &V4| corner_distance(f, a, b) <= INIT_AGREE_M;
            let support = |a: &V4| proposals.iter().filter(|(_, b)| agree(a, b)).map(|(e, _)| self.pairs[*e].strength).sum::<f64>();
            let Some((_, best)) = proposals.iter().max_by(|a, b| support(&a.1).total_cmp(&support(&b.1))) else {
                continue;
            };
            let mut pts = Vec::new();
            for (e, q) in &proposals {
                if agree(best, q) {
                    pts.extend(self.link_points(*e, to, x));
                } else {
                    let t = &self.pairs[*e];
                    debug!("initial placement: link #{}-#{} disagrees with the others", t.i, t.j);
                }
            }
            if let Some(fit) = fit_similarity(&pts) {
                place(&mut heap, x, to, fit.p);
            }
        }
    }

    /// Correspondences of pair `k` as (pixel in `to`, ground position given by the other photo).
    fn link_points(&self, k: usize, to: usize, x: &[Option<V4>]) -> Vec<(f64, f64, f64, f64)> {
        let t = &self.pairs[k];
        let from = t.other(to);
        let pf = x[from].expect("linked to a placed photo");
        t.pts
            .iter()
            .map(|q| {
                let (fx, fy, tx, ty) = if from == t.i { (q[0], q[1], q[2], q[3]) } else { (q[2], q[3], q[0], q[1]) };
                let (e, n) = apply(&pf, fx, fy);
                (tx, ty, e, n)
            })
            .collect()
    }

    fn pair_used(&self, k: usize, role: &[Role]) -> bool {
        let (ri, rj) = (role[self.pairs[k].i], role[self.pairs[k].j]);
        ri != Role::Out && rj != Role::Out && (ri.solved() || rj.solved())
    }

    fn pair_rms(&self, x: &[V4]) -> Vec<f64> {
        self.pairs.iter().map(|t| t.rms(&x[t.i], &x[t.j])).collect()
    }

    fn anchor_rms(&self, x: &[V4]) -> Vec<f64> {
        self.anchors.iter().map(|a| a.rms(&x[a.photo])).collect()
    }

    /// Takes free photos that are no longer tied to a fixed photo or an anchor out of the solve.
    fn prune(&self, role: &mut [Role], pw: &[f64], aw: &[f64]) {
        let n = role.len();
        let mut seen = vec![false; n];
        let mut stack: Vec<usize> = (0..n)
            .filter(|&i| {
                matches!(role[i], Role::Fixed | Role::Pinned) || (role[i] == Role::Free && self.anchor_of[i].is_some_and(|k| aw[k] * self.anchors[k].w > 0.0))
            })
            .collect();
        for &i in &stack {
            seen[i] = true;
        }
        while let Some(i) = stack.pop() {
            for &k in &self.adj[i] {
                let j = self.pairs[k].other(i);
                if pw[k] > 0.0 && role[j] != Role::Out && !seen[j] {
                    seen[j] = true;
                    stack.push(j);
                }
            }
        }
        for i in 0..n {
            if role[i] == Role::Free && !seen[i] {
                debug!("photo #{i} lost its connection to the network");
                role[i] = Role::Out;
            }
        }
    }

    /// Weighted linear least squares for the free and pinned photos; returns CG iterations.
    fn solve_linear(&self, role: &[Role], prior: &[V4], pw: &[f64], aw: &[f64], x: &mut [V4]) -> usize {
        let mut var = vec![usize::MAX; role.len()];
        let free: Vec<usize> = (0..role.len()).filter(|&i| role[i].solved()).collect();
        for (v, &i) in free.iter().enumerate() {
            var[i] = v;
        }
        if free.is_empty() {
            return 0;
        }
        let m = free.len();
        let mut sys = System { diag: vec![[[0.0; 4]; 4]; m], off: Vec::new(), rhs: vec![[0.0; 4]; m] };
        for (k, t) in self.pairs.iter().enumerate() {
            let w = pw[k] * t.w;
            if w <= 0.0 {
                continue;
            }
            match (role[t.i], role[t.j]) {
                (ri, rj) if ri.solved() && rj.solved() => {
                    add_scaled(&mut sys.diag[var[t.i]], &t.hii, w);
                    add_scaled(&mut sys.diag[var[t.j]], &t.hjj, w);
                    let mut b = [[0.0; 4]; 4];
                    add_scaled(&mut b, &t.hij, w);
                    sys.off.push((var[t.i], var[t.j], b));
                }
                (ri, Role::Fixed) if ri.solved() => {
                    add_scaled(&mut sys.diag[var[t.i]], &t.hii, w);
                    axpy(&mut sys.rhs[var[t.i]], -w, &mul(&t.hij, &x[t.j]));
                }
                (Role::Fixed, rj) if rj.solved() => {
                    add_scaled(&mut sys.diag[var[t.j]], &t.hjj, w);
                    axpy(&mut sys.rhs[var[t.j]], -w, &mul_t(&t.hij, &x[t.i]));
                }
                _ => {}
            }
        }
        for (k, a) in self.anchors.iter().enumerate() {
            let w = aw[k] * a.w;
            if w > 0.0 && role[a.photo].solved() {
                add_scaled(&mut sys.diag[var[a.photo]], &a.h, w);
                axpy(&mut sys.rhs[var[a.photo]], w, &a.g);
            }
        }
        for (v, &i) in free.iter().enumerate() {
            let r2 = self.frames[i].radius2();
            for (q, d) in [r2, r2, 1.0, 1.0].into_iter().enumerate() {
                sys.diag[v][q][q] += RIDGE * d;
                sys.rhs[v][q] += RIDGE * d * prior[i][q];
            }
            // Pull (a, b) towards the expected scale, keeping the current rotation: the
            // corners' squared displacement is 4·r²·|Δ(a, b)|².
            if let Some(s0) = self.scale_target[i] {
                let s = x[i][0].hypot(x[i][1]);
                if s > 0.0 {
                    let w = SCALE_PRIOR_WEIGHT * 4.0 * r2;
                    for q in 0..2 {
                        sys.diag[v][q][q] += w;
                        sys.rhs[v][q] += w * s0 * x[i][q] / s;
                    }
                }
            }
        }
        for (v, &i) in free.iter().enumerate() {
            if role[i] == Role::Pinned {
                sys.hold(v, &[2, 3], &x[i]);
            }
        }
        let mut sol: Vec<V4> = free.iter().map(|&i| x[i]).collect();
        let iters = sys.pcg(&mut sol);
        if iters >= CG_MAX_ITERS {
            warn!("conjugate gradients did not converge");
        }
        for (v, &i) in free.iter().enumerate() {
            x[i] = sol[v];
        }
        iters
    }

    /// How well photo `i`'s links to other kept photos confirm its placement.
    fn support(&self, i: usize, fit: &Fit, rp: &[f64], link_lim: f64) -> Support {
        let mut s = Support::default();
        let (mut sq, mut cnt, mut sq_all, mut cnt_all) = (0.0, 0, 0.0, 0);
        for &k in &self.adj[i] {
            let t = &self.pairs[k];
            if fit.role[t.other(i)] == Role::Out {
                continue;
            }
            let strong = t.is_strong();
            s.strong += (strong && fit.pair_ok[k]) as usize;
            if !fit.pair_ok[k] || rp[k] > link_lim {
                s.conflicts += 1;
            } else {
                s.agreeing += strong as usize;
                sq += rp[k].powi(2) * t.pts.len() as f64;
                cnt += t.pts.len();
            }
            if fit.pair_ok[k] {
                sq_all += rp[k].powi(2) * t.pts.len() as f64;
                cnt_all += t.pts.len();
            }
        }
        s.rms = if cnt > 0 { (sq / cnt as f64).sqrt() } else { 0.0 };
        s.badness = if cnt_all > 0 { (sq_all / cnt_all as f64).sqrt() } else { 0.0 } + s.conflicts as f64;
        s
    }

    /// Drops every photo the matches don't confirm beyond doubt, re-solving without it until
    /// nothing changes: too few strong links, links that disagree, high residuals, or a group
    /// cut off from the root without enough consistent anchors of its own. Reasons go to
    /// `excluded`. Returns CG iterations.
    fn gate(&self, fit: &mut Fit, roots: &[usize], excluded: &mut [Option<String>]) -> usize {
        let n = fit.role.len();
        let mut is_root = vec![false; n];
        roots.iter().for_each(|&r| is_root[r] = true);
        let pw: Vec<f64> = fit.pair_ok.iter().map(|&ok| if ok { 1.0 } else { 0.0 }).collect();
        let aw: Vec<f64> = fit.anchor_ok.iter().map(|&ok| if ok { 1.0 } else { 0.0 }).collect();
        let prior = fit.x.clone();
        let kept = |fit: &Fit, i: usize| fit.role[i] != Role::Out;

        // Thresholds from this area's residuals.
        let rp = self.pair_rms(&fit.x);
        let med_pair = median(
            (0..self.pairs.len()).filter(|&k| fit.pair_ok[k] && self.pair_used(k, &fit.role)).map(|k| rp[k]).collect(),
        );
        let link_lim = (LINK_RMS_MEDIANS * med_pair).clamp(LINK_RMS_RANGE.0, LINK_RMS_RANGE.1);
        let med_photo = median(
            (0..n)
                .filter(|&i| kept(fit, i))
                .map(|i| self.support(i, fit, &rp, link_lim))
                .filter(|s| s.agreeing > 0)
                .map(|s| s.rms)
                .collect(),
        );
        let photo_lim = (PHOTO_RMS_MEDIANS * med_photo).clamp(PHOTO_RMS_RANGE.0, PHOTO_RMS_RANGE.1);
        info!(
            "gating: median pair {med_pair:.1} m, median photo {med_photo:.1} m -> links agree within {link_lim:.1} m, \
             photos within {photo_lim:.1} m, {MIN_LINKS} strong links needed"
        );

        let mut iters = 0;
        for _ in 0..GATE_ROUNDS {
            let mut drop: Vec<(usize, String)> = Vec::new();

            // Groups cut off from the root need several consistent anchors of their own.
            let mut comp = vec![usize::MAX; n];
            for s in (0..n).filter(|&i| kept(fit, i)) {
                if comp[s] != usize::MAX {
                    continue;
                }
                comp[s] = s;
                let mut members = vec![s];
                let mut next = 0;
                while next < members.len() {
                    let i = members[next];
                    next += 1;
                    for &k in &self.adj[i] {
                        let j = self.pairs[k].other(i);
                        if fit.pair_ok[k] && kept(fit, j) && comp[j] == usize::MAX {
                            comp[j] = s;
                            members.push(j);
                        }
                    }
                }
                let mut label = vec![usize::MAX; n];
                members.iter().for_each(|&i| label[i] = 0);
                let anchors =
                    self.credible_within(&fit.x, &label, &fit.anchor_ok, ISLAND_AGREE).iter().filter(|&&c| c).count();
                if !members.iter().any(|&i| is_root[i]) && anchors < ISLAND_MIN_ANCHORS {
                    let reason =
                        format!("island: {} photos cut off from the root with {anchors} mutually consistent anchors", members.len());
                    drop.extend(members.iter().map(|&i| (i, reason.clone())));
                }
            }

            // Photo by photo. Too few strong links is a matter of the matches alone, so all
            // such photos go at once; disagreement may be a neighbour's fault, so only the
            // worst photo in each neighbourhood goes per round.
            if drop.is_empty() {
                let rp = self.pair_rms(&fit.x);
                let support: Vec<Option<Support>> =
                    (0..n).map(|i| (kept(fit, i) && !is_root[i]).then(|| self.support(i, fit, &rp, link_lim))).collect();
                let mut doubtful: Vec<Option<String>> = vec![None; n];
                for (i, s) in support.iter().enumerate() {
                    let Some(s) = s else { continue };
                    if s.strong < MIN_LINKS {
                        let reason = if s.strong == 0 && self.anchor_of[i].is_some() {
                            "anchor_only: no strong links to other kept photos".to_string()
                        } else {
                            format!("few_links: {} strong links to other kept photos", s.strong)
                        };
                        drop.push((i, reason));
                    } else if s.agreeing < MIN_LINKS {
                        doubtful[i] =
                            Some(format!("conflicting_links: {} of {} strong links agree", s.agreeing, s.strong));
                    } else if 2 * s.conflicts >= s.agreeing {
                        doubtful[i] = Some(format!("conflicting_links: {} links disagree, {} agree", s.conflicts, s.agreeing));
                    } else if s.rms > photo_lim {
                        doubtful[i] = Some(format!("residual: {:.1} m rms", s.rms));
                    }
                }
                if drop.is_empty() {
                    let bad = |j: usize| support[j].as_ref().map_or(0.0, |s| s.badness);
                    for (i, reason) in doubtful.iter().enumerate() {
                        let Some(reason) = reason else { continue };
                        let worst = self.adj[i].iter().map(|&k| self.pairs[k].other(i)).all(|j| {
                            doubtful[j].is_none() || bad(j) < bad(i) || (bad(j) == bad(i) && j < i)
                        });
                        if worst {
                            drop.push((i, reason.clone()));
                        }
                    }
                }
            }
            if drop.is_empty() {
                break;
            }
            for (i, reason) in drop {
                if fit.role[i] != Role::Out {
                    debug!("excluding photo #{i}: {reason}");
                    fit.role[i] = Role::Out;
                    excluded[i] = Some(reason);
                }
            }
            let before = fit.role.clone();
            self.prune(&mut fit.role, &pw, &aw);
            for i in (0..n).filter(|&i| before[i] != fit.role[i]) {
                excluded[i] = Some("disconnected: its links went with excluded photos".to_string());
            }
            iters += self.solve_linear(&fit.role, &prior, &pw, &aw, &mut fit.x);
        }
        fit.pair_rms = self.pair_rms(&fit.x);
        fit.anchor_rms = self.anchor_rms(&fit.x);
        iters
    }

    /// IRLS with a shrinking Cauchy scale, then hard outlier rejection and a clean solve.
    /// Anchors not `anchor_enabled` are ignored.
    fn robust(&self, mut role: Vec<Role>, mut x: Vec<V4>, anchor_enabled: &[bool]) -> Fit {
        let prior = x.clone();
        // The initial placement was grown along a spanning tree, so pairs off the tree that
        // disagree with it are suspect from the start: a single gross outlier (a few km) can
        // otherwise bend the whole network in the first, unweighted solve.
        let mut pw: Vec<f64> = self.pair_rms(&x).into_iter().map(|r| cauchy(r, PAIR_SCALE_START_M)).collect();
        let mut aw: Vec<f64> = anchor_enabled.iter().map(|&e| if e { 1.0 } else { 0.0 }).collect();
        let mut cg_iters = 0;
        let pair_median = |role: &[Role], rp: &[f64]| {
            median((0..self.pairs.len()).filter(|&k| self.pair_used(k, role)).map(|k| rp[k]).collect())
        };
        let anchor_median = |role: &[Role], ra: &[f64]| {
            median(
                (0..self.anchors.len())
                    .filter(|&k| anchor_enabled[k] && role[self.anchors[k].photo].solved())
                    .map(|k| ra[k])
                    .collect(),
            )
        };

        for it in 0..IRLS_ITERS {
            cg_iters += self.solve_linear(&role, &prior, &pw, &aw, &mut x);
            let rp = self.pair_rms(&x);
            let c = (PAIR_SCALE_START_M * 0.5f64.powi(it)).max(PAIR_SCALE_MIN_M).max(PAIR_SCALE_MEDIANS * pair_median(&role, &rp));
            for (w, r) in pw.iter_mut().zip(&rp) {
                *w = cauchy(*r, c);
            }
            let ra = self.anchor_rms(&x);
            let c = (ANCHOR_SCALE_START_M * 0.5f64.powi(it)).max(ANCHOR_SCALE_MIN_M);
            for k in (0..aw.len()).filter(|&k| anchor_enabled[k]) {
                aw[k] = cauchy(ra[k], c);
            }
        }

        let mut pair_ok = vec![true; self.pairs.len()];
        let mut anchor_ok = anchor_enabled.to_vec();
        for round in 0..HARD_ROUNDS {
            let rp = self.pair_rms(&x);
            let ra = self.anchor_rms(&x);
            let pair_lim = PAIR_REJECT_MIN_M.max(PAIR_REJECT_MEDIANS * pair_median(&role, &rp));
            let anchor_lim = ANCHOR_REJECT_MIN_M.max(ANCHOR_REJECT_MEDIANS * anchor_median(&role, &ra));
            let new_pair_ok: Vec<bool> = rp.iter().map(|&r| r <= pair_lim).collect();
            let new_anchor_ok: Vec<bool> = (0..ra.len()).map(|k| anchor_enabled[k] && ra[k] <= anchor_lim).collect();
            if round > 0 && new_pair_ok == pair_ok && new_anchor_ok == anchor_ok {
                break;
            }
            (pair_ok, anchor_ok) = (new_pair_ok, new_anchor_ok);
            pw = pair_ok.iter().map(|&ok| if ok { 1.0 } else { 0.0 }).collect();
            aw = anchor_ok.iter().map(|&ok| if ok { 1.0 } else { 0.0 }).collect();
            self.prune(&mut role, &pw, &aw);
            cg_iters += self.solve_linear(&role, &prior, &pw, &aw, &mut x);
        }
        let pair_rms = self.pair_rms(&x);
        let anchor_rms = self.anchor_rms(&x);
        Fit { role, x, pair_ok, pair_rms, anchor_ok, anchor_rms, cg_iters }
    }
}

fn cauchy(r: f64, c: f64) -> f64 {
    1.0 / (1.0 + (r / c).powi(2))
}

fn median(mut v: Vec<f64>) -> f64 {
    if v.is_empty() {
        return 0.0;
    }
    let mid = v.len() / 2;
    *v.select_nth_unstable_by(mid, f64::total_cmp).1
}

/// Block-sparse symmetric normal equations with 4x4 blocks: `diag[i]` and, for each
/// `(i, j, m)` in `off`, `m` at (i, j) and its transpose at (j, i).
struct System {
    diag: Vec<M4>,
    off: Vec<(usize, usize, M4)>,
    rhs: Vec<V4>,
}

impl System {
    fn apply(&self, x: &[V4], y: &mut [V4]) {
        for ((yi, d), xi) in y.iter_mut().zip(&self.diag).zip(x) {
            *yi = mul(d, xi);
        }
        for (i, j, m) in &self.off {
            axpy(&mut y[*i], 1.0, &mul(m, &x[*j]));
            axpy(&mut y[*j], 1.0, &mul_t(m, &x[*i]));
        }
    }

    /// Constrains components `dofs` of unknown `v` to their values in `value`, eliminating
    /// them symmetrically (their rows and columns become identity).
    fn hold(&mut self, v: usize, dofs: &[usize], value: &V4) {
        let mut fixed = [0.0; 4];
        for &d in dofs {
            fixed[d] = value[d];
        }
        // Move the known values' contributions to the right-hand side, then clear them.
        let d = &mut self.diag[v];
        axpy(&mut self.rhs[v], -1.0, &mul(d, &fixed));
        for &q in dofs {
            for k in 0..4 {
                d[q][k] = 0.0;
                d[k][q] = 0.0;
            }
            d[q][q] = 1.0;
            self.rhs[v][q] = value[q];
        }
        for (i, j, m) in &mut self.off {
            if *j == v {
                axpy(&mut self.rhs[*i], -1.0, &mul(m, &fixed));
                dofs.iter().for_each(|&q| (0..4).for_each(|k| m[k][q] = 0.0));
            } else if *i == v {
                axpy(&mut self.rhs[*j], -1.0, &mul_t(m, &fixed));
                dofs.iter().for_each(|&q| m[q] = [0.0; 4]);
            }
        }
    }

    /// Block-Jacobi preconditioned conjugate gradients, warm-started from `x`.
    fn pcg(&self, x: &mut [V4]) -> usize {
        let m = x.len();
        let pre: Vec<M4> = self.diag.iter().map(|d| invert(d).unwrap_or_else(|| diag_inverse(d))).collect();
        let precondition = |r: &[V4]| -> Vec<V4> { pre.iter().zip(r).map(|(p, r)| mul(p, r)).collect() };
        let mut r = vec![[0.0; 4]; m];
        self.apply(x, &mut r);
        for (ri, bi) in r.iter_mut().zip(&self.rhs) {
            for q in 0..4 {
                ri[q] = bi[q] - ri[q];
            }
        }
        let tol = CG_TOL * dot(&self.rhs, &self.rhs).sqrt().max(1e-30);
        let mut z = precondition(&r);
        let mut p = z.clone();
        let mut rz = dot(&r, &z);
        let mut ap = vec![[0.0; 4]; m];
        for it in 0..CG_MAX_ITERS {
            if dot(&r, &r).sqrt() <= tol {
                return it;
            }
            self.apply(&p, &mut ap);
            let pap = dot(&p, &ap);
            if pap <= 0.0 || !pap.is_finite() {
                return it;
            }
            let alpha = rz / pap;
            for i in 0..m {
                axpy(&mut x[i], alpha, &p[i]);
                axpy(&mut r[i], -alpha, &ap[i]);
            }
            z = precondition(&r);
            let rz_new = dot(&r, &z);
            let beta = rz_new / rz;
            rz = rz_new;
            for i in 0..m {
                for q in 0..4 {
                    p[i][q] = z[i][q] + beta * p[i][q];
                }
            }
        }
        CG_MAX_ITERS
    }
}

fn dot(a: &[V4], b: &[V4]) -> f64 {
    a.iter().zip(b).map(|(a, b)| a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3]).sum()
}

fn axpy(y: &mut V4, s: f64, x: &V4) {
    for q in 0..4 {
        y[q] += s * x[q];
    }
}

fn add_outer(m: &mut M4, u: &V4, v: &V4, s: f64) {
    for (row, ur) in m.iter_mut().zip(u) {
        axpy(row, s * ur, v);
    }
}

fn add_scaled(m: &mut M4, a: &M4, s: f64) {
    for r in 0..4 {
        for c in 0..4 {
            m[r][c] += s * a[r][c];
        }
    }
}

fn mul(m: &M4, v: &V4) -> V4 {
    m.map(|row| row[0] * v[0] + row[1] * v[1] + row[2] * v[2] + row[3] * v[3])
}

fn mul_t(m: &M4, v: &V4) -> V4 {
    std::array::from_fn(|c| m[0][c] * v[0] + m[1][c] * v[1] + m[2][c] * v[2] + m[3][c] * v[3])
}

/// Gauss–Jordan with partial pivoting.
fn invert(m: &M4) -> Option<M4> {
    let mut a = *m;
    let mut inv: M4 = std::array::from_fn(|r| std::array::from_fn(|c| if r == c { 1.0 } else { 0.0 }));
    for c in 0..4 {
        let piv = (c..4).max_by(|&r, &s| a[r][c].abs().total_cmp(&a[s][c].abs()))?;
        if a[piv][c].abs() < 1e-300 {
            return None;
        }
        a.swap(c, piv);
        inv.swap(c, piv);
        let d = a[c][c];
        for k in 0..4 {
            a[c][k] /= d;
            inv[c][k] /= d;
        }
        for r in (0..4).filter(|&r| r != c) {
            let f = a[r][c];
            for k in 0..4 {
                a[r][k] -= f * a[c][k];
                inv[r][k] -= f * inv[c][k];
            }
        }
    }
    Some(inv)
}

fn diag_inverse(m: &M4) -> M4 {
    std::array::from_fn(|r| std::array::from_fn(|c| if r == c && m[r][r] > 0.0 { 1.0 / m[r][r] } else { 0.0 }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use common::{Fit as PhotoFit, Photo};

    /// SplitMix64, so tests need no dependencies.
    struct Rng(u64);

    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^ (z >> 31)
        }

        fn uniform(&mut self) -> f64 {
            (self.next() >> 11) as f64 / (1u64 << 53) as f64
        }

        fn normal(&mut self) -> f64 {
            let (u, v) = (self.uniform().max(1e-300), self.uniform());
            (-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * v).cos()
        }
    }

    const W: u32 = 600;
    const H: u32 = 400;
    /// Photo spacing (east, north): ~60% overlap along strips, ~50% between them.
    const STEP: (f64, f64) = (700.0, 900.0);

    /// Similarity with the image centre at (e, n).
    fn centred(scale: f64, rot: f64, e: f64, n: f64) -> Similarity {
        let mut s = Similarity::new(scale, rot, 0.0, 0.0);
        let (ce, cn) = s.apply(W as f64 / 2.0, H as f64 / 2.0);
        s.tx = e - ce;
        s.ty = n - cn;
        s
    }

    fn centre(s: &Similarity) -> (f64, f64) {
        s.apply(W as f64 / 2.0, H as f64 / 2.0)
    }

    struct Scene {
        photos: Vec<StitchPhoto>,
        truth: Vec<Similarity>,
        pairs: Vec<PairMatch>,
        anchors: Vec<Anchor>,
    }

    /// Strips of photos flown alternately east and west, ~3 m/px (1200 x 1800 m footprints),
    /// `step` (east, north) apart, offset by `(e0, n0)`.
    fn grid(rng: &mut Rng, prefix: &str, rows: usize, cols: usize, step: (f64, f64), e0: f64, n0: f64) -> (Vec<StitchPhoto>, Vec<Similarity>) {
        let mut photos = Vec::new();
        let mut truth = Vec::new();
        for r in 0..rows {
            for c in 0..cols {
                let e = e0 + c as f64 * step.0 + 30.0 * rng.normal();
                let n = n0 + r as f64 * step.1 + 30.0 * rng.normal();
                let rot = if r % 2 == 0 { 90.0 } else { 270.0 } + 2.0 * rng.normal();
                let s = centred(3.0 * (1.0 + 0.03 * rng.normal()), rot, e, n);
                let id = format!("{prefix}{r:02}_{c:03}");
                let photo = Photo {
                    id: id.clone(),
                    bild_id: id,
                    strip: format!("{prefix}{r:02}"),
                    number: Some(c as u32),
                    year: 1929,
                    e: e + 1000.0 * rng.normal(),
                    n: n + 1000.0 * rng.normal(),
                    side_m: 1200.0 * (1.0 + 0.1 * rng.normal()),
                    aspect: Some(1.5),
                    heading_deg: 0.0,
                    rotation_deg: s.rotation_deg() + 5.0 * rng.normal(),
                    fit: PhotoFit::Matched,
                    camera: None,
                };
                photos.push(StitchPhoto { image: String::new(), photo, width: W, height: H });
                truth.push(s);
            }
        }
        (photos, truth)
    }

    /// Correspondences between every overlapping pair, with pixel noise.
    fn match_all(rng: &mut Rng, photos: &[StitchPhoto], truth: &[Similarity], noise_px: f64) -> Vec<PairMatch> {
        let mut out = Vec::new();
        for i in 0..truth.len() {
            for j in i + 1..truth.len() {
                let ((ei, ni), (ej, nj)) = (centre(&truth[i]), centre(&truth[j]));
                if (ei - ej).hypot(ni - nj) > 2500.0 {
                    continue;
                }
                let mut points = Vec::new();
                for _ in 0..300 {
                    let (xa, ya) = (rng.uniform() * W as f64, rng.uniform() * H as f64);
                    let (e, n) = truth[i].apply(xa, ya);
                    let (xb, yb) = truth[j].invert(e, n);
                    if (0.0..W as f64).contains(&xb) && (0.0..H as f64).contains(&yb) && points.len() < 30 {
                        points.push([xa, ya, xb, yb].map(|v| v + noise_px * rng.normal()));
                    }
                }
                if points.len() >= 8 {
                    out.push(pair(&photos[i], &photos[j], points));
                }
            }
        }
        out
    }

    fn pair(a: &StitchPhoto, b: &StitchPhoto, points: Vec<[f64; 4]>) -> PairMatch {
        PairMatch {
            a: a.photo.bild_id.clone(),
            b: b.photo.bild_id.clone(),
            inliers: points.len(),
            candidates: 2 * points.len(),
            points,
            scale: 1.0,
            rotation_deg: 0.0,
        }
    }

    /// Anchors for a fraction of the photos, off by `sigma_m` per axis plus a little scale
    /// and rotation error.
    fn anchors(rng: &mut Rng, photos: &[StitchPhoto], truth: &[Similarity], frac: f64, sigma_m: f64) -> Vec<Anchor> {
        let mut out = Vec::new();
        for (p, s) in photos.iter().zip(truth) {
            if rng.uniform() < frac {
                let (e, n) = centre(s);
                let t = centred(
                    s.scale() * (1.0 + 0.02 * rng.normal()),
                    s.rotation_deg() + 0.5 * rng.normal(),
                    e + sigma_m * rng.normal(),
                    n + sigma_m * rng.normal(),
                );
                out.push(Anchor { bild_id: p.photo.bild_id.clone(), transform: t, ncc: 0.5 + 0.4 * rng.uniform() });
            }
        }
        out
    }

    /// Largest corner distance between two placements of a photo.
    fn corner_err(a: &Similarity, b: &Similarity) -> f64 {
        [(0.0, 0.0), (W as f64, 0.0), (W as f64, H as f64), (0.0, H as f64)]
            .iter()
            .map(|&(x, y)| {
                let (p, q) = (a.apply(x, y), b.apply(x, y));
                (p.0 - q.0).hypot(p.1 - q.1)
            })
            .fold(0.0, f64::max)
    }

    /// 6 x 8 grid with 3 corrupted pairs, 2 spurious ones and 2 badly wrong anchors.
    fn scene(rng: &mut Rng) -> (Scene, Vec<(String, String)>, Vec<String>) {
        let (photos, truth) = grid(rng, "T", 6, 8, STEP, 300_000.0, 6_440_000.0);
        let mut pairs = match_all(rng, &photos, &truth, 0.7);
        let mut bad = Vec::new();
        for k in [5, pairs.len() / 2, pairs.len() - 7] {
            for q in &mut pairs[k].points {
                q[2] += 90.0;
                q[3] -= 60.0;
            }
            bad.push((pairs[k].a.clone(), pairs[k].b.clone()));
        }
        // Spurious matches between photos that don't overlap at all.
        for (i, j) in [(0, 47), (10, 30)] {
            let points = (0..15)
                .map(|_| {
                    let (x, y) = (rng.uniform() * 500.0, rng.uniform() * 300.0);
                    [x, y, 0.98 * x + 40.0, 0.98 * y + 20.0]
                })
                .collect();
            pairs.push(pair(&photos[i], &photos[j], points));
            bad.push((photos[i].photo.bild_id.clone(), photos[j].photo.bild_id.clone()));
        }
        let mut anchors = anchors(rng, &photos, &truth, 0.6, 40.0);
        let mut wrong = Vec::new();
        for a in anchors.iter_mut().skip(3).step_by(11).take(2) {
            a.transform.tx += 1500.0;
            a.transform.ty -= 700.0;
            a.ncc = 0.9;
            wrong.push(a.bild_id.clone());
        }
        (Scene { photos, truth, pairs, anchors }, bad, wrong)
    }

    #[test]
    fn similarity_fit_and_frames() {
        let p = [2.0, -1.5, 100.0, -40.0];
        let pts: Vec<_> = [(1.0, 2.0), (-30.0, 5.0), (12.0, -40.0)]
            .iter()
            .map(|&(x, y)| {
                let (e, n) = apply(&p, x, y);
                (x, y, e, n)
            })
            .collect();
        let f = fit_similarity(&pts).unwrap();
        assert!(f.rms < 1e-9 && p.iter().zip(&f.p).all(|(a, b)| (a - b).abs() < 1e-9));

        let frame = Frame { cx: 300.0, cy: 200.0 };
        let s = Similarity::new(2.5, 123.0, 301_000.0, 6_441_000.0);
        let q = frame.params(&s, (300_000.0, 6_440_000.0));
        let back = frame.to_similarity(&q, (300_000.0, 6_440_000.0));
        assert!(corner_err(&s, &back) < 1e-6);
        let inv = invert(&[[4.0, 1.0, 0.0, 2.0], [1.0, 3.0, 0.0, 0.0], [0.0, 0.0, 2.0, 0.0], [2.0, 0.0, 0.0, 5.0]]).unwrap();
        let v = mul(&inv, &[7.0, 4.0, 2.0, 7.0]);
        assert!(v.iter().all(|c| (c - 1.0).abs() < 1e-12));
    }

    /// Largest corner error over the placed photos.
    fn worst_error(s: &Scene, sol: &Solution) -> f64 {
        s.photos
            .iter()
            .zip(&s.truth)
            .filter_map(|(p, t)| Some(corner_err(sol.transforms.get(&p.photo.bild_id)?, t)))
            .fold(0.0, f64::max)
    }

    /// Every photo is either placed or excluded with a reason, never both.
    fn assert_accounted(photos: &[StitchPhoto], sol: &Solution) {
        assert_eq!(sol.transforms.len() + sol.excluded.len(), photos.len(), "{:?}", sol.excluded);
        assert!(sol.excluded.iter().all(|(id, _)| !sol.transforms.contains_key(id)));
    }

    /// The scene with its root's anchor made exact.
    fn exact_root(rng: &mut Rng) -> (Scene, Vec<(String, String)>, Vec<String>, String) {
        let (mut s, bad, wrong) = scene(rng);
        let root = 2 * 8 + 3;
        let id = s.photos[root].photo.bild_id.clone();
        s.anchors.retain(|a| a.bild_id != id);
        s.anchors.push(Anchor { bild_id: id.clone(), transform: s.truth[root], ncc: 0.8 });
        (s, bad, wrong, id)
    }

    #[test]
    fn network_alone_recovers_grid_and_rejects_outliers() {
        let (s, bad, _, id) = exact_root(&mut Rng(1));
        let opts = SolveOptions { root: Some(id.clone()), anchor_weight: 0.0, ..Default::default() };
        let sol = solve(&s.photos, &s.pairs, &s.anchors, &opts);
        assert_eq!(sol.root, id);
        assert_accounted(&s.photos, &sol);
        // Photos next to the corrupted pairs may lose too many confirming links.
        assert!(sol.transforms.len() >= s.photos.len() - 3, "{:?}", sol.excluded);
        let worst = worst_error(&s, &sol);
        assert!(worst < 10.0, "worst corner error {worst:.1} m");
        let mut expected = bad.clone();
        expected.sort();
        assert_eq!(sol.rejected_pairs, expected);
        assert!(sol.rms_m < 6.0, "rms {:.1}", sol.rms_m);
    }

    #[test]
    fn noisy_anchors_bend_the_network_only_slightly() {
        let (s, bad, _, id) = exact_root(&mut Rng(1));
        let sol = solve(&s.photos, &s.pairs, &s.anchors, &SolveOptions { root: Some(id.clone()), ..Default::default() });
        assert_accounted(&s.photos, &sol);
        assert!(sol.transforms.len() >= s.photos.len() - 3, "{:?}", sol.excluded);
        // Anchors are off by 40 m (per axis) and 2% in scale; they pull a little.
        let worst = worst_error(&s, &sol);
        assert!(worst < 20.0, "worst corner error {worst:.1} m");
        assert_eq!(sol.rejected_pairs.len(), bad.len(), "{:?}", sol.rejected_pairs);
    }

    #[test]
    fn auto_root_avoids_wrong_anchors() {
        let mut rng = Rng(2);
        let (s, bad, wrong) = scene(&mut rng);
        let sol = solve(&s.photos, &s.pairs, &s.anchors, &SolveOptions::default());
        assert!(!wrong.contains(&sol.root), "picked a wrong anchor as root");
        assert_accounted(&s.photos, &sol);
        assert!(sol.transforms.len() >= s.photos.len() - 3, "{:?}", sol.excluded);
        // Absolute placement is only as good as the root's anchor; the shape must be right.
        let pts: Vec<_> = s
            .photos
            .iter()
            .zip(&s.truth)
            .filter_map(|(p, t)| {
                let ((x, y), (e, n)) = (centre(t), centre(sol.transforms.get(&p.photo.bild_id)?));
                // y flipped: `fit_similarity` fits pixel-style (mirrored) similarities.
                Some((x - 300_000.0, 6_440_000.0 - y, e - 300_000.0, n - 6_440_000.0))
            })
            .collect();
        let f = fit_similarity(&pts).unwrap();
        assert!(f.rms < 5.0, "shape error {:.1} m rms", f.rms);
        let (scale, offset) = (f.p[0].hypot(f.p[1]), f.p[2].hypot(f.p[3]));
        assert!((scale - 1.0).abs() < 0.01 && offset < 100.0, "scale {scale}, offset {offset:.0} m");
        let worst = worst_error(&s, &sol);
        assert!(worst < 100.0, "worst corner error {worst:.1} m");
        for b in &bad {
            assert!(sol.rejected_pairs.contains(b), "{b:?} not rejected");
        }
    }

    #[test]
    fn excludes_leaf_with_a_single_wrong_link() {
        let mut rng = Rng(5);
        let (mut photos, mut truth) = grid(&mut rng, "A", 4, 5, STEP, 300_000.0, 6_440_000.0);
        let mut pairs = match_all(&mut rng, &photos, &truth, 0.5);
        let anchors = anchors(&mut rng, &photos, &truth, 0.5, 30.0);
        // A photo beyond the east edge, overlapping only the last photo of the first strip,
        // through a match that is consistent but wrong (shifted ~400 m). Nothing contradicts it.
        let (leaf, leaf_truth) = grid(&mut rng, "Z", 1, 1, STEP, 300_000.0 + 5.0 * 700.0, 6_440_000.0);
        let mut link = match_all(&mut rng, &[photos[4].clone(), leaf[0].clone()], &[truth[4], leaf_truth[0]], 0.5);
        assert_eq!(link.len(), 1);
        for q in &mut link[0].points {
            q[2] += 100.0;
            q[3] += 70.0;
        }
        pairs.extend(link);
        photos.extend(leaf.iter().cloned());
        truth.extend(leaf_truth.iter().copied());

        let sol = solve(&photos, &pairs, &anchors, &SolveOptions::default());
        assert_accounted(&photos, &sol);
        assert!(!sol.transforms.contains_key("Z00_000"), "misplaced leaf kept");
        let reason = &sol.excluded.iter().find(|(id, _)| id == "Z00_000").unwrap().1;
        assert!(reason.starts_with("few_links"), "{reason}");
        assert_eq!(sol.transforms.len(), 20, "{:?}", sol.excluded);
        for (p, t) in photos.iter().zip(&truth).take(20) {
            let err = corner_err(&sol.transforms[&p.photo.bild_id], t);
            assert!(err < 60.0, "{} off by {err:.0} m", p.photo.bild_id);
        }
    }

    #[test]
    fn keeps_well_anchored_islands_only() {
        let mut rng = Rng(3);
        let (mut photos, mut truth) = grid(&mut rng, "A", 4, 5, STEP, 300_000.0, 6_440_000.0);
        let mut pairs = match_all(&mut rng, &photos, &truth, 0.5);
        let mut anchors = anchors(&mut rng, &photos, &truth, 0.5, 30.0);
        // B: anchored throughout, kept. C: no anchors. D: only two anchors.
        let mut islands = Vec::new();
        for (name, e0, frac) in [("B", 320_000.0, 1.0), ("C", 340_000.0, 0.0), ("D", 360_000.0, 1.0)] {
            let (p, t) = grid(&mut rng, name, 2, 3, STEP, e0, 6_440_000.0);
            pairs.extend(match_all(&mut rng, &p, &t, 0.5));
            let n = if name == "D" { 2 } else { 6 };
            anchors.extend(super::tests::anchors(&mut rng, &p[..n], &t[..n], frac, 30.0));
            photos.extend(p.iter().cloned());
            truth.extend(t.iter().copied());
            islands.push(p);
        }

        let sol = solve(&photos, &pairs, &anchors, &SolveOptions::default());
        assert_accounted(&photos, &sol);
        assert!(sol.root.starts_with('A'));
        assert_eq!(sol.transforms.len(), 20 + 6, "{:?}", sol.excluded);
        let reason = |id: &str| sol.excluded.iter().find(|(e, _)| e == id).map(|(_, r)| r.split(':').next().unwrap().to_string());
        assert!(islands[1].iter().all(|p| reason(&p.photo.bild_id).as_deref() == Some("unanchored_island")));
        assert!(islands[2].iter().all(|p| reason(&p.photo.bild_id).as_deref() == Some("island")), "{:?}", sol.excluded);
        for (p, t) in photos.iter().zip(&truth).filter(|(p, _)| sol.transforms.contains_key(&p.photo.bild_id)) {
            let err = corner_err(&sol.transforms[&p.photo.bild_id], t);
            assert!(err < 100.0, "{} off by {err:.0} m", p.photo.bild_id);
        }
    }

    #[test]
    fn cuts_a_bad_bridge_photo_and_keeps_the_anchored_block() {
        let mut rng = Rng(6);
        let (mut photos, mut truth) = grid(&mut rng, "A", 4, 5, STEP, 300_000.0, 6_440_000.0);
        let mut pairs = match_all(&mut rng, &photos, &truth, 0.5);
        let mut anchors = anchors(&mut rng, &photos, &truth, 0.5, 30.0);
        // Block B east of A with a gap, joined only through photo X, whose matches into B
        // are consistent but wrong: they would put B 800 m off.
        let (pb, tb) = grid(&mut rng, "B", 4, 5, STEP, 304_400.0, 6_440_000.0);
        pairs.extend(match_all(&mut rng, &pb, &tb, 0.5));
        anchors.extend(super::tests::anchors(&mut rng, &pb, &tb, 0.6, 30.0));
        let (px, tx) = grid(&mut rng, "X", 1, 1, STEP, 303_600.0, 6_440_450.0);
        let mut with_a = photos.clone();
        with_a.push(px[0].clone());
        let mut ta = truth.clone();
        ta.push(tx[0]);
        pairs.extend(match_all(&mut rng, &with_a, &ta, 0.5).into_iter().filter(|m| m.b == "X00_000"));
        let mut fake = tx[0];
        fake.tx += 700.0;
        fake.ty -= 400.0;
        let mut with_b = pb.clone();
        with_b.push(px[0].clone());
        let mut tbf = tb.clone();
        tbf.push(fake);
        let bridge: Vec<PairMatch> = match_all(&mut rng, &with_b, &tbf, 0.5).into_iter().filter(|m| m.b == "X00_000").collect();
        assert!(bridge.len() >= 2, "X must overlap B");
        pairs.extend(bridge);
        photos.extend(pb.iter().cloned());
        photos.extend(px.iter().cloned());
        truth.extend(tb.iter().copied());
        truth.extend(tx.iter().copied());

        let root = photos[7].photo.bild_id.clone();
        let sol = solve(&photos, &pairs, &anchors, &SolveOptions { root: Some(root), ..Default::default() });
        assert_accounted(&photos, &sol);
        let reason = &sol.excluded.iter().find(|(id, _)| id == "X00_000").expect("bridge kept").1;
        // Cut as a bridge its block's anchors contradict, or by the per-photo gate (its links
        // into A are rejected once B stands on its anchors).
        assert!(reason.starts_with("bad_bridge") || reason.starts_with("conflicting_links"), "{reason}");
        for (p, t) in photos.iter().zip(&truth).take(40) {
            let s = sol.transforms.get(&p.photo.bild_id).unwrap_or_else(|| panic!("{} left out: {:?}", p.photo.bild_id, sol.excluded));
            let err = corner_err(s, t);
            assert!(err < 150.0, "{} off by {err:.0} m", p.photo.bild_id);
        }
    }

    /// Largest error over `ids` after the best similarity between truth and solution (the
    /// shape error, metres).
    fn shape_error(photos: &[StitchPhoto], truth: &[Similarity], sol: &Solution, prefix: char) -> f64 {
        let pts: Vec<_> = photos
            .iter()
            .zip(truth)
            .filter(|(p, _)| p.photo.bild_id.starts_with(prefix))
            .filter_map(|(p, t)| {
                let ((x, y), (e, n)) = (centre(t), centre(sol.transforms.get(&p.photo.bild_id)?));
                Some((x - 300_000.0, 6_440_000.0 - y, e - 300_000.0, n - 6_440_000.0))
            })
            .collect();
        let f = fit_similarity(&pts).unwrap();
        pts.iter()
            .map(|&(x, y, e, n)| {
                let (pe, pn) = apply(&f.p, x, y);
                (pe - e).hypot(pn - n)
            })
            .fold(0.0, f64::max)
    }

    #[test]
    fn bootstrap_places_every_confident_group_without_anchors() {
        let mut rng = Rng(7);
        let (mut photos, mut truth) = grid(&mut rng, "A", 4, 5, STEP, 300_000.0, 6_440_000.0);
        let mut pairs = match_all(&mut rng, &photos, &truth, 0.5);
        let (pc, tc) = grid(&mut rng, "C", 2, 3, STEP, 340_000.0, 6_440_000.0);
        pairs.extend(match_all(&mut rng, &pc, &tc, 0.5));
        photos.extend(pc.iter().cloned());
        truth.extend(tc.iter().copied());
        // A lone photo with no matches, and a leaf hanging on C by a single link.
        let (lone, tl) = grid(&mut rng, "L", 1, 1, STEP, 360_000.0, 6_440_000.0);
        let (leaf, tf) = grid(&mut rng, "Z", 1, 1, STEP, 340_000.0 + 3.0 * 700.0, 6_440_000.0);
        pairs.extend(match_all(&mut rng, &[pc[2].clone(), leaf[0].clone()], &[tc[2], tf[0]], 0.5));
        photos.extend(lone.iter().chain(&leaf).cloned());
        truth.extend(tl.iter().chain(&tf).copied());

        // Normal mode keeps only the root's group.
        let sol = solve(&photos, &pairs, &[], &SolveOptions::default());
        assert_accounted(&photos, &sol);
        assert_eq!(sol.transforms.len(), 20, "{:?}", sol.excluded);
        assert_eq!(sol.components.len(), 1);

        let sol = solve(&photos, &pairs, &[], &SolveOptions { bootstrap: true, ..Default::default() });
        assert_accounted(&photos, &sol);
        assert_eq!(sol.transforms.len(), 26, "{:?}", sol.excluded);
        let sizes: Vec<usize> = sol.components.iter().map(Vec::len).collect();
        assert_eq!(sizes, [20, 6]);
        assert!(sol.components[1].iter().all(|id| id.starts_with('C')));
        let reason = |id: &str| sol.excluded.iter().find(|(e, _)| e == id).map(|(_, r)| r.split(':').next().unwrap().to_string());
        assert_eq!(reason("L00_000").as_deref(), Some("no_matches"));
        assert_eq!(reason("Z00_000").as_deref(), Some("few_links"));
        // Each group is placed only roughly (raw estimate), but its shape is right.
        for prefix in ['A', 'C'] {
            let err = shape_error(&photos, &truth, &sol, prefix);
            assert!(err < 15.0, "group {prefix}: shape error {err:.1} m");
        }
    }

    /// `cargo test --release -p stitch-solve -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn scales_to_large_areas() {
        let mut rng = Rng(4);
        let (photos, truth) = grid(&mut rng, "L", 38, 40, (450.0, 600.0), 300_000.0, 6_440_000.0);
        let pairs = match_all(&mut rng, &photos, &truth, 0.7);
        let anchors = anchors(&mut rng, &photos, &truth, 0.6, 60.0);
        let t = std::time::Instant::now();
        let sol = solve(&photos, &pairs, &anchors, &SolveOptions::default());
        let elapsed = t.elapsed();
        let errs: Vec<f64> = photos
            .iter()
            .zip(&truth)
            .filter_map(|(p, t)| Some(corner_err(sol.transforms.get(&p.photo.bild_id)?, t)))
            .collect();
        let mean = errs.iter().sum::<f64>() / errs.len() as f64;
        let worst = errs.iter().copied().fold(0.0, f64::max);
        println!(
            "{} photos, {} pairs: {elapsed:?}, {} kept, rms {:.1} m, {} rejected, corner error mean {mean:.1} m, worst {worst:.1} m",
            photos.len(),
            pairs.len(),
            sol.transforms.len(),
            sol.rms_m,
            sol.rejected_pairs.len()
        );
        assert!(sol.transforms.len() >= photos.len() - 10);
        assert!(elapsed.as_secs_f64() < 30.0);
    }
}



