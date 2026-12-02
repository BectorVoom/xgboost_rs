//! Quantile cuts — a port of XGBoost's weighted-quantile sketch.
//!
//! This is a faithful port of `WQSummary` + `QuantileSketchTemplate` +
//! `HostSketchContainer` (xgboost 3.0.5, `src/common/quantile.{h,cc}`). The cut
//! points it produces are the single largest divergence risk against the
//! reference implementation, so the structure is kept deliberately close to the
//! original — same pruning arithmetic, same `f32` rank type, same push order —
//! and is asserted bit-for-bit against `DMatrix.get_quantile_cut()` fixtures in
//! `tests/oracle.rs`.

use super::DMatrix;
use crate::Result;
use rayon::prelude::*;
use std::cmp::Ordering;

/// Sketch capacity factor: `WQSketch::kFactor` upstream.
///
/// 3.4.0 lowered this from `8.0` to `2.0`. Combined with the epsilon change
/// (see [`sketch_epsilon`]) the internal epsilon a level is sized to goes from
/// `1 / (8 * bins)` to `1 / (2 * bins)` — four times coarser — so a feature's
/// summary is pruned in cases where 3.0.5 kept every value. That is the change
/// with the widest reach: it moves cut values whenever a column has more
/// distinct values than roughly `2 * max_bin`.
const K_FACTOR: f32 = 2.0;

/// One summary element: a value with its rank interval `[rmin, rmax]`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct Entry {
    rmin: f32,
    rmax: f32,
    wmin: f32,
    value: f32,
}

impl Entry {
    /// Rank lower bound for values strictly greater than `value`.
    #[inline]
    fn rmin_next(&self) -> f32 {
        self.rmin + self.wmin
    }

    /// Rank upper bound for values strictly smaller than `value`.
    #[inline]
    fn rmax_prev(&self) -> f32 {
        self.rmax - self.wmin
    }
}

#[derive(Clone, Copy, Debug, Default)]
struct QEntry {
    value: f32,
    weight: f32,
}

/// Order-preserving `f32` -> `u32` mapping, so floats can be radix sorted.
///
/// Flipping the sign bit orders the positives above the negatives; inverting
/// negatives reverses their descending bit pattern.
#[inline]
fn float_key(f: f32) -> u32 {
    let b = f.to_bits();
    if (b as i32) < 0 { !b } else { b ^ 0x8000_0000 }
}

/// Sort the staging queue by value.
///
/// The queue holds tens of thousands of entries and is re-sorted every time it
/// fills, which makes it the dominant cost of sketching. A least-significant
/// digit radix sort beats the comparison sort here; passes whose digit is
/// constant across the queue are skipped, which is common when a feature's
/// values share an exponent range.
fn sort_queue(queue: &mut [QEntry], scratch: &mut Vec<QEntry>) {
    let n = queue.len();
    // Radix bookkeeping does not pay for itself on short queues.
    if n < 512 {
        queue.sort_unstable_by(|a, b| a.value.partial_cmp(&b.value).unwrap_or(Ordering::Equal));
        return;
    }

    let mut counts = [[0u32; 256]; 4];
    for e in queue.iter() {
        let k = float_key(e.value);
        for (p, c) in counts.iter_mut().enumerate() {
            c[((k >> (8 * p)) & 0xff) as usize] += 1;
        }
    }

    scratch.clear();
    scratch.resize(n, QEntry::default());
    let mut in_scratch = false;
    for p in 0..4 {
        // Every entry shares this digit: the pass would be a plain copy.
        if counts[p].iter().any(|&c| c as usize == n) {
            continue;
        }
        let mut offsets = [0u32; 256];
        let mut acc = 0u32;
        for (o, c) in offsets.iter_mut().zip(&counts[p]) {
            *o = acc;
            acc += c;
        }
        let (src, dst): (&[QEntry], &mut [QEntry]) = if in_scratch {
            (scratch, queue)
        } else {
            (queue, scratch)
        };
        for e in src {
            let bucket = ((float_key(e.value) >> (8 * p)) & 0xff) as usize;
            dst[offsets[bucket] as usize] = *e;
            offsets[bucket] += 1;
        }
        in_scratch = !in_scratch;
    }
    if in_scratch {
        queue.copy_from_slice(scratch);
    }
}

/// `WQSummary::Queue::MakeSummary` — sort the staging queue and fold equal
/// values into one entry each.
fn make_summary(queue: &mut [QEntry], scratch: &mut Vec<QEntry>, out: &mut Vec<Entry>) {
    sort_queue(queue, scratch);
    out.clear();
    let mut wsum = 0.0f32;
    let mut i = 0usize;
    while i < queue.len() {
        let mut j = i + 1;
        let mut w = queue[i].weight;
        while j < queue.len() && queue[j].value == queue[i].value {
            w += queue[j].weight;
            j += 1;
        }
        out.push(Entry {
            rmin: wsum,
            rmax: wsum + w,
            wmin: w,
            value: queue[i].value,
        });
        wsum += w;
        i = j;
    }
}

/// `WQSummary::SetPrune` — keep at most `maxsize` entries, spaced evenly in
/// rank space.
fn set_prune(src: &[Entry], maxsize: usize, out: &mut Vec<Entry>) {
    out.clear();
    if src.len() <= maxsize {
        out.extend_from_slice(src);
        return;
    }
    let begin = src[0].rmax;
    let range = src[src.len() - 1].rmin - src[0].rmax;
    let n = maxsize - 1;
    out.push(src[0]);
    // `lastidx` avoids emitting the same source entry twice.
    let mut i = 1usize;
    let mut lastidx = 0usize;
    for k in 1..n {
        let dx2 = 2.0 * ((k as f32 * range) / n as f32 + begin);
        while i < src.len() - 1 && dx2 >= src[i + 1].rmax + src[i + 1].rmin {
            i += 1;
        }
        if i == src.len() - 1 {
            break;
        }
        if dx2 < src[i].rmin_next() + src[i + 1].rmax_prev() {
            if i != lastidx {
                out.push(src[i]);
                lastidx = i;
            }
        } else if i + 1 != lastidx {
            out.push(src[i + 1]);
            lastidx = i + 1;
        }
    }
    if lastidx != src.len() - 1 {
        out.push(src[src.len() - 1]);
    }
}

/// `WQSummary::SetCombine` — merge two summaries, then repair rank ordering
/// that rounding may have broken.
fn set_combine(sa: &[Entry], sb: &[Entry], out: &mut Vec<Entry>) {
    out.clear();
    if sa.is_empty() {
        out.extend_from_slice(sb);
        return;
    }
    if sb.is_empty() {
        out.extend_from_slice(sa);
        return;
    }
    let (mut ai, mut bi) = (0usize, 0usize);
    let (mut aprev_rmin, mut bprev_rmin) = (0.0f32, 0.0f32);
    while ai < sa.len() && bi < sb.len() {
        let (a, b) = (sa[ai], sb[bi]);
        if a.value == b.value {
            out.push(Entry {
                rmin: a.rmin + b.rmin,
                rmax: a.rmax + b.rmax,
                wmin: a.wmin + b.wmin,
                value: a.value,
            });
            aprev_rmin = a.rmin_next();
            bprev_rmin = b.rmin_next();
            ai += 1;
            bi += 1;
        } else if a.value < b.value {
            out.push(Entry {
                rmin: a.rmin + bprev_rmin,
                rmax: a.rmax + b.rmax_prev(),
                wmin: a.wmin,
                value: a.value,
            });
            aprev_rmin = a.rmin_next();
            ai += 1;
        } else {
            out.push(Entry {
                rmin: b.rmin + aprev_rmin,
                rmax: b.rmax + a.rmax_prev(),
                wmin: b.wmin,
                value: b.value,
            });
            bprev_rmin = b.rmin_next();
            bi += 1;
        }
    }
    if ai < sa.len() {
        let brmax = sb[sb.len() - 1].rmax;
        while ai < sa.len() {
            let a = sa[ai];
            out.push(Entry {
                rmin: a.rmin + bprev_rmin,
                rmax: a.rmax + brmax,
                ..a
            });
            ai += 1;
        }
    }
    if bi < sb.len() {
        let armax = sa[sa.len() - 1].rmax;
        while bi < sb.len() {
            let b = sb[bi];
            out.push(Entry {
                rmin: b.rmin + aprev_rmin,
                rmax: b.rmax + armax,
                ..b
            });
            bi += 1;
        }
    }
    fix_error(out);
}

/// `WQSummary::FixError` — re-establish monotone ranks after rounding.
fn fix_error(data: &mut [Entry]) {
    let (mut prev_rmin, mut prev_rmax) = (0.0f32, 0.0f32);
    for e in data.iter_mut() {
        if e.rmin < prev_rmin {
            e.rmin = prev_rmin;
        } else {
            prev_rmin = e.rmin;
        }
        if e.rmax < prev_rmax {
            e.rmax = prev_rmax;
        }
        let rmin_next = e.rmin_next();
        if e.rmax < rmin_next {
            e.rmax = rmin_next;
        }
        prev_rmax = e.rmax;
    }
}

/// `common::SketchEpsilon` — the approximation error a feature's sketch is
/// built to.
///
/// One over the number of bins the feature can actually fill, which is capped
/// by how many values it has. 3.0.5 folded [`K_FACTOR`] in here and passed
/// `1 / (bins * 8)`; 3.4.0 passes `1 / bins` and divides by `K_FACTOR` inside
/// [`limit_size_level`] instead. The product is the same either way — this
/// follows 3.4.0 so the two halves line up with upstream's names.
fn sketch_epsilon(max_bins: usize, num_samples: usize) -> f64 {
    let n = num_samples.max(1);
    let n_bins = max_bins.min(n);
    1.0 / n_bins as f64
}

/// `common::SketchSummaryBudget` — how many entries a feature's summary keeps
/// when it is pruned before the cuts are read off it.
///
/// 3.0.5 used a flat `min(n, max_bin * K_FACTOR)`. 3.4.0 asks the sketch for
/// the same `O(log n / eps)` budget its own levels are sized to, which is what
/// [`limit_size_level`] already computes.
fn sketch_summary_budget(max_bins: usize, num_samples: usize) -> usize {
    limit_size_level(num_samples, sketch_epsilon(max_bins, num_samples)).1
}

/// `QuantileSketchTemplate::LimitSizeLevel`.
///
/// `eps` is the user-facing epsilon; the level sizing uses `eps / K_FACTOR`,
/// which is where the factor of 8 lives in 3.4.0.
fn limit_size_level(maxn: usize, eps: f64) -> (usize, usize) {
    if maxn == 0 {
        return (1, 1);
    }
    let internal_eps = eps / K_FACTOR as f64;
    let mut nlevel = 1usize;
    loop {
        let limit_size = ((nlevel as f64 / internal_eps).ceil() as usize + 1).min(maxn);
        let n = 1usize.checked_shl(nlevel as u32).unwrap_or(usize::MAX);
        if n.saturating_mul(limit_size) >= maxn {
            return (nlevel, limit_size);
        }
        nlevel += 1;
    }
}

/// `WQSummary::QueryCutValues` — read the histogram cut values off a pruned
/// summary.
///
/// This is the step 3.4.0 rewrote. 3.0.5 took the summary's retained entries
/// directly (`data[1..min(size, max_bin)]`, de-duplicated) and then appended a
/// sentinel above every observed value. 3.4.0 keeps that shortcut only when the
/// summary already fits in `max_bin`; otherwise it answers `max_bin - 1` evenly
/// spaced *rank* queries against the summary, which is what changes the cut
/// values — a rank query lands between retained entries rather than on one.
///
/// Either way the result is forced strictly increasing, and the sentinel above
/// the largest value is appended last so a value above every cut still has a
/// bin.
fn query_cut_values(data: &[Entry], max_bin: usize) -> Vec<f32> {
    if data.is_empty() {
        return vec![1e-5];
    }
    let n_entries = data.len();
    let mut cut_values: Vec<f32> = Vec::with_capacity(n_entries.min(max_bin) + 1);

    // First index at or after `cursor` whose value exceeds `value`.
    let advance = |mut cursor: usize, value: f32| {
        while cursor < n_entries && data[cursor].value <= value {
            cursor += 1;
        }
        cursor
    };

    let mut last_cut = data[0].value;
    let mut next_value_cursor = advance(1, last_cut);

    if n_entries <= max_bin {
        // Every retained value fits, so no rank query is needed: emit the
        // distinct values above the first one.
        while next_value_cursor < n_entries {
            let cpt = data[next_value_cursor].value;
            cut_values.push(cpt);
            last_cut = cpt;
            next_value_cursor = advance(next_value_cursor + 1, last_cut);
        }
    } else {
        let total = data[n_entries - 1].rmax as f64;
        let mut query_cursor = 0usize;
        for i in 1..max_bin {
            let rank = i as f64 * total / max_bin as f64;
            let rank2 = 2.0 * rank;
            while query_cursor < n_entries - 2
                && rank2 >= (data[query_cursor + 1].rmin + data[query_cursor + 1].rmax) as f64
            {
                query_cursor += 1;
            }
            let queried = if rank2
                < (data[query_cursor].rmin_next() + data[query_cursor + 1].rmax_prev()) as f64
            {
                data[query_cursor]
            } else {
                data[query_cursor + 1]
            };
            let mut cpt = queried.value;
            // Force strictly increasing: a repeated rank answer falls back to
            // the next distinct value, and running out of those ends the list.
            if cpt <= last_cut {
                next_value_cursor = advance(next_value_cursor, last_cut);
                if next_value_cursor == n_entries {
                    break;
                }
                cpt = data[next_value_cursor].value;
            } else if next_value_cursor < n_entries && data[next_value_cursor].value <= cpt {
                next_value_cursor = advance(next_value_cursor + 1, cpt);
            }
            cut_values.push(cpt);
            last_cut = cpt;
        }
    }

    let cpt = data[n_entries - 1].value;
    cut_values.push(cpt + (cpt.abs() + 1e-5));
    cut_values
}

/// The cut values an *exact* summary of `sorted` would give: every distinct
/// value with its true rank range, as [`query_cut_values`] reads them.
///
/// The sketch proper keeps an approximate summary, so its cuts differ from
/// these; this is the reference for a route that has the whole column sorted
/// — the device sketch (`gpu::sketch`), which is checked against it. `sorted`
/// is ascending with no NaN.
pub fn exact_cuts_from_sorted(sorted: &[f32], max_bin: usize) -> Vec<f32> {
    let mut data: Vec<Entry> = Vec::new();
    let mut i = 0usize;
    while i < sorted.len() {
        let v = sorted[i];
        let mut j = i + 1;
        while j < sorted.len() && sorted[j] == v {
            j += 1;
        }
        data.push(Entry {
            rmin: i as f32,
            rmax: j as f32,
            wmin: (j - i) as f32,
            value: v,
        });
        i = j;
    }
    query_cut_values(&data, max_bin)
}

/// A single feature's sketch: `WQuantileSketch<float, float>`.
#[derive(Debug, Default)]
struct QuantileSketch {
    queue: Vec<QEntry>,
    qtail: usize,
    limit_size: usize,
    /// `level[0]` is scratch space, matching upstream.
    level: Vec<Vec<Entry>>,
    temp: Vec<Entry>,
    /// Double buffer for the radix sort of `queue`.
    sort_scratch: Vec<QEntry>,
    /// Reusable buffer for prune/combine results.
    scratch: Vec<Entry>,
}

impl QuantileSketch {
    fn init(&mut self, maxn: usize, eps: f64) {
        let (_nlevel, limit_size) = limit_size_level(maxn, eps);
        self.limit_size = limit_size;
        // `HostSketchContainer` immediately grows the queue to its full size,
        // so the lazy one-element path upstream never triggers here.
        self.queue = vec![QEntry::default(); limit_size * 2];
        self.qtail = 0;
        self.level.clear();
        self.temp.clear();
    }

    #[inline]
    fn push(&mut self, x: f32, w: f32) {
        if w == 0.0 {
            return;
        }
        if self.qtail == self.queue.len() && self.queue[self.qtail - 1].value != x {
            if self.queue.len() == 1 {
                self.queue.resize(self.limit_size * 2, QEntry::default());
            } else {
                let mut temp = std::mem::take(&mut self.temp);
                let mut scratch = std::mem::take(&mut self.sort_scratch);
                make_summary(&mut self.queue[..self.qtail], &mut scratch, &mut temp);
                self.sort_scratch = scratch;
                self.temp = temp;
                self.qtail = 0;
                self.push_summary();
            }
        }
        if self.qtail == 0 || self.queue[self.qtail - 1].value != x {
            self.queue[self.qtail] = QEntry {
                value: x,
                weight: w,
            };
            self.qtail += 1;
        } else {
            self.queue[self.qtail - 1].weight += w;
        }
    }

    fn init_level(&mut self, nlevel: usize) {
        while self.level.len() < nlevel {
            self.level.push(Vec::new());
        }
    }

    /// `QuantileSketchTemplate::PushSummary` — cascade `temp` up the level
    /// stack, carrying whenever a level overflows.
    ///
    /// 3.4.0 restructured this: the cascade starts at level **0**, which is now
    /// a resident level like any other. 3.0.5 started at level 1 and kept
    /// `level[0]` as scratch, which is why [`get_summary`](Self::get_summary)
    /// had to seed it from the queue.
    fn push_summary(&mut self) {
        let limit_size = self.limit_size;
        let mut l = 0usize;
        loop {
            self.init_level(l + 1);

            // Clamp the incoming summary to per-level capacity, then merge it
            // with the resident level, which is consumed.
            let mut scratch = std::mem::take(&mut self.scratch);
            set_prune(&self.temp, limit_size, &mut scratch);
            let mut temp = std::mem::take(&mut self.temp);
            set_combine(&scratch, &self.level[l], &mut temp);
            self.temp = temp;
            self.scratch = scratch;
            self.level[l].clear();

            if self.temp.len() <= limit_size {
                break;
            }
            l += 1;
        }
        // The first level the merged summary fits in.
        self.level[l].clear();
        let temp = std::mem::take(&mut self.temp);
        self.level[l].extend_from_slice(&temp);
        self.temp = temp;
    }

    /// `QuantileSketchTemplate::GetSummary`.
    /// The summary of everything pushed so far, pruned to `max_size`.
    ///
    /// 3.4.0's shape: flush the pending queue through the level cascade first,
    /// then merge *every* level into a fresh accumulator, pruning to
    /// `max(max_size, limit_size)` as it goes, and prune once more to
    /// `max_size` at the end. 3.0.5 instead started from the queue summary and
    /// folded levels into `level[0]`, pruning only to `limit_size` — which is
    /// what made its cuts differ once the sketch was pruned at all.
    fn get_summary(&mut self, max_size: usize, out: &mut Vec<Entry>) {
        // Flush the queue into the level hierarchy.
        if self.qtail > 0 {
            let mut temp = std::mem::take(&mut self.temp);
            let mut sort_scratch = std::mem::take(&mut self.sort_scratch);
            make_summary(&mut self.queue[..self.qtail], &mut sort_scratch, &mut temp);
            self.sort_scratch = sort_scratch;
            self.temp = temp;
            self.qtail = 0;
            self.push_summary();
        }

        let prune_size = max_size.max(self.limit_size);
        out.clear();
        let mut merged = std::mem::take(&mut self.temp);
        for l in 0..self.level.len() {
            if self.level[l].is_empty() {
                continue;
            }
            set_combine(out, &self.level[l], &mut merged);
            set_prune(&merged, prune_size, out);
        }
        self.temp = merged;

        let mut scratch = std::mem::take(&mut self.scratch);
        set_prune(out, max_size, &mut scratch);
        out.clear();
        out.extend_from_slice(&scratch);
        self.scratch = scratch;
    }
}

/// Per-feature bin boundaries, the analogue of `common::HistogramCuts`.
///
/// `cut_values[cut_ptrs[f]..cut_ptrs[f + 1]]` are feature `f`'s upper bin
/// bounds; `min_values[f]` is a value below every observed one, used as the
/// split point when the backward scan splits on the first bin.
///
/// A categorical feature is binned differently: its cut values are the category
/// codes `0, 1, .., max_category` themselves, one bin per code, so a bin index
/// *is* a category. `is_categorical` records which features those are, because
/// nothing else about the layout distinguishes them.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct HistogramCuts {
    pub cut_ptrs: Vec<u32>,
    pub cut_values: Vec<f32>,
    pub min_values: Vec<f32>,
    /// One flag per feature; empty when no feature is categorical.
    pub is_categorical: Vec<bool>,
}

impl HistogramCuts {
    pub fn num_features(&self) -> usize {
        self.cut_ptrs.len().saturating_sub(1)
    }

    /// Whether feature `fidx` is binned by category code rather than quantile.
    #[inline]
    pub fn is_cat(&self, fidx: usize) -> bool {
        self.is_categorical.get(fidx).copied().unwrap_or(false)
    }

    /// Whether any feature is categorical.
    pub fn has_categorical(&self) -> bool {
        self.is_categorical.iter().any(|c| *c)
    }

    /// Total bins across all features.
    pub fn total_bins(&self) -> usize {
        self.cut_values.len()
    }

    pub fn feature_bins(&self, fidx: usize) -> usize {
        (self.cut_ptrs[fidx + 1] - self.cut_ptrs[fidx]) as usize
    }

    /// Global bin index for `value` in feature `fidx`: the first cut strictly
    /// greater than `value`, clamped to the feature's last bin.
    ///
    /// The search is branchless. Binning is a hot setup loop — one call per
    /// stored value — and a mispredicting binary search over a couple of
    /// hundred cuts costs far more than the compares themselves.
    #[inline]
    pub fn search_bin(&self, value: f32, fidx: usize) -> u32 {
        let beg = self.cut_ptrs[fidx] as usize;
        let end = self.cut_ptrs[fidx + 1] as usize;
        let vals = &self.cut_values[beg..end];

        // Invariant: the answer lies in `vals[base..base + n]`.
        let mut base = 0usize;
        let mut n = vals.len();
        while n > 1 {
            let half = n / 2;
            // Conditional move, not a branch: pick the upper half when its
            // first element is still <= value.
            base = if vals[base + half] <= value {
                base + half
            } else {
                base
            };
            n -= half;
        }
        let lo = base + usize::from(vals[base] <= value);

        let idx = beg + lo;
        // A value above every cut belongs to the last bin.
        (if idx == end { idx - 1 } else { idx }) as u32
    }

    /// Global bin index for a categorical `value` in feature `fidx`, or `None`
    /// when the category was never seen.
    ///
    /// `search_bin`'s binary search would also find it — the cut values are
    /// sorted — but for a categorical feature they are exactly `0..=max_cat`,
    /// so the code indexes its own bin and the search is a subtraction.
    /// Upstream reaches the same conclusion by a different route, doing an
    /// `equal_range` over the same values in `HistogramCuts::SearchCatBin`.
    #[inline]
    pub fn search_cat_bin(&self, value: f32, fidx: usize) -> Option<u32> {
        if crate::tree::cat::invalid_cat(value) {
            return None;
        }
        let code = crate::tree::cat::as_cat(value) as usize;
        if code >= self.feature_bins(fidx) {
            return None;
        }
        Some(self.cut_ptrs[fidx] + code as u32)
    }

    /// Global bin of `value` in feature `fidx`, whichever kind of feature it is.
    ///
    /// Returns `None` only for an unseen category; a numerical value always has
    /// a bin.
    #[inline]
    pub fn bin_of(&self, value: f32, fidx: usize) -> Option<u32> {
        if self.is_cat(fidx) {
            self.search_cat_bin(value, fidx)
        } else {
            Some(self.search_bin(value, fidx))
        }
    }

    /// Split point used by the backward scan when splitting at global bin
    /// `bin_idx` of feature `fidx`.
    #[inline]
    pub fn backward_split_point(&self, fidx: usize, bin_idx: usize) -> f32 {
        if bin_idx == self.cut_ptrs[fidx] as usize {
            self.min_values[fidx]
        } else {
            self.cut_values[bin_idx - 1]
        }
    }
}

/// Compute quantile cuts, mirroring `SketchOnDMatrix` for the CPU `hist` path.
///
/// Features are sketched independently, so the work is split across threads by
/// feature. Each feature still sees its values in row order, exactly as the
/// serial path does, so the cuts do not depend on the thread count.
pub fn build_cuts(dmat: &DMatrix, max_bin: u32) -> Result<HistogramCuts> {
    build_cuts_weighted(dmat, max_bin, None)
}

/// The same sketch, with an explicit per-row weight.
///
/// This is the `hessian` argument of upstream's `SketchOnDMatrix`, and it is
/// what makes `approx` a different tree method from `hist`: `hist` sketches
/// once with the matrix's own row weights, `approx` re-sketches every round
/// with `hessian * row weight`, so the bin boundaries follow wherever the
/// current model is least certain. A row whose weight is zero — which is what
/// row sampling produces — contributes nothing, exactly as upstream's
/// zero-weight skip does.
pub fn build_cuts_weighted(
    dmat: &DMatrix,
    max_bin: u32,
    row_weights: Option<&[f32]>,
) -> Result<HistogramCuts> {
    if let Some(w) = row_weights
        && w.len() != dmat.num_row()
    {
        return Err(crate::Error::DataShape {
            expected: dmat.num_row(),
            got: w.len(),
        });
    }
    build_cuts_impl(dmat, max_bin, row_weights)
}

/// The observed value range of one categorical column, which is all the cut
/// builder needs from it: the bins are `0..=max`, and `min` only has to prove
/// no value was negative.
#[derive(Clone, Copy, Debug)]
struct CatRange {
    min: f32,
    max: f32,
}

impl Default for CatRange {
    fn default() -> Self {
        Self {
            min: f32::INFINITY,
            max: f32::NEG_INFINITY,
        }
    }
}

impl CatRange {
    #[inline]
    fn push(&mut self, v: f32) {
        // NaN must not be folded away silently: it is not a category, and
        // `min`/`max` would drop it. Recording it as a violation of both bounds
        // makes the validation below reject it.
        if v.is_nan() {
            self.min = f32::NAN;
            self.max = f32::NAN;
            return;
        }
        self.min = self.min.min(v);
        self.max = self.max.max(v);
    }

    fn is_empty(&self) -> bool {
        self.max < self.min
    }
}

fn build_cuts_impl(
    dmat: &DMatrix,
    max_bin: u32,
    row_weights: Option<&[f32]>,
) -> Result<HistogramCuts> {
    let n_features = dmat.num_col();
    let column_sizes = dmat.column_sizes();
    let max_bins = max_bin as usize;

    let is_cat: Vec<bool> = (0..n_features)
        .map(|f| dmat.info.is_categorical(f))
        .collect();
    let any_cat = is_cat.iter().any(|c| *c);

    let mut sketches: Vec<QuantileSketch> = (0..n_features)
        .map(|f| {
            let mut s = QuantileSketch::default();
            // A categorical column is not sketched at all, so it needs no
            // staging buffers.
            if column_sizes[f] > 0 && !is_cat[f] {
                s.init(column_sizes[f], sketch_epsilon(max_bins, column_sizes[f]));
            }
            s
        })
        .collect();
    let mut cat_ranges = vec![CatRange::default(); n_features];

    // Group features so each task makes one pass over the rows; a task per
    // feature would re-read the whole matrix once per column.
    let chunk = n_features
        .div_ceil(crate::threading::num_threads() * 2)
        .max(1);
    crate::threading::install(|| {
        sketches
            .par_chunks_mut(chunk)
            .zip(cat_ranges.par_chunks_mut(chunk))
            .enumerate()
            .for_each(|(c, (group, cats))| {
                let first = c * chunk;
                let last = first + group.len();
                for r in 0..dmat.num_row() {
                    let w = match row_weights {
                        Some(weights) => weights[r],
                        None => dmat.info.weight(r),
                    };
                    let (idx, val) = dmat.row(r);
                    for (&col, &v) in idx.iter().zip(val) {
                        let col = col as usize;
                        if col >= first && col < last {
                            if is_cat[col] {
                                cats[col - first].push(v);
                            } else {
                                group[col - first].push(v, w);
                            }
                        }
                    }
                }
            });
    });

    // `AddCategories` refuses a column it could not encode, rather than
    // rounding a value into the wrong category.
    for (f, range) in cat_ranges.iter().enumerate() {
        if !is_cat[f] || range.is_empty() {
            continue;
        }
        if crate::tree::cat::invalid_cat(range.min) || crate::tree::cat::invalid_cat(range.max) {
            return Err(crate::Error::invalid(
                "feature_types",
                format!(
                    "column {f} is marked categorical but holds values outside \
                     [0, {}); category codes must be non-negative whole numbers",
                    crate::tree::cat::OUT_OF_RANGE_CAT
                ),
            ));
        }
    }

    // `AllReduce`: prune each sketch to the intermediate cut count.
    let mut reduced: Vec<Vec<Entry>> = vec![Vec::new(); n_features];
    let mut num_cuts = vec![0usize; n_features];
    crate::threading::install(|| {
        sketches
            .par_iter_mut()
            .zip(reduced.par_iter_mut())
            .zip(num_cuts.par_iter_mut())
            .enumerate()
            .for_each(|(f, ((sketch, reduced), num_cuts))| {
                if column_sizes[f] == 0 || is_cat[f] {
                    return;
                }
                let budget = sketch_summary_budget(max_bins, column_sizes[f]);
                sketch.get_summary(budget, reduced);
                *num_cuts = budget;
            });
    });

    // `MakeCuts`.
    let mut cuts = HistogramCuts {
        cut_ptrs: vec![0u32],
        cut_values: Vec::new(),
        min_values: vec![0.0f32; n_features],
        is_categorical: if any_cat { is_cat.clone() } else { Vec::new() },
    };
    for f in 0..n_features {
        // 3.4.0 removed `HistogramCuts::min_vals_` outright. The lower bound of
        // a feature's first bin is now `-inf`
        // (`HistogramCuts::NumericBinLowerBound`), which is what the backward
        // scan splits against; 3.0.5 stored `min - |min| - 1e-5` instead.
        // Categorical features never reach the backward scan.
        cuts.min_values[f] = if is_cat[f] { 0.0 } else { f32::NEG_INFINITY };
    }

    for f in 0..n_features {
        if is_cat[f] {
            // `AddCategories`: one bin per category code from 0 to the largest
            // one observed, so a bin index is the category itself. Codes in
            // that range that never occur still get a bin, which is what lets
            // the index skip a search entirely.
            let n_cats = if cat_ranges[f].is_empty() {
                // A column with no stored values still needs one bin, matching
                // what an all-missing numerical column gets.
                1
            } else {
                crate::tree::cat::as_cat(cat_ranges[f].max) as usize + 1
            };
            for code in 0..n_cats {
                cuts.cut_values.push(code as f32);
            }
            cuts.cut_ptrs.push(cuts.cut_values.len() as u32);
            continue;
        }
        // `AddCutPoints`: the bin count is capped by what the summary actually
        // retained, and the values are read off it by rank.
        let a = &reduced[f];
        let max_num_bins = a.len().min(max_bins);
        cuts.cut_values
            .extend_from_slice(&query_cut_values(a, max_num_bins));
        cuts.cut_ptrs.push(cuts.cut_values.len() as u32);
    }

    Ok(cuts)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn radix_sort_matches_the_comparison_sort() {
        // Mixed signs, zeros, duplicates and a wide exponent range.
        let values: Vec<f32> = (0..5000)
            .map(|i| {
                let x = ((i * 2654435761u64 as usize) % 9973) as f32;
                match i % 5 {
                    0 => -x,
                    1 => x * 1e-8,
                    2 => x * 1e8,
                    3 => 0.0,
                    _ => x,
                }
            })
            .collect();
        let mut a: Vec<QEntry> = values
            .iter()
            .map(|&v| QEntry {
                value: v,
                weight: 1.0,
            })
            .collect();
        let mut b = a.clone();

        sort_queue(&mut a, &mut Vec::new());
        b.sort_unstable_by(|x, y| x.value.partial_cmp(&y.value).unwrap());

        let a: Vec<f32> = a.iter().map(|e| e.value).collect();
        let b: Vec<f32> = b.iter().map(|e| e.value).collect();
        assert_eq!(a, b);
    }

    #[test]
    fn single_distinct_value_yields_one_bin() {
        let d = DMatrix::from_dense(&[1.0, 1.0, 1.0, 1.0], 4, 1, f32::NAN).unwrap();
        let cuts = build_cuts(&d, 16).unwrap();
        assert_eq!(cuts.cut_ptrs, vec![0, 1]);
        assert!(cuts.cut_values[0] > 1.0);
        assert!(cuts.min_values[0] < 1.0);
        assert_eq!(cuts.search_bin(1.0, 0), 0);
    }

    #[test]
    fn few_distinct_values_are_kept_exactly() {
        let vals: Vec<f32> = (0..40).map(|i| (i % 4) as f32).collect();
        let d = DMatrix::from_dense(&vals, 40, 1, f32::NAN).unwrap();
        let cuts = build_cuts(&d, 16).unwrap();
        // Values 0..3: cuts are the upper bounds 1, 2, 3 plus a final sentinel.
        assert_eq!(cuts.cut_values[..3], [1.0, 2.0, 3.0]);
        assert_eq!(cuts.search_bin(0.0, 0), 0);
        assert_eq!(cuts.search_bin(1.0, 0), 1);
        assert_eq!(cuts.search_bin(3.0, 0), 3);
    }

    #[test]
    fn bins_never_exceed_max_bin() {
        let vals: Vec<f32> = (0..1000).map(|i| i as f32 * 0.5).collect();
        let d = DMatrix::from_dense(&vals, 1000, 1, f32::NAN).unwrap();
        for max_bin in [2u32, 8, 37, 256] {
            let cuts = build_cuts(&d, max_bin).unwrap();
            assert!(
                cuts.feature_bins(0) <= max_bin as usize,
                "max_bin={max_bin} produced {} bins",
                cuts.feature_bins(0)
            );
        }
    }

    #[test]
    fn empty_column_still_gets_one_bin() {
        let d = DMatrix::from_dense(&[1.0, f32::NAN, 2.0, f32::NAN], 2, 2, f32::NAN).unwrap();
        let cuts = build_cuts(&d, 16).unwrap();
        assert_eq!(cuts.feature_bins(1), 1);
    }
}
