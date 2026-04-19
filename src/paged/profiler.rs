//! Lightweight Metal-dispatch profiler (Phase 1 diagnostic).
//!
//! Drop a `let _t = DispatchTimer::new("kernel_label");` at the top of every
//! Metal kernel wrapper.  When `VELOX_PROFILE=1`, the timer:
//!   * counts dispatches per label (one per `command_encoder()` block).
//!   * accumulates CPU-side wall time spent inside the wrapper (encoder
//!     creation + buffer binding + dispatch call + drop).
//!
//! The model `forward()` records its full wall time and the batch size, then
//! calls [`maybe_dump`] which prints aggregated stats every
//! `VELOX_PROFILE_EVERY` forwards (default 32).
//!
//! Knobs:
//!   * `VELOX_PROFILE=1` enables collection (zero-cost otherwise).
//!   * `VELOX_PROFILE_EVERY=N` (default 32) flushes stats every N forwards.
//!
//! NB: this measures *CPU-side wrapper cost only* — it does NOT directly
//! capture GPU compute time or inter-dispatch GPU bubbles.  However, the
//! per-token wall time minus our wrapper time gives a good upper-bound on
//! "everything else" (Candle native ops + GPU sync at sampling).
//! For true per-dispatch GPU timing, use Instruments → Metal System Trace.

use parking_lot::Mutex;
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::OnceLock;
use std::time::Instant;

static ENABLED: AtomicBool = AtomicBool::new(false);
static EVERY: AtomicU64 = AtomicU64::new(32);
static FORWARDS_SEEN: AtomicU64 = AtomicU64::new(0);
static INIT: OnceLock<()> = OnceLock::new();

#[derive(Default, Clone)]
pub struct LabelStats {
    pub count: u64,
    pub total_ns: u64,
}

#[derive(Default)]
struct State {
    by_label: HashMap<&'static str, LabelStats>,
    by_phase: HashMap<&'static str, LabelStats>,
    forwards: u64,
    fwd_wall_us_total: u64,
    fwd_batch_total: u64,
}

static STATE: OnceLock<Mutex<State>> = OnceLock::new();

fn ensure_init() {
    INIT.get_or_init(|| {
        let on = std::env::var("VELOX_PROFILE")
            .map(|v| v != "0" && !v.is_empty())
            .unwrap_or(false);
        ENABLED.store(on, Ordering::Relaxed);
        if let Ok(s) = std::env::var("VELOX_PROFILE_EVERY") {
            if let Ok(n) = s.parse::<u64>() {
                if n > 0 {
                    EVERY.store(n, Ordering::Relaxed);
                }
            }
        }
        STATE.get_or_init(|| Mutex::new(State::default()));
    });
}

#[inline]
pub fn enabled() -> bool {
    ensure_init();
    ENABLED.load(Ordering::Relaxed)
}

/// RAII timer that records (count, elapsed_ns) under `label` on drop when
/// `VELOX_PROFILE=1`.  Zero-cost when disabled (single atomic load).
pub struct DispatchTimer {
    label: &'static str,
    start: Option<Instant>,
}

impl DispatchTimer {
    #[inline]
    pub fn new(label: &'static str) -> Self {
        if enabled() {
            Self {
                label,
                start: Some(Instant::now()),
            }
        } else {
            Self { label, start: None }
        }
    }
}

impl Drop for DispatchTimer {
    fn drop(&mut self) {
        if let Some(t0) = self.start {
            let elapsed = t0.elapsed().as_nanos() as u64;
            let mut g = STATE.get().unwrap().lock();
            let entry = g.by_label.entry(self.label).or_default();
            entry.count += 1;
            entry.total_ns += elapsed;
        }
    }
}

/// RAII timer for a logical *phase* (forward, sample, etc.) — recorded in a
/// separate bucket so it doesn't inflate dispatch counts.
pub struct PhaseTimer {
    label: &'static str,
    start: Option<Instant>,
}

impl PhaseTimer {
    #[inline]
    pub fn new(label: &'static str) -> Self {
        if enabled() {
            Self {
                label,
                start: Some(Instant::now()),
            }
        } else {
            Self { label, start: None }
        }
    }
}

impl Drop for PhaseTimer {
    fn drop(&mut self) {
        if let Some(t0) = self.start {
            let elapsed = t0.elapsed().as_nanos() as u64;
            let mut g = STATE.get().unwrap().lock();
            let entry = g.by_phase.entry(self.label).or_default();
            entry.count += 1;
            entry.total_ns += elapsed;
        }
    }
}

/// Record one model `forward()` wall-time (microseconds) and batch size.
pub fn record_forward_wall(wall_us: u64, batch: usize) {
    if !enabled() {
        return;
    }
    let mut g = STATE.get().unwrap().lock();
    g.forwards += 1;
    g.fwd_wall_us_total += wall_us;
    g.fwd_batch_total += batch as u64;
    FORWARDS_SEEN.fetch_add(1, Ordering::Relaxed);
}

/// Dump + clear state if the cadence has elapsed.
pub fn maybe_dump() {
    if !enabled() {
        return;
    }
    let every = EVERY.load(Ordering::Relaxed);
    let n = FORWARDS_SEEN.load(Ordering::Relaxed);
    if n == 0 || n % every != 0 {
        return;
    }
    dump_and_reset_inner();
}

/// Force a dump + reset (for end-of-run summaries).
pub fn dump_and_reset() {
    if !enabled() {
        return;
    }
    dump_and_reset_inner();
}

fn dump_and_reset_inner() {
    let (rows, phases, total_count, total_ns, forwards, fwd_wall_us, batch_total) = {
        let mut g = STATE.get().unwrap().lock();
        let mut rows: Vec<(&'static str, u64, u64)> = g
            .by_label
            .iter()
            .map(|(k, v)| (*k, v.count, v.total_ns))
            .collect();
        let mut phases: Vec<(&'static str, u64, u64)> = g
            .by_phase
            .iter()
            .map(|(k, v)| (*k, v.count, v.total_ns))
            .collect();
        let forwards = g.forwards;
        let fwd_wall_us = g.fwd_wall_us_total;
        let batch_total = g.fwd_batch_total;
        g.by_label.clear();
        g.by_phase.clear();
        g.forwards = 0;
        g.fwd_wall_us_total = 0;
        g.fwd_batch_total = 0;
        rows.sort_by(|a, b| b.2.cmp(&a.2));
        phases.sort_by(|a, b| b.2.cmp(&a.2));
        let total_count: u64 = rows.iter().map(|r| r.1).sum();
        let total_ns: u64 = rows.iter().map(|r| r.2).sum();
        (rows, phases, total_count, total_ns, forwards, fwd_wall_us, batch_total)
    };
    if forwards == 0 {
        return;
    }
    let avg_dispatches = total_count as f64 / forwards as f64;
    let avg_wrapper_us = (total_ns as f64) / 1000.0 / forwards as f64;
    let avg_wall_us = fwd_wall_us as f64 / forwards as f64;
    let avg_batch = batch_total as f64 / forwards as f64;
    let avg_per_dispatch_us = if total_count > 0 {
        (total_ns as f64) / (total_count as f64) / 1000.0
    } else {
        0.0
    };
    let other_us = avg_wall_us - avg_wrapper_us;
    let pct_wrappers = if avg_wall_us > 0.0 {
        avg_wrapper_us / avg_wall_us * 100.0
    } else {
        0.0
    };
    eprintln!(
        "[velox-profile] over {forwards} forwards (avg_batch={avg_batch:.1}):"
    );
    eprintln!(
        "  wall:           {avg_wall_us:8.1}µs/forward   ({:.1} tok/s @batch=1)",
        if avg_wall_us > 0.0 { 1e6 / avg_wall_us } else { 0.0 }
    );
    eprintln!(
        "  dispatches:     {avg_dispatches:8.1}/forward    ({:.1} per token, batch_avg={avg_batch:.2})",
        if avg_batch > 0.0 { avg_dispatches / avg_batch } else { 0.0 }
    );
    eprintln!(
        "  wrapper CPU:    {avg_wrapper_us:8.1}µs/forward  ({pct_wrappers:5.1}% of wall, avg {avg_per_dispatch_us:.1}µs/dispatch)"
    );
    eprintln!(
        "  other (Candle native ops + GPU sync + sampling): {other_us:8.1}µs/forward ({:5.1}% of wall)",
        if avg_wall_us > 0.0 { other_us / avg_wall_us * 100.0 } else { 0.0 }
    );
    if !phases.is_empty() {
        eprintln!("  phase breakdown (logical timers, scheduler-level):");
        for (label, count, ns) in phases.iter() {
            let total_ms = *ns as f64 / 1e6;
            let avg_us = (*ns as f64) / (*count as f64) / 1000.0;
            let per_fwd = *count as f64 / forwards as f64;
            let pct = if fwd_wall_us > 0 {
                (*ns as f64) / 1000.0 / (fwd_wall_us as f64) * 100.0
            } else {
                0.0
            };
            eprintln!(
                "    {label:38}  n/fwd={per_fwd:6.2}  total={total_ms:7.2}ms ({pct:5.1}% of wall)  avg={avg_us:7.1}µs"
            );
        }
    }
    eprintln!("  per-kernel breakdown (sorted by total time):");
    for (label, count, ns) in rows.iter().take(20) {
        let total_ms = *ns as f64 / 1e6;
        let avg_us = (*ns as f64) / (*count as f64) / 1000.0;
        let per_fwd = *count as f64 / forwards as f64;
        let pct = if total_ns > 0 {
            (*ns as f64) / (total_ns as f64) * 100.0
        } else {
            0.0
        };
        eprintln!(
            "    {label:38}  n/fwd={per_fwd:6.1}  total={total_ms:7.2}ms ({pct:5.1}%)  avg={avg_us:6.1}µs"
        );
    }
}
