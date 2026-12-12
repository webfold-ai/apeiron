//! The `MoE` expert cold tier: published experts on SSD, a byte-budgeted staging cache in RAM, and
//! the prefetch driven by the router's own selection.
//!
//! [`ExpertTier::publish`] seals one expert's three projection payloads under
//! `experts/<layer>/<expert>/{gate,up,down}`. [`ExpertTier::stage`] returns the payloads as
//! `Arc` clones, cache hit or SSD read. [`ExpertTier::moe_ffn_fixed_tiered`] runs the proved
//! router kernels over the real logits — [`route_topk`](crate::engine::ops::moe::route_topk) for
//! the selection, [`gate_weights`](crate::engine::ops::moe::gate_weights) for the weights — then
//! one [`ffn_fixed`](crate::engine::ops::ffn::ffn_fixed) per selected expert over the staged
//! payloads and the same checked `i128` multiply-accumulate and single value-path epilogue as
//! [`moe_ffn_fixed`](crate::engine::ops::moe::moe_ffn_fixed). Given identical expert bytes the
//! result is bit-identical; the parity test asserts it.
//!
//! # Prefetch
//!
//! After layer `L`'s selection exists, the tier enqueues layer `L + 1` under the same selection on
//! one worker thread (`HybriMoE`'s impact-driven inter-layer prefetch, with the carried-selection
//! predictor of the Edge0 design as the v0 policy — see `docs/design/moe-ssd-tier.md` for the
//! paper mapping). The predictor is a mapping, not evidence: a wrong prediction costs one
//! redundant SSD read, never a wrong answer, because the executed selection is always
//! `route_topk` on the real logits and staging is a cache. There is no in-flight registry: a
//! record is immutable once published, so a concurrent worker and a staging miss write identical
//! bytes and the loser is dropped. The queue receives at most `k` names per step.
//!
//! # Bytes, stated separately
//!
//! `staged_bytes` (the cache payload) is `O(staged experts)` and bounded by the budget; the SSD
//! payload is `O(layers · experts)` and lives on disk, not in this process. Both are reported by
//! [`ExpertTier::stats`] and never summed.

use std::collections::{HashMap, VecDeque};
use std::path::Path;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::mpsc::{self, Sender};
use std::sync::{Arc, Mutex, MutexGuard, RwLock};

use crate::engine::num::value::round_shift_32;
use crate::engine::ops::ffn::{ffn_fixed, FfnError, ProjWeights};
use crate::engine::ops::matvec::{matvec_fixed, MatvecError};
use crate::engine::ops::moe::{gate_weights, route_topk, ExpertWeights, MoeError};
use crate::format::quant::QuantError;

use super::{SsdStore, TierError};

/// The expert table geometry the tier serves: `layers` layers of `experts` experts, every expert
/// `n_ff` hidden words wide. One uniform hidden width per tier; a mixed-width expert table is not
/// on this path.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExpertGeometry {
    /// Layer count.
    pub layers: usize,
    /// Experts per layer, the router logit count.
    pub experts: usize,
    /// Every expert's hidden width, the `n_ff` argument of [`ffn_fixed`].
    pub n_ff: usize,
}

/// One staged expert: the three projection payloads as `Arc` clones. Eviction drops the cache's
/// own reference; a held [`StagedExpert`] keeps its bytes alive, so an `ffn_fixed` running over a
/// staged expert is safe across a concurrent eviction.
#[derive(Debug, Clone)]
pub struct StagedExpert {
    /// The `n_ff × n_embd` gate-projection rows, in the gate payload's own precision.
    pub gate: Arc<Vec<u8>>,
    /// The `n_ff × n_embd` up-projection rows, in the up payload's own precision.
    pub up: Arc<Vec<u8>>,
    /// The `n_embd × n_ff` down-projection rows, in the down payload's own precision.
    pub down: Arc<Vec<u8>>,
    /// The ggml type ids per payload, gate/up/down order. Mixed quantization assigns one
    /// precision per expert, so the three ids match on this tier's records; the field keeps
    /// them separate so a per-projection ladder needs no second record format.
    pub ggml_types: [u32; 3],
}

impl StagedExpert {
    /// The [`ExpertWeights`] view over the staged payloads, the argument [`ffn_fixed`] takes.
    ///
    /// The payloads are quantized raw bytes exactly as sealed; the engine's dequant
    /// ([`matvec_fixed`](crate::engine::ops::matvec::matvec_fixed)) is the only place they
    /// become words, and it is deterministic: one row, one thread, one fixed reduction order —
    /// the same bytes yield the same logits whichever tier staged them.
    #[must_use]
    pub fn weights(&self, n_ff: usize) -> ExpertWeights<'_> {
        ExpertWeights {
            gate: ProjWeights {
                ggml_type: self.ggml_types[0],
                raw: &self.gate,
            },
            up: ProjWeights {
                ggml_type: self.ggml_types[1],
                raw: &self.up,
            },
            down: ProjWeights {
                ggml_type: self.ggml_types[2],
                raw: &self.down,
            },
            n_ff,
        }
    }

    /// Payload bytes of the three projections.
    #[must_use]
    pub fn bytes(&self) -> usize {
        self.gate.len() + self.up.len() + self.down.len()
    }
}

/// One [`ExpertTier::stats`] read. The counters are relaxed atomics on one decode path plus one
/// worker, so the snapshot is near-consistent; it is reported apart and never summed into a
/// resident-bytes claim.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct TierStatsSnapshot {
    /// Whole-record reads from SSD: staging misses plus completed prefetches.
    pub ssd_reads: u64,
    /// Stage calls served from the cache.
    pub cache_hits: u64,
    /// Prefetch names accepted onto the worker's queue.
    pub prefetch_enqueued: u64,
    /// Prefetch names the worker finished staging.
    pub prefetch_completed: u64,
    /// Prefetch names that refused (a missing expert, a corrupt or refused record); the next real
    /// stage of that expert re-reads and surfaces the refusal, so an error never serves wrong
    /// bytes.
    pub prefetch_errors: u64,
    /// Selected experts whose gate weight was exactly `0` and whose record was therefore never
    /// staged: `0 · y` is exactly `0` in the checked accumulate, so the output is unchanged and
    /// the payload read is saved — `moe_ffn_fixed`'s zero-weight rule on the tiered path.
    pub experts_skipped: u64,
    /// Cache entries dropped by the byte budget.
    pub evictions: u64,
    /// Payload bytes currently in the cache.
    pub staged_bytes: usize,
    /// Sealed payload bytes read from SSD this session: the mixed-quant receipt's
    /// bytes-per-token figure.
    pub ssd_bytes: u64,
}

/// The atomics behind [`ExpertTier::stats`].
#[derive(Debug, Default)]
struct TierStats {
    ssd_reads: AtomicU64,
    cache_hits: AtomicU64,
    prefetch_enqueued: AtomicU64,
    prefetch_completed: AtomicU64,
    prefetch_errors: AtomicU64,
    experts_skipped: AtomicU64,
    evictions: AtomicU64,
    staged_bytes: AtomicUsize,
    ssd_bytes: AtomicU64,
}

/// The staging cache: an LRU over `(layer, expert)`, byte-budgeted by payload size.
#[derive(Debug)]
struct CacheState {
    map: HashMap<(usize, usize), StagedExpert>,
    lru: VecDeque<(usize, usize)>,
    bytes: usize,
    budget: usize,
}

impl CacheState {
    fn touch(&mut self, key: (usize, usize)) {
        if let Some(at) = self.lru.iter().position(|&k| k == key) {
            self.lru.remove(at);
        }
        self.lru.push_back(key);
    }

    /// Insert `entry`, evicting LRU entries until the budget fits. The inserted entry leaves the
    /// queue before the eviction pass, so it is never evicted by its own insert; a budget smaller
    /// than one expert keeps that one expert resident rather than thrashing.
    fn insert(&mut self, key: (usize, usize), entry: StagedExpert, evictions: &AtomicU64) {
        if let Some(old) = self.map.remove(&key) {
            self.bytes -= old.bytes();
        }
        self.lru.retain(|&k| k != key);
        let fresh = entry.bytes();
        while self.bytes + fresh > self.budget {
            let Some(victim) = self.lru.pop_front() else {
                break;
            };
            if let Some(old) = self.map.remove(&victim) {
                self.bytes -= old.bytes();
                evictions.fetch_add(1, Ordering::Relaxed);
            }
        }
        self.bytes += fresh;
        self.lru.push_back(key);
        self.map.insert(key, entry);
    }
}

/// The state the decode thread and the worker thread share.
struct TierInner {
    store: SsdStore,
    geom: ExpertGeometry,
    ggml_type: u32,
    cache: Mutex<CacheState>,
    stats: TierStats,
    /// The optional prerouter: given the layer, its activation, its router logits and the
    /// executed selection, returns the selection to prefetch for `layer + 1`. `None` carries the
    /// executed selection forward. It is a cache hint only — the executed routing is always
    /// [`route_topk`] on the true logits, so a wrong prediction never changes an output.
    predictor: RwLock<Option<Predictor>>,
}

/// The prerouter closure type: see [`TierInner::predictor`].
pub type Predictor = Arc<dyn Fn(usize, &[i64], &[i64], &[u32]) -> Vec<u32> + Send + Sync>;

impl TierInner {
    /// Lock the cache, riding out a poisoned lock the crash-safe way: the invariants live in the
    /// byte records, not the mutex, so a panicking holder leaves recoverable state.
    fn lock_cache(&self) -> MutexGuard<'_, CacheState> {
        match self.cache.lock() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        }
    }

    fn check_key(&self, layer: usize, expert: usize) -> Result<(), TierError> {
        if layer >= self.geom.layers || expert >= self.geom.experts {
            return Err(TierError::Geometry("layer or expert outside the geometry"));
        }
        Ok(())
    }

    /// The up-front geometry checks of a weight-0 selected expert, without staging it.
    ///
    /// `moe_ffn_fixed`'s rule: a selected expert whose gate weight is exactly `0` is not
    /// evaluated, but its geometry is still validated, so it refuses exactly as an evaluated
    /// expert would on the length checks. The tier reads only the 16-byte record headers and the
    /// file sizes — the payload bytes are never touched — and applies
    /// [`matvec_check`](crate::engine::ops::matvec::matvec_check)'s refusals: an unknown type is
    /// `UnsupportedQuant`, a payload shorter than `required_bytes(type, rows · cols)` is
    /// `ShortPayload`, a sizing that leaves its integer range is `LengthOverflow`.
    ///
    /// # Errors
    ///
    /// [`TierError::Missing`] for an unpublished expert; [`TierError::Ffn`] wrapping the
    /// [`MatvecError`] the resident path would have produced.
    fn check_zero_weight_geometry(
        &self,
        layer: usize,
        expert: usize,
        n_embd: usize,
    ) -> Result<(), TierError> {
        self.check_key(layer, expert)?;
        let n_ff = self.geom.n_ff;
        for (name, rows, cols) in [
            (gate_name(layer, expert), n_ff, n_embd),
            (up_name(layer, expert), n_ff, n_embd),
            (down_name(layer, expert), n_embd, n_ff),
        ] {
            let head = self.store.read_header(&name)?;
            let ggml_type = u32::from_le_bytes([head[4], head[5], head[6], head[7]]);
            let sealed = self.store.size(&name).ok_or(TierError::Missing)?;
            let have = usize::try_from(
                sealed.saturating_sub(u64::try_from(super::ssd::RECORD_HEADER_BYTES).unwrap_or(0)),
            )
            .unwrap_or(usize::MAX);
            let Some(elems) = u64::try_from(rows)
                .ok()
                .and_then(|r| u64::try_from(cols).ok().and_then(|c| r.checked_mul(c)))
            else {
                return Err(TierError::Ffn(FfnError::Matvec(
                    MatvecError::LengthOverflow,
                )));
            };
            match crate::format::quant::required_bytes(ggml_type, elems) {
                Ok(need64) => {
                    let need = usize::try_from(need64).unwrap_or(usize::MAX);
                    if have < need {
                        return Err(TierError::Ffn(FfnError::Matvec(
                            MatvecError::ShortPayload { need, have },
                        )));
                    }
                }
                Err(QuantError::UnknownType(t)) => {
                    return Err(TierError::Ffn(FfnError::Matvec(
                        MatvecError::UnsupportedQuant { ggml_type: t },
                    )));
                }
                Err(_) => {
                    return Err(TierError::Ffn(FfnError::Matvec(
                        MatvecError::LengthOverflow,
                    )));
                }
            }
        }
        Ok(())
    }

    /// The staged payloads of one expert, cache hit or SSD read. The SSD read runs outside the
    /// cache lock; the insert re-locks. A record is immutable once published, so a worker insert
    /// and a miss insert of the same key race only on identical bytes.
    fn stage(&self, layer: usize, expert: usize) -> Result<StagedExpert, TierError> {
        self.check_key(layer, expert)?;
        {
            let mut cache = self.lock_cache();
            if let Some(hit) = cache.map.get(&(layer, expert)).cloned() {
                cache.touch((layer, expert));
                drop(cache);
                self.stats.cache_hits.fetch_add(1, Ordering::Relaxed);
                return Ok(hit);
            }
        }
        let gate = self.store.read_record(&gate_name(layer, expert))?;
        let up = self.store.read_record(&up_name(layer, expert))?;
        let down = self.store.read_record(&down_name(layer, expert))?;
        let read_bytes =
            u64::try_from(gate.bytes.len() + up.bytes.len() + down.bytes.len()).unwrap_or(u64::MAX);
        let entry = StagedExpert {
            gate: Arc::new(gate.bytes),
            up: Arc::new(up.bytes),
            down: Arc::new(down.bytes),
            ggml_types: [gate.ggml_type, up.ggml_type, down.ggml_type],
        };
        self.stats.ssd_reads.fetch_add(1, Ordering::Relaxed);
        self.stats
            .ssd_bytes
            .fetch_add(read_bytes, Ordering::Relaxed);
        let mut cache = self.lock_cache();
        cache.insert((layer, expert), entry.clone(), &self.stats.evictions);
        cache.touch((layer, expert));
        self.stats
            .staged_bytes
            .store(cache.bytes, Ordering::Relaxed);
        Ok(entry)
    }
}

/// The `MoE` expert cold tier over one data directory. `Clone`s share one cache and one worker;
/// [`Drop`] closes the prefetch queue and joins the worker.
pub struct ExpertTier {
    inner: Arc<TierInner>,
    tx: Sender<(usize, usize)>,
    worker: Mutex<Option<std::thread::JoinHandle<()>>>,
}

impl Drop for ExpertTier {
    fn drop(&mut self) {
        // Replace the queue with a closed one: the worker drains what it accepted and exits.
        self.tx = {
            let (tx, _rx) = mpsc::channel();
            tx
        };
        if let Ok(mut slot) = self.worker.lock() {
            if let Some(worker) = slot.take() {
                let _joined = worker.join();
            }
        }
    }
}

impl ExpertTier {
    /// A tier over `data_dir`, staging at most `budget` payload bytes, every payload of ggml type
    /// `ggml_type`.
    ///
    /// One worker thread is spawned for the prefetch queue.
    ///
    /// # Errors
    ///
    /// [`TierError::Geometry`] for a zero geometry or budget; [`TierError::Io`] when the data
    /// directory or the worker spawn refuses.
    pub fn open(
        data_dir: &Path,
        geom: ExpertGeometry,
        ggml_type: u32,
        budget: usize,
    ) -> Result<ExpertTier, TierError> {
        if geom.layers == 0 || geom.experts == 0 || geom.n_ff == 0 || budget == 0 {
            return Err(TierError::Geometry(
                "layers, experts, n_ff and the staging budget are non-zero",
            ));
        }
        let store = SsdStore::open(data_dir)?;
        let inner = Arc::new(TierInner {
            store,
            geom,
            ggml_type,
            cache: Mutex::new(CacheState {
                map: HashMap::new(),
                lru: VecDeque::new(),
                bytes: 0,
                budget,
            }),
            stats: TierStats::default(),
            predictor: RwLock::new(None),
        });
        let (tx, rx) = mpsc::channel::<(usize, usize)>();
        let worker_inner = Arc::clone(&inner);
        let worker = std::thread::Builder::new()
            .name("moe-prefetch".to_string())
            .spawn(move || {
                // Drain until the queue closes. A refused name is counted, never substituted:
                // the next real stage of that expert re-reads from SSD and surfaces the refusal.
                while let Ok((layer, expert)) = rx.recv() {
                    if worker_inner.stage(layer, expert).is_err() {
                        worker_inner
                            .stats
                            .prefetch_errors
                            .fetch_add(1, Ordering::Relaxed);
                    }
                    worker_inner
                        .stats
                        .prefetch_completed
                        .fetch_add(1, Ordering::Relaxed);
                }
            })
            .map_err(|e| TierError::Io(e.to_string()))?;
        Ok(ExpertTier {
            inner,
            tx,
            worker: Mutex::new(Some(worker)),
        })
    }

    /// The geometry the tier serves.
    #[must_use]
    pub fn geometry(&self) -> ExpertGeometry {
        self.inner.geom
    }

    /// Seal one expert's three payloads. The SSD copy is the authority after this returns; the
    /// RAM copy that fed it can be freed. A re-publish replaces the file (the old bytes are gone
    /// once the rename lands).
    ///
    /// # Errors
    ///
    /// [`TierError::Geometry`] for a key outside the geometry or an empty payload;
    /// [`TierError::Io`] for a refused write.
    pub fn publish(
        &self,
        layer: usize,
        expert: usize,
        gate: &[u8],
        up: &[u8],
        down: &[u8],
    ) -> Result<(), TierError> {
        self.publish_with_types(layer, expert, gate, up, down, [self.inner.ggml_type; 3])
    }

    /// Seal one expert's three payloads in the caller-chosen per-payload precisions — the
    /// mixed-quantization entry point. Each payload goes under the cold-tier record header with
    /// its own ggml type; the staged payload serves [`matvec_fixed`] in that precision, so the
    /// executing dequant stays on the proved path and its reduction order is fixed per row.
    ///
    /// # Errors
    ///
    /// [`TierError::Geometry`] for a key outside the geometry or an empty payload;
    /// [`TierError::Io`] for a refused write.
    pub fn publish_with_types(
        &self,
        layer: usize,
        expert: usize,
        gate: &[u8],
        up: &[u8],
        down: &[u8],
        ggml_types: [u32; 3],
    ) -> Result<(), TierError> {
        self.inner.check_key(layer, expert)?;
        if gate.is_empty() || up.is_empty() || down.is_empty() {
            return Err(TierError::Geometry("an empty payload seals nothing"));
        }
        self.inner.store.put_sealed(
            &gate_name(layer, expert),
            &super::ssd::seal_record(ggml_types[0], gate),
        )?;
        self.inner.store.put_sealed(
            &up_name(layer, expert),
            &super::ssd::seal_record(ggml_types[1], up),
        )?;
        self.inner.store.put_sealed(
            &down_name(layer, expert),
            &super::ssd::seal_record(ggml_types[2], down),
        )?;
        Ok(())
    }

    /// The staged payloads of one expert, cache hit or SSD read.
    ///
    /// # Errors
    ///
    /// [`TierError::Geometry`] for a key outside the geometry; [`TierError::Missing`] or
    /// [`TierError::Corrupt`] from the read.
    ///
    /// # Complexity
    ///
    /// `O(1)` probe on a hit; one whole-record read per payload on a miss.
    pub fn stage(&self, layer: usize, expert: usize) -> Result<StagedExpert, TierError> {
        self.inner.stage(layer, expert)
    }

    /// Enqueue the prefetch of `experts` at `layer`. Returns at once; a refused name is counted in
    /// [`TierStatsSnapshot::prefetch_errors`], never surfaced on the decode path.
    pub fn prefetch(&self, layer: usize, experts: &[u32]) {
        if layer >= self.inner.geom.layers {
            return;
        }
        for &e in experts {
            let Ok(expert) = usize::try_from(e) else {
                continue;
            };
            if expert >= self.inner.geom.experts {
                continue;
            }
            self.inner
                .stats
                .prefetch_enqueued
                .fetch_add(1, Ordering::Relaxed);
            if self.tx.send((layer, expert)).is_err() {
                self.inner
                    .stats
                    .prefetch_errors
                    .fetch_add(1, Ordering::Relaxed);
            }
        }
    }

    /// Best-effort wait until every accepted prefetch has landed. `false` after `timeout_ms`
    /// ticks of one millisecond — a wedged worker never hangs the caller.
    pub fn wait_pending(&self, timeout_ms: usize) -> bool {
        let mut waited = 0usize;
        while waited < timeout_ms {
            let enqueued = self.inner.stats.prefetch_enqueued.load(Ordering::Relaxed);
            let completed = self.inner.stats.prefetch_completed.load(Ordering::Relaxed);
            if completed >= enqueued {
                return true;
            }
            std::thread::sleep(std::time::Duration::from_millis(1));
            waited += 1;
        }
        false
    }

    /// One routed `MoE` FFN token over the tier: the proved router kernels on the real logits, one
    /// staged `ffn_fixed` per selected expert, the shared expert on RAM payloads, and the prefetch
    /// of layer `layer + 1` under this selection.
    ///
    /// The composition is [`moe_ffn_fixed`](crate::engine::ops::moe::moe_ffn_fixed)'s, bit for
    /// bit: the same top-`k` selection and gate weights, the same checked `i128`
    /// multiply-accumulate `Σ_e w_e·y_e`, the same one-round epilogue
    /// [`round_shift_32`](crate::engine::num::value::round_shift_32), the same shared-expert add.
    /// Only where the expert bytes come from differs.
    ///
    /// # Errors
    ///
    /// [`TierError::Moe`] for an empty `x`, a bad `k`, a router projection or a weight refusal;
    /// [`TierError::Ffn`] for an expert or shared FFN refusal; [`TierError::Geometry`],
    /// [`TierError::Missing`] or [`TierError::Corrupt`] through [`ExpertTier::stage`] — a selected
    /// expert the tier cannot serve is a refusal, never a substitute.
    ///
    /// # Complexity
    ///
    /// `O(E·n_in + E·k + k·n_ff·n_in)` checked integer multiply-adds as in `moe_ffn_fixed`, plus
    /// the selected experts' payload reads on cache misses.
    #[allow(
        clippy::many_single_char_names,
        reason = "the composition keeps the engine's short names (`k`, `x`, `e`, `i`, `w`) so it \
                  reads like the `moe_ffn_fixed` body it must match bit for bit"
    )]
    #[allow(
        clippy::too_many_lines,
        reason = "the body is `moe_ffn_fixed`'s three stages (router, checked accumulate, \
                  epilogue, shared add) plus the prefetch hook it feeds; splitting it would \
                  break the side-by-side readability the parity claim rests on"
    )]
    pub fn moe_ffn_fixed_tiered(
        &self,
        layer: usize,
        router: ProjWeights<'_>,
        shared: Option<ExpertWeights<'_>>,
        k: usize,
        renorm: bool,
        x: &[i64],
    ) -> Result<Vec<i64>, TierError> {
        if x.is_empty() {
            return Err(TierError::Moe(MoeError::EmptyInput));
        }
        let n_in = x.len();
        let n_experts = self.inner.geom.experts;
        let logits = matvec_fixed(router.ggml_type, router.raw, n_experts, n_in, x)
            .map_err(MoeError::Matvec)
            .map_err(TierError::Moe)?;
        let sel = route_topk(&logits, k).map_err(TierError::Moe)?;
        let weights = gate_weights(&logits, &sel, renorm).map_err(TierError::Moe)?;

        // The prefetch hook: layer L's selection predicts layer L + 1's set. With a prerouter
        // installed the prediction is the prerouter's; without one the executed selection is
        // carried forward. Either way it is a cache hint — the module docs state what this
        // does and does not claim.
        if layer + 1 < self.inner.geom.layers {
            let predicted = match self.inner.predictor.read() {
                Ok(guard) => match guard.as_ref() {
                    Some(predict) => predict(layer, x, &logits, &sel),
                    None => sel.clone(),
                },
                Err(poisoned) => match poisoned.into_inner().as_ref() {
                    Some(predict) => predict(layer, x, &logits, &sel),
                    None => sel.clone(),
                },
            };
            self.prefetch(layer + 1, &predicted);
        }

        // Checked `i128` multiply-accumulate of the selected expert outputs: `moe_ffn_fixed`'s
        // loop, over staged payloads instead of resident slices.
        let mut acc: Vec<i128> = vec![0; n_in];
        let mut e = 0usize;
        let mut ok = true;
        let mut err: Option<TierError> = None;
        while e < sel.len() && ok {
            if weights[e] == 0 {
                // `0 · y` is exactly `0` in `i128`, so the expert's output cannot reach `acc`.
                // `moe_ffn_fixed`'s zero-weight rule applies unchanged: the up-front geometry
                // checks still run — here from the record headers and file sizes, never the
                // payload bytes — while the expert is not staged and no weight row is read.
                let checked = match usize::try_from(sel[e]) {
                    Ok(index) => self.inner.check_zero_weight_geometry(layer, index, n_in),
                    Err(_) => Err(TierError::Moe(MoeError::Overflow)),
                };
                match checked {
                    Ok(()) => {
                        self.inner
                            .stats
                            .experts_skipped
                            .fetch_add(1, Ordering::Relaxed);
                    }
                    Err(te) => {
                        err = Some(te);
                        ok = false;
                    }
                }
                e += 1;
                continue;
            }
            let staged = match usize::try_from(sel[e]) {
                Ok(index) => self.inner.stage(layer, index),
                Err(_) => Err(TierError::Moe(MoeError::Overflow)),
            };
            match staged {
                Ok(payloads) => {
                    let expert = payloads.weights(self.inner.geom.n_ff);
                    match ffn_fixed(expert.gate, expert.up, expert.down, expert.n_ff, x) {
                        Ok(y) => {
                            let w = i128::from(weights[e]);
                            let mut i = 0usize;
                            while i < n_in && ok {
                                if let Some(prod) = i128::from(y[i]).checked_mul(w) {
                                    if let Some(s) = acc[i].checked_add(prod) {
                                        acc[i] = s;
                                    } else {
                                        err = Some(TierError::Moe(MoeError::Overflow));
                                        ok = false;
                                    }
                                } else {
                                    err = Some(TierError::Moe(MoeError::Overflow));
                                    ok = false;
                                }
                                i += 1;
                            }
                        }
                        Err(fe) => {
                            err = Some(TierError::Ffn(fe));
                            ok = false;
                        }
                    }
                }
                Err(te) => {
                    err = Some(te);
                    ok = false;
                }
            }
            e += 1;
        }
        if let Some(er) = err {
            return Err(er);
        }

        // One value-path epilogue per component of the routed sum.
        let mut out: Vec<i64> = Vec::with_capacity(n_in);
        let mut i = 0usize;
        let mut ok = true;
        let mut err: Option<TierError> = None;
        while i < n_in && ok {
            let rounded = round_shift_32(acc[i]);
            if let Ok(v) = i64::try_from(rounded) {
                out.push(v);
            } else {
                err = Some(TierError::Moe(MoeError::Overflow));
                ok = false;
            }
            i += 1;
        }
        if let Some(er) = err {
            return Err(er);
        }

        // The always-active shared expert, added to the reduced routed sum.
        if let Some(sh) = shared {
            let sy = ffn_fixed(sh.gate, sh.up, sh.down, sh.n_ff, x).map_err(TierError::Ffn)?;
            let mut i = 0usize;
            let mut ok = true;
            let mut err: Option<TierError> = None;
            while i < n_in && ok {
                if let Some(v) = out[i].checked_add(sy[i]) {
                    out[i] = v;
                } else {
                    err = Some(TierError::Moe(MoeError::Overflow));
                    ok = false;
                }
                i += 1;
            }
            if let Some(er) = err {
                return Err(er);
            }
        }
        Ok(out)
    }

    /// One stats snapshot.
    #[must_use]
    pub fn stats(&self) -> TierStatsSnapshot {
        let s = &self.inner.stats;
        TierStatsSnapshot {
            ssd_reads: s.ssd_reads.load(Ordering::Relaxed),
            cache_hits: s.cache_hits.load(Ordering::Relaxed),
            prefetch_enqueued: s.prefetch_enqueued.load(Ordering::Relaxed),
            prefetch_completed: s.prefetch_completed.load(Ordering::Relaxed),
            prefetch_errors: s.prefetch_errors.load(Ordering::Relaxed),
            experts_skipped: s.experts_skipped.load(Ordering::Relaxed),
            evictions: s.evictions.load(Ordering::Relaxed),
            staged_bytes: s.staged_bytes.load(Ordering::Relaxed),
            ssd_bytes: s.ssd_bytes.load(Ordering::Relaxed),
        }
    }

    /// Install the prerouter that predicts layer `L + 1`'s prefetch set from layer `L`'s
    /// activation, logits and executed selection. `None` restores the carried-selection default.
    ///
    /// The predictor is a cache hint only: the executed routing stays [`route_topk`] on the true
    /// logits, so a wrong prediction costs one redundant SSD read and never changes an output.
    /// See `docs/design/moe-ssd-tier.md` for the face this closure is expected to wrap and the
    /// seed that trains it.
    pub fn set_predictor(&self, predictor: Option<Predictor>) {
        let mut slot = match self.inner.predictor.write() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        };
        *slot = predictor;
    }
}

/// The record name of one expert's gate projection.
fn gate_name(layer: usize, expert: usize) -> String {
    format!("experts/{layer}/{expert}/gate")
}

/// The record name of one expert's up projection.
fn up_name(layer: usize, expert: usize) -> String {
    format!("experts/{layer}/{expert}/up")
}

/// The record name of one expert's down projection.
fn down_name(layer: usize, expert: usize) -> String {
    format!("experts/{layer}/{expert}/down")
}

#[cfg(test)]
mod tests {
    use crate::engine::ops::ffn::{FfnError, ProjWeights};
    use crate::engine::ops::matvec::MatvecError;
    use crate::engine::ops::moe::{moe_ffn_fixed, ExpertWeights, MoeError};
    use crate::engine::tier::experts::{ExpertGeometry, ExpertTier};
    use crate::engine::tier::test_util::{f16_payload, scratch, x_vector, Lcg};
    use crate::engine::TierError;
    use crate::format::quant::GGML_TYPE_F16;

    const LAYERS: usize = 2;
    const EXPERTS: usize = 8;
    const N_FF: usize = 32;
    const N_IN: usize = 64;
    const K: usize = 2;

    const GEOM: ExpertGeometry = ExpertGeometry {
        layers: LAYERS,
        experts: EXPERTS,
        n_ff: N_FF,
    };

    /// One expert's weights borrowed from caller-owned payloads, the RAM-resident layout.
    fn ram_expert<'a>(gate: &'a [u8], up: &'a [u8], down: &'a [u8]) -> ExpertWeights<'a> {
        ExpertWeights {
            gate: ProjWeights {
                ggml_type: GGML_TYPE_F16,
                raw: gate,
            },
            up: ProjWeights {
                ggml_type: GGML_TYPE_F16,
                raw: up,
            },
            down: ProjWeights {
                ggml_type: GGML_TYPE_F16,
                raw: down,
            },
            n_ff: N_FF,
        }
    }

    /// One expert's three payloads plus the router rows.
    type Fixture = (Vec<Vec<u8>>, Vec<Vec<u8>>, Vec<Vec<u8>>, Vec<u8>);

    /// `E` experts' payloads plus the router rows, deterministic.
    fn fixture(seed: u64) -> Fixture {
        let mut rng = Lcg(seed);
        let mut gates = Vec::with_capacity(EXPERTS);
        let mut ups = Vec::with_capacity(EXPERTS);
        let mut downs = Vec::with_capacity(EXPERTS);
        for _ in 0..EXPERTS {
            gates.push(f16_payload(N_FF * N_IN, (rng.next() & 0xffff) | 1));
            ups.push(f16_payload(N_FF * N_IN, (rng.next() & 0xffff) | 1));
            downs.push(f16_payload(N_IN * N_FF, (rng.next() & 0xffff) | 1));
        }
        let router = f16_payload(EXPERTS * N_IN, (rng.next() & 0xffff) | 1);
        (gates, ups, downs, router)
    }

    /// A tier with every expert published; returns the fixture too, for the RAM comparison.
    fn tiered(
        seed: u64,
    ) -> (
        crate::engine::tier::test_util::ScratchDir,
        ExpertTier,
        Fixture,
    ) {
        let dir = scratch("experts");
        let tier = ExpertTier::open(&dir.0, GEOM, GGML_TYPE_F16, 4 * 1024 * 1024).expect("open");
        let fixture = fixture(seed);
        for (e, ((gate, up), down)) in fixture.0.iter().zip(&fixture.1).zip(&fixture.2).enumerate()
        {
            tier.publish(0, e, gate, up, down).expect("publish");
        }
        (dir, tier, fixture)
    }

    #[test]
    fn tiered_matches_ram_bit_for_bit() {
        let (_dir, tier, (gates, ups, downs, router)) = tiered(0x00C0_FFEE);
        let experts: Vec<ExpertWeights<'_>> = gates
            .iter()
            .zip(&ups)
            .zip(&downs)
            .map(|((g, u), d)| ram_expert(g, u, d))
            .collect();
        for step in 0..4u64 {
            let x = x_vector(N_IN, 0x1234 + step);
            let ram = moe_ffn_fixed(
                ProjWeights {
                    ggml_type: GGML_TYPE_F16,
                    raw: &router,
                },
                &experts,
                None,
                K,
                true,
                &x,
            )
            .expect("ram");
            let cold = tier
                .moe_ffn_fixed_tiered(
                    0,
                    ProjWeights {
                        ggml_type: GGML_TYPE_F16,
                        raw: &router,
                    },
                    None,
                    K,
                    true,
                    &x,
                )
                .expect("tiered");
            assert_eq!(cold, ram, "step {step}");
        }
    }

    #[test]
    fn tiered_matches_ram_without_renorm_and_with_shared() {
        let (_dir, tier, (gates, ups, downs, router)) = tiered(42);
        let experts: Vec<ExpertWeights<'_>> = gates
            .iter()
            .zip(&ups)
            .zip(&downs)
            .map(|((g, u), d)| ram_expert(g, u, d))
            .collect();
        // The shared expert stays resident in both layouts, byte-identical.
        let shared_gate = f16_payload(N_FF * N_IN, 7);
        let shared_up = f16_payload(N_FF * N_IN, 8);
        let shared_down = f16_payload(N_IN * N_FF, 9);
        let shared = ram_expert(&shared_gate, &shared_up, &shared_down);
        let x = x_vector(N_IN, 99);
        for renorm in [false, true] {
            let ram = moe_ffn_fixed(
                ProjWeights {
                    ggml_type: GGML_TYPE_F16,
                    raw: &router,
                },
                &experts,
                Some(shared),
                K,
                renorm,
                &x,
            )
            .expect("ram");
            let cold = tier
                .moe_ffn_fixed_tiered(
                    0,
                    ProjWeights {
                        ggml_type: GGML_TYPE_F16,
                        raw: &router,
                    },
                    Some(shared),
                    K,
                    renorm,
                    &x,
                )
                .expect("tiered");
            assert_eq!(cold, ram, "renorm {renorm}");
        }
    }

    #[test]
    fn staging_is_a_cache_and_prefetch_lands() {
        let (_dir, tier, _) = tiered(7);
        assert_eq!(tier.stats().ssd_reads, 0);
        tier.prefetch(0, &[2, 5]); // layer 0 is published
        assert!(tier.wait_pending(10_000), "worker did not drain");
        assert_eq!(tier.stats().prefetch_enqueued, 2);
        assert_eq!(tier.stats().prefetch_completed, 2);
        assert_eq!(tier.stats().ssd_reads, 2);
        // The prefetched expert stages from the cache: no new SSD read.
        tier.stage(0, 5).expect("stage prefetched");
        assert_eq!(tier.stats().cache_hits, 1);
        assert_eq!(tier.stats().ssd_reads, 2);
        // An unprefetched expert reads from SSD.
        tier.stage(0, 0).expect("stage cold");
        assert_eq!(tier.stats().ssd_reads, 3);
        // Prefetch of a layer past the geometry is dropped, not an error.
        tier.prefetch(LAYERS, &[0]);
        assert_eq!(tier.stats().prefetch_enqueued, 2);
        // A refused prefetch (an unpublished layer) is counted, never served.
        let last = u32::try_from(EXPERTS - 1).expect("expert index fits u32");
        tier.prefetch(1, &[last]);
        assert!(tier.wait_pending(10_000));
        assert_eq!(tier.stats().prefetch_enqueued, 3);
        assert_eq!(tier.stats().prefetch_completed, 3);
        assert_eq!(tier.stats().prefetch_errors, 1);
    }

    #[test]
    fn missing_selected_expert_refuses_the_step() {
        let (_dir, tier, (_, _, _, router)) = tiered(11);
        // Layer 1 has nothing published: a routed step there refuses, it never substitutes.
        let x = x_vector(N_IN, 3);
        let result = tier.moe_ffn_fixed_tiered(
            1,
            ProjWeights {
                ggml_type: GGML_TYPE_F16,
                raw: &router,
            },
            None,
            K,
            true,
            &x,
        );
        assert_eq!(result.unwrap_err(), crate::engine::TierError::Missing);
    }

    #[test]
    fn zero_weight_selected_expert_skips_staging_and_stays_bit_exact() {
        let (_dir, tier, (gates, ups, downs, _router)) = tiered(0x5E17_4906);
        // A router whose top logit clears the runner-up by far more than the 16·ONE softmax
        // floor: the second selected expert's gate weight is exactly 0, so both paths skip it —
        // the resident path never evaluates its FFN, the tiered path never stages its records.
        let mut router = vec![0u8; EXPERTS * N_IN * 2];
        let strong = 0x4000_u16; // +2.0
        let mid = 0x3C00_u16; // +1.0
        let rest = 0x3800_u16; // +0.5
        for o in 0..EXPERTS {
            let fill = match o {
                0 => strong,
                1 => mid,
                _ => rest,
            };
            for i in 0..N_IN {
                let at = (o * N_IN + i) * 2;
                router[at..at + 2].copy_from_slice(&fill.to_le_bytes());
            }
        }
        let experts: Vec<ExpertWeights<'_>> = gates
            .iter()
            .zip(&ups)
            .zip(&downs)
            .map(|((g, u), d)| ram_expert(g, u, d))
            .collect();
        let one = crate::engine::f16_to_fixed(0x3C00).expect("1.0 is an exact palette value");
        let x: Vec<i64> = vec![one; N_IN];
        let ram = moe_ffn_fixed(
            ProjWeights {
                ggml_type: GGML_TYPE_F16,
                raw: &router,
            },
            &experts,
            None,
            K,
            true,
            &x,
        )
        .expect("ram");
        let cold = tier
            .moe_ffn_fixed_tiered(
                0,
                ProjWeights {
                    ggml_type: GGML_TYPE_F16,
                    raw: &router,
                },
                None,
                K,
                true,
                &x,
            )
            .expect("tiered");
        assert_eq!(cold, ram, "the zero-weight skip changes no bits");
        // The skipped expert: counted, never staged. The prefetch worker enqueues the selection
        // for layer 1, which is unpublished — counted as errors, never read.
        assert!(tier.wait_pending(10_000), "worker did not drain");
        assert_eq!(tier.stats().experts_skipped, 1);
        assert_eq!(tier.stats().ssd_reads, 1);
        assert_eq!(tier.stats().cache_hits, 0);
        assert_eq!(tier.stats().prefetch_enqueued, 2);
        assert_eq!(tier.stats().prefetch_errors, 2);
    }

    #[test]
    fn zero_weight_geometry_refusal_matches_the_resident_refusal() {
        let dir = scratch("experts-zero-geometry");
        let tier = ExpertTier::open(&dir.0, GEOM, GGML_TYPE_F16, 1024 * 1024).expect("open");
        let (gates, ups, downs, _router) = fixture(0x9E9);
        // Expert 0 publishes whole; expert 1's gate payload is half a gate's length. Publish
        // does not validate lengths — sealing is a byte contract — so the geometry refusal is
        // the decode path's job, on both layouts.
        tier.publish(0, 0, &gates[0], &ups[0], &downs[0])
            .expect("publish");
        let short_gate = &gates[1][..gates[1].len() / 2];
        tier.publish(0, 1, short_gate, &ups[1], &downs[1])
            .expect("publish short");
        // The router of the zero-weight test: expert 0 at +2.0, expert 1 at +1.0, the rest at
        // +0.5, `x` all 1.0 — expert 1 is selected with gate weight exactly 0.
        let mut router = vec![0u8; EXPERTS * N_IN * 2];
        for o in 0..EXPERTS {
            for i in 0..N_IN {
                let at = (o * N_IN + i) * 2;
                let fill: u16 = match o {
                    0 => 0x4000,
                    1 => 0x3C00,
                    _ => 0x3800,
                };
                router[at..at + 2].copy_from_slice(&fill.to_le_bytes());
            }
        }
        let ram_experts: Vec<ExpertWeights<'_>> = gates
            .iter()
            .zip(&ups)
            .zip(&downs)
            .map(|((g, u), d)| ram_expert(g, u, d))
            .collect();
        let ram_experts = {
            let mut v = ram_experts;
            v[1] = ram_expert(short_gate, &ups[1], &downs[1]);
            v
        };
        let one = crate::engine::f16_to_fixed(0x3C00).expect("1.0 is an exact palette value");
        let x: Vec<i64> = vec![one; N_IN];
        let router_view = ProjWeights {
            ggml_type: GGML_TYPE_F16,
            raw: &router,
        };
        let ram = moe_ffn_fixed(router_view, &ram_experts, None, K, true, &x).unwrap_err();
        let cold = tier
            .moe_ffn_fixed_tiered(0, router_view, None, K, true, &x)
            .unwrap_err();
        // The refusals carry the same numbers: the tier's metadata check refuses exactly as the
        // resident path's up-front checks do.
        match (ram, cold) {
            (
                MoeError::Ffn(FfnError::Matvec(MatvecError::ShortPayload { need, have })),
                TierError::Ffn(FfnError::Matvec(MatvecError::ShortPayload {
                    need: cold_need,
                    have: cold_have,
                })),
            ) => {
                assert_eq!((need, have), (cold_need, cold_have));
                assert_eq!(have, N_FF * N_IN, "half an f16 gate payload, in bytes");
            }
            (ram, cold) => panic!("expected matching ShortPayload refusals: {ram:?} / {cold:?}"),
        }
    }

    #[test]
    fn eviction_holds_the_budget() {
        let dir = scratch("experts-evict");
        let (gates, ups, downs, _router) = fixture(13);
        let gate_bytes = gates[0].len() + ups[0].len() + downs[0].len();
        // A budget of exactly one expert's payload: every new stage evicts the old one.
        let tier = ExpertTier::open(&dir.0, GEOM, GGML_TYPE_F16, gate_bytes).expect("open");
        for e in 0..EXPERTS {
            tier.publish(0, e, &gates[e], &ups[e], &downs[e])
                .expect("publish");
        }
        for e in 0..3 {
            tier.stage(0, e).expect("stage");
            assert!(tier.stats().staged_bytes <= gate_bytes);
        }
        assert!(tier.stats().evictions >= 2);
    }

    #[test]
    fn geometry_and_empty_refuse() {
        let dir = scratch("experts-geometry");
        assert!(ExpertTier::open(
            &dir.0,
            ExpertGeometry {
                layers: 0,
                experts: 1,
                n_ff: 1
            },
            GGML_TYPE_F16,
            1024
        )
        .is_err());
        let tier = ExpertTier::open(&dir.0, GEOM, GGML_TYPE_F16, 1024).expect("open");
        assert!(tier.stage(0, EXPERTS).is_err());
        assert!(tier.stage(LAYERS, 0).is_err());
        assert!(tier.publish(0, 0, &[], &[1u8], &[1u8]).is_err());
        let x = x_vector(N_IN, 1);
        assert!(tier
            .moe_ffn_fixed_tiered(
                0,
                ProjWeights {
                    ggml_type: GGML_TYPE_F16,
                    raw: &[0u8; 2]
                },
                None,
                K,
                true,
                &x
            )
            .is_err());
    }
}
