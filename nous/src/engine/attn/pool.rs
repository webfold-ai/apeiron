//! The cross-layer KV channel pool: a conversion of a completed per-layer [`KvState`] into `k`
//! shared channels, the bookkeeping the byte accounting reads, and the frozen read mode.
//!
//! `WhiteMatter` (arXiv:2608.18486) replaces `L` per-layer KV projections with one cross-layer pool
//! of `k` channels: channel `j` is a weighted mixture of the source layers' key/value rows, and a
//! consumer layer `ℓ` reads channel `ℓ mod k`. This module is the cache geometry of that idea on
//! apeiron's existing numeric faces, not a training implementation: the mixture weights are
//! static and supplied by the caller, and the pool is read-only. An online write needs the
//! cross-layer prefill fixed point, which item 327's report leaves as an unproved research row and
//! item 328 does not measure.
//!
//! The identity router (`k = L`, `channel_of[ℓ] = ℓ`, weight `2³²` on the diagonal) is the
//! control: the converted planes are the baseline planes bit for bit.
//!
//! Registered experiment: item 327 report §1.4, run under item 328.

use super::{round_shift_32, KvCarrier, KvState, KvStorage};

/// A refused pool conversion.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PoolError {
    /// The state is already a pool.
    AlreadyPooled,
    /// `channels` is zero or exceeds the layer count.
    Channels,
    /// The layer→channel map is not `n_layer` long, names a channel outside `0..channels`, or
    /// does not fix the channel representatives (`channel_of[c] == c` for `c < channels`).
    ChannelMap,
    /// The weight table is not `channels · n_layer` words.
    Weights,
    /// Source layers of one channel hold different numbers of positions.
    Occupied,
    /// A carrier the mixture cannot be computed in: only the identity conversion supports
    /// `F32` / `I8`, a real mixture is Q32.32.
    Carrier,
    /// The cache geometry constructor refused (zero geometry, capacity, or a range overflow).
    Geometry,
}

/// The static cross-layer pool bookkeeping: `k` channels, the layer→channel map and the
/// Q32.32 mixing weights.
#[derive(Debug, Clone)]
pub(super) struct Pool {
    channels: usize,
    /// `n_layer` entries: the channel layer `ℓ` reads and writes.
    channel_of: Vec<usize>,
    /// `channels · n_layer` Q32.32 words, channel-major: `weights[j·L + ℓ]` is layer `ℓ`'s
    /// contribution to channel `j`.
    weights: Vec<i64>,
}

impl Pool {
    /// The channel count `k`.
    pub(super) fn channels(&self) -> usize {
        self.channels
    }

    /// The channel of `layer`.
    pub(super) fn channel_of(&self, layer: usize) -> usize {
        self.channel_of[layer]
    }

    /// The fixed bytes the pool's map and weights occupy: per cache, not per position.
    pub(super) fn bookkeeping_bytes(&self) -> usize {
        self.channel_of.len() * core::mem::size_of::<usize>()
            + self.weights.len() * core::mem::size_of::<i64>()
    }
}

impl KvState {
    /// Convert this completed per-layer cache into a `channels`-channel cross-layer pool.
    ///
    /// Channel `j`'s row at position `s` is `round(Σ_ℓ w[j, ℓ]·row_ℓ(s))` in Q32.32, summed
    /// exactly in `i128` and rounded once. `channel_of[ℓ]` is the channel layer `ℓ` reads and
    /// writes; it must fix the representatives (`channel_of[c] == c` for `c < channels`) so the
    /// mapping is idempotent. The identity router is `channels == n_layer`, `channel_of[ℓ] = ℓ`
    /// and `w[j, ℓ] = 2³²·[j = ℓ]`, and it copies every plane exactly, for every carrier. A
    /// non-identity mixture is Q32.32 only.
    ///
    /// The result is read-only: [`KvState::append`] refuses it. [`KvState::set_frozen_position`]
    /// puts it in the frozen read mode the conversion experiment re-reads it in.
    ///
    /// # Errors
    ///
    /// [`PoolError`] for a bad channel count, map or weight table, differing source positions,
    /// an unsupported carrier, or a state that is already a pool.
    ///
    /// # Complexity
    ///
    /// `O(channels · L · occupied · n_head_kv · head_dim)` checked `i128` multiply-adds for a
    /// mixture, `O(channels · plane)` copies for the identity; `O(channels · plane)` space.
    #[allow(
        clippy::too_many_lines,
        reason = "the conversion is one read of each channel's sources; a helper would thread six locals"
    )]
    pub fn convert_to_pool(
        &self,
        channels: usize,
        channel_of: &[usize],
        weights: &[i64],
    ) -> Result<KvState, PoolError> {
        if self.pool.is_some() {
            return Err(PoolError::AlreadyPooled);
        }
        if channels == 0 || channels > self.n_layer || channel_of.len() != self.n_layer {
            return Err(PoolError::Channels);
        }
        if channel_of.iter().any(|&c| c >= channels) {
            return Err(PoolError::ChannelMap);
        }
        for (c, &ch) in channel_of.iter().take(channels).enumerate() {
            if ch != c {
                return Err(PoolError::ChannelMap);
            }
        }
        if weights.len() != channels * self.n_layer {
            return Err(PoolError::Weights);
        }
        let identity = channels == self.n_layer
            && channel_of.iter().enumerate().all(|(l, &c)| c == l)
            && weights.iter().enumerate().all(|(w, &x)| {
                let (j, l) = (w / self.n_layer, w % self.n_layer);
                x == if j == l { 1_i64 << 32 } else { 0 }
            });
        if !identity && self.carrier != KvCarrier::Q32 {
            return Err(PoolError::Carrier);
        }
        // Every source layer of one channel must hold the same positions; the conversion mixes
        // rows of the same position and would otherwise read an unwritten row.
        let mut occupied = vec![usize::MAX; channels];
        for (l, &c) in channel_of.iter().enumerate() {
            let n = self.occupied[l];
            if occupied[c] == usize::MAX {
                occupied[c] = n;
            } else if occupied[c] != n {
                return Err(PoolError::Occupied);
            }
        }
        if occupied.contains(&usize::MAX) {
            return Err(PoolError::ChannelMap);
        }
        let mut pooled = KvState::with_carrier(
            channels,
            self.n_head,
            self.n_head_kv,
            self.head_dim,
            self.cap,
            self.carrier,
        )
        .map_err(|_| PoolError::Geometry)?;
        // The external layer count stays the baseline's: the pool is a plane mapping, not a
        // shorter model. Storage and `occupied` are channel-indexed.
        pooled.n_layer = self.n_layer;
        pooled.pool = Some(Pool {
            channels,
            channel_of: channel_of.to_vec(),
            weights: weights.to_vec(),
        });
        pooled.occupied.copy_from_slice(&occupied);
        // The planes: a channel's every row is the mixture of its sources' rows.
        let kv = self.n_head_kv;
        let hd = self.head_dim;
        let cap = self.cap;
        match (&mut pooled.storage, &self.storage) {
            (KvStorage::Q32 { k: dk, v: dv }, KvStorage::Q32 { k: sk, v: sv }) => {
                for c in 0..channels {
                    for s in 0..occupied[c] {
                        // KV-head-major, the layout every carrier writes: head `h`'s row for
                        // position `s` is `(h · cap + s) · head_dim`.
                        for h in 0..kv {
                            let base = (h * cap + s) * hd;
                            for w in 0..hd {
                                let at = base + w;
                                let mut ak: i128 = 0;
                                let mut av: i128 = 0;
                                for (l, &cl) in channel_of.iter().enumerate() {
                                    if cl == c {
                                        let wt = i128::from(weights[c * self.n_layer + l]);
                                        ak += wt * i128::from(sk[l][at]);
                                        av += wt * i128::from(sv[l][at]);
                                    }
                                }
                                dk[c][at] = i64::try_from(round_shift_32(ak))
                                    .map_err(|_| PoolError::Weights)?;
                                dv[c][at] = i64::try_from(round_shift_32(av))
                                    .map_err(|_| PoolError::Weights)?;
                            }
                        }
                    }
                }
            }
            (KvStorage::F32 { k: dk, v: dv }, KvStorage::F32 { k: sk, v: sv }) => {
                debug_assert!(identity, "a non-identity mixture is Q32-only");
                for c in 0..channels {
                    dk[c].copy_from_slice(&sk[c]);
                    dv[c].copy_from_slice(&sv[c]);
                }
            }
            (
                KvStorage::I8 {
                    k: dk,
                    v: dv,
                    ks: dks,
                    vs: dvs,
                },
                KvStorage::I8 {
                    k: sk,
                    v: sv,
                    ks: sks,
                    vs: svs,
                },
            ) => {
                debug_assert!(identity, "a non-identity mixture is Q32-only");
                for c in 0..channels {
                    dk[c].copy_from_slice(&sk[c]);
                    dv[c].copy_from_slice(&sv[c]);
                    dks[c].copy_from_slice(&sks[c]);
                    dvs[c].copy_from_slice(&svs[c]);
                }
            }
            _ => return Err(PoolError::Carrier),
        }
        Ok(pooled)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::AttnError;

    const ONE: i64 = 1 << 32;

    /// A deterministic Q32.32 word in `[-4·ONE, 4·ONE)` from an LCG state.
    fn word(state: &mut u64) -> i64 {
        *state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let wide = i64::try_from(*state >> 1).expect("the top 63 bits fit i64");
        wide % (8 * ONE) - 4 * ONE
    }

    /// A Q32.32 cache with `tokens` positions appended to every layer, each layer's rows drawn
    /// from its own stream so the layers differ.
    fn filled(
        n_layer: usize,
        n_head_kv: usize,
        head_dim: usize,
        cap: usize,
        tokens: usize,
    ) -> KvState {
        let n_head = n_head_kv * 2;
        let mut kv =
            KvState::with_carrier(n_layer, n_head, n_head_kv, head_dim, cap, KvCarrier::Q32)
                .expect("geometry");
        let width = n_head_kv * head_dim;
        let mut seed = 0x9e37_79b9_7f4a_7c15_u64;
        for _ in 0..tokens {
            for layer in 0..n_layer {
                let k: Vec<i64> = (0..width).map(|_| word(&mut seed)).collect();
                let v: Vec<i64> = (0..width).map(|_| word(&mut seed)).collect();
                kv.append(layer, &k, &v).expect("append");
            }
        }
        kv
    }

    /// The identity router is the control: at `k = L` every converted plane equals the baseline
    /// plane word for word, the occupied counters agree, and every attention read is identical.
    /// This is the first test of the pool and the pre-registered control of item 327 §1.4.
    #[test]
    fn identity_router_reproduces_baseline_bit_for_bit() {
        for (n_layer, n_head_kv, head_dim, cap, tokens) in [
            (6usize, 2usize, 8usize, 64usize, 5usize),
            (10, 4, 128, 32, 3),
        ] {
            let base = filled(n_layer, n_head_kv, head_dim, cap, tokens);
            let channel_of: Vec<usize> = (0..n_layer).collect();
            let mut weights = vec![0i64; n_layer * n_layer];
            for l in 0..n_layer {
                weights[l * n_layer + l] = ONE;
            }
            let pool = base
                .convert_to_pool(n_layer, &channel_of, &weights)
                .expect("identity conversion");
            // Planes: the byte arrays of the control.
            let (bk, bv) = match &base.storage {
                KvStorage::Q32 { k, v } => (k, v),
                KvStorage::F32 { .. }
                | KvStorage::F16 { .. }
                | KvStorage::I8 { .. }
                | KvStorage::Q4 { .. } => {
                    unreachable!("Q32 baseline")
                }
            };
            let (pk, pv) = match &pool.storage {
                KvStorage::Q32 { k, v } => (k, v),
                KvStorage::F32 { .. }
                | KvStorage::F16 { .. }
                | KvStorage::I8 { .. }
                | KvStorage::Q4 { .. } => {
                    unreachable!("Q32 pool")
                }
            };
            for l in 0..n_layer {
                assert_eq!(bk[l].to_vec(), pk[l].to_vec(), "key plane {l}");
                assert_eq!(bv[l].to_vec(), pv[l].to_vec(), "value plane {l}");
                assert_eq!(base.occupied[l], pool.occupied[l], "occupied {l}");
            }
            // The read path: every layer's attention over the same query and position.
            let mut seed = 0x1234_5678_9abc_def0_u64;
            for l in 0..n_layer {
                let q: Vec<i64> = (0..head_dim).map(|_| word(&mut seed)).collect();
                for q_head in 0..2 {
                    let mut want = vec![0i64; head_dim];
                    let mut got = vec![0i64; head_dim];
                    base.attn_head(l, q_head, &q, tokens - 1, &mut want)
                        .expect("baseline read");
                    pool.attn_head(l, q_head, &q, tokens - 1, &mut got)
                        .expect("pool read");
                    assert_eq!(want, got, "read layer {l} head {q_head}");
                }
            }
            // Bytes: the plane term is the baseline's; the pool bookkeeping is charged on top.
            assert_eq!(pool.bytes_per_position_kv(), base.bytes_per_position_kv());
            assert!(pool.bytes_per_position() >= pool.bytes_per_position_kv());
        }
    }

    /// A static mixture of `k` channels holds `k/L` of the KV plane bytes, and the reported cut
    /// ratio is the measured one, for `k ∈ {1, 2, 4, 8}`.
    #[test]
    fn static_mixture_bytes_fall_by_the_channel_count() {
        let (n_layer, n_head_kv, head_dim, cap, tokens) =
            (8usize, 4usize, 128usize, 4096usize, 2usize);
        let base = filled(n_layer, n_head_kv, head_dim, cap, tokens);
        let base_bytes = base.bytes_per_position_kv();
        for k in [1usize, 2, 4, 8] {
            let channel_of: Vec<usize> = (0..n_layer).map(|l| l % k).collect();
            let mut weights = vec![0i64; k * n_layer];
            for c in 0..k {
                let sources: Vec<usize> = (0..n_layer).filter(|&l| l % k == c).collect();
                let share = ONE / i64::try_from(sources.len()).expect("sources fit");
                for &l in &sources {
                    weights[c * n_layer + l] = share;
                }
            }
            let pool = base
                .convert_to_pool(k, &channel_of, &weights)
                .expect("mixture conversion");
            assert_eq!(pool.bytes_per_position_kv() * n_layer, base_bytes * k);
            let cut = base_bytes / pool.bytes_per_position_kv();
            assert_eq!(cut, n_layer / k, "measured cut at k = {k}");
            assert!(pool.bytes_per_position() >= pool.bytes_per_position_kv());
            // The read maps layer l to channel l mod k: two layers of one channel read the same
            // plane, and the channel's row is their weighted mixture.
            let pair = (0..n_layer).filter(|&l| l % k == 0).collect::<Vec<_>>();
            if pair.len() >= 2 {
                let q = vec![ONE / 4; head_dim];
                let mut a = vec![0i64; head_dim];
                let mut b = vec![0i64; head_dim];
                pool.attn_head(pair[0], 0, &q, tokens - 1, &mut a)
                    .expect("read a");
                pool.attn_head(pair[1], 0, &q, tokens - 1, &mut b)
                    .expect("read b");
                assert_eq!(a, b, "one channel, one plane");
            }
        }
    }

    /// The pool is read-only: a live append refuses, and a frozen append is a no-op that returns
    /// the frozen position and leaves every plane untouched.
    #[test]
    fn pooled_append_refuses_and_frozen_append_is_a_noop() {
        let (n_layer, n_head_kv, head_dim, cap, tokens) = (4usize, 2usize, 8usize, 16usize, 3usize);
        let base = filled(n_layer, n_head_kv, head_dim, cap, tokens);
        let channel_of: Vec<usize> = (0..n_layer).map(|l| l % 2).collect();
        let mut weights = vec![0i64; 2 * n_layer];
        for c in 0..2 {
            let sources: Vec<usize> = (0..n_layer).filter(|&l| l % 2 == c).collect();
            let share = ONE / i64::try_from(sources.len()).expect("sources fit");
            for l in sources {
                weights[c * n_layer + l] = share;
            }
        }
        let mut pool = base
            .convert_to_pool(2, &channel_of, &weights)
            .expect("mixture");
        let width = n_head_kv * head_dim;
        assert_eq!(
            pool.append(0, &vec![0; width], &vec![0; width]),
            Err(AttnError::BadGeometry)
        );
        let before = match &pool.storage {
            KvStorage::Q32 { k, v } => (k[0].to_vec(), v[0].to_vec()),
            _ => unreachable!("Q32"),
        };
        pool.set_frozen_position(tokens - 1);
        assert_eq!(
            pool.append(0, &vec![0; width], &vec![0; width]),
            Ok(tokens - 1)
        );
        assert_eq!(pool.position(0), Ok(tokens - 1));
        let after = match &pool.storage {
            KvStorage::Q32 { k, v } => (k[0].to_vec(), v[0].to_vec()),
            _ => unreachable!("Q32"),
        };
        assert_eq!(before, after, "a frozen append writes nothing");
    }

    /// The conversion refuses a map that does not fix the channel representatives, a wrong
    /// weight table, and a mixture in a non-Q32 carrier.
    #[test]
    fn conversion_refuses_bad_bookkeeping() {
        let base = filled(4, 1, 4, 8, 1);
        assert_eq!(
            base.convert_to_pool(2, &[0, 0, 1, 1], &[0; 8]).unwrap_err(),
            PoolError::ChannelMap
        );
        assert_eq!(
            base.convert_to_pool(2, &[0, 1, 0, 1], &[0; 7]).unwrap_err(),
            PoolError::Weights
        );
        assert_eq!(
            base.convert_to_pool(0, &[], &[]).unwrap_err(),
            PoolError::Channels
        );
        let f32base = KvState::with_carrier(4, 2, 1, 4, 8, KvCarrier::F32).expect("geometry");
        assert_eq!(
            f32base
                .convert_to_pool(2, &[0, 1, 0, 1], &[ONE / 2; 8])
                .unwrap_err(),
            PoolError::Carrier
        );
    }
}
