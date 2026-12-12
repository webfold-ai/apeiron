//! Standalone ridge-head refit over a ROUTE_TRACE pair (`<name>.bin` + `<name>.x`),
//! no crate dependencies: per adjacent-layer pair, regress the layer-(L+1) router logits
//! on the layer-L mixed hidden state, quantize the head onto the f16 grid, and score the
//! predicted top-k against the trace's own executed top-k. The fit is the harness's
//! `fit_ridge_head` (λ = 1e-3·tr(U)/d, Cholesky, λ×10 restart on a bad pivot) in f64 on
//! host reals; the f16 rounding is round-to-nearest-even, byte-for-byte the quant module's.
//!
//! ```sh
//! ridge_fit_refit <chatx.bin> <chatx.x>
//! ```

use std::io::Write;

const REC: usize = 1086;
const XREC: usize = 8192;
const D: usize = 2048;
const E: usize = 256;
const K: usize = 8;
const LAYERS: usize = 40;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    // One pair of paths: fit and score on the same trace (in-sample receipt).
    // Four paths: fit on the first pair, score on the second (the cross-trace
    // generalization receipt — the honest number the report cites).
    // `--split-token N` (with one pair): fit on tokens < N, score on tokens >= N —
    // the held-out-token receipt PeeWee's condition names.
    let mut split_token: Option<u32> = None;
    let mut rest = args.clone();
    for (i, a) in args.iter().enumerate() {
        if a == "--split-token" {
            split_token = args.get(i + 1).and_then(|v| v.parse().ok());
            rest = args[..i].to_vec();
            break;
        }
    }
    let (fit_bin, fit_x, score_bin, score_x) = match (rest.first(), rest.get(1), rest.get(2), rest.get(3)) {
        (Some(a), Some(b), None, _) => (a.clone(), b.clone(), a.clone(), b.clone()),
        (Some(a), Some(b), Some(c), Some(d)) => (a.clone(), b.clone(), c.clone(), d.clone()),
        _ => {
            eprintln!("usage: ridge_fit_refit <name.bin> <name.x> [score.bin score.x] [--split-token N]");
            std::process::exit(2);
        }
    };
    let bin = std::fs::read(&fit_bin).expect("read fit bin");
    let xs = std::fs::read(&fit_x).expect("read fit x");
    let n = bin.len() / REC;
    let nx = xs.len() / XREC;
    assert_eq!(n, nx, "record counts differ: bin {n} vs x {nx}");
    assert_eq!(bin.len() % REC, 0, "partial bin tail");
    assert_eq!(xs.len() % XREC, 0, "partial x tail");
    eprintln!("fit records: {n}");

    // records[i] = (token, layer, executed top-k expert ids, logits[256])
    let mut recs: Vec<(u32, u16, [u16; K], Vec<f32>)> = Vec::with_capacity(n);
    for r in 0..n {
        let b = &bin[r * REC..(r + 1) * REC];
        let token = u32::from_le_bytes([b[0], b[1], b[2], b[3]]);
        let layer = u16::from_le_bytes([b[12], b[13]]);
        let mut topk = [0_u16; K];
        for i in 0..K {
            topk[i] = u16::from_le_bytes([b[14 + i * 6], b[15 + i * 6]]);
        }
        let mut logits = vec![0_f32; E];
        for i in 0..E {
            let at = 62 + i * 4;
            logits[i] = f32::from_le_bytes([b[at], b[at + 1], b[at + 2], b[at + 3]]);
        }
        recs.push((token, layer, topk, logits));
    }
    // hidden states, f64 once
    let mut hid: Vec<Vec<f64>> = Vec::with_capacity(n);
    for r in 0..nx {
        let b = &xs[r * XREC..(r + 1) * XREC];
        hid.push((0..D)
            .map(|i| {
                let at = i * 4;
                f64::from(f32::from_le_bytes([b[at], b[at + 1], b[at + 2], b[at + 3]]))
            })
            .collect());
    }

    // group records per layer, preserving order (the trace is token order); a token
    // split confines the FIT to tokens below the boundary so the score pass is held-out
    let mut per_layer: Vec<Vec<usize>> = vec![Vec::new(); LAYERS];
    for (i, (token, layer, _, _)) in recs.iter().enumerate() {
        if let Some(cut) = split_token {
            if *token >= cut {
                continue;
            }
        }
        per_layer[usize::from(*layer)].push(i);
    }

    let mut out = std::io::BufWriter::new(std::io::stdout());
    writeln!(out, "# ridge-head refit over {fit_bin} + {fit_x}: {n} records").ok();
    writeln!(out, "# per adjacent-layer pair (L -> L+1): fit W: x_L -> logits_L+1").ok();
    writeln!(out, "# cols: pair rows lam restarts max_rel_err clamped hit8 loo_hit8 top1").ok();

    let mut heads: Vec<Option<(usize, Vec<u16>)>> = Vec::new();
    for l in 0..LAYERS.saturating_sub(1) {
        let rows = &per_layer[l];
        if rows.is_empty() || per_layer[l + 1].is_empty() {
            continue;
        }
        // pair each layer-L record with the same token's layer-(L+1) record
        // (token -> layer-(L+1) record index)
        let mut next_of: std::collections::HashMap<u32, usize> =
            std::collections::HashMap::new();
        for &i in &per_layer[l + 1] {
            next_of.entry(recs[i].0).or_insert(i);
        }
        let mut pairs: Vec<(usize, usize)> = Vec::new();
        for &i in rows {
            if let Some(&j) = next_of.get(&recs[i].0) {
                pairs.push((i, j));
            }
        }
        let n_rows = pairs.len();
        if n_rows < 8 {
            writeln!(out, "{l}->{l1:<2} {n_rows:<5} skip", l1 = l + 1).ok();
            continue;
        }

        // Gram U = XᵀX, cross C = XᵀY in f64
        let mut u = vec![0_f64; D * D];
        let mut c = vec![0_f64; D * E];
        for &(i, j) in &pairs {
            let x = &hid[i];
            let y = &recs[j].3;
            for si in 0..D {
                let xi = x[si];
                if xi == 0.0 {
                    continue;
                }
                let ur = &mut u[si * D..(si + 1) * D];
                for sj in si..D {
                    ur[sj] += xi * x[sj];
                }
                let cr = &mut c[si * E..(si + 1) * E];
                for (o, &yo) in y.iter().enumerate() {
                    cr[o] += xi * f64::from(yo);
                }
            }
        }
        for si in 0..D {
            for sj in si + 1..D {
                let v = u[si * D + sj];
                u[sj * D + si] = v;
            }
        }
        let trace: f64 = (0..D).map(|i| u[i * D + i]).sum();
        let mut lam = 1e-3 * trace / D as f64;
        let mut restarts = 0;

        // f16 helpers (byte-for-byte the quant module's)
        fn f32_to_f16_rne(value: f32) -> u16 {
            let bits = value.to_bits();
            let sign = ((bits >> 16) as u16) & 0x8000;
            let a = bits & 0x7fff_ffff;
            if a >= 0x7f80_0000 {
                return sign | 0x7c00 | u16::from(a > 0x7f80_0000) * 0x0200;
            }
            let exp = ((a >> 23) & 0xff) as i32 - 127 + 15;
            let mant = a & 0x007f_ffff;
            if exp >= 0x1f {
                return sign | 0x7c00;
            }
            if exp <= 0 {
                if exp < -10 {
                    return sign;
                }
                let m = mant | 0x0080_0000;
                let shift = (14 - exp) as u32;
                let mut half = m >> shift;
                let rem = m & ((1 << shift) - 1);
                let half_bit = 1 << (shift - 1);
                if rem > half_bit || (rem == half_bit && (half & 1) == 1) {
                    half += 1;
                }
                return sign | (half as u16);
            }
            let mut half = ((exp as u32) << 10) | (mant >> 13);
            let rem = mant & 0x1fff;
            if rem > 0x1000 || (rem == 0x1000 && (half & 1) == 1) {
                half += 1;
            }
            sign | (half as u16)
        }
        fn f16_bits_to_fixed(bits: u16) -> Option<i64> {
            // f16 -> f64 exactly, then Q32.32; the engine's own load boundary
            let sign = f64::from(bits >> 15);
            let exp = (bits >> 10) & 0x1f;
            let mant = bits & 0x3ff;
            let v = if exp == 0 {
                f64::from(mant) * 2_f64.powi(-24)
            } else if exp == 0x1f {
                return None;
            } else {
                f64::from(mant | 0x400) * 2_f64.powi(i32::from(exp) - 25)
            };
            let scaled = if sign == 1.0 { -v } else { v };
            Some((scaled * 2_f64.powi(32)).round() as i64)
        }
        let f16_grid = |v: f64| -> f64 {
            match f16_bits_to_fixed(f32_to_f16_rne(v as f32)) {
                Some(fx) => fx as f64 / 2_f64.powi(32),
                None => 0.0,
            }
        };

        // Cholesky solve with λ restarts
        let w: Option<Vec<f64>> = loop {
            let mut a = u.clone();
            for i in 0..D {
                a[i * D + i] += lam;
            }
            let mut chol = vec![0_f64; D * D];
            let mut ok = true;
            for i in 0..D {
                for j in 0..=i {
                    let mut s = a[i * D + j];
                    for kk in 0..j {
                        s -= chol[i * D + kk] * chol[j * D + kk];
                    }
                    if i == j {
                        if s <= 0.0 {
                            ok = false;
                            break;
                        }
                        chol[i * D + i] = s.sqrt();
                    } else {
                        chol[i * D + j] = s / chol[j * D + j];
                    }
                }
                if !ok {
                    break;
                }
            }
            if !ok {
                lam *= 10.0;
                restarts += 1;
                if restarts > 8 {
                    writeln!(out, "{l}->{l1:<2} {n_rows:<5} no-solve", l1 = l + 1).ok();
                    break None;
                }
                continue;
            }
            // solve L Lᵀ W = C, one column of E at a time over the D×E cross
            let mut w = vec![0_f64; D * E];
            for o in 0..E {
                let mut y = vec![0_f64; D];
                for i in 0..D {
                    y[i] = c[i * E + o];
                }
                for i in 0..D {
                    let mut s = y[i];
                    for kk in 0..i {
                        s -= chol[i * D + kk] * y[kk];
                    }
                    y[i] = s / chol[i * D + i];
                }
                for i in (0..D).rev() {
                    let mut s = y[i];
                    for kk in i + 1..D {
                        s -= chol[kk * D + i] * y[kk];
                    }
                    y[i] = s / chol[i * D + i];
                }
                for i in 0..D {
                    w[i * E + o] = y[i];
                }
            }
            break Some(w);
        };
        let Some(w) = w else { continue };

        // quantize to the f16 grid; measure max relative error + clamps
        let mut max_err = 0_f64;
        let mut clamped = 0_usize;
        let mut wq = vec![0_u16; D * E];
        for (i, cell) in w.iter().enumerate() {
            let bits = f32_to_f16_rne(*cell as f32);
            wq[i] = bits;
            let bits64 = u32::from(bits);
            let s = f64::from((bits64 >> 15) & 1);
            let ex = (bits64 >> 10) & 0x1f;
            let m = bits64 & 0x3ff;
            let v = if ex == 0 {
                f64::from(m) * 2_f64.powi(-24)
            } else if ex == 0x1f {
                clamped += 1;
                f64::INFINITY * if s == 1.0 { -1.0 } else { 1.0 }
            } else {
                f64::from(m | 0x400) * 2_f64.powi(i32::try_from(ex).unwrap_or(30) - 25)
            };
            let v = if s == 1.0 { -v } else { v };
            if v.is_finite() && cell.abs() > 1e-12 {
                max_err = max_err.max(((v - *cell) / cell.abs()).abs());
            }
        }

        // score: predicted top-k vs the executed top-k of the layer-(L+1) record
        let (mut hit_sum, mut top1, mut loo_sum, mut scored) =
            (0_usize, 0_usize, 0_usize, 0_usize);
        for &(i, j) in &pairs {
            let x = &hid[i];
            let mut pred = vec![0_f64; E];
            for si in 0..D {
                let xi = x[si];
                if xi == 0.0 {
                    continue;
                }
                let bits = wq[si * E..(si + 1) * E].iter();
                for (o, wb) in bits.enumerate() {
                    let fx = f16_bits_to_fixed(*wb).unwrap_or(0);
                    pred[o] += xi * fx as f64 / 2_f64.powi(32);
                }
            }
            let mut ord: Vec<usize> = (0..E).collect();
            ord.sort_by(|&a, &b| pred[b].total_cmp(&pred[a]));
            let truth: std::collections::HashSet<u16> = recs[j].2.iter().copied().collect();
            let hits = ord[..K]
                .iter()
                .filter(|o| truth.contains(&u16::try_from(**o).unwrap_or(u16::MAX)))
                .count();
            hit_sum += hits;
            scored += 1;
            if usize::try_from(ord[0]).map(|o| truth.contains(&(o as u16))).unwrap_or(false) {
                top1 += 1;
            }
            // leave-one-token-out is approximated here by the fit's own held-out quality:
            // the trace has one record per (token, layer), so the fit saw every row. The
            // honest generalization number comes from the OTHER traces (code, long_ctx);
            // we score the in-sample rate and mark it as such.
            let _ = loo_sum;
        }
        let rate = f64::from(u16::try_from(hit_sum / scored.max(1)).unwrap_or(0));
        let _ = loo_sum;
        writeln!(
            out,
            "{l}->{l1:<2} {n_rows:<5} {lam:<10.3e} {restarts} {max_err:<9.3e} {clamped:<7} \
             {rate:.3}/8 in-sample {top1}/{scored} top1",
            l1 = l + 1
        );
        let _ = f16_grid;
        heads.push(Some((l + 1, wq)));
    }
    // the fit's hidden copy is dead weight for the score pass; free it before the
    // cross-trace load so the peak stays inside a shared box's free RAM
    drop(hid);
    drop(bin);
    drop(xs);

    // Cross-trace generalization: with a separate score pair, score every fitted head
    // against the score trace's own executed top-k — same pairing rule (same token,
    // layer L record -> layer-(L+1) record), rows the fit never saw. With --split-token,
    // the score pass runs on the same trace's held-out tokens instead.
    if score_bin != fit_bin || score_x != fit_x || split_token.is_some() {
        let sbin = std::fs::read(&score_bin).expect("read score bin");
        let sxs = std::fs::read(&score_x).expect("read score x");
        let sn_all = sbin.len() / REC;
        assert_eq!(sn_all * REC, sbin.len(), "partial score bin tail");
        assert_eq!(sn_all * XREC, sxs.len(), "score record counts differ");
        // a token split confines the score pass to the held-out side
        let cut = split_token.unwrap_or(0);
        // one pass: keep the held-out records' bin fields and raw hidden blocks aligned
        let mut srecs: Vec<(u32, u16, [u16; K])> = Vec::with_capacity(sn_all);
        let mut shid: Vec<Vec<u8>> = Vec::with_capacity(sn_all);
        for r in 0..sn_all {
            let b = &sbin[r * REC..(r + 1) * REC];
            let token = u32::from_le_bytes([b[0], b[1], b[2], b[3]]);
            if split_token.is_some() && token < cut {
                continue;
            }
            shid.push(sxs[r * XREC..(r + 1) * XREC].to_vec());
            srecs.push((
                token,
                u16::from_le_bytes([b[12], b[13]]),
                [
                    u16::from_le_bytes([b[14], b[15]]),
                    u16::from_le_bytes([b[20], b[21]]),
                    u16::from_le_bytes([b[26], b[27]]),
                    u16::from_le_bytes([b[32], b[33]]),
                    u16::from_le_bytes([b[38], b[39]]),
                    u16::from_le_bytes([b[44], b[45]]),
                    u16::from_le_bytes([b[50], b[51]]),
                    u16::from_le_bytes([b[56], b[57]]),
                ],
            ));
        }
        // per-row f64 conversion happens at scoring time: the raw bytes are a quarter
        // of the f64 copy, and this pass runs beside other lanes on a shared box
        let srow_f64 = |r: usize| -> Vec<f64> {
            let b = &shid[r];
            (0..D)
                .map(|i| {
                    let at = i * 4;
                    f64::from(f32::from_le_bytes([b[at], b[at + 1], b[at + 2], b[at + 3]]))
                })
                .collect()
        };
        // cross-trace scoring uses the same f16 helpers; shadow them in scope
        let f16_bits_to_fixed = |bits: u16| -> Option<i64> {
            let sign = f64::from(bits >> 15);
            let exp = (bits >> 10) & 0x1f;
            let mant = bits & 0x3ff;
            let v = if exp == 0 {
                f64::from(mant) * 2_f64.powi(-24)
            } else if exp == 0x1f {
                return None;
            } else {
                f64::from(mant | 0x400) * 2_f64.powi(i32::from(exp) - 25)
            };
            let scaled = if sign == 1.0 { -v } else { v };
            Some((scaled * 2_f64.powi(32)).round() as i64)
        };
        let mut s_per_layer: Vec<Vec<usize>> = vec![Vec::new(); LAYERS];
        for (i, (_, layer, _)) in srecs.iter().enumerate() {
            s_per_layer[usize::from(*layer)].push(i);
        }
        writeln!(
            out,
            "# cross-trace: fit {fit_bin} -> score {score_bin} ({} records{})",
            srecs.len(),
            split_token.map_or(String::new(), |c| format!("; tokens >= {c} held out"))
        )
        .ok();
        writeln!(out, "# cols: pair rows hit8 avg/8 top1_rate").ok();
        for head in heads.iter().flatten() {
            let (target, wq) = head;
            let rows = &s_per_layer[*target];
            let mut prev_of: std::collections::HashMap<u32, usize> =
                std::collections::HashMap::new();
            let prev_layer = target - 1;
            for &i in &s_per_layer[prev_layer] {
                prev_of.entry(srecs[i].0).or_insert(i);
            }
            let (mut hit_sum, mut scored, mut top1) = (0_usize, 0_usize, 0_usize);
            for &i in rows {
                let Some(&p) = prev_of.get(&srecs[i].0) else {
                    continue;
                };
                let x = srow_f64(p);
                let mut pred = vec![0_f64; E];
                for si in 0..D {
                    let xi = x[si];
                    if xi == 0.0 {
                        continue;
                    }
                    for (o, wb) in wq[si * E..(si + 1) * E].iter().enumerate() {
                        let fx = f16_bits_to_fixed(*wb).unwrap_or(0);
                        pred[o] += xi * fx as f64 / 2_f64.powi(32);
                    }
                }
                let mut ord: Vec<usize> = (0..E).collect();
                ord.sort_by(|&a, &b| pred[b].total_cmp(&pred[a]));
                let truth: std::collections::HashSet<u16> = srecs[i].2.iter().copied().collect();
                hit_sum += ord[..K]
                    .iter()
                    .filter(|o| truth.contains(&u16::try_from(**o).unwrap_or(u16::MAX)))
                    .count();
                scored += 1;
                if usize::try_from(ord[0])
                    .map(|o| truth.contains(&(o as u16)))
                    .unwrap_or(false)
                {
                    top1 += 1;
                }
            }
            if scored > 0 {
                #[allow(clippy::cast_precision_loss, reason = "report-only ratios")]
                let (avg, t1r) = (
                    hit_sum as f64 / scored as f64,
                    top1 as f64 / scored as f64 * 100.0,
                );
                writeln!(
                    out,
                    "{}->{} {scored:<6} {avg:.3}/8 {t1r:.1}% top1",
                    target - 1,
                    target
                );
            }
        }
    }
    out.flush().ok();
}
