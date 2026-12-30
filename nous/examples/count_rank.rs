//! The rank of a count block: how many dimensions a shared read would need.
//!
//! ```sh
//! cargo run --release --example count_rank -- \
//!   --fit ~/data/tok/train800.tok --rank 128 --power 4
//! ```
//!
//! # Operator
//!
//! The bigram block `N` is a `vocab × vocab` table of predecessor → successor counts, the trace
//! face of the read (`A = I`: one observed pair, one count). Its row and column marginals are the
//! unigram frequency on each side, and a read that shares across contexts can only use what is
//! left after the marginals are removed. The instrument is double centering in log-space over the
//! observed cells:
//!
//! ```text
//! x_ij = ln n_ij − r_i − c_j + g
//! ```
//!
//! with `r_i` the row mean, `c_j` the column mean and `g` the grand mean of `ln n` on the support.
//! `x` is the two-way interaction: the part a rank-`k` read has to carry.
//!
//! # Statistic and threshold
//!
//! `erank = exp(−Σ pᵢ ln pᵢ)` over the singular values, with `pᵢ = σᵢ/Σσ` (amplitude) and
//! `pᵢ = σᵢ²/Σσᵢ²` (energy), plus the cumulative energy at `k = 1, 2, 4, …, rank`. The
//! factorisation read is dead if 128 dimensions cannot carry the interaction, so the threshold
//! stated before the run is
//!
//! > proceed only if `energy@128 ≥ 0.90`.
//!
//! For order 3 the goal's gate is `energy@128 ≥ 0.60`: above it the learned read targets the
//! trigram, below it the bigram is the only order a low-rank read can carry. The order-3 block
//! has one row per two-token context, so `--contexts` keeps the head by total count and reports
//! the mass it covers; the spectrum is over that head block, not the full context set.
//!
//! Rayleigh–Ritz values are variational lower bounds on the true eigenvalues, so a low
//! `energy@128` is decisive against the build; a high one is a bound in the build's favour whose
//! tightness the tail column reports.
//!
//! # Method
//!
//! Randomized subspace iteration: `Ω` Gaussian (`rank + 8` columns), four power steps with a
//! re-orthogonalised QR each, then a Jacobi eigendecomposition of the `k × k` Rayleigh–Ritz Gram
//! matrix. No dense `vocab × vocab` allocation, no SVD crate; the block is a `HashMap` of observed
//! cells and every product is a pass over those cells.
//!
//! # Scope
//!
//! This measures the gate the build has to pass, not the build. It says nothing about whether a
//! rank-`k` read *beats* the exact row in bits; it only says whether the interaction can be
//! carried by `k` dimensions at all. The bigram block is the smallest context order, so a negative
//! here is a negative for every deeper block, which conditions on strictly more.

use std::collections::HashMap;
use std::error::Error;

/// A 64-bit linear congruential generator: deterministic, no dependency.
struct Lcg(u64);

impl Lcg {
    /// The next raw word.
    fn next(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        self.0
    }

    /// One standard normal by Box–Muller.
    fn normal(&mut self) -> f64 {
        let unit = |bits: u64| {
            let high = f64::from(u32::try_from(bits >> 32).expect("32 bits"));
            let low = f64::from(u32::try_from(bits & 0xFFFF_FFFF).expect("32 bits"));
            (high * 4_294_967_296.0 + low + 0.5) / 18_446_744_073_709_551_616.0
        };
        let u1 = unit(self.next());
        let u2 = unit(self.next());
        (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
    }
}

fn read_u32s(path: &str) -> Result<Vec<u32>, Box<dyn Error>> {
    let raw = std::fs::read(path)?;
    if raw.len() % 4 != 0 {
        return Err(format!("{path} is not a u32 stream").into());
    }
    let mut out = Vec::with_capacity(raw.len() / 4);
    for chunk in raw.as_chunks::<4>().0 {
        out.push(u32::from_le_bytes(*chunk));
    }
    Ok(out)
}

/// Modified Gram–Schmidt with one re-orthogonalisation, in place on a row-major `m × l` matrix.
fn qr(columns: &mut [f64], m: usize, l: usize) {
    for a in 0..l {
        for _ in 0..2 {
            for b in 0..a {
                let mut dot = 0.0f64;
                for i in 0..m {
                    dot += columns[i * l + a] * columns[i * l + b];
                }
                for i in 0..m {
                    columns[i * l + a] -= dot * columns[i * l + b];
                }
            }
        }
        let mut norm = 0.0f64;
        for i in 0..m {
            norm += columns[i * l + a] * columns[i * l + a];
        }
        let norm = norm.sqrt();
        if norm > 0.0 {
            for i in 0..m {
                columns[i * l + a] /= norm;
            }
        }
    }
}

/// Cyclic Jacobi eigenvalues of a symmetric `l × l` row-major matrix; the matrix is destroyed.
fn jacobi(matrix: &mut [f64], l: usize) -> Vec<f64> {
    let mut scale = 0.0f64;
    for value in matrix.iter() {
        scale += value * value;
    }
    let limit = scale.sqrt() * 1e-13;
    for _ in 0..80 {
        let mut off = 0.0f64;
        for p in 0..l {
            for q in (p + 1)..l {
                off += matrix[p * l + q] * matrix[p * l + q];
            }
        }
        if off.sqrt() <= limit {
            break;
        }
        for p in 0..l {
            for q in (p + 1)..l {
                let apq = matrix[p * l + q];
                if apq == 0.0 {
                    continue;
                }
                let app = matrix[p * l + p];
                let aqq = matrix[q * l + q];
                let theta = (aqq - app) / (2.0 * apq);
                let sign = if theta < 0.0 { -1.0 } else { 1.0 };
                let t = sign / (theta.abs() + (theta * theta + 1.0).sqrt());
                let c = 1.0 / (t * t + 1.0).sqrt();
                let s = t * c;
                for k in 0..l {
                    let akp = matrix[k * l + p];
                    let akq = matrix[k * l + q];
                    matrix[k * l + p] = c * akp - s * akq;
                    matrix[k * l + q] = s * akp + c * akq;
                }
                for k in 0..l {
                    let apk = matrix[p * l + k];
                    let aqk = matrix[q * l + k];
                    matrix[p * l + k] = c * apk - s * aqk;
                    matrix[q * l + k] = s * apk + c * aqk;
                }
            }
        }
    }
    (0..l).map(|i| matrix[i * l + i]).collect()
}

#[allow(
    clippy::too_many_lines,
    clippy::cast_precision_loss,
    reason = "one measurement run: fit, centre, subspace iteration and the report over one table; \
              the counts are printed as ratios, where 52 mantissa bits far exceed the digits shown"
)]
fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<String> = std::env::args().collect();
    let mut fit = String::new();
    let mut rank = 128usize;
    let mut power = 4usize;
    let mut max_tokens = 0usize;
    let mut weighted = false;
    let mut order = 2usize;
    let mut contexts = 0usize;
    let mut it = args.iter().skip(1);
    while let Some(flag) = it.next() {
        let mut value = || it.next().ok_or_else(|| format!("{flag} needs a value"));
        match flag.as_str() {
            "--fit" => value()?.clone_into(&mut fit),
            "--rank" => rank = value()?.parse()?,
            "--power" => power = value()?.parse()?,
            "--max-tokens" => max_tokens = value()?.parse()?,
            "--weight" => weighted = value()? == "count",
            "--order" => order = value()?.parse()?,
            "--contexts" => contexts = value()?.parse()?,
            other => return Err(format!("unknown flag {other}").into()),
        }
    }
    if fit.is_empty() || rank == 0 || rank > 512 || power > 32 {
        return Err("--fit, --rank in 1..=512 and --power in 0..=32 are required".into());
    }
    if !(2..=4).contains(&order) {
        return Err("--order outside 2..=4".into());
    }

    let tokens = read_u32s(&fit)?;
    let limit = if max_tokens == 0 {
        tokens.len()
    } else {
        max_tokens.min(tokens.len())
    };
    let mut top = 0u32;
    for &token in &tokens[..limit] {
        if token != u32::MAX {
            top = top.max(token + 1);
        }
    }
    let width_bits = 32 - (top.max(1) - 1).leading_zeros() as usize;
    if (order - 1) * width_bits > 64 {
        return Err(format!("order {order} at vocab {top} overflows the 64-bit context").into());
    }
    let depth = order - 1;
    let mut cells: HashMap<(u32, u32), u32> = HashMap::new();
    let mut ids: HashMap<u64, u32> = HashMap::new();
    let mut window: Vec<u32> = Vec::with_capacity(depth);
    let mut context = 0u64;
    let mut pairs = 0u64;
    for &token in &tokens[..limit] {
        if token == u32::MAX {
            window.clear();
            context = 0;
            continue;
        }
        if window.len() == depth {
            let next = u32::try_from(ids.len()).expect("contexts below 2^32");
            let row = *ids.entry(context).or_insert(next);
            *cells.entry((row, token)).or_insert(0) += 1;
            pairs += 1;
        }
        window.push(token);
        if window.len() > depth {
            window.remove(0);
        }
        context = 0;
        for &seen in &window {
            context = (context << width_bits) | u64::from(seen);
        }
    }
    let mut rows = ids.len();
    let mut coverage = 1.0f64;
    if contexts > 0 && contexts < rows {
        let mut totals = vec![0u64; rows];
        for (&(row, _), &count) in &cells {
            totals[row as usize] += u64::from(count);
        }
        let mut ranked: Vec<u32> = (0..u32::try_from(rows).expect("rows below 2^32")).collect();
        ranked.sort_unstable_by_key(|&row| std::cmp::Reverse(totals[row as usize]));
        ranked.truncate(contexts);
        let mut keep = vec![u32::MAX; rows];
        for (new, &old) in ranked.iter().enumerate() {
            keep[old as usize] = u32::try_from(new).expect("kept below 2^32");
        }
        let mut kept = HashMap::with_capacity(cells.len());
        let mut mass = 0u64;
        for (&(row, token), &count) in &cells {
            let mapped = keep[row as usize];
            if mapped != u32::MAX {
                kept.insert((mapped, token), count);
                mass += u64::from(count);
            }
        }
        coverage = mass as f64 / pairs.max(1) as f64;
        cells = kept;
        rows = contexts;
    }
    let vocab = usize::try_from(top).expect("vocabulary fits usize");
    let density = f64::from(u32::try_from(cells.len()).expect("cells below 2^32"))
        / (rows as f64 * vocab as f64);
    println!(
        "fit {limit} tokens, order {order}, {pairs} pairs, vocab {vocab}, {rows} contexts, \
         {} cells, density {density:.6}, coverage {coverage:.4}",
        cells.len(),
    );

    // Marginals over the observed support: each row and column mean of ln n.
    let mut row_sum = vec![0.0f64; rows];
    let mut row_len = vec![0u32; rows];
    let mut col_sum = vec![0.0f64; vocab];
    let mut col_len = vec![0u32; vocab];
    let mut grand = 0.0f64;
    let mut raw_energy = 0.0f64;
    let mut log_sum = 0.0f64;
    let mut log_len = 0u64;
    for (&(row, column), &count) in &cells {
        let row = row as usize;
        let column = column as usize;
        let value = f64::from(count).ln();
        row_sum[row] += value;
        row_len[row] += 1;
        col_sum[column] += value;
        col_len[column] += 1;
        grand += value;
        log_sum += value * value;
        log_len += 1;
    }
    grand /= f64::from(u32::try_from(log_len).expect("support below 2^32"));
    let mut triplets: Vec<(usize, usize, f64)> = Vec::with_capacity(cells.len());
    for (&(row, column), &count) in &cells {
        let row = row as usize;
        let column = column as usize;
        let value = f64::from(count).ln()
            - row_sum[row] / f64::from(row_len[row])
            - col_sum[column] / f64::from(col_len[column])
            + grand;
        // `--weight count` runs the same subspace iteration on `diag(√n) X`: the singular values
        // are those of the count-weighted interaction, so a token carries weight equal to how
        // often its cell is read. Unweighted, a cell seen once counts as much as one seen 10^6
        // times, which is the wrong norm for a prediction that is scored per token.
        let value = if weighted {
            value * f64::from(count).sqrt()
        } else {
            value
        };
        raw_energy += value * value;
        triplets.push((row, column, value));
    }
    println!(
        "norm {}, ln N energy {:.4e}, interaction energy {:.4e}, share {:.3}",
        if weighted {
            "count-weighted"
        } else {
            "unweighted"
        },
        log_sum,
        raw_energy,
        raw_energy / log_sum
    );

    // Randomized subspace iteration on the interaction.
    let width = rank + 8;
    let mut rng = Lcg(0x5EED_1234_ABCD_9876);
    let mut omega = vec![0.0f64; vocab * width];
    for value in &mut omega {
        *value = rng.normal();
    }
    let mut basis = vec![0.0f64; rows * width];
    for &(row, column, value) in &triplets {
        let target = &mut basis[row * width..(row + 1) * width];
        let source = &omega[column * width..(column + 1) * width];
        for (y, x) in target.iter_mut().zip(source) {
            *y += value * x;
        }
    }
    let mut scratch = vec![0.0f64; vocab * width];
    for step in 0..=power {
        qr(&mut basis, rows, width);
        if step == power {
            break;
        }
        // Z = Aᵀ Q, then Y = A Z.
        scratch.fill(0.0);
        for &(row, column, value) in &triplets {
            let source = &basis[row * width..(row + 1) * width];
            let target = &mut scratch[column * width..(column + 1) * width];
            for (z, q) in target.iter_mut().zip(source) {
                *z += value * q;
            }
        }
        basis.fill(0.0);
        for &(row, column, value) in &triplets {
            let source = &scratch[column * width..(column + 1) * width];
            let target = &mut basis[row * width..(row + 1) * width];
            for (y, z) in target.iter_mut().zip(source) {
                *y += value * z;
            }
        }
    }

    // B = Qᵀ A, then G = B Bᵀ: the Rayleigh–Ritz Gram matrix of the interaction.
    let mut b = vec![0.0f64; width * vocab];
    for &(row, column, value) in &triplets {
        for a in 0..width {
            b[a * vocab + column] += basis[row * width + a] * value;
        }
    }
    let mut gram = vec![0.0f64; width * width];
    for column in 0..vocab {
        for a in 0..width {
            let ba = b[a * vocab + column];
            if ba == 0.0 {
                continue;
            }
            for c in 0..=a {
                gram[a * width + c] += ba * b[c * vocab + column];
            }
        }
    }
    for a in 0..width {
        for c in (a + 1)..width {
            gram[a * width + c] = gram[c * width + a];
        }
    }
    let mut eigenvalues = jacobi(&mut gram, width);
    eigenvalues.sort_by(|left, right| right.partial_cmp(left).unwrap_or(std::cmp::Ordering::Equal));
    let captured: f64 = eigenvalues.iter().sum();
    let tail = (raw_energy - captured).max(0.0);

    let amplitude: f64 = eigenvalues.iter().map(|value| value.max(0.0).sqrt()).sum();
    let entropy_amplitude: f64 = eigenvalues
        .iter()
        .map(|value| {
            let p = value.max(0.0).sqrt() / amplitude;
            if p > 0.0 {
                -p * p.ln()
            } else {
                0.0
            }
        })
        .sum();
    let entropy_energy: f64 = eigenvalues
        .iter()
        .map(|value| {
            let p = value.max(0.0) / captured;
            if p > 0.0 {
                -p * p.ln()
            } else {
                0.0
            }
        })
        .sum();

    let top: Vec<String> = eigenvalues
        .iter()
        .take(8)
        .map(|value| format!("{:.3e}", value.max(0.0)))
        .collect();
    println!("sigma^2 top 8: {}", top.join(" "));
    let mut cumulative = 0.0f64;
    let mut next = 1usize;
    let mut report = Vec::new();
    while next <= rank && next <= eigenvalues.len() {
        for index in (next / 2)..next {
            if index < eigenvalues.len() {
                cumulative += eigenvalues[index].max(0.0);
            }
        }
        report.push(format!("{next}:{:.3}", cumulative / raw_energy));
        next *= 2;
    }
    println!("energy@k {}", report.join(" "));
    println!(
        "erank amplitude {:.1}, energy {:.1}, captured {:.4}, tail {:.4e}",
        entropy_amplitude.exp(),
        entropy_energy.exp(),
        captured / raw_energy,
        tail / raw_energy
    );
    let reached = if rank <= eigenvalues.len() {
        let mut sum = 0.0f64;
        for value in eigenvalues.iter().take(rank) {
            sum += value.max(0.0);
        }
        sum / raw_energy
    } else {
        captured / raw_energy
    };
    let mut gate = 0.0f64;
    for value in eigenvalues.iter().take(128) {
        gate += value.max(0.0);
    }
    let gate = gate / raw_energy;
    println!(
        "threshold energy@{} = {:.4} -> {}",
        rank,
        reached,
        if reached >= 0.90 { "PROCEED" } else { "DEAD" }
    );
    println!(
        "gate energy@128 = {gate:.4} -> {}",
        if gate >= 0.60 {
            "ORDER-3 READ"
        } else {
            "BIGRAM ONLY"
        }
    );
    Ok(())
}
