//! Import the inline `NanoQuant` factors of a GGUF into the `.nqp` pack the engine maps.
//!
//! The published `NanoQuant` GGUFs (`arelath/Qwen3-8B-nanoquant-GGUF` and its siblings) replace
//! each served linear with `…nq_u`, `…nq_v`, `…nq_scale_{pre,mid,post}`, `…nq_salient_idx` and
//! `…nq_salient_weight` tensors; a fused `attn_qkv` carries q, k and v in one factor group.
//! [`Engine::open`] serves the skeleton's embeddings, head and norms; this example writes the
//! factors as an [`.nqp`](nous::format::nq) pack, splitting the fused group into the three
//! sections the engine's directory expects.
//!
//! The pack is written in version 2 (no dense residual; every section carries its own shared
//! block). The sign words and the scale and salient planes are copied verbatim: the GGUF writer
//! packs a set bit as `-1`, and the engine's sign dot reads a set bit as `-t`, so the stored
//! product is already the one the kernel computes. A `…nq_salient_scale` sidecar is refused,
//! because the pack's salient residuals are already scaled binary16 values and folding a second
//! scale is not part of this importer.
//!
//! ```sh
//! cargo run --release --locked --example nq_import -- model.gguf model.nqp
//! ```

use std::error::Error;
use std::fs::File;
use std::io::{self, BufWriter, Write};

use nous::engine::Engine;
use nous::format::nq::{self, PackedLinear, Plane, NQ_HEADER_BYTES, NQ_KINDS, NQ_MAGIC};

/// The model's linear widths, resolved once from the GGUF config.
struct Geometry {
    layers: usize,
    n_embd: usize,
    n_ff: usize,
    q_out: usize,
    kv_out: usize,
    sections: usize,
}

/// One section read from a prefix: `out` of the source's `total_out` output rows, starting at
/// `row0`. A standalone linear has `row0 = 0` and `total_out = out`; a fused `attn_qkv` uses the
/// same prefix three times with the q/k/v row ranges.
struct Section {
    prefix: String,
    out: usize,
    inn: usize,
    row0: usize,
    total_out: usize,
}

fn main() -> Result<(), Box<dyn Error>> {
    let (model, out) = parse_args()?;
    let engine = Engine::open(&model)?;
    let cfg = &engine.config;
    if cfg.affine.is_some() {
        return Err("the importer serves softmax-attention trunks only".into());
    }
    if cfg.attn_gate {
        return Err("the importer does not split a gated attention query".into());
    }
    let geometry = Geometry {
        layers: cfg.n_layer,
        n_embd: cfg.n_embd,
        n_ff: cfg.n_ff,
        q_out: cfg
            .n_head
            .checked_mul(cfg.head_dim)
            .ok_or("query width overflow")?,
        kv_out: cfg
            .n_head_kv
            .checked_mul(cfg.head_dim)
            .ok_or("key/value width overflow")?,
        sections: cfg
            .n_layer
            .checked_mul(NQ_KINDS)
            .ok_or("section count overflow")?,
    };
    let part = format!("{out}.part");
    write_pack(&engine, &part, &geometry)?;
    finish(&part, &out, &geometry)?;
    Ok(())
}

fn parse_args() -> Result<(String, String), Box<dyn Error>> {
    let mut args = std::env::args().skip(1);
    let model = args.next().ok_or("usage: nq_import MODEL.gguf OUT.nqp")?;
    let out = args.next().ok_or("usage: nq_import MODEL.gguf OUT.nqp")?;
    if args.next().is_some() {
        return Err("usage: nq_import MODEL.gguf OUT.nqp".into());
    }
    Ok((model, out))
}

fn write_pack(engine: &Engine, path: &str, geometry: &Geometry) -> Result<(), Box<dyn Error>> {
    let mut sink = BufWriter::new(File::create(path)?);
    sink.write_all(&NQ_MAGIC)?;
    put_u32(&mut sink, 2)?; // version 2: no residual, no shared block
    put_u32(&mut sink, NQ_HEADER_BYTES)?;
    put_u32(&mut sink, geometry.layers)?;
    put_u32(&mut sink, NQ_KINDS)?;
    put_u32(&mut sink, geometry.sections)?;
    put_u32(&mut sink, 0)?;
    for layer in 0..geometry.layers {
        write_layer(&mut sink, engine, layer, geometry)?;
    }
    sink.flush()?;
    Ok(())
}

fn write_layer(
    sink: &mut impl Write,
    engine: &Engine,
    layer: usize,
    geometry: &Geometry,
) -> Result<(), Box<dyn Error>> {
    let fused = format!("blk.{layer}.attn_qkv");
    if engine.table().get(&format!("{fused}.nq_u")).is_some() {
        let total_out = elements(engine, &format!("{fused}.nq_scale_post"))?;
        let want = geometry
            .q_out
            .checked_add(geometry.kv_out.checked_mul(2).ok_or("qkv width overflow")?)
            .ok_or("qkv width overflow")?;
        if total_out != want {
            return Err(format!(
                "{fused}: {total_out} output rows, want {want} (q {} + 2·k/v {})",
                geometry.q_out, geometry.kv_out
            )
            .into());
        }
        for (kind, out, row0) in [
            (0, geometry.q_out, 0),
            (1, geometry.kv_out, geometry.q_out),
            (2, geometry.kv_out, geometry.q_out + geometry.kv_out),
        ] {
            write_rows(
                sink,
                engine,
                layer,
                kind,
                &Section {
                    prefix: fused.clone(),
                    out,
                    inn: geometry.n_embd,
                    row0,
                    total_out,
                },
            )?;
        }
    } else {
        for (kind, part, out) in [
            (0, "attn_q", geometry.q_out),
            (1, "attn_k", geometry.kv_out),
            (2, "attn_v", geometry.kv_out),
        ] {
            write_rows(
                sink,
                engine,
                layer,
                kind,
                &Section {
                    prefix: format!("blk.{layer}.{part}"),
                    out,
                    inn: geometry.n_embd,
                    row0: 0,
                    total_out: out,
                },
            )?;
        }
    }
    for (kind, part, out, inn) in [
        (3, "attn_output", geometry.n_embd, geometry.q_out),
        (4, "ffn_gate", geometry.n_ff, geometry.n_embd),
        (5, "ffn_up", geometry.n_ff, geometry.n_embd),
        (6, "ffn_down", geometry.n_embd, geometry.n_ff),
    ] {
        write_rows(
            sink,
            engine,
            layer,
            kind,
            &Section {
                prefix: format!("blk.{layer}.{part}"),
                out,
                inn,
                row0: 0,
                total_out: out,
            },
        )?;
    }
    Ok(())
}

fn finish(part: &str, out: &str, geometry: &Geometry) -> Result<(), Box<dyn Error>> {
    let pack = nq::open(part)?;
    if pack.layers != geometry.layers || pack.linears.len() != geometry.sections {
        return Err(format!(
            "wrote {} layers and {} sections, want {} and {}",
            pack.layers,
            pack.linears.len(),
            geometry.layers,
            geometry.sections
        )
        .into());
    }
    let bits: u64 = pack.linears.iter().map(PackedLinear::stored_bits).sum();
    let weights: u64 = pack.linears.iter().map(PackedLinear::weights).sum();
    drop(pack);
    std::fs::rename(part, out)?;
    let bytes = std::fs::metadata(out)?.len();
    #[allow(
        clippy::cast_precision_loss,
        reason = "the printed rate is a diagnostic; the exact bit count is above"
    )]
    let rate = bits as f64 / weights as f64;
    println!(
        "imported {} layers, {} sections, {bytes} bytes, {rate:.6} b/w",
        geometry.layers, geometry.sections
    );
    Ok(())
}

fn put_u32<W: Write>(w: &mut W, v: usize) -> io::Result<()> {
    let v = u32::try_from(v)
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "value past u32"))?;
    w.write_all(&v.to_le_bytes())
}

fn elements(engine: &Engine, name: &str) -> Result<usize, Box<dyn Error>> {
    let t = engine
        .table()
        .get(name)
        .ok_or_else(|| format!("missing tensor {name}"))?;
    Ok(usize::try_from(t.n_elements)?)
}

/// The exact payload of `name`, checked to `want` elements of `ggml_type`. Read with `pread`
/// rather than borrowed from the engine's mapping so a 2 GB model does not fault its nq payload
/// into the process's resident set; the page cache holds the read and remains reclaimable.
fn payload(
    engine: &Engine,
    name: &str,
    want: usize,
    ggml_type: u32,
) -> Result<Vec<u8>, Box<dyn Error>> {
    let t = engine
        .table()
        .get(name)
        .ok_or_else(|| format!("missing tensor {name}"))?;
    if t.ggml_type != ggml_type {
        return Err(format!("{name}: ggml type {}, want {ggml_type}", t.ggml_type).into());
    }
    let width: u64 = match t.ggml_type {
        26 => 4,
        30 | 1 => 2,
        other => return Err(format!("{name}: no width for ggml type {other}").into()),
    };
    let have = usize::try_from(t.n_elements)?;
    if have != want {
        return Err(format!("{name}: {have} elements, want {want}").into());
    }
    let bytes = t
        .n_elements
        .checked_mul(width)
        .ok_or_else(|| format!("{name}: byte length overflow"))?;
    Ok(engine.read_range(t.byte_range.start, bytes)?)
}

fn words(bytes: &[u8]) -> Vec<u32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| u32::from_le_bytes(*c))
        .collect()
}

fn halves(bytes: &[u8]) -> Vec<u16> {
    bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|c| u16::from_le_bytes(*c))
        .collect()
}

fn write_rows(
    sink: &mut impl Write,
    engine: &Engine,
    layer: usize,
    kind: usize,
    spec: &Section,
) -> Result<(), Box<dyn Error>> {
    let named = |suffix: &str| format!("{}.{suffix}", spec.prefix);
    let rank = elements(engine, &named("nq_scale_mid"))?;
    let u_words = rank.div_ceil(32);
    let v_words = spec.inn.div_ceil(32);
    let end = spec.row0.checked_add(spec.out).ok_or("row overflow")?;
    if end > spec.total_out {
        return Err(format!(
            "{}: rows {}..{end} leave {}",
            spec.prefix, spec.row0, spec.total_out
        )
        .into());
    }
    if engine.table().get(&named("nq_salient_scale")).is_some() {
        return Err(format!(
            "{}: nq_salient_scale is not folded by the importer",
            spec.prefix
        )
        .into());
    }
    let u = payload(engine, &named("nq_u"), spec.total_out * u_words, 26)?;
    let v = payload(engine, &named("nq_v"), rank * v_words, 26)?;
    let pre = payload(engine, &named("nq_scale_pre"), spec.inn, 30)?;
    let mid = payload(engine, &named("nq_scale_mid"), rank, 30)?;
    let post = payload(engine, &named("nq_scale_post"), spec.total_out, 30)?;
    let has_idx = engine.table().get(&named("nq_salient_idx")).is_some();
    let has_weight = engine.table().get(&named("nq_salient_weight")).is_some();
    if has_idx != has_weight {
        return Err(format!(
            "{}: nq_salient_idx and nq_salient_weight are a pair",
            spec.prefix
        )
        .into());
    }
    let (idx, sal, k) = if has_idx {
        let k = elements(engine, &named("nq_salient_idx"))?;
        (
            payload(engine, &named("nq_salient_idx"), k, 26)?,
            payload(engine, &named("nq_salient_weight"), spec.total_out * k, 1)?,
            k,
        )
    } else {
        (Vec::new(), Vec::new(), 0)
    };

    let u_row = u_words * 4;
    let sal_row = k * 2;
    let mut u_rows = words(&u[spec.row0 * u_row..(spec.row0 + spec.out) * u_row]);
    let mut post_rows = halves(&post[spec.row0 * 2..(spec.row0 + spec.out) * 2]);
    let mut sal_rows = halves(&sal[spec.row0 * sal_row..(spec.row0 + spec.out) * sal_row]);
    // The llama.cpp converter writes a Llama checkpoint's Q and K rows in its interleaved
    // head layout; this engine reads head-major rows. Every HF class the converter registers
    // with `undo_permute` writes `general.architecture = "llama"`; Qwen2 rows are not permuted.
    if engine.config.architecture == "llama" && (kind == 0 || kind == 1) {
        let head_dim = engine.config.head_dim;
        if head_dim == 0 || !spec.out.is_multiple_of(head_dim) {
            return Err(format!(
                "{}.{kind}: {} rows do not split into heads of {head_dim}",
                spec.prefix, spec.out
            )
            .into());
        }
        let heads = spec.out / head_dim;
        unpermute_rows(&mut u_rows, spec.out, u_words, heads)
            .map_err(|e| format!("{}.{kind}: {e}", spec.prefix))?;
        unpermute_rows(&mut post_rows, spec.out, 1, heads)
            .map_err(|e| format!("{}.{kind}: {e}", spec.prefix))?;
        unpermute_rows(&mut sal_rows, spec.out, k, heads)
            .map_err(|e| format!("{}.{kind}: {e}", spec.prefix))?;
    }
    let linear = PackedLinear {
        layer,
        kind,
        out: spec.out,
        inn: spec.inn,
        rank,
        u: Plane::Owned(u_rows),
        v: Plane::Owned(words(&v)),
        s_pre: Plane::Owned(halves(&pre)),
        s_mid: Plane::Owned(halves(&mid)),
        s_post: Plane::Owned(post_rows),
        salient_idx: Plane::Owned(words(&idx)),
        salient: Plane::Owned(sal_rows),
        res_layers: 0,
        shared: false,
        res: Plane::Owned(Vec::new()),
        s_res: Plane::Owned(Vec::new()),
    };
    write_section(sink, &linear)?;
    Ok(())
}

/// The inverse of `LlamaModel.permute`: the converter writes each head's Q/K rows as
/// `(2, rows/heads/2)`, swaps those axes and flattens. Pulling `(b, a)` back to `(a, b)` inside
/// each head restores the head-major rows this engine reads.
fn unpermute_rows<T: Copy>(
    rows: &mut [T],
    n_rows: usize,
    row_len: usize,
    heads: usize,
) -> Result<(), String> {
    if heads == 0 || !n_rows.is_multiple_of(heads) {
        return Err(format!("{n_rows} rows do not split into {heads} heads"));
    }
    let per_head = n_rows / heads;
    if !per_head.is_multiple_of(2) {
        return Err(format!("{per_head} rows per head is odd"));
    }
    let want = n_rows
        .checked_mul(row_len)
        .ok_or_else(|| format!("{n_rows} rows of {row_len} overflow"))?;
    if rows.len() != want {
        return Err(format!("{} elements, want {want}", rows.len()));
    }
    let half = per_head / 2;
    let old = rows.to_vec();
    for h in 0..heads {
        for a in 0..2 {
            for b in 0..half {
                let src = (h * per_head + b * 2 + a) * row_len;
                let dst = ((h * 2 + a) * half + b) * row_len;
                rows[dst..dst + row_len].copy_from_slice(&old[src..src + row_len]);
            }
        }
    }
    Ok(())
}

/// Append one version-2 section: the eight-word header and the stored planes. This is the byte
/// layout `nq::write` emits for a residual-free, unshared section; the importer's finished pack is
/// read back with `nq::open`, which checks every stride, scale length and salient index.
fn write_section<W: Write>(sink: &mut W, linear: &PackedLinear) -> io::Result<()> {
    if linear.res_layers != 0 || linear.shared || !linear.res.is_empty() || !linear.s_res.is_empty()
    {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "the importer writes version-2 sections only",
        ));
    }
    put_u32(sink, linear.layer)?;
    put_u32(sink, linear.kind)?;
    put_u32(sink, linear.out)?;
    put_u32(sink, linear.inn)?;
    put_u32(sink, linear.rank)?;
    put_u32(sink, linear.u_words())?;
    put_u32(sink, linear.v_words())?;
    put_u32(sink, linear.salient_idx.len())?;
    for &w in linear.u.iter() {
        sink.write_all(&w.to_le_bytes())?;
    }
    for &w in linear.v.iter() {
        sink.write_all(&w.to_le_bytes())?;
    }
    for &s in linear.s_pre.iter() {
        sink.write_all(&s.to_le_bytes())?;
    }
    for &s in linear.s_mid.iter() {
        sink.write_all(&s.to_le_bytes())?;
    }
    for &s in linear.s_post.iter() {
        sink.write_all(&s.to_le_bytes())?;
    }
    for &j in linear.salient_idx.iter() {
        sink.write_all(&j.to_le_bytes())?;
    }
    for &s in linear.salient.iter() {
        sink.write_all(&s.to_le_bytes())?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::unpermute_rows;

    /// The converter's forward order: `(heads, 2, per_head/2)` with the inner axes swapped.
    fn permute_rows<T: Copy>(rows: &mut [T], n_rows: usize, row_len: usize, heads: usize) {
        let per_head = n_rows / heads;
        let half = per_head / 2;
        let old = rows.to_vec();
        for h in 0..heads {
            for a in 0..2 {
                for b in 0..half {
                    let src = ((h * 2 + a) * half + b) * row_len;
                    let dst = (h * per_head + b * 2 + a) * row_len;
                    rows[dst..dst + row_len].copy_from_slice(&old[src..src + row_len]);
                }
            }
        }
    }

    #[test]
    fn the_llama_qk_row_order_is_restored() {
        // Two heads of eight: the converter writes [0, 4, 1, 5, 2, 6, 3, 7, 8, 12, 9, 13, 10,
        // 14, 11, 15]. At this head width the forward map is not the identity, so the test fails
        // if the inverse is replaced by the exporter's own permutation.
        let mut rows: Vec<u32> = (0..32).collect();
        let source = rows.clone();
        permute_rows(&mut rows, 16, 2, 2);
        assert_ne!(
            rows, source,
            "the converter order must differ from the source"
        );
        unpermute_rows(&mut rows, 16, 2, 2).unwrap();
        assert_eq!(rows, source);
    }

    #[test]
    fn an_odd_head_width_is_refused() {
        let mut rows = [0u32; 6];
        assert!(unpermute_rows(&mut rows, 6, 1, 2).is_err());
        assert!(unpermute_rows(&mut rows, 6, 1, 0).is_err());
        assert!(unpermute_rows(&mut rows[..5], 6, 1, 1).is_err());
    }
}
