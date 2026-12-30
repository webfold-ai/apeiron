use apeiron::engine::Engine;
use apeiron::format::gguf::Gguf;
use apeiron::format::quant::{GGML_TYPE_Q4_K, GGML_TYPE_Q5_0, GGML_TYPE_Q6_K};
use apeiron::gpu::decode::{chart_bytes, segs};
use apeiron::gpu::nn::{gemv_actq_bytes_sc, gemv_coop_bytes_sc, gemv_norm_bytes_sc, ActQ};
use apeiron::gpu::simt::{gemv_dp4a_dyn_bytes_sc, Carrier};
use apeiron::gpu::vulkan::Vk;
use std::fs;

fn tname(t: u32) -> &'static str {
    match t {
        0 => "F32",
        1 => "F16",
        2 => "Q4_0",
        6 => "Q5_0",
        8 => "Q8_0",
        12 => "Q4_K",
        14 => "Q6_K",
        _ => "OTHER",
    }
}

fn pick_carrier(gguf: &Gguf, names: &[String], k: usize, plane_b_ok: bool) -> (Carrier, Vec<&'static str>) {
    let mut types = Vec::new();
    for nm in names {
        let t = gguf.header.tensor(nm).unwrap();
        types.push(tname(t.ggml_type));
    }
    let all_q4k = names.iter().all(|nm| {
        let t = gguf.header.tensor(nm).unwrap();
        t.ggml_type == GGML_TYPE_Q4_K && k % 256 == 0
    });
    if all_q4k {
        return (Carrier::Q4, types);
    }
    let all_q5_0 = names.iter().all(|nm| gguf.header.tensor(nm).unwrap().ggml_type == GGML_TYPE_Q5_0);
    if plane_b_ok && k % 32 == 0 && all_q5_0 {
        return (Carrier::Q5, types);
    }
    let all_q6_k = names.iter().all(|nm| gguf.header.tensor(nm).unwrap().ggml_type == GGML_TYPE_Q6_K);
    if plane_b_ok && k % 256 == 0 && all_q6_k {
        return (Carrier::Q6, types);
    }
    (Carrier::Q8, types)
}

fn main() {
    let vk = unsafe { Vk::load() }.expect("Vk::load");
    println!("vk.has_coopmat={} max_shared={}", vk.has_coopmat, vk.max_shared);
    let path = "/root/models/Qwen2.5-7B-Instruct-Q4_K_M.gguf";
    let gguf = Gguf::open(path).expect("gguf");
    let eng = Engine::open(path).expect("engine");
    let ec = &eng.config;
    let h = ec.n_embd as u32;
    let dff = ec.n_ff as u32;
    let qn = (ec.n_head * ec.head_dim) as u32;
    let kn = (ec.n_head_kv * ec.head_dim) as u32;
    let qkv_m = qn + 2 * kn;
    let vocab = ec.vocab_size as u32;
    println!("7B geom: n_layer={} h={h} dff={dff} qn={qn} kn={kn} qkv_m={qkv_m} vocab={vocab}", ec.n_layer);

    let mut tot_qkv = 0u64;
    let mut tot_o = 0u64;
    let mut tot_gu = 0u64;
    let mut tot_dn = 0u64;
    let mut gguf_layers = 0u64;
    for li in 0..ec.n_layer {
        let n = |s: &str| format!("blk.{li}.{s}");
        let groups = [
            ("qkv", vec![n("attn_q.weight"), n("attn_k.weight"), n("attn_v.weight")], qkv_m, h),
            ("o", vec![n("attn_output.weight")], h, qn),
            ("gu", vec![n("ffn_gate.weight"), n("ffn_up.weight")], 2 * dff, h),
            ("dn", vec![n("ffn_down.weight")], h, dff),
        ];
        let mut line = format!("layer {li:02}:");
        for (tag, names, m, k) in &groups {
            let (car, types) = pick_carrier(&gguf, names, *k as usize, vk.has_coopmat);
            let cb = chart_bytes(*m, *k, car);
            let s = segs(*m, *k / 32);
            let gb: u64 = names.iter().map(|nm| {
                let td = gguf.header.tensor(nm).unwrap();
                gguf.tensor_bytes(td).unwrap().len() as u64
            }).sum();
            gguf_layers += gb;
            match *tag {
                "qkv" => tot_qkv += cb,
                "o" => tot_o += cb,
                "gu" => tot_gu += cb,
                "dn" => tot_dn += cb,
                _ => {}
            }
            line.push_str(&format!(" {tag}={:?}(gguf={:?},segs={s},B={cb},raw={gb})", car, types));
        }
        println!("{line}");
    }
    let lm_td = gguf.header.tensor("output.weight").unwrap();
    let lm_raw = gguf.tensor_bytes(lm_td).unwrap().len() as u64;
    let lm_cb = chart_bytes(vocab, h, Carrier::Q8);
    let tot_all = tot_qkv + tot_o + tot_gu + tot_dn + lm_cb;
    println!("TOTAL CHART BYTES: qkv={tot_qkv} o={tot_o} gu={tot_gu} dn={tot_dn} lm_head={lm_cb} (raw={lm_raw}) sum={tot_all} gguf_layers+head={}", gguf_layers + lm_raw);

    // Emit SPIR-V modules to /tmp/spv/
    fs::create_dir_all("/tmp/spv").unwrap();
    fs::write("/tmp/spv/lm_head_row.spv", gemv_dp4a_dyn_bytes_sc(vocab, h, 128, segs(vocab, h / 32), Carrier::Q8, false)).unwrap();
    fs::write("/tmp/spv/lm_head_coop_r4_l64.spv", gemv_coop_bytes_sc(vocab, h, 64, 4, Carrier::Q8, 32, false)).unwrap();
    fs::write("/tmp/spv/lm_head_coop_r4_l128.spv", gemv_coop_bytes_sc(vocab, h, 128, 4, Carrier::Q8, 32, false)).unwrap();
    fs::write("/tmp/spv/lm_head_coop_r8_l256.spv", gemv_coop_bytes_sc(vocab, h, 256, 8, Carrier::Q8, 32, false)).unwrap();
    fs::write("/tmp/spv/gu_q4_norm.spv", gemv_norm_bytes_sc(2 * dff, h, 256, segs(2 * dff, h / 32), Carrier::Q4, 1e-6, Some(segs(h, qn / 32)), false)).unwrap();
    fs::write("/tmp/spv/dn_q4_actq.spv", gemv_actq_bytes_sc(h, dff, segs(h, dff / 32), Carrier::Q4, ActQ::SiluMul(dff), false)).unwrap();
    fs::write("/tmp/spv/dn_q6_actq.spv", gemv_actq_bytes_sc(h, dff, segs(h, dff / 32), Carrier::Q6, ActQ::SiluMul(dff), false)).unwrap();
    fs::write("/tmp/spv/qkv_q8_norm.spv", gemv_norm_bytes_sc(qkv_m, h, 256, segs(qkv_m, h / 32), Carrier::Q8, 1e-6, Some(segs(h, dff / 32)), false)).unwrap();
    fs::write("/tmp/spv/o_q4_actq.spv", gemv_actq_bytes_sc(h, qn, segs(h, qn / 32), Carrier::Q4, ActQ::FlashCombine(128, 7), false)).unwrap();
    println!("SPV_EMIT_OK");
}
