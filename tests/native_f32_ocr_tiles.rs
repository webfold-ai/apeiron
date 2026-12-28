// Native actual Apeiron kernel regression, no OCR runtime dependency.
use apeiron::crt_complex::gemm_i8::{gemm_f32_nt, F32GemmPolicy, F32PackedA, F32PackedB};
fn inputs(m: usize, n: usize, k: usize) -> (Vec<f32>, Vec<f32>) {
    (
        (0..m * k)
            .map(|i| ((i * 137 % 251) as f32 - 125.) / 127.)
            .collect(),
        (0..n * k)
            .map(|i| ((i * 113 % 239) as f32 - 119.) / 121.)
            .collect(),
    )
}
#[test]
fn packed_shapes_and_partial_tiles() {
    for (m, n, k) in [
        (1, 17, 31),
        (3, 33, 17),
        (4, 131, 259),
        (24, 125, 253),
        (47, 130, 267),
        (103, 129, 521),
        (128, 257, 1024),
        (229, 257, 1017),
    ] {
        let (a, b) = inputs(m, n, k);
        let mut expected = vec![0.; m * n];
        let mut actual = expected.clone();
        gemm_f32_nt(&a, &b, &mut expected, m, n, k);
        let pa = F32PackedA::new(&a, m, k);
        assert_eq!(pa.rows(), a);
        let pb = F32PackedB::new(&b, n, k);
        pb.multiply(&a, &mut actual, m);
        assert!(
            actual
                .iter()
                .zip(&expected)
                .all(|(a, b)| a.to_bits() == b.to_bits()),
            "B {m}x{n}x{k}"
        );
        pb.multiply_packed_a(&pa, &mut actual);
        assert!(
            actual
                .iter()
                .zip(&expected)
                .all(|(a, b)| a.to_bits() == b.to_bits()),
            "AB {m}x{n}x{k}"
        );
        let policy = F32GemmPolicy {
            avx512: true,
            ..F32GemmPolicy::default()
        };
        pb.multiply_with_policy(&a, &mut actual, m, policy);
        assert!(
            actual
                .iter()
                .zip(&expected)
                .all(|(a, b)| a.to_bits() == b.to_bits()),
            "AVX512 B {m}x{n}x{k}"
        );
        pb.multiply_packed_a_with_policy(&pa, &mut actual, policy);
        assert!(
            actual
                .iter()
                .zip(&expected)
                .all(|(a, b)| a.to_bits() == b.to_bits()),
            "AVX512 AB {m}x{n}x{k}"
        );
        let kn = (0..n * k)
            .map(|i| b[(i % n) * k + i / n])
            .collect::<Vec<_>>();
        F32PackedB::from_kn(&kn, n, k).multiply(&a, &mut actual, m);
        assert!(
            actual
                .iter()
                .zip(&expected)
                .all(|(a, b)| (a - b).abs() < 0.0001),
            "KN {m}x{n}x{k}"
        );
    }
}
#[test]
fn scalar_fma_kblock_oracle() {
    // 24 rows and fixed pool width four avoid the original <=3-row dot fallback.
    let (m, n, k) = (24, 131, 521);
    let (a, b) = inputs(m, n, k);
    let pa = F32PackedA::new(&a, m, k);
    let pb = F32PackedB::new(&b, n, k);
    let mut actual = vec![0.; m * n];
    for policy in [
        F32GemmPolicy {
            threads: 1,
            avx512: false,
        },
        F32GemmPolicy {
            threads: 4,
            avx512: true,
        },
        F32GemmPolicy {
            threads: 0,
            avx512: true,
        },
    ] {
        pb.multiply_packed_a_with_policy(&pa, &mut actual, policy);
        #[cfg(target_arch = "x86_64")]
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            for i in 0..m {
                for j in 0..n {
                    let mut total = 0f32;
                    for k0 in (0..k).step_by(256) {
                        let mut sum = 0f32;
                        for h in k0..(k0 + 256).min(k) {
                            sum = a[i * k + h].mul_add(b[j * k + h], sum)
                        }
                        total = if k0 == 0 { sum } else { total + sum };
                    }
                    assert_eq!(actual[i * n + j].to_bits(), total.to_bits(), "{i},{j}");
                }
            }
        }
    }
}

#[test]
fn checked_extent_refuses_before_tile_fill() {
    assert!(
        std::panic::catch_unwind(|| F32PackedA::from_tiles(usize::MAX, 2, |_, _, _| panic!(
            "should not fill"
        )))
        .is_err()
    );
    assert!(std::panic::catch_unwind(|| F32PackedB::new(&[], usize::MAX, 2)).is_err());
    assert!(std::panic::catch_unwind(|| F32PackedB::from_kn(&[], usize::MAX, 2)).is_err());
}

#[test]
fn empty_extents_do_not_iterate_or_allocate_tiles() {
    assert!(
        F32PackedA::from_tiles(0, usize::MAX, |_, _, _| panic!("empty tile"))
            .rows()
            .is_empty()
    );
    assert!(
        F32PackedA::from_tiles(usize::MAX, 0, |_, _, _| panic!("empty tile"))
            .rows()
            .is_empty()
    );
    let pb = F32PackedB::new(&[], 4, 0);
    let pa = F32PackedA::new(&[], 3, 0);
    let mut z = vec![5.; 12];
    pb.multiply_packed_a(&pa, &mut z);
    assert_eq!(z, vec![0.; 12]);
    z.fill(8.);
    F32PackedB::from_kn(&[], 4, 0).multiply(&[], &mut z, 3);
    assert_eq!(z, vec![0.; 12]);
    let _ = F32PackedB::new(&[], 0, usize::MAX);
    let _ = F32PackedB::from_kn(&[], usize::MAX, 0);
}
