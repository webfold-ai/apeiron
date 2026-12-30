# The bound, named (RTX 3060, Orca item 749)

The PQ2 gemv reads the stored block once a weight and does one DP4A a code: the arithmetic
intensity the format fixes. The two ceilings below are measured on the same card, in the same run
as the gemv rows (`3060/occupancy-3060-b.txt`), and the binding one is named from them.

## The two ceilings

| ceiling | the probe | the reading |
|---|---|---|
| memory | a `uvec4` streaming read of the code array (no arithmetic in the loop) | [real ededc9fc0a8a] PQ2_0 weights / int8 activation chart / gguf rows; artifact `evidence/item749/3060/occupancy-3060-b.txt`: 218.6 GB/s on the head shape (spread 0.3 %); the smaller shapes read 81-134 GB/s, a grid too small to saturate |
| compute | `dp4a_roofline_module`: an `OpSUDot` loop, no memory | 2.691e12 OpSUDot/s = 21.5 TOPS int8 (a lower bound: unroll 64 is at least 93 % of the ceiling) |

The best dials move the stored block at 208-233 GB/s, the streaming read's band: the read is the
binding term. The compute probe's 2.691e12 OpSUDot/s is **13x** the 2.05e11 the best dial achieves,
so the arithmetic is not what limits the kernel: the gemv is a bandwidth kernel, and the only
levers that can move it are the ones that read the stored block better (wider code reads, fewer
index instructions, more work a byte, more waves in flight), not more arithmetic.

## Where the kernel stands against it

| shape (m × k) | default kernel, device | best dial | best | stored-block rate |
|---|---|---|---|---|
| attn_qkv 10240 × 5120 | 81.4 us (warm; the first reading, 1591 us, is the idle clock) | `l128 s2 UX` | 64.1 us | 217.4 GB/s |
| ffn_gate 17408 × 5120 | 111.1 us | `l128 s2 UX` | 105.5 us | 224.3 GB/s |
| ffn_down 5120 × 17408 | 243.6 us | `l128 s4 UX` | 107.0 us | 221.2 GB/s |
| ssm_out 5120 × 6144 | 87.5 us | `l128 s4 UX` | 40.1 us | 208.6 GB/s |
| attn_gate 6144 × 5120 | 74.6 us | `l128 s4` | 40.2 us | 207.9 GB/s |
| head 248320 × 5120 | 1456.0 us | `l128 r4 UX` | 1449.2 us | 233.0 GB/s |

The head is already in the read band in the default kernel (232 GB/s); the mid shapes are
2.0-2.3x under it and the winning dials take them to it. `attn_qkv`'s default first reading ran
before the GPU's clock ramped (277 MHz idle, 1897 MHz under load): its warm pair is the 81.4 us
last reading, and the best dial is 64.1 us, 1.27x.

The SM count the occupancy model would divide by is **not reported**: the driver advertises
`VK_NV_shader_sm_builtins` but returns `shaderSMCount = 0, shaderWarpsPerSM = 0`, chained either
way. The rows state the launch geometry, the driver's register and shared-memory statistics and
the measured rates instead, and no SKU figure is assumed.
