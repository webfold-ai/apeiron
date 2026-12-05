
/home/ubuntu/llama-src/build/bin/libggml-cpu.so:     file format elf64-x86-64


Disassembly of section .init:

Disassembly of section .plt:

Disassembly of section .plt.got:

Disassembly of section .plt.sec:

Disassembly of section .text:

00000000000cc640 <ggml_vec_dot_q8_0_q8_0>:
   cc640:	f3 0f 1e fa          	endbr64
   cc644:	85 ff                	test   %edi,%edi
   cc646:	44 8d 57 1f          	lea    0x1f(%rdi),%r10d
   cc64a:	49 89 f3             	mov    %rsi,%r11
   cc64d:	44 0f 49 d7          	cmovns %edi,%r10d
   cc651:	41 c1 fa 05          	sar    $0x5,%r10d
   cc655:	83 ff 1f             	cmp    $0x1f,%edi
   cc658:	0f 8e a2 00 00 00    	jle    cc700 <ggml_vec_dot_q8_0_q8_0+0xc0>
   cc65e:	48 8b 3d 63 38 03 00 	mov    0x33863(%rip),%rdi        # ffec8 <ggml_table_f32_f16@@Base-0x1798>
   cc665:	be 01 00 00 00       	mov    $0x1,%esi
   cc66a:	31 c0                	xor    %eax,%eax
   cc66c:	c5 e0 57 db          	vxorps %xmm3,%xmm3,%xmm3
   cc670:	c5 f9 6e e6          	vmovd  %esi,%xmm4
   cc674:	31 d2                	xor    %edx,%edx
   cc676:	c4 e2 7d 79 e4       	vpbroadcastw %xmm4,%ymm4
   cc67b:	0f 1f 44 00 00       	nopl   0x0(%rax,%rax,1)
   cc680:	44 0f b7 04 01       	movzwl (%rcx,%rax,1),%r8d
   cc685:	41 0f b7 34 01       	movzwl (%r9,%rax,1),%esi
   cc68a:	ff c2                	inc    %edx
   cc68c:	c5 fe 6f 6c 01 02    	vmovdqu 0x2(%rcx,%rax,1),%ymm5
   cc692:	c4 c1 7e 6f 74 01 02 	vmovdqu 0x2(%r9,%rax,1),%ymm6
   cc699:	48 83 c0 22          	add    $0x22,%rax
   cc69d:	c4 a1 7a 10 0c 87    	vmovss (%rdi,%r8,4),%xmm1
   cc6a3:	c5 f2 59 0c b7       	vmulss (%rdi,%rsi,4),%xmm1,%xmm1
   cc6a8:	c4 e2 55 08 c5       	vpsignb %ymm5,%ymm5,%ymm0
   cc6ad:	c4 e2 4d 08 d5       	vpsignb %ymm5,%ymm6,%ymm2
   cc6b2:	c4 e2 7d 04 c2       	vpmaddubsw %ymm2,%ymm0,%ymm0
   cc6b7:	c5 dd f5 c0          	vpmaddwd %ymm0,%ymm4,%ymm0
   cc6bb:	c5 fc 5b c0          	vcvtdq2ps %ymm0,%ymm0
   cc6bf:	c4 e2 7d 18 c9       	vbroadcastss %xmm1,%ymm1
   cc6c4:	c4 e2 75 b8 d8       	vfmadd231ps %ymm0,%ymm1,%ymm3
   cc6c9:	41 39 d2             	cmp    %edx,%r10d
   cc6cc:	7f b2                	jg     cc680 <ggml_vec_dot_q8_0_q8_0+0x40>
   cc6ce:	c4 e3 7d 19 d8 01    	vextractf128 $0x1,%ymm3,%xmm0
   cc6d4:	c5 f8 58 c3          	vaddps %xmm3,%xmm0,%xmm0
   cc6d8:	c5 f8 12 c8          	vmovhlps %xmm0,%xmm0,%xmm1
   cc6dc:	c5 f8 58 c1          	vaddps %xmm1,%xmm0,%xmm0
   cc6e0:	c5 fa 16 c8          	vmovshdup %xmm0,%xmm1
   cc6e4:	c5 fa 58 c1          	vaddss %xmm1,%xmm0,%xmm0
   cc6e8:	c4 c1 7a 11 03       	vmovss %xmm0,(%r11)
   cc6ed:	c5 f8 77             	vzeroupper
   cc6f0:	c3                   	ret
   cc6f1:	66 66 2e 0f 1f 84 00 	data16 cs nopw 0x0(%rax,%rax,1)
   cc6f8:	00 00 00 00 
   cc6fc:	0f 1f 40 00          	nopl   0x0(%rax)
   cc700:	c5 e0 57 db          	vxorps %xmm3,%xmm3,%xmm3
   cc704:	eb c8                	jmp    cc6ce <ggml_vec_dot_q8_0_q8_0+0x8e>

Disassembly of section .fini:
