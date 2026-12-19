
/home/ubuntu/llama-src/build/bin/libggml-cpu.so:     file format elf64-x86-64


Disassembly of section .init:

Disassembly of section .plt:

Disassembly of section .plt.got:

Disassembly of section .plt.sec:

Disassembly of section .text:

00000000000cdab0 <ggml_vec_dot_q6_K_q8_K>:
   cdab0:	f3 0f 1e fa          	endbr64
   cdab4:	55                   	push   %rbp
   cdab5:	49 89 f0             	mov    %rsi,%r8
   cdab8:	48 89 e5             	mov    %rsp,%rbp
   cdabb:	48 83 e4 e0          	and    $0xffffffffffffffe0,%rsp
   cdabf:	48 81 ec a0 00 00 00 	sub    $0xa0,%rsp
   cdac6:	64 48 8b 04 25 28 00 	mov    %fs:0x28,%rax
   cdacd:	00 00 
   cdacf:	48 89 84 24 98 00 00 	mov    %rax,0x98(%rsp)
   cdad6:	00 
   cdad7:	31 c0                	xor    %eax,%eax
   cdad9:	85 ff                	test   %edi,%edi
   cdadb:	8d 87 ff 00 00 00    	lea    0xff(%rdi),%eax
   cdae1:	0f 49 c7             	cmovns %edi,%eax
   cdae4:	c1 f8 08             	sar    $0x8,%eax
   cdae7:	81 ff ff 00 00 00    	cmp    $0xff,%edi
   cdaed:	0f 8e ef 02 00 00    	jle    cdde2 <ggml_vec_dot_q6_K_q8_K+0x332>
   cdaf3:	41 89 c2             	mov    %eax,%r10d
   cdaf6:	48 b8 03 03 03 03 03 	movabs $0x303030303030303,%rax
   cdafd:	03 03 03 
   cdb00:	48 8b 35 c1 23 03 00 	mov    0x323c1(%rip),%rsi        # ffec8 <ggml_table_f32_f16@@Base-0x1798>
   cdb07:	31 d2                	xor    %edx,%edx
   cdb09:	c4 61 f9 6e f8       	vmovq  %rax,%xmm15
   cdb0e:	48 b8 0c 0c 0c 0c 0c 	movabs $0xc0c0c0c0c0c0c0c,%rax
   cdb15:	0c 0c 0c 
   cdb18:	c4 41 08 57 f6       	vxorps %xmm14,%xmm14,%xmm14
   cdb1d:	c4 c2 7d 59 e7       	vpbroadcastq %xmm15,%ymm4
   cdb22:	c5 fd 7f 64 24 40    	vmovdqa %ymm4,0x40(%rsp)
   cdb28:	c4 e1 f9 6e e0       	vmovq  %rax,%xmm4
   cdb2d:	48 b8 c0 c0 c0 c0 c0 	movabs $0xc0c0c0c0c0c0c0c0,%rax
   cdb34:	c0 c0 c0 
   cdb37:	c4 e2 7d 59 e4       	vpbroadcastq %xmm4,%ymm4
   cdb3c:	c5 fd 7f 64 24 20    	vmovdqa %ymm4,0x20(%rsp)
   cdb42:	c4 e1 f9 6e e0       	vmovq  %rax,%xmm4
   cdb47:	48 b8 0f 0f 0f 0f 0f 	movabs $0xf0f0f0f0f0f0f0f,%rax
   cdb4e:	0f 0f 0f 
   cdb51:	c4 e2 7d 59 e4       	vpbroadcastq %xmm4,%ymm4
   cdb56:	c4 e1 f9 6e f0       	vmovq  %rax,%xmm6
   cdb5b:	48 b8 30 30 30 30 30 	movabs $0x3030303030303030,%rax
   cdb62:	30 30 30 
   cdb65:	c5 fd 7f 24 24       	vmovdqa %ymm4,(%rsp)
   cdb6a:	c4 e1 f9 6e e0       	vmovq  %rax,%xmm4
   cdb6f:	c4 e2 7d 59 f6       	vpbroadcastq %xmm6,%ymm6
   cdb74:	c4 e2 7d 59 e4       	vpbroadcastq %xmm4,%ymm4
   cdb79:	c5 fd 7f 64 24 60    	vmovdqa %ymm4,0x60(%rsp)
   cdb7f:	90                   	nop
   cdb80:	c5 7d 6f 6c 24 40    	vmovdqa 0x40(%rsp),%ymm13
   cdb86:	ff c2                	inc    %edx
   cdb88:	48 81 c1 d2 00 00 00 	add    $0xd2,%rcx
   cdb8f:	c5 95 db 69 ae       	vpand  -0x52(%rcx),%ymm13,%ymm5
   cdb94:	c5 4d db 91 2e ff ff 	vpand  -0xd2(%rcx),%ymm6,%ymm10
   cdb9b:	ff 
   cdb9c:	c5 7d 6f 5c 24 20    	vmovdqa 0x20(%rsp),%ymm11
   cdba2:	c5 7d 6f 24 24       	vmovdqa (%rsp),%ymm12
   cdba7:	c5 a5 db 51 ae       	vpand  -0x52(%rcx),%ymm11,%ymm2
   cdbac:	c5 fe 6f b9 2e ff ff 	vmovdqu -0xd2(%rcx),%ymm7
   cdbb3:	ff 
   cdbb4:	c5 fe 6f 99 4e ff ff 	vmovdqu -0xb2(%rcx),%ymm3
   cdbbb:	ff 
   cdbbc:	c5 9d db 41 ae       	vpand  -0x52(%rcx),%ymm12,%ymm0
   cdbc1:	0f b7 41 fe          	movzwl -0x2(%rcx),%eax
   cdbc5:	c5 fa 6f 49 ee       	vmovdqu -0x12(%rcx),%xmm1
   cdbca:	c5 d5 71 f5 04       	vpsllw $0x4,%ymm5,%ymm5
   cdbcf:	c5 2d eb d5          	vpor   %ymm5,%ymm10,%ymm10
   cdbd3:	c5 cd db a9 4e ff ff 	vpand  -0xb2(%rcx),%ymm6,%ymm5
   cdbda:	ff 
   cdbdb:	c5 7a 10 3c 86       	vmovss (%rsi,%rax,4),%xmm15
   cdbe0:	c4 41 02 59 39       	vmulss (%r9),%xmm15,%xmm15
   cdbe5:	c4 42 2d 04 51 04    	vpmaddubsw 0x4(%r9),%ymm10,%ymm10
   cdbeb:	c5 ed 71 f2 02       	vpsllw $0x2,%ymm2,%ymm2
   cdbf0:	c5 c5 71 d7 04       	vpsrlw $0x4,%ymm7,%ymm7
   cdbf5:	c5 c5 db fe          	vpand  %ymm6,%ymm7,%ymm7
   cdbf9:	c5 e5 71 d3 04       	vpsrlw $0x4,%ymm3,%ymm3
   cdbfe:	c5 e5 db de          	vpand  %ymm6,%ymm3,%ymm3
   cdc02:	c5 fd 71 d0 02       	vpsrlw $0x2,%ymm0,%ymm0
   cdc07:	c5 e5 eb d8          	vpor   %ymm0,%ymm3,%ymm3
   cdc0b:	c4 c2 65 04 59 64    	vpmaddubsw 0x64(%r9),%ymm3,%ymm3
   cdc11:	c4 62 71 00 0d 36 5a 	vpshufb 0x15a36(%rip),%xmm1,%xmm9        # e3650 <__func__.1+0x8e0>
   cdc18:	01 00 
   cdc1a:	c4 62 71 00 05 5d 52 	vpshufb 0x1525d(%rip),%xmm1,%xmm8        # e2e80 <__func__.1+0x110>
   cdc21:	01 00 
   cdc23:	c4 42 7d 20 c9       	vpmovsxbw %xmm9,%ymm9
   cdc28:	c4 42 7d 20 c0       	vpmovsxbw %xmm8,%ymm8
   cdc2d:	c4 e2 7d 20 e1       	vpmovsxbw %xmm1,%ymm4
   cdc32:	c4 c1 5d f5 a1 04 01 	vpmaddwd 0x104(%r9),%ymm4,%ymm4
   cdc39:	00 00 
   cdc3b:	c4 e2 71 00 05 fc 59 	vpshufb 0x159fc(%rip),%xmm1,%xmm0        # e3640 <__func__.1+0x8d0>
   cdc42:	01 00 
   cdc44:	c4 e2 7d 20 c0       	vpmovsxbw %xmm0,%ymm0
   cdc49:	c5 d5 eb ea          	vpor   %ymm2,%ymm5,%ymm5
   cdc4d:	c5 fd 6f 54 24 60    	vmovdqa 0x60(%rsp),%ymm2
   cdc53:	c4 c2 55 04 69 24    	vpmaddubsw 0x24(%r9),%ymm5,%ymm5
   cdc59:	c5 ed db 51 ae       	vpand  -0x52(%rcx),%ymm2,%ymm2
   cdc5e:	c4 c1 7d f5 c2       	vpmaddwd %ymm10,%ymm0,%ymm0
   cdc63:	c5 7a 11 bc 24 94 00 	vmovss %xmm15,0x94(%rsp)
   cdc6a:	00 00 
   cdc6c:	c4 42 7d 18 ff       	vbroadcastss %xmm15,%ymm15
   cdc71:	c5 dd 72 f4 05       	vpslld $0x5,%ymm4,%ymm4
   cdc76:	c5 35 f5 cd          	vpmaddwd %ymm5,%ymm9,%ymm9
   cdc7a:	c5 ed eb d7          	vpor   %ymm7,%ymm2,%ymm2
   cdc7e:	c4 c2 6d 04 51 44    	vpmaddubsw 0x44(%r9),%ymm2,%ymm2
   cdc84:	c4 e2 71 00 3d 03 52 	vpshufb 0x15203(%rip),%xmm1,%xmm7        # e2e90 <__func__.1+0x120>
   cdc8b:	01 00 
   cdc8d:	c4 c1 7d fe c1       	vpaddd %ymm9,%ymm0,%ymm0
   cdc92:	c4 e2 7d 20 ff       	vpmovsxbw %xmm7,%ymm7
   cdc97:	c5 c5 f5 fb          	vpmaddwd %ymm3,%ymm7,%ymm7
   cdc9b:	c5 95 db 59 ce       	vpand  -0x32(%rcx),%ymm13,%ymm3
   cdca0:	c5 3d f5 c2          	vpmaddwd %ymm2,%ymm8,%ymm8
   cdca4:	c5 a5 db 51 ce       	vpand  -0x32(%rcx),%ymm11,%ymm2
   cdca9:	c5 fe 6f a9 6e ff ff 	vmovdqu -0x92(%rcx),%ymm5
   cdcb0:	ff 
   cdcb1:	c4 62 71 00 2d e6 51 	vpshufb 0x151e6(%rip),%xmm1,%xmm13        # e2ea0 <__func__.1+0x130>
   cdcb8:	01 00 
   cdcba:	c5 1d db 59 ce       	vpand  -0x32(%rcx),%ymm12,%ymm11
   cdcbf:	c4 42 7d 20 ed       	vpmovsxbw %xmm13,%ymm13
   cdcc4:	c4 c1 7d fe c0       	vpaddd %ymm8,%ymm0,%ymm0
   cdcc9:	c5 e5 71 f3 04       	vpsllw $0x4,%ymm3,%ymm3
   cdcce:	c5 fd fe c7          	vpaddd %ymm7,%ymm0,%ymm0
   cdcd2:	c5 9d 71 d5 04       	vpsrlw $0x4,%ymm5,%ymm12
   cdcd7:	c5 fe 6f 69 8e       	vmovdqu -0x72(%rcx),%ymm5
   cdcdc:	c5 ed 71 f2 02       	vpsllw $0x2,%ymm2,%ymm2
   cdce1:	c5 1d db e6          	vpand  %ymm6,%ymm12,%ymm12
   cdce5:	c4 c1 25 71 d3 02    	vpsrlw $0x2,%ymm11,%ymm11
   cdceb:	c5 ad 71 d5 04       	vpsrlw $0x4,%ymm5,%ymm10
   cdcf0:	c5 cd db a9 6e ff ff 	vpand  -0x92(%rcx),%ymm6,%ymm5
   cdcf7:	ff 
   cdcf8:	c5 2d db d6          	vpand  %ymm6,%ymm10,%ymm10
   cdcfc:	c4 41 2d eb d3       	vpor   %ymm11,%ymm10,%ymm10
   cdd01:	c4 42 2d 04 91 e4 00 	vpmaddubsw 0xe4(%r9),%ymm10,%ymm10
   cdd08:	00 00 
   cdd0a:	c4 62 71 00 1d ad 51 	vpshufb 0x151ad(%rip),%xmm1,%xmm11        # e2ec0 <__func__.1+0x150>
   cdd11:	01 00 
   cdd13:	c4 42 7d 20 db       	vpmovsxbw %xmm11,%ymm11
   cdd18:	c5 d5 eb eb          	vpor   %ymm3,%ymm5,%ymm5
   cdd1c:	c5 cd db 59 8e       	vpand  -0x72(%rcx),%ymm6,%ymm3
   cdd21:	c4 c2 55 04 a9 84 00 	vpmaddubsw 0x84(%r9),%ymm5,%ymm5
   cdd28:	00 00 
   cdd2a:	c5 e5 eb da          	vpor   %ymm2,%ymm3,%ymm3
   cdd2e:	c5 fd 6f 54 24 60    	vmovdqa 0x60(%rsp),%ymm2
   cdd34:	c4 c2 65 04 99 a4 00 	vpmaddubsw 0xa4(%r9),%ymm3,%ymm3
   cdd3b:	00 00 
   cdd3d:	c5 95 f5 ed          	vpmaddwd %ymm5,%ymm13,%ymm5
   cdd41:	c5 ed db 51 ce       	vpand  -0x32(%rcx),%ymm2,%ymm2
   cdd46:	c5 fd fe c5          	vpaddd %ymm5,%ymm0,%ymm0
   cdd4a:	c4 c1 6d eb d4       	vpor   %ymm12,%ymm2,%ymm2
   cdd4f:	c4 c2 6d 04 91 c4 00 	vpmaddubsw 0xc4(%r9),%ymm2,%ymm2
   cdd56:	00 00 
   cdd58:	c4 62 71 00 25 4f 51 	vpshufb 0x1514f(%rip),%xmm1,%xmm12        # e2eb0 <__func__.1+0x140>
   cdd5f:	01 00 
   cdd61:	c4 e2 71 00 0d 66 51 	vpshufb 0x15166(%rip),%xmm1,%xmm1        # e2ed0 <__func__.1+0x160>
   cdd68:	01 00 
   cdd6a:	c4 42 7d 20 e4       	vpmovsxbw %xmm12,%ymm12
   cdd6f:	c4 e2 7d 20 c9       	vpmovsxbw %xmm1,%ymm1
   cdd74:	49 81 c1 24 01 00 00 	add    $0x124,%r9
   cdd7b:	c5 9d f5 db          	vpmaddwd %ymm3,%ymm12,%ymm3
   cdd7f:	c4 c1 75 f5 ca       	vpmaddwd %ymm10,%ymm1,%ymm1
   cdd84:	c5 fd fe c3          	vpaddd %ymm3,%ymm0,%ymm0
   cdd88:	c5 a5 f5 d2          	vpmaddwd %ymm2,%ymm11,%ymm2
   cdd8c:	c5 fd fe c2          	vpaddd %ymm2,%ymm0,%ymm0
   cdd90:	c5 fd fe c1          	vpaddd %ymm1,%ymm0,%ymm0
   cdd94:	c5 fd fa c4          	vpsubd %ymm4,%ymm0,%ymm0
   cdd98:	c5 fc 5b c0          	vcvtdq2ps %ymm0,%ymm0
   cdd9c:	c4 62 05 b8 f0       	vfmadd231ps %ymm0,%ymm15,%ymm14
   cdda1:	41 39 d2             	cmp    %edx,%r10d
   cdda4:	0f 8f d6 fd ff ff    	jg     cdb80 <ggml_vec_dot_q6_K_q8_K+0xd0>
   cddaa:	c4 63 7d 19 f0 01    	vextractf128 $0x1,%ymm14,%xmm0
   cddb0:	c4 c1 78 58 c6       	vaddps %xmm14,%xmm0,%xmm0
   cddb5:	c5 f8 12 c8          	vmovhlps %xmm0,%xmm0,%xmm1
   cddb9:	c5 f8 58 c1          	vaddps %xmm1,%xmm0,%xmm0
   cddbd:	c5 fa 16 c8          	vmovshdup %xmm0,%xmm1
   cddc1:	c5 fa 58 c1          	vaddss %xmm1,%xmm0,%xmm0
   cddc5:	c4 c1 7a 11 00       	vmovss %xmm0,(%r8)
   cddca:	48 8b 84 24 98 00 00 	mov    0x98(%rsp),%rax
   cddd1:	00 
   cddd2:	64 48 2b 04 25 28 00 	sub    %fs:0x28,%rax
   cddd9:	00 00 
   cdddb:	75 0c                	jne    cdde9 <ggml_vec_dot_q6_K_q8_K+0x339>
   cdddd:	c5 f8 77             	vzeroupper
   cdde0:	c9                   	leave
   cdde1:	c3                   	ret
   cdde2:	c4 41 08 57 f6       	vxorps %xmm14,%xmm14,%xmm14
   cdde7:	eb c1                	jmp    cddaa <ggml_vec_dot_q6_K_q8_K+0x2fa>
   cdde9:	c5 f8 77             	vzeroupper
   cddec:	e8 0f 69 f4 ff       	call   14700 <__stack_chk_fail@plt>

Disassembly of section .fini:
