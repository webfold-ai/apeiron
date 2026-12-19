
/home/ubuntu/llama-src/build/bin/libggml-cpu.so:     file format elf64-x86-64


Disassembly of section .init:

Disassembly of section .plt:

Disassembly of section .plt.got:

Disassembly of section .plt.sec:

Disassembly of section .text:

00000000000d5db0 <ggml_gemv_q4_K_8x8_q8_K>:
   d5db0:	f3 0f 1e fa          	endbr64
   d5db4:	55                   	push   %rbp
   d5db5:	48 89 e5             	mov    %rsp,%rbp
   d5db8:	41 57                	push   %r15
   d5dba:	41 56                	push   %r14
   d5dbc:	41 55                	push   %r13
   d5dbe:	41 54                	push   %r12
   d5dc0:	53                   	push   %rbx
   d5dc1:	4d 63 f1             	movslq %r9d,%r14
   d5dc4:	48 83 e4 e0          	and    $0xffffffffffffffe0,%rsp
   d5dc8:	48 81 ec e0 02 00 00 	sub    $0x2e0,%rsp
   d5dcf:	48 89 74 24 18       	mov    %rsi,0x18(%rsp)
   d5dd4:	8b 75 10             	mov    0x10(%rbp),%esi
   d5dd7:	64 48 8b 04 25 28 00 	mov    %fs:0x28,%rax
   d5dde:	00 00 
   d5de0:	48 89 84 24 d8 02 00 	mov    %rax,0x2d8(%rsp)
   d5de7:	00 
   d5de8:	31 c0                	xor    %eax,%eax
   d5dea:	85 ff                	test   %edi,%edi
   d5dec:	8d 87 ff 00 00 00    	lea    0xff(%rdi),%eax
   d5df2:	0f 49 c7             	cmovns %edi,%eax
   d5df5:	c1 f8 08             	sar    $0x8,%eax
   d5df8:	4d 85 f6             	test   %r14,%r14
   d5dfb:	0f 8e ea 06 00 00    	jle    d64eb <ggml_gemv_q4_K_8x8_q8_K+0x73b>
   d5e01:	85 f6                	test   %esi,%esi
   d5e03:	48 63 d8             	movslq %eax,%rbx
   d5e06:	8d 46 07             	lea    0x7(%rsi),%eax
   d5e09:	0f 49 c6             	cmovns %esi,%eax
   d5e0c:	c1 f8 03             	sar    $0x3,%eax
   d5e0f:	4c 63 c8             	movslq %eax,%r9
   d5e12:	83 fe 07             	cmp    $0x7,%esi
   d5e15:	0f 8e d0 06 00 00    	jle    d64eb <ggml_gemv_q4_K_8x8_q8_K+0x73b>
   d5e1b:	4c 89 c2             	mov    %r8,%rdx
   d5e1e:	48 8d 04 db          	lea    (%rbx,%rbx,8),%rax
   d5e22:	48 83 e9 80          	sub    $0xffffffffffffff80,%rcx
   d5e26:	45 31 c0             	xor    %r8d,%r8d
   d5e29:	4c 8d 7a 04          	lea    0x4(%rdx),%r15
   d5e2d:	48 ba 0f 0f 0f 0f 0f 	movabs $0xf0f0f0f0f0f0f0f,%rdx
   d5e34:	0f 0f 0f 
   d5e37:	48 c1 e0 07          	shl    $0x7,%rax
   d5e3b:	45 31 ed             	xor    %r13d,%r13d
   d5e3e:	c4 e1 f9 6e ea       	vmovq  %rdx,%xmm5
   d5e43:	49 89 c2             	mov    %rax,%r10
   d5e46:	48 89 4c 24 10       	mov    %rcx,0x10(%rsp)
   d5e4b:	31 c0                	xor    %eax,%eax
   d5e4d:	c4 62 7d 59 ed       	vpbroadcastq %xmm5,%ymm13
   d5e52:	48 89 5c 24 70       	mov    %rbx,0x70(%rsp)
   d5e57:	4c 89 4c 24 50       	mov    %r9,0x50(%rsp)
   d5e5c:	89 7c 24 4c          	mov    %edi,0x4c(%rsp)
   d5e60:	4c 89 7c 24 08       	mov    %r15,0x8(%rsp)
   d5e65:	48 8b 4c 24 18       	mov    0x18(%rsp),%rcx
   d5e6a:	49 69 f0 24 01 00 00 	imul   $0x124,%r8,%rsi
   d5e71:	4c 89 6c 24 38       	mov    %r13,0x38(%rsp)
   d5e76:	4c 89 74 24 30       	mov    %r14,0x30(%rsp)
   d5e7b:	48 89 44 24 28       	mov    %rax,0x28(%rsp)
   d5e80:	4c 89 44 24 20       	mov    %r8,0x20(%rsp)
   d5e85:	48 8b 7c 24 08       	mov    0x8(%rsp),%rdi
   d5e8a:	48 8d 14 81          	lea    (%rcx,%rax,4),%rdx
   d5e8e:	48 8b 4c 24 10       	mov    0x10(%rsp),%rcx
   d5e93:	48 01 f7             	add    %rsi,%rdi
   d5e96:	31 f6                	xor    %esi,%esi
   d5e98:	48 89 7c 24 40       	mov    %rdi,0x40(%rsp)
   d5e9d:	48 89 f7             	mov    %rsi,%rdi
   d5ea0:	81 7c 24 4c ff 00 00 	cmpl   $0xff,0x4c(%rsp)
   d5ea7:	00 
   d5ea8:	0f 8e 5f 06 00 00    	jle    d650d <ggml_gemv_q4_K_8x8_q8_K+0x75d>
   d5eae:	4c 8b 4c 24 40       	mov    0x40(%rsp),%r9
   d5eb3:	c5 c8 57 f6          	vxorps %xmm6,%xmm6,%xmm6
   d5eb7:	4c 8d b9 00 04 00 00 	lea    0x400(%rcx),%r15
   d5ebe:	49 89 ce             	mov    %rcx,%r14
   d5ec1:	48 89 4c 24 58       	mov    %rcx,0x58(%rsp)
   d5ec6:	31 f6                	xor    %esi,%esi
   d5ec8:	c5 fc 28 ee          	vmovaps %ymm6,%ymm5
   d5ecc:	4c 8d ac 24 b0 02 00 	lea    0x2b0(%rsp),%r13
   d5ed3:	00 
   d5ed4:	4c 8d a4 24 c0 02 00 	lea    0x2c0(%rsp),%r12
   d5edb:	00 
   d5edc:	48 89 7c 24 68       	mov    %rdi,0x68(%rsp)
   d5ee1:	48 89 54 24 60       	mov    %rdx,0x60(%rsp)
   d5ee6:	4c 89 d1             	mov    %r10,%rcx
   d5ee9:	0f 1f 80 00 00 00 00 	nopl   0x0(%rax)
   d5ef0:	4d 8d 5e a0          	lea    -0x60(%r14),%r11
   d5ef4:	4c 89 f0             	mov    %r14,%rax
   d5ef7:	4c 89 74 24 78       	mov    %r14,0x78(%rsp)
   d5efc:	4d 89 ca             	mov    %r9,%r10
   d5eff:	c4 c1 7a 6f 66 80    	vmovdqu -0x80(%r14),%xmm4
   d5f05:	4c 89 8c 24 a8 02 00 	mov    %r9,0x2a8(%rsp)
   d5f0c:	00 
   d5f0d:	48 89 b4 24 a0 02 00 	mov    %rsi,0x2a0(%rsp)
   d5f14:	00 
   d5f15:	c5 fc 29 b4 24 a0 00 	vmovaps %ymm6,0xa0(%rsp)
   d5f1c:	00 00 
   d5f1e:	c5 fc 29 ac 24 80 00 	vmovaps %ymm5,0x80(%rsp)
   d5f25:	00 00 
   d5f27:	c4 c1 7e 6f b9 00 01 	vmovdqu 0x100(%r9),%ymm7
   d5f2e:	00 00 
   d5f30:	c4 c2 7d 18 51 fc    	vbroadcastss -0x4(%r9),%ymm2
   d5f36:	c4 e2 59 00 05 a1 cf 	vpshufb 0xcfa1(%rip),%xmm4,%xmm0        # e2ee0 <__func__.1+0x170>
   d5f3d:	00 00 
   d5f3f:	c4 c2 7d 13 66 90    	vcvtph2ps -0x70(%r14),%ymm4
   d5f45:	49 89 ce             	mov    %rcx,%r14
   d5f48:	c4 e2 7d 13 d8       	vcvtph2ps %xmm0,%ymm3
   d5f4d:	c4 c1 7a 6f 81 00 01 	vmovdqu 0x100(%r9),%xmm0
   d5f54:	00 00 
   d5f56:	c4 e3 7d 39 f9 01    	vextracti128 $0x1,%ymm7,%xmm1
   d5f5c:	c5 c1 ef ff          	vpxor  %xmm7,%xmm7,%xmm7
   d5f60:	c5 fd 7f bc 24 80 02 	vmovdqa %ymm7,0x280(%rsp)
   d5f67:	00 00 
   d5f69:	c5 fd 7f bc 24 60 02 	vmovdqa %ymm7,0x260(%rsp)
   d5f70:	00 00 
   d5f72:	c5 fc 29 94 24 00 01 	vmovaps %ymm2,0x100(%rsp)
   d5f79:	00 00 
   d5f7b:	c5 fc 29 9c 24 e0 00 	vmovaps %ymm3,0xe0(%rsp)
   d5f82:	00 00 
   d5f84:	c4 e2 79 01 c1       	vphaddw %xmm1,%xmm0,%xmm0
   d5f89:	c4 63 7d 46 f8 00    	vperm2i128 $0x0,%ymm0,%ymm0,%ymm15
   d5f8f:	c5 fc 29 a4 24 c0 00 	vmovaps %ymm4,0xc0(%rsp)
   d5f96:	00 00 
   d5f98:	49 8b 13             	mov    (%r11),%rdx
   d5f9b:	48 05 00 01 00 00    	add    $0x100,%rax
   d5fa1:	49 83 c3 18          	add    $0x18,%r11
   d5fa5:	49 83 c2 40          	add    $0x40,%r10
   d5fa9:	4d 8b 43 f4          	mov    -0xc(%r11),%r8
   d5fad:	c5 fe 6f 40 c0       	vmovdqu -0x40(%rax),%ymm0
   d5fb2:	45 8b 4b f0          	mov    -0x10(%r11),%r9d
   d5fb6:	c5 fe 6f 48 e0       	vmovdqu -0x20(%rax),%ymm1
   d5fbb:	c5 fe 6f b0 20 ff ff 	vmovdqu -0xe0(%rax),%ymm6
   d5fc2:	ff 
   d5fc3:	c5 fe 6f 98 60 ff ff 	vmovdqu -0xa0(%rax),%ymm3
   d5fca:	ff 
   d5fcb:	48 89 d3             	mov    %rdx,%rbx
   d5fce:	89 d6                	mov    %edx,%esi
   d5fd0:	49 89 55 00          	mov    %rdx,0x0(%r13)
   d5fd4:	c5 fe 6f 50 a0       	vmovdqu -0x60(%rax),%ymm2
   d5fd9:	48 c1 eb 20          	shr    $0x20,%rbx
   d5fdd:	44 89 c2             	mov    %r8d,%edx
   d5fe0:	4d 89 04 24          	mov    %r8,(%r12)
   d5fe4:	c5 fe 6f a8 00 ff ff 	vmovdqu -0x100(%rax),%ymm5
   d5feb:	ff 
   d5fec:	89 df                	mov    %ebx,%edi
   d5fee:	4c 89 c3             	mov    %r8,%rbx
   d5ff1:	45 8b 43 fc          	mov    -0x4(%r11),%r8d
   d5ff5:	45 89 4d 08          	mov    %r9d,0x8(%r13)
   d5ff9:	48 c1 eb 20          	shr    $0x20,%rbx
   d5ffd:	89 d9                	mov    %ebx,%ecx
   d5fff:	89 f3                	mov    %esi,%ebx
   d6001:	c1 ee 02             	shr    $0x2,%esi
   d6004:	81 e3 3f 3f 3f 3f    	and    $0x3f3f3f3f,%ebx
   d600a:	c5 fd 71 d0 04       	vpsrlw $0x4,%ymm0,%ymm0
   d600f:	c5 fd 7f 84 24 80 01 	vmovdqa %ymm0,0x180(%rsp)
   d6016:	00 00 
   d6018:	81 e6 30 30 30 30    	and    $0x30303030,%esi
   d601e:	c5 f9 6e c3          	vmovd  %ebx,%xmm0
   d6022:	44 89 cb             	mov    %r9d,%ebx
   d6025:	41 c1 e9 04          	shr    $0x4,%r9d
   d6029:	c5 f5 71 d1 04       	vpsrlw $0x4,%ymm1,%ymm1
   d602e:	81 e3 0f 0f 0f 0f    	and    $0xf0f0f0f,%ebx
   d6034:	41 81 e1 0f 0f 0f 0f 	and    $0xf0f0f0f,%r9d
   d603b:	c5 fd 7f 8c 24 60 01 	vmovdqa %ymm1,0x160(%rsp)
   d6042:	00 00 
   d6044:	c5 dd 71 d6 04       	vpsrlw $0x4,%ymm6,%ymm4
   d6049:	09 de                	or     %ebx,%esi
   d604b:	89 fb                	mov    %edi,%ebx
   d604d:	c1 ef 02             	shr    $0x2,%edi
   d6050:	c5 c5 71 d3 04       	vpsrlw $0x4,%ymm3,%ymm7
   d6055:	81 e3 3f 3f 3f 3f    	and    $0x3f3f3f3f,%ebx
   d605b:	81 e7 30 30 30 30    	and    $0x30303030,%edi
   d6061:	c4 e3 79 22 c6 01    	vpinsrd $0x1,%esi,%xmm0,%xmm0
   d6067:	44 89 c6             	mov    %r8d,%esi
   d606a:	44 09 cf             	or     %r9d,%edi
   d606d:	c5 79 6e f3          	vmovd  %ebx,%xmm14
   d6071:	81 e6 0f 0f 0f 0f    	and    $0xf0f0f0f,%esi
   d6077:	c5 fe 6f b0 40 ff ff 	vmovdqu -0xc0(%rax),%ymm6
   d607e:	ff 
   d607f:	c4 e3 09 22 cf 01    	vpinsrd $0x1,%edi,%xmm14,%xmm1
   d6085:	89 d7                	mov    %edx,%edi
   d6087:	c1 ea 02             	shr    $0x2,%edx
   d608a:	c5 fe 6f 58 80       	vmovdqu -0x80(%rax),%ymm3
   d608f:	81 e2 30 30 30 30    	and    $0x30303030,%edx
   d6095:	45 89 44 24 08       	mov    %r8d,0x8(%r12)
   d609a:	41 c1 e8 04          	shr    $0x4,%r8d
   d609e:	81 e7 3f 3f 3f 3f    	and    $0x3f3f3f3f,%edi
   d60a4:	09 f2                	or     %esi,%edx
   d60a6:	89 ce                	mov    %ecx,%esi
   d60a8:	c1 e9 02             	shr    $0x2,%ecx
   d60ab:	41 81 e0 0f 0f 0f 0f 	and    $0xf0f0f0f,%r8d
   d60b2:	81 e6 3f 3f 3f 3f    	and    $0x3f3f3f3f,%esi
   d60b8:	81 e1 30 30 30 30    	and    $0x30303030,%ecx
   d60be:	c5 f9 6c c1          	vpunpcklqdq %xmm1,%xmm0,%xmm0
   d60c2:	c5 f9 6e cf          	vmovd  %edi,%xmm1
   d60c6:	c5 79 6e f6          	vmovd  %esi,%xmm14
   d60ca:	44 09 c1             	or     %r8d,%ecx
   d60cd:	c5 ed 71 d2 04       	vpsrlw $0x4,%ymm2,%ymm2
   d60d2:	c4 e3 71 22 ca 01    	vpinsrd $0x1,%edx,%xmm1,%xmm1
   d60d8:	c5 fd 7f 94 24 a0 01 	vmovdqa %ymm2,0x1a0(%rsp)
   d60df:	00 00 
   d60e1:	c4 e3 09 22 d1 01    	vpinsrd $0x1,%ecx,%xmm14,%xmm2
   d60e7:	c4 62 79 00 25 40 ce 	vpshufb 0xce40(%rip),%xmm0,%xmm12        # e2f30 <__func__.1+0x1c0>
   d60ee:	00 00 
   d60f0:	c5 fd 7f a4 24 20 02 	vmovdqa %ymm4,0x220(%rsp)
   d60f7:	00 00 
   d60f9:	c5 f1 6c ca          	vpunpcklqdq %xmm2,%xmm1,%xmm1
   d60fd:	c5 f9 70 c0 4e       	vpshufd $0x4e,%xmm0,%xmm0
   d6102:	c5 fd 7f bc 24 e0 01 	vmovdqa %ymm7,0x1e0(%rsp)
   d6109:	00 00 
   d610b:	c5 d5 71 d5 04       	vpsrlw $0x4,%ymm5,%ymm5
   d6110:	c4 e2 71 00 15 17 ce 	vpshufb 0xce17(%rip),%xmm1,%xmm2        # e2f30 <__func__.1+0x1c0>
   d6117:	00 00 
   d6119:	c5 f9 70 c9 4e       	vpshufd $0x4e,%xmm1,%xmm1
   d611e:	c4 c1 7a 6f 7a d0    	vmovdqu -0x30(%r10),%xmm7
   d6124:	c5 fd 7f ac 24 40 02 	vmovdqa %ymm5,0x240(%rsp)
   d612b:	00 00 
   d612d:	c5 f9 60 c1          	vpunpcklbw %xmm1,%xmm0,%xmm0
   d6131:	c4 62 7d 30 f2       	vpmovzxbw %xmm2,%ymm14
   d6136:	c4 c1 7a 6f 4a c0    	vmovdqu -0x40(%r10),%xmm1
   d613c:	c5 cd 71 d6 04       	vpsrlw $0x4,%ymm6,%ymm6
   d6141:	c4 62 7d 30 d0       	vpmovzxbw %xmm0,%ymm10
   d6146:	c4 c1 7a 6f 6a f0    	vmovdqu -0x10(%r10),%xmm5
   d614c:	c5 fd 7f b4 24 00 02 	vmovdqa %ymm6,0x200(%rsp)
   d6153:	00 00 
   d6155:	c5 7d 7f b4 24 40 01 	vmovdqa %ymm14,0x140(%rsp)
   d615c:	00 00 
   d615e:	c5 7d 7f 94 24 20 01 	vmovdqa %ymm10,0x120(%rsp)
   d6165:	00 00 
   d6167:	c5 e5 71 d3 04       	vpsrlw $0x4,%ymm3,%ymm3
   d616c:	c5 fd 7f 9c 24 c0 01 	vmovdqa %ymm3,0x1c0(%rsp)
   d6173:	00 00 
   d6175:	c4 42 7d 30 e4       	vpmovzxbw %xmm12,%ymm12
   d617a:	c4 c1 7a 6f 72 e0    	vmovdqu -0x20(%r10),%xmm6
   d6180:	c5 95 db 90 20 ff ff 	vpand  -0xe0(%rax),%ymm13,%ymm2
   d6187:	ff 
   d6188:	c5 95 db a0 00 ff ff 	vpand  -0x100(%rax),%ymm13,%ymm4
   d618f:	ff 
   d6190:	c5 15 db 58 e0       	vpand  -0x20(%rax),%ymm13,%ymm11
   d6195:	c4 e3 45 46 ff 00    	vperm2i128 $0x0,%ymm7,%ymm7,%ymm7
   d619b:	c4 e3 75 46 c9 00    	vperm2i128 $0x0,%ymm1,%ymm1,%ymm1
   d61a1:	c5 7d 70 f7 aa       	vpshufd $0xaa,%ymm7,%ymm14
   d61a6:	c5 fd 70 d9 00       	vpshufd $0x0,%ymm1,%ymm3
   d61ab:	c5 7d 70 c1 aa       	vpshufd $0xaa,%ymm1,%ymm8
   d61b0:	c4 e3 55 46 ed 00    	vperm2i128 $0x0,%ymm5,%ymm5,%ymm5
   d61b6:	c5 fd 70 c2 b1       	vpshufd $0xb1,%ymm2,%ymm0
   d61bb:	c4 e3 4d 46 f6 00    	vperm2i128 $0x0,%ymm6,%ymm6,%ymm6
   d61c1:	c4 e3 5d 02 c0 aa    	vpblendd $0xaa,%ymm0,%ymm4,%ymm0
   d61c7:	c5 fd 70 e4 b1       	vpshufd $0xb1,%ymm4,%ymm4
   d61cc:	c4 e2 7d 04 c3       	vpmaddubsw %ymm3,%ymm0,%ymm0
   d61d1:	c4 e3 5d 02 e2 aa    	vpblendd $0xaa,%ymm2,%ymm4,%ymm4
   d61d7:	c5 fd 70 d9 55       	vpshufd $0x55,%ymm1,%ymm3
   d61dc:	c5 95 db 90 60 ff ff 	vpand  -0xa0(%rax),%ymm13,%ymm2
   d61e3:	ff 
   d61e4:	c4 e2 5d 04 e3       	vpmaddubsw %ymm3,%ymm4,%ymm4
   d61e9:	c5 95 db 98 40 ff ff 	vpand  -0xc0(%rax),%ymm13,%ymm3
   d61f0:	ff 
   d61f1:	c5 fd 70 c9 ff       	vpshufd $0xff,%ymm1,%ymm1
   d61f6:	c5 fd fd c4          	vpaddw %ymm4,%ymm0,%ymm0
   d61fa:	c5 95 db a4 24 40 02 	vpand  0x240(%rsp),%ymm13,%ymm4
   d6201:	00 00 
   d6203:	c5 7d 70 d2 b1       	vpshufd $0xb1,%ymm2,%ymm10
   d6208:	c4 43 65 02 d2 aa    	vpblendd $0xaa,%ymm10,%ymm3,%ymm10
   d620e:	c5 fd 70 db b1       	vpshufd $0xb1,%ymm3,%ymm3
   d6213:	c4 e3 65 02 da aa    	vpblendd $0xaa,%ymm2,%ymm3,%ymm3
   d6219:	c5 95 db 50 80       	vpand  -0x80(%rax),%ymm13,%ymm2
   d621e:	c4 42 2d 04 d0       	vpmaddubsw %ymm8,%ymm10,%ymm10
   d6223:	c5 7d 70 c7 00       	vpshufd $0x0,%ymm7,%ymm8
   d6228:	c4 e2 65 04 d9       	vpmaddubsw %ymm1,%ymm3,%ymm3
   d622d:	c5 95 db 48 a0       	vpand  -0x60(%rax),%ymm13,%ymm1
   d6232:	c4 c1 7d fd c2       	vpaddw %ymm10,%ymm0,%ymm0
   d6237:	c5 15 db 94 24 60 01 	vpand  0x160(%rsp),%ymm13,%ymm10
   d623e:	00 00 
   d6240:	c5 fd fd c3          	vpaddw %ymm3,%ymm0,%ymm0
   d6244:	c5 95 db 9c 24 20 02 	vpand  0x220(%rsp),%ymm13,%ymm3
   d624b:	00 00 
   d624d:	c5 7d 70 c9 b1       	vpshufd $0xb1,%ymm1,%ymm9
   d6252:	c4 43 6d 02 c9 aa    	vpblendd $0xaa,%ymm9,%ymm2,%ymm9
   d6258:	c5 fd 70 d2 b1       	vpshufd $0xb1,%ymm2,%ymm2
   d625d:	c4 e3 6d 02 d1 aa    	vpblendd $0xaa,%ymm1,%ymm2,%ymm2
   d6263:	c5 95 db 48 c0       	vpand  -0x40(%rax),%ymm13,%ymm1
   d6268:	c4 42 35 04 c8       	vpmaddubsw %ymm8,%ymm9,%ymm9
   d626d:	c5 7d 70 c7 55       	vpshufd $0x55,%ymm7,%ymm8
   d6272:	c4 c2 6d 04 d0       	vpmaddubsw %ymm8,%ymm2,%ymm2
   d6277:	c4 41 7d 70 c3 b1    	vpshufd $0xb1,%ymm11,%ymm8
   d627d:	c4 c1 7d fd c1       	vpaddw %ymm9,%ymm0,%ymm0
   d6282:	c5 15 db 8c 24 c0 01 	vpand  0x1c0(%rsp),%ymm13,%ymm9
   d6289:	00 00 
   d628b:	c5 fd 70 ff ff       	vpshufd $0xff,%ymm7,%ymm7
   d6290:	c5 fd fd c2          	vpaddw %ymm2,%ymm0,%ymm0
   d6294:	c5 fd 70 d6 00       	vpshufd $0x0,%ymm6,%ymm2
   d6299:	c4 43 75 02 c0 aa    	vpblendd $0xaa,%ymm8,%ymm1,%ymm8
   d629f:	c5 fd 70 c9 b1       	vpshufd $0xb1,%ymm1,%ymm1
   d62a4:	c4 c3 75 02 cb aa    	vpblendd $0xaa,%ymm11,%ymm1,%ymm1
   d62aa:	c4 42 3d 04 c6       	vpmaddubsw %ymm14,%ymm8,%ymm8
   d62af:	c5 15 db 9c 24 80 01 	vpand  0x180(%rsp),%ymm13,%ymm11
   d62b6:	00 00 
   d62b8:	c4 e2 75 04 cf       	vpmaddubsw %ymm7,%ymm1,%ymm1
   d62bd:	c5 95 db bc 24 e0 01 	vpand  0x1e0(%rsp),%ymm13,%ymm7
   d62c4:	00 00 
   d62c6:	c4 c1 7d fd c0       	vpaddw %ymm8,%ymm0,%ymm0
   d62cb:	c5 15 db 84 24 00 02 	vpand  0x200(%rsp),%ymm13,%ymm8
   d62d2:	00 00 
   d62d4:	c5 fd fd c1          	vpaddw %ymm1,%ymm0,%ymm0
   d62d8:	c5 fd 70 cb b1       	vpshufd $0xb1,%ymm3,%ymm1
   d62dd:	c4 e3 5d 02 c9 aa    	vpblendd $0xaa,%ymm1,%ymm4,%ymm1
   d62e3:	c5 fd 70 e4 b1       	vpshufd $0xb1,%ymm4,%ymm4
   d62e8:	c4 c1 7d f5 c4       	vpmaddwd %ymm12,%ymm0,%ymm0
   d62ed:	c4 e2 75 04 ca       	vpmaddubsw %ymm2,%ymm1,%ymm1
   d62f2:	c4 e3 5d 02 e3 aa    	vpblendd $0xaa,%ymm3,%ymm4,%ymm4
   d62f8:	c5 fd 70 d6 55       	vpshufd $0x55,%ymm6,%ymm2
   d62fd:	c4 e2 5d 04 e2       	vpmaddubsw %ymm2,%ymm4,%ymm4
   d6302:	c5 fd 70 de aa       	vpshufd $0xaa,%ymm6,%ymm3
   d6307:	c5 fd 70 f6 ff       	vpshufd $0xff,%ymm6,%ymm6
   d630c:	c5 f5 fd cc          	vpaddw %ymm4,%ymm1,%ymm1
   d6310:	c5 fd 70 d7 b1       	vpshufd $0xb1,%ymm7,%ymm2
   d6315:	c4 e3 3d 02 d2 aa    	vpblendd $0xaa,%ymm2,%ymm8,%ymm2
   d631b:	c4 41 7d 70 c0 b1    	vpshufd $0xb1,%ymm8,%ymm8
   d6321:	c4 63 3d 02 c7 aa    	vpblendd $0xaa,%ymm7,%ymm8,%ymm8
   d6327:	c5 95 db bc 24 a0 01 	vpand  0x1a0(%rsp),%ymm13,%ymm7
   d632e:	00 00 
   d6330:	c4 e2 6d 04 d3       	vpmaddubsw %ymm3,%ymm2,%ymm2
   d6335:	c4 62 3d 04 c6       	vpmaddubsw %ymm6,%ymm8,%ymm8
   d633a:	c5 fd 70 f5 00       	vpshufd $0x0,%ymm5,%ymm6
   d633f:	c5 f5 fd ca          	vpaddw %ymm2,%ymm1,%ymm1
   d6343:	c4 c1 75 fd c8       	vpaddw %ymm8,%ymm1,%ymm1
   d6348:	c5 fd 70 df b1       	vpshufd $0xb1,%ymm7,%ymm3
   d634d:	c4 e3 35 02 db aa    	vpblendd $0xaa,%ymm3,%ymm9,%ymm3
   d6353:	c4 41 7d 70 c9 b1    	vpshufd $0xb1,%ymm9,%ymm9
   d6359:	c4 e2 65 04 de       	vpmaddubsw %ymm6,%ymm3,%ymm3
   d635e:	c4 63 35 02 cf aa    	vpblendd $0xaa,%ymm7,%ymm9,%ymm9
   d6364:	c5 fd 70 f5 55       	vpshufd $0x55,%ymm5,%ymm6
   d6369:	c4 62 35 04 ce       	vpmaddubsw %ymm6,%ymm9,%ymm9
   d636e:	c4 c1 7d 70 f2 b1    	vpshufd $0xb1,%ymm10,%ymm6
   d6374:	c5 fd 70 fd aa       	vpshufd $0xaa,%ymm5,%ymm7
   d6379:	c5 f5 fd cb          	vpaddw %ymm3,%ymm1,%ymm1
   d637d:	c4 e3 25 02 f6 aa    	vpblendd $0xaa,%ymm6,%ymm11,%ymm6
   d6383:	c4 41 7d 70 db b1    	vpshufd $0xb1,%ymm11,%ymm11
   d6389:	c5 fd 70 ed ff       	vpshufd $0xff,%ymm5,%ymm5
   d638e:	c4 c1 75 fd c9       	vpaddw %ymm9,%ymm1,%ymm1
   d6393:	c4 e2 4d 04 f7       	vpmaddubsw %ymm7,%ymm6,%ymm6
   d6398:	c4 43 25 02 da aa    	vpblendd $0xaa,%ymm10,%ymm11,%ymm11
   d639e:	c4 c1 7d 70 ff 00    	vpshufd $0x0,%ymm15,%ymm7
   d63a4:	c5 c5 f5 bc 24 20 01 	vpmaddwd 0x120(%rsp),%ymm7,%ymm7
   d63ab:	00 00 
   d63ad:	c4 62 25 04 dd       	vpmaddubsw %ymm5,%ymm11,%ymm11
   d63b2:	c5 f5 fd ce          	vpaddw %ymm6,%ymm1,%ymm1
   d63b6:	c5 c5 fe bc 24 80 02 	vpaddd 0x280(%rsp),%ymm7,%ymm7
   d63bd:	00 00 
   d63bf:	c4 c1 05 73 df 04    	vpsrldq $0x4,%ymm15,%ymm15
   d63c5:	c4 c1 75 fd cb       	vpaddw %ymm11,%ymm1,%ymm1
   d63ca:	c5 f5 f5 8c 24 40 01 	vpmaddwd 0x140(%rsp),%ymm1,%ymm1
   d63d1:	00 00 
   d63d3:	c5 fd 7f bc 24 80 02 	vmovdqa %ymm7,0x280(%rsp)
   d63da:	00 00 
   d63dc:	c5 fd fe c1          	vpaddd %ymm1,%ymm0,%ymm0
   d63e0:	c5 fd fe 84 24 60 02 	vpaddd 0x260(%rsp),%ymm0,%ymm0
   d63e7:	00 00 
   d63e9:	c5 fd 7f 84 24 60 02 	vmovdqa %ymm0,0x260(%rsp)
   d63f0:	00 00 
   d63f2:	49 39 c7             	cmp    %rax,%r15
   d63f5:	0f 85 9d fb ff ff    	jne    d5f98 <ggml_gemv_q4_K_8x8_q8_K+0x1e8>
   d63fb:	c5 fc 28 94 24 00 01 	vmovaps 0x100(%rsp),%ymm2
   d6402:	00 00 
   d6404:	4c 89 f1             	mov    %r14,%rcx
   d6407:	c5 fc 5b c0          	vcvtdq2ps %ymm0,%ymm0
   d640b:	49 81 c7 80 04 00 00 	add    $0x480,%r15
   d6412:	c5 fc 28 9c 24 e0 00 	vmovaps 0xe0(%rsp),%ymm3
   d6419:	00 00 
   d641b:	c5 fc 28 a4 24 c0 00 	vmovaps 0xc0(%rsp),%ymm4
   d6422:	00 00 
   d6424:	c5 fc 5b ff          	vcvtdq2ps %ymm7,%ymm7
   d6428:	c5 fc 28 b4 24 a0 00 	vmovaps 0xa0(%rsp),%ymm6
   d642f:	00 00 
   d6431:	c5 fc 28 ac 24 80 00 	vmovaps 0x80(%rsp),%ymm5
   d6438:	00 00 
   d643a:	4c 8b 8c 24 a8 02 00 	mov    0x2a8(%rsp),%r9
   d6441:	00 
   d6442:	48 8b b4 24 a0 02 00 	mov    0x2a0(%rsp),%rsi
   d6449:	00 
   d644a:	4c 8b 74 24 78       	mov    0x78(%rsp),%r14
   d644f:	48 ff c6             	inc    %rsi
   d6452:	49 81 c1 24 01 00 00 	add    $0x124,%r9
   d6459:	49 81 c6 80 04 00 00 	add    $0x480,%r14
   d6460:	c5 ec 59 db          	vmulps %ymm3,%ymm2,%ymm3
   d6464:	c5 ec 59 d4          	vmulps %ymm4,%ymm2,%ymm2
   d6468:	c4 e2 7d b8 eb       	vfmadd231ps %ymm3,%ymm0,%ymm5
   d646d:	c4 e2 45 b8 f2       	vfmadd231ps %ymm2,%ymm7,%ymm6
   d6472:	48 39 74 24 70       	cmp    %rsi,0x70(%rsp)
   d6477:	0f 85 73 fa ff ff    	jne    d5ef0 <ggml_gemv_q4_K_8x8_q8_K+0x140>
   d647d:	49 89 ca             	mov    %rcx,%r10
   d6480:	48 8b 7c 24 68       	mov    0x68(%rsp),%rdi
   d6485:	48 8b 54 24 60       	mov    0x60(%rsp),%rdx
   d648a:	48 8b 4c 24 58       	mov    0x58(%rsp),%rcx
   d648f:	c5 fd 6f 25 69 d4 00 	vmovdqa 0xd469(%rip),%ymm4        # e3900 <__func__.1+0xb90>
   d6496:	00 
   d6497:	48 8b 44 24 50       	mov    0x50(%rsp),%rax
   d649c:	48 ff c7             	inc    %rdi
   d649f:	48 83 c2 20          	add    $0x20,%rdx
   d64a3:	4c 01 d1             	add    %r10,%rcx
   d64a6:	c4 e2 5d 16 ed       	vpermps %ymm5,%ymm4,%ymm5
   d64ab:	c5 d4 5c ee          	vsubps %ymm6,%ymm5,%ymm5
   d64af:	c5 fc 11 6a e0       	vmovups %ymm5,-0x20(%rdx)
   d64b4:	48 39 c7             	cmp    %rax,%rdi
   d64b7:	0f 8c e3 f9 ff ff    	jl     d5ea0 <ggml_gemv_q4_K_8x8_q8_K+0xf0>
   d64bd:	4c 8b 6c 24 38       	mov    0x38(%rsp),%r13
   d64c2:	4c 8b 74 24 30       	mov    0x30(%rsp),%r14
   d64c7:	48 8b 44 24 28       	mov    0x28(%rsp),%rax
   d64cc:	4c 8b 44 24 20       	mov    0x20(%rsp),%r8
   d64d1:	48 8b 4c 24 70       	mov    0x70(%rsp),%rcx
   d64d6:	49 ff c5             	inc    %r13
   d64d9:	4c 01 f0             	add    %r14,%rax
   d64dc:	49 01 c8             	add    %rcx,%r8
   d64df:	4d 39 f5             	cmp    %r14,%r13
   d64e2:	0f 85 7d f9 ff ff    	jne    d5e65 <ggml_gemv_q4_K_8x8_q8_K+0xb5>
   d64e8:	c5 f8 77             	vzeroupper
   d64eb:	48 8b 84 24 d8 02 00 	mov    0x2d8(%rsp),%rax
   d64f2:	00 
   d64f3:	64 48 2b 04 25 28 00 	sub    %fs:0x28,%rax
   d64fa:	00 00 
   d64fc:	75 1c                	jne    d651a <ggml_gemv_q4_K_8x8_q8_K+0x76a>
   d64fe:	48 8d 65 d8          	lea    -0x28(%rbp),%rsp
   d6502:	5b                   	pop    %rbx
   d6503:	41 5c                	pop    %r12
   d6505:	41 5d                	pop    %r13
   d6507:	41 5e                	pop    %r14
   d6509:	41 5f                	pop    %r15
   d650b:	5d                   	pop    %rbp
   d650c:	c3                   	ret
   d650d:	c5 c8 57 f6          	vxorps %xmm6,%xmm6,%xmm6
   d6511:	c5 fc 28 ee          	vmovaps %ymm6,%ymm5
   d6515:	e9 75 ff ff ff       	jmp    d648f <ggml_gemv_q4_K_8x8_q8_K+0x6df>
   d651a:	e8 e1 e1 f3 ff       	call   14700 <__stack_chk_fail@plt>

Disassembly of section .fini:
