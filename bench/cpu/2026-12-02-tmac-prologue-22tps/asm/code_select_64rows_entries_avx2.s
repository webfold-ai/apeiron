0000000000120df0 <apeiron::engine::kern::nq::lut::code_select_64rows_entries_avx2>:
  120df0:	55                   	push   %rbp
  120df1:	41 57                	push   %r15
  120df3:	41 56                	push   %r14
  120df5:	41 55                	push   %r13
  120df7:	41 54                	push   %r12
  120df9:	53                   	push   %rbx
  120dfa:	48 81 ec a8 02 00 00 	sub    $0x2a8,%rsp
  120e01:	48 89 54 24 08       	mov    %rdx,0x8(%rsp)
  120e06:	48 8b 84 24 e8 02 00 	mov    0x2e8(%rsp),%rax
  120e0d:	00 
  120e0e:	48 89 c3             	mov    %rax,%rbx
  120e11:	48 c1 eb 05          	shr    $0x5,%rbx
  120e15:	89 c2                	mov    %eax,%edx
  120e17:	83 e2 1f             	and    $0x1f,%edx
  120e1a:	48 83 fa 01          	cmp    $0x1,%rdx
  120e1e:	48 83 db ff          	sbb    $0xffffffffffffffff,%rbx
  120e22:	48 8d 14 dd 00 00 00 	lea    0x0(,%rbx,8),%rdx
  120e29:	00 
  120e2a:	48 39 d6             	cmp    %rdx,%rsi
  120e2d:	40 0f 92 c6          	setb   %sil
  120e31:	48 89 0c 24          	mov    %rcx,(%rsp)
  120e35:	48 39 d9             	cmp    %rbx,%rcx
  120e38:	0f 92 c2             	setb   %dl
  120e3b:	40 08 f2             	or     %sil,%dl
  120e3e:	48 89 d9             	mov    %rbx,%rcx
  120e41:	48 c1 e9 39          	shr    $0x39,%rcx
  120e45:	0f 95 c1             	setne  %cl
  120e48:	48 89 de             	mov    %rbx,%rsi
  120e4b:	48 c1 ee 38          	shr    $0x38,%rsi
  120e4f:	40 0f 95 c6          	setne  %sil
  120e53:	40 08 ce             	or     %cl,%sil
  120e56:	40 08 d6             	or     %dl,%sil
  120e59:	75 22                	jne    120e7d <apeiron::engine::kern::nq::lut::code_select_64rows_entries_avx2+0x8d>
  120e5b:	48 89 d9             	mov    %rbx,%rcx
  120e5e:	48 c1 e1 08          	shl    $0x8,%rcx
  120e62:	48 39 8c 24 e0 02 00 	cmp    %rcx,0x2e0(%rsp)
  120e69:	00 
  120e6a:	0f 92 c1             	setb   %cl
  120e6d:	48 83 bc 24 00 03 00 	cmpq   $0x40,0x300(%rsp)
  120e74:	00 40 
  120e76:	0f 92 c2             	setb   %dl
  120e79:	08 ca                	or     %cl,%dl
  120e7b:	74 17                	je     120e94 <apeiron::engine::kern::nq::lut::code_select_64rows_entries_avx2+0xa4>
  120e7d:	31 c0                	xor    %eax,%eax
  120e7f:	48 81 c4 a8 02 00 00 	add    $0x2a8,%rsp
  120e86:	5b                   	pop    %rbx
  120e87:	41 5c                	pop    %r12
  120e89:	41 5d                	pop    %r13
  120e8b:	41 5e                	pop    %r14
  120e8d:	41 5f                	pop    %r15
  120e8f:	5d                   	pop    %rbp
  120e90:	c5 f8 77             	vzeroupper
  120e93:	c3                   	ret
  120e94:	48 8b 8c 24 f0 02 00 	mov    0x2f0(%rsp),%rcx
  120e9b:	00 
  120e9c:	c5 f9 ef c0          	vpxor  %xmm0,%xmm0,%xmm0
  120ea0:	c5 fe 7f 84 24 40 01 	vmovdqu %ymm0,0x140(%rsp)
  120ea7:	00 00 
  120ea9:	c5 fe 7f 84 24 20 01 	vmovdqu %ymm0,0x120(%rsp)
  120eb0:	00 00 
  120eb2:	c5 fe 7f 84 24 00 01 	vmovdqu %ymm0,0x100(%rsp)
  120eb9:	00 00 
  120ebb:	c5 fe 7f 84 24 e0 00 	vmovdqu %ymm0,0xe0(%rsp)
  120ec2:	00 00 
  120ec4:	c5 fe 7f 84 24 c0 00 	vmovdqu %ymm0,0xc0(%rsp)
  120ecb:	00 00 
  120ecd:	c5 fe 7f 84 24 a0 00 	vmovdqu %ymm0,0xa0(%rsp)
  120ed4:	00 00 
  120ed6:	c5 fe 7f 84 24 80 00 	vmovdqu %ymm0,0x80(%rsp)
  120edd:	00 00 
  120edf:	c5 fe 7f 44 24 60    	vmovdqu %ymm0,0x60(%rsp)
  120ee5:	48 83 f9 01          	cmp    $0x1,%rcx
  120ee9:	48 89 ca             	mov    %rcx,%rdx
  120eec:	48 83 d2 00          	adc    $0x0,%rdx
  120ef0:	48 39 d9             	cmp    %rbx,%rcx
  120ef3:	b9 01 00 00 00       	mov    $0x1,%ecx
  120ef8:	48 0f 46 ca          	cmovbe %rdx,%rcx
  120efc:	48 85 c0             	test   %rax,%rax
  120eff:	0f 84 3f 07 00 00    	je     121644 <apeiron::engine::kern::nq::lut::code_select_64rows_entries_avx2+0x854>
  120f05:	49 89 de             	mov    %rbx,%r14
  120f08:	49 c1 e6 07          	shl    $0x7,%r14
  120f0c:	4d 01 ce             	add    %r9,%r14
  120f0f:	45 31 db             	xor    %r11d,%r11d
  120f12:	41 bf 08 00 00 00    	mov    $0x8,%r15d
  120f18:	c4 e2 7d 78 2d e7 9c 	vpbroadcastb -0xf6319(%rip),%ymm5        # 2ac08 <anon.58eee5048a92fe063016020062c55ee5.204.llvm.1256977954462923463+0x307>
  120f1f:	f0 ff 
  120f21:	c5 f1 ef c9          	vpxor  %xmm1,%xmm1,%xmm1
  120f25:	c5 d9 ef e4          	vpxor  %xmm4,%xmm4,%xmm4
  120f29:	c4 41 31 ef c9       	vpxor  %xmm9,%xmm9,%xmm9
  120f2e:	c5 c9 ef f6          	vpxor  %xmm6,%xmm6,%xmm6
  120f32:	c5 c1 ef ff          	vpxor  %xmm7,%xmm7,%xmm7
  120f36:	c5 e9 ef d2          	vpxor  %xmm2,%xmm2,%xmm2
  120f3a:	c5 fe 7f 54 24 30    	vmovdqu %ymm2,0x30(%rsp)
  120f40:	c5 fe 7f 54 24 10    	vmovdqu %ymm2,0x10(%rsp)
  120f46:	c4 41 29 ef d2       	vpxor  %xmm10,%xmm10,%xmm10
  120f4b:	c4 41 21 ef db       	vpxor  %xmm11,%xmm11,%xmm11
  120f50:	c4 41 11 ef ed       	vpxor  %xmm13,%xmm13,%xmm13
  120f55:	c4 41 09 ef f6       	vpxor  %xmm14,%xmm14,%xmm14
  120f5a:	c4 41 19 ef e4       	vpxor  %xmm12,%xmm12,%xmm12
  120f5f:	c4 41 01 ef ff       	vpxor  %xmm15,%xmm15,%xmm15
  120f64:	eb 13                	jmp    120f79 <apeiron::engine::kern::nq::lut::code_select_64rows_entries_avx2+0x189>
  120f66:	66 2e 0f 1f 84 00 00 	cs nopw 0x0(%rax,%rax,1)
  120f6d:	00 00 00 
  120f70:	48 39 d8             	cmp    %rbx,%rax
  120f73:	0f 83 7a 06 00 00    	jae    1215f3 <apeiron::engine::kern::nq::lut::code_select_64rows_entries_avx2+0x803>
  120f79:	4c 89 de             	mov    %r11,%rsi
  120f7c:	48 83 f9 01          	cmp    $0x1,%rcx
  120f80:	76 1e                	jbe    120fa0 <apeiron::engine::kern::nq::lut::code_select_64rows_entries_avx2+0x1b0>
  120f82:	48 89 f0             	mov    %rsi,%rax
  120f85:	48 09 c8             	or     %rcx,%rax
  120f88:	48 c1 e8 20          	shr    $0x20,%rax
  120f8c:	74 18                	je     120fa6 <apeiron::engine::kern::nq::lut::code_select_64rows_entries_avx2+0x1b6>
  120f8e:	48 89 f0             	mov    %rsi,%rax
  120f91:	31 d2                	xor    %edx,%edx
  120f93:	48 f7 f1             	div    %rcx
  120f96:	eb 14                	jmp    120fac <apeiron::engine::kern::nq::lut::code_select_64rows_entries_avx2+0x1bc>
  120f98:	0f 1f 84 00 00 00 00 	nopl   0x0(%rax,%rax,1)
  120f9f:	00 
  120fa0:	48 8d 46 01          	lea    0x1(%rsi),%rax
  120fa4:	eb 0d                	jmp    120fb3 <apeiron::engine::kern::nq::lut::code_select_64rows_entries_avx2+0x1c3>
  120fa6:	89 f0                	mov    %esi,%eax
  120fa8:	31 d2                	xor    %edx,%edx
  120faa:	f7 f1                	div    %ecx
  120fac:	48 ff c0             	inc    %rax
  120faf:	48 0f af c1          	imul   %rcx,%rax
  120fb3:	48 39 d8             	cmp    %rbx,%rax
  120fb6:	49 89 db             	mov    %rbx,%r11
  120fb9:	4c 0f 42 d8          	cmovb  %rax,%r11
  120fbd:	48 3b 34 24          	cmp    (%rsp),%rsi
  120fc1:	0f 83 2a 07 00 00    	jae    1216f1 <apeiron::engine::kern::nq::lut::code_select_64rows_entries_avx2+0x901>
  120fc7:	49 39 f3             	cmp    %rsi,%r11
  120fca:	74 a4                	je     120f70 <apeiron::engine::kern::nq::lut::code_select_64rows_entries_avx2+0x180>
  120fcc:	4c 89 da             	mov    %r11,%rdx
  120fcf:	48 29 f2             	sub    %rsi,%rdx
  120fd2:	49 89 f2             	mov    %rsi,%r10
  120fd5:	49 c1 e2 05          	shl    $0x5,%r10
  120fd9:	4c 8b 64 24 08       	mov    0x8(%rsp),%r12
  120fde:	c4 81 7a 10 0c 14    	vmovss (%r12,%r10,1),%xmm1
  120fe4:	c5 f8 29 4c 24 50    	vmovaps %xmm1,0x50(%rsp)
  120fea:	c5 7d 7f d1          	vmovdqa %ymm10,%ymm1
  120fee:	c5 7d 7f dc          	vmovdqa %ymm11,%ymm4
  120ff2:	c5 fd 6f f2          	vmovdqa %ymm2,%ymm6
  120ff6:	c5 7d 7f ef          	vmovdqa %ymm13,%ymm7
  120ffa:	c5 7e 7f 74 24 30    	vmovdqu %ymm14,0x30(%rsp)
  121000:	45 31 ed             	xor    %r13d,%r13d
  121003:	c5 7e 7f 64 24 10    	vmovdqu %ymm12,0x10(%rsp)
  121009:	c4 41 7d 6f cf       	vmovdqa %ymm15,%ymm9
  12100e:	e9 eb 01 00 00       	jmp    1211fe <apeiron::engine::kern::nq::lut::code_select_64rows_entries_avx2+0x40e>
  121013:	66 66 66 66 2e 0f 1f 	data16 data16 data16 cs nopw 0x0(%rax,%rax,1)
  12101a:	84 00 00 00 00 00 
  121020:	c4 41 11 ef ed       	vpxor  %xmm13,%xmm13,%xmm13
  121025:	c4 41 31 ef c9       	vpxor  %xmm9,%xmm9,%xmm9
  12102a:	c4 41 01 ef ff       	vpxor  %xmm15,%xmm15,%xmm15
  12102f:	c4 41 19 ef e4       	vpxor  %xmm12,%xmm12,%xmm12
  121034:	c5 f1 ef c9          	vpxor  %xmm1,%xmm1,%xmm1
  121038:	c4 41 39 ef c0       	vpxor  %xmm8,%xmm8,%xmm8
  12103d:	c4 c1 1d 61 d7       	vpunpcklwd %ymm15,%ymm12,%ymm2
  121042:	c4 c1 1d 69 df       	vpunpckhwd %ymm15,%ymm12,%ymm3
  121047:	c4 c2 7d 20 e5       	vpmovsxbw %xmm13,%ymm4
  12104c:	c4 43 7d 39 ea 01    	vextracti128 $0x1,%ymm13,%xmm10
  121052:	c4 42 7d 20 d2       	vpmovsxbw %xmm10,%ymm10
  121057:	c4 62 7d 33 ea       	vpmovzxwd %xmm2,%ymm13
  12105c:	c4 62 7d 23 f4       	vpmovsxwd %xmm4,%ymm14
  121061:	c4 c1 0d 72 f6 08    	vpslld $0x8,%ymm14,%ymm14
  121067:	c4 41 0d fe ed       	vpaddd %ymm13,%ymm14,%ymm13
  12106c:	c4 62 7d 33 f3       	vpmovzxwd %xmm3,%ymm14
  121071:	c4 e3 7d 39 e4 01    	vextracti128 $0x1,%ymm4,%xmm4
  121077:	c4 e2 7d 23 e4       	vpmovsxwd %xmm4,%ymm4
  12107c:	c5 dd 72 f4 08       	vpslld $0x8,%ymm4,%ymm4
  121081:	c5 8d fe e4          	vpaddd %ymm4,%ymm14,%ymm4
  121085:	c4 e3 7d 39 d2 01    	vextracti128 $0x1,%ymm2,%xmm2
  12108b:	c4 e2 7d 33 d2       	vpmovzxwd %xmm2,%ymm2
  121090:	c4 42 7d 23 f2       	vpmovsxwd %xmm10,%ymm14
  121095:	c4 c1 0d 72 f6 08    	vpslld $0x8,%ymm14,%ymm14
  12109b:	c5 8d fe d2          	vpaddd %ymm2,%ymm14,%ymm2
  12109f:	c4 e3 7d 39 db 01    	vextracti128 $0x1,%ymm3,%xmm3
  1210a5:	c4 e2 7d 33 db       	vpmovzxwd %xmm3,%ymm3
  1210aa:	c4 43 7d 39 d2 01    	vextracti128 $0x1,%ymm10,%xmm10
  1210b0:	c4 42 7d 23 d2       	vpmovsxwd %xmm10,%ymm10
  1210b5:	c4 c1 2d 72 f2 08    	vpslld $0x8,%ymm10,%ymm10
  1210bb:	c5 ad fe db          	vpaddd %ymm3,%ymm10,%ymm3
  1210bf:	c5 79 6f 7c 24 50    	vmovdqa 0x50(%rsp),%xmm15
  1210c5:	c4 41 15 f2 d7       	vpslld %xmm15,%ymm13,%ymm10
  1210ca:	c5 7e 6f 64 24 10    	vmovdqu 0x10(%rsp),%ymm12
  1210d0:	c4 41 2d fe e4       	vpaddd %ymm12,%ymm10,%ymm12
  1210d5:	c4 c1 5d f2 e7       	vpslld %xmm15,%ymm4,%ymm4
  1210da:	c5 7e 6f 74 24 30    	vmovdqu 0x30(%rsp),%ymm14
  1210e0:	c5 0d fe f4          	vpaddd %ymm4,%ymm14,%ymm14
  1210e4:	c4 c1 6d f2 d7       	vpslld %xmm15,%ymm2,%ymm2
  1210e9:	c4 c1 65 f2 df       	vpslld %xmm15,%ymm3,%ymm3
  1210ee:	c5 fe 6f bc 24 80 01 	vmovdqu 0x180(%rsp),%ymm7
  1210f5:	00 00 
  1210f7:	c5 ed fe ff          	vpaddd %ymm7,%ymm2,%ymm7
  1210fb:	c5 fe 6f b4 24 a0 01 	vmovdqu 0x1a0(%rsp),%ymm6
  121102:	00 00 
  121104:	c5 e5 fe f6          	vpaddd %ymm6,%ymm3,%ymm6
  121108:	c5 b5 61 d1          	vpunpcklwd %ymm1,%ymm9,%ymm2
  12110c:	c5 b5 69 d9          	vpunpckhwd %ymm1,%ymm9,%ymm3
  121110:	c4 c2 7d 20 e0       	vpmovsxbw %xmm8,%ymm4
  121115:	c4 43 7d 39 c0 01    	vextracti128 $0x1,%ymm8,%xmm8
  12111b:	c4 42 7d 20 c0       	vpmovsxbw %xmm8,%ymm8
  121120:	c4 62 7d 33 d2       	vpmovzxwd %xmm2,%ymm10
  121125:	c4 62 7d 23 dc       	vpmovsxwd %xmm4,%ymm11
  12112a:	c4 c1 25 72 f3 08    	vpslld $0x8,%ymm11,%ymm11
  121130:	c4 41 25 fe d2       	vpaddd %ymm10,%ymm11,%ymm10
  121135:	c4 62 7d 33 db       	vpmovzxwd %xmm3,%ymm11
  12113a:	c4 e3 7d 39 e4 01    	vextracti128 $0x1,%ymm4,%xmm4
  121140:	c4 e2 7d 23 e4       	vpmovsxwd %xmm4,%ymm4
  121145:	c5 dd 72 f4 08       	vpslld $0x8,%ymm4,%ymm4
  12114a:	c5 a5 fe e4          	vpaddd %ymm4,%ymm11,%ymm4
  12114e:	c4 e3 7d 39 d2 01    	vextracti128 $0x1,%ymm2,%xmm2
  121154:	c4 e2 7d 33 d2       	vpmovzxwd %xmm2,%ymm2
  121159:	c4 42 7d 23 d8       	vpmovsxwd %xmm8,%ymm11
  12115e:	c4 c1 25 72 f3 08    	vpslld $0x8,%ymm11,%ymm11
  121164:	c5 a5 fe d2          	vpaddd %ymm2,%ymm11,%ymm2
  121168:	c4 e3 7d 39 db 01    	vextracti128 $0x1,%ymm3,%xmm3
  12116e:	c4 e2 7d 33 db       	vpmovzxwd %xmm3,%ymm3
  121173:	c4 43 7d 39 c0 01    	vextracti128 $0x1,%ymm8,%xmm8
  121179:	c4 42 7d 23 c0       	vpmovsxwd %xmm8,%ymm8
  12117e:	c4 c1 3d 72 f0 08    	vpslld $0x8,%ymm8,%ymm8
  121184:	c4 41 2d f2 d7       	vpslld %xmm15,%ymm10,%ymm10
  121189:	c5 bd fe db          	vpaddd %ymm3,%ymm8,%ymm3
  12118d:	c5 7e 6f 8c 24 60 01 	vmovdqu 0x160(%rsp),%ymm9
  121194:	00 00 
  121196:	c4 41 2d fe c9       	vpaddd %ymm9,%ymm10,%ymm9
  12119b:	c4 c1 5d f2 e7       	vpslld %xmm15,%ymm4,%ymm4
  1211a0:	c5 fe 6f 84 24 c0 01 	vmovdqu 0x1c0(%rsp),%ymm0
  1211a7:	00 00 
  1211a9:	c5 dd fe e0          	vpaddd %ymm0,%ymm4,%ymm4
  1211ad:	c4 c1 6d f2 d7       	vpslld %xmm15,%ymm2,%ymm2
  1211b2:	c5 fe 6f 8c 24 e0 01 	vmovdqu 0x1e0(%rsp),%ymm1
  1211b9:	00 00 
  1211bb:	c5 ed fe c9          	vpaddd %ymm1,%ymm2,%ymm1
  1211bf:	c4 c1 65 f2 d7       	vpslld %xmm15,%ymm3,%ymm2
  1211c4:	c5 fe 6f 84 24 00 02 	vmovdqu 0x200(%rsp),%ymm0
  1211cb:	00 00 
  1211cd:	c5 ed fe c0          	vpaddd %ymm0,%ymm2,%ymm0
  1211d1:	4d 01 e5             	add    %r12,%r13
  1211d4:	c5 7d 6f d1          	vmovdqa %ymm1,%ymm10
  1211d8:	c5 7d 6f dc          	vmovdqa %ymm4,%ymm11
  1211dc:	c5 fd 6f d6          	vmovdqa %ymm6,%ymm2
  1211e0:	c5 7d 6f ef          	vmovdqa %ymm7,%ymm13
  1211e4:	c5 7e 7f 74 24 30    	vmovdqu %ymm14,0x30(%rsp)
  1211ea:	c4 41 7d 6f f9       	vmovdqa %ymm9,%ymm15
  1211ef:	c5 7e 7f 64 24 10    	vmovdqu %ymm12,0x10(%rsp)
  1211f5:	49 39 d5             	cmp    %rdx,%r13
  1211f8:	0f 83 72 fd ff ff    	jae    120f70 <apeiron::engine::kern::nq::lut::code_select_64rows_entries_avx2+0x180>
  1211fe:	c5 7e 7f 8c 24 60 01 	vmovdqu %ymm9,0x160(%rsp)
  121205:	00 00 
  121207:	c5 fe 7f bc 24 80 01 	vmovdqu %ymm7,0x180(%rsp)
  12120e:	00 00 
  121210:	c5 fe 7f b4 24 a0 01 	vmovdqu %ymm6,0x1a0(%rsp)
  121217:	00 00 
  121219:	c5 fe 7f 8c 24 e0 01 	vmovdqu %ymm1,0x1e0(%rsp)
  121220:	00 00 
  121222:	c5 fe 7f 84 24 00 02 	vmovdqu %ymm0,0x200(%rsp)
  121229:	00 00 
  12122b:	49 89 d4             	mov    %rdx,%r12
  12122e:	4d 29 ec             	sub    %r13,%r12
  121231:	49 83 fc 08          	cmp    $0x8,%r12
  121235:	4d 0f 43 e7          	cmovae %r15,%r12
  121239:	4c 39 ea             	cmp    %r13,%rdx
  12123c:	c5 fe 7f a4 24 c0 01 	vmovdqu %ymm4,0x1c0(%rsp)
  121243:	00 00 
  121245:	0f 84 d5 fd ff ff    	je     121020 <apeiron::engine::kern::nq::lut::code_select_64rows_entries_avx2+0x230>
  12124b:	4e 8d 14 2e          	lea    (%rsi,%r13,1),%r10
  12124f:	49 c1 e2 07          	shl    $0x7,%r10
  121253:	49 83 ca 60          	or     $0x60,%r10
  121257:	c5 f1 ef c9          	vpxor  %xmm1,%xmm1,%xmm1
  12125b:	c4 41 39 ef c0       	vpxor  %xmm8,%xmm8,%xmm8
  121260:	4c 89 e5             	mov    %r12,%rbp
  121263:	c4 41 19 ef e4       	vpxor  %xmm12,%xmm12,%xmm12
  121268:	c4 41 01 ef ff       	vpxor  %xmm15,%xmm15,%xmm15
  12126d:	c4 41 11 ef ed       	vpxor  %xmm13,%xmm13,%xmm13
  121272:	c4 41 31 ef c9       	vpxor  %xmm9,%xmm9,%xmm9
  121277:	66 0f 1f 84 00 00 00 	nopw   0x0(%rax,%rax,1)
  12127e:	00 00 
  121280:	c4 a2 7d 5a 9c 57 40 	vbroadcasti128 -0xc0(%rdi,%r10,2),%ymm3
  121287:	ff ff ff 
  12128a:	c4 81 7e 6f 64 11 a0 	vmovdqu -0x60(%r9,%r10,1),%ymm4
  121291:	c4 81 7e 6f 54 11 c0 	vmovdqu -0x40(%r9,%r10,1),%ymm2
  121298:	c5 5d db d5          	vpand  %ymm5,%ymm4,%ymm10
  12129c:	c5 7d 6f f5          	vmovdqa %ymm5,%ymm14
  1212a0:	c4 c2 65 00 ea       	vpshufb %ymm10,%ymm3,%ymm5
  1212a5:	c4 a2 7d 5a b4 57 50 	vbroadcasti128 -0xb0(%rdi,%r10,2),%ymm6
  1212ac:	ff ff ff 
  1212af:	c4 42 4d 00 d2       	vpshufb %ymm10,%ymm6,%ymm10
  1212b4:	c4 c1 2d fc fd       	vpaddb %ymm13,%ymm10,%ymm7
  1212b9:	c4 62 7d 79 15 44 99 	vpbroadcastw -0xf66bc(%rip),%ymm10        # 2ac06 <anon.58eee5048a92fe063016020062c55ee5.204.llvm.1256977954462923463+0x305>
  1212c0:	f0 ff 
  1212c2:	c5 2d db ed          	vpand  %ymm5,%ymm10,%ymm13
  1212c6:	c4 41 15 fd dc       	vpaddw %ymm12,%ymm13,%ymm11
  1212cb:	c5 d5 71 d5 08       	vpsrlw $0x8,%ymm5,%ymm5
  1212d0:	c5 85 fd ed          	vpaddw %ymm5,%ymm15,%ymm5
  1212d4:	c4 01 7e 6f 7c 16 a0 	vmovdqu -0x60(%r14,%r10,1),%ymm15
  1212db:	c4 01 7e 6f 6c 16 c0 	vmovdqu -0x40(%r14,%r10,1),%ymm13
  1212e2:	c4 c1 05 db c6       	vpand  %ymm14,%ymm15,%ymm0
  1212e7:	c4 e2 65 00 d8       	vpshufb %ymm0,%ymm3,%ymm3
  1212ec:	c4 e2 4d 00 c0       	vpshufb %ymm0,%ymm6,%ymm0
  1212f1:	c5 bd fc c0          	vpaddb %ymm0,%ymm8,%ymm0
  1212f5:	c5 ad db f3          	vpand  %ymm3,%ymm10,%ymm6
  1212f9:	c5 b5 fd f6          	vpaddw %ymm6,%ymm9,%ymm6
  1212fd:	c5 e5 71 d3 08       	vpsrlw $0x8,%ymm3,%ymm3
  121302:	c5 65 fd c9          	vpaddw %ymm1,%ymm3,%ymm9
  121306:	c5 e5 71 d4 04       	vpsrlw $0x4,%ymm4,%ymm3
  12130b:	c4 c1 5d 71 d7 04    	vpsrlw $0x4,%ymm15,%ymm4
  121311:	c4 22 7d 5a bc 57 60 	vbroadcasti128 -0xa0(%rdi,%r10,2),%ymm15
  121318:	ff ff ff 
  12131b:	c5 8d db db          	vpand  %ymm3,%ymm14,%ymm3
  12131f:	c4 62 05 00 e3       	vpshufb %ymm3,%ymm15,%ymm12
  121324:	c4 a2 7d 5a 8c 57 70 	vbroadcasti128 -0x90(%rdi,%r10,2),%ymm1
  12132b:	ff ff ff 
  12132e:	c4 e2 75 00 db       	vpshufb %ymm3,%ymm1,%ymm3
  121333:	c5 45 fc c3          	vpaddb %ymm3,%ymm7,%ymm8
  121337:	c4 c1 1d db da       	vpand  %ymm10,%ymm12,%ymm3
  12133c:	c5 25 fd db          	vpaddw %ymm3,%ymm11,%ymm11
  121340:	c4 c1 65 71 d4 08    	vpsrlw $0x8,%ymm12,%ymm3
  121346:	c5 55 fd e3          	vpaddw %ymm3,%ymm5,%ymm12
  12134a:	c5 8d db dc          	vpand  %ymm4,%ymm14,%ymm3
  12134e:	c4 e2 05 00 e3       	vpshufb %ymm3,%ymm15,%ymm4
  121353:	c4 e2 75 00 cb       	vpshufb %ymm3,%ymm1,%ymm1
  121358:	c5 fd fc d9          	vpaddb %ymm1,%ymm0,%ymm3
  12135c:	c5 ad db c4          	vpand  %ymm4,%ymm10,%ymm0
  121360:	c5 4d fd f8          	vpaddw %ymm0,%ymm6,%ymm15
  121364:	c5 fd 71 d4 08       	vpsrlw $0x8,%ymm4,%ymm0
  121369:	c5 b5 fd c0          	vpaddw %ymm0,%ymm9,%ymm0
  12136d:	c5 fe 7f 84 24 20 02 	vmovdqu %ymm0,0x220(%rsp)
  121374:	00 00 
  121376:	c4 a2 7d 5a 44 57 80 	vbroadcasti128 -0x80(%rdi,%r10,2),%ymm0
  12137d:	c5 8d db ca          	vpand  %ymm2,%ymm14,%ymm1
  121381:	c4 e2 7d 00 e9       	vpshufb %ymm1,%ymm0,%ymm5
  121386:	c4 a2 7d 5a 64 57 90 	vbroadcasti128 -0x70(%rdi,%r10,2),%ymm4
  12138d:	c4 e2 5d 00 c9       	vpshufb %ymm1,%ymm4,%ymm1
  121392:	c5 ad db f5          	vpand  %ymm5,%ymm10,%ymm6
  121396:	c4 c1 15 db fe       	vpand  %ymm14,%ymm13,%ymm7
  12139b:	c4 e2 7d 00 c7       	vpshufb %ymm7,%ymm0,%ymm0
  1213a0:	c4 e2 5d 00 ff       	vpshufb %ymm7,%ymm4,%ymm7
  1213a5:	c5 ed 71 d2 04       	vpsrlw $0x4,%ymm2,%ymm2
  1213aa:	c5 8d db d2          	vpand  %ymm2,%ymm14,%ymm2
  1213ae:	c4 22 7d 5a 4c 57 b0 	vbroadcasti128 -0x50(%rdi,%r10,2),%ymm9
  1213b5:	c4 e2 35 00 e2       	vpshufb %ymm2,%ymm9,%ymm4
  1213ba:	c5 f5 fc cc          	vpaddb %ymm4,%ymm1,%ymm1
  1213be:	c4 a2 7d 5a 64 57 a0 	vbroadcasti128 -0x60(%rdi,%r10,2),%ymm4
  1213c5:	c4 e2 5d 00 d2       	vpshufb %ymm2,%ymm4,%ymm2
  1213ca:	c5 bd fc c9          	vpaddb %ymm1,%ymm8,%ymm1
  1213ce:	c5 fe 7f 8c 24 80 02 	vmovdqu %ymm1,0x280(%rsp)
  1213d5:	00 00 
  1213d7:	c5 ad db ca          	vpand  %ymm2,%ymm10,%ymm1
  1213db:	c5 cd fd f1          	vpaddw %ymm1,%ymm6,%ymm6
  1213df:	c4 81 7e 6f 4c 11 e0 	vmovdqu -0x20(%r9,%r10,1),%ymm1
  1213e6:	c5 a5 fd f6          	vpaddw %ymm6,%ymm11,%ymm6
  1213ea:	c5 fe 7f b4 24 60 02 	vmovdqu %ymm6,0x260(%rsp)
  1213f1:	00 00 
  1213f3:	c4 81 7e 6f 74 16 e0 	vmovdqu -0x20(%r14,%r10,1),%ymm6
  1213fa:	c5 d5 71 d5 08       	vpsrlw $0x8,%ymm5,%ymm5
  1213ff:	c5 ed 71 d2 08       	vpsrlw $0x8,%ymm2,%ymm2
  121404:	c5 d5 fd d2          	vpaddw %ymm2,%ymm5,%ymm2
  121408:	c5 ad db e8          	vpand  %ymm0,%ymm10,%ymm5
  12140c:	c5 fd 71 d0 08       	vpsrlw $0x8,%ymm0,%ymm0
  121411:	c4 c1 15 71 d5 04    	vpsrlw $0x4,%ymm13,%ymm13
  121417:	c5 1d fd e2          	vpaddw %ymm2,%ymm12,%ymm12
  12141b:	c4 c1 15 db d6       	vpand  %ymm14,%ymm13,%ymm2
  121420:	c4 e2 5d 00 e2       	vpshufb %ymm2,%ymm4,%ymm4
  121425:	c4 e2 35 00 d2       	vpshufb %ymm2,%ymm9,%ymm2
  12142a:	c5 c5 fc d2          	vpaddb %ymm2,%ymm7,%ymm2
  12142e:	c5 65 fc ea          	vpaddb %ymm2,%ymm3,%ymm13
  121432:	c5 ad db d4          	vpand  %ymm4,%ymm10,%ymm2
  121436:	c5 d5 fd d2          	vpaddw %ymm2,%ymm5,%ymm2
  12143a:	c5 85 fd d2          	vpaddw %ymm2,%ymm15,%ymm2
  12143e:	c5 fe 7f 94 24 40 02 	vmovdqu %ymm2,0x240(%rsp)
  121445:	00 00 
  121447:	c5 ed 71 d4 08       	vpsrlw $0x8,%ymm4,%ymm2
  12144c:	c5 fd fd c2          	vpaddw %ymm2,%ymm0,%ymm0
  121450:	c5 7d fd bc 24 20 02 	vpaddw 0x220(%rsp),%ymm0,%ymm15
  121457:	00 00 
  121459:	c4 a2 7d 5a 44 57 c0 	vbroadcasti128 -0x40(%rdi,%r10,2),%ymm0
  121460:	c5 8d db d1          	vpand  %ymm1,%ymm14,%ymm2
  121464:	c4 e2 7d 00 da       	vpshufb %ymm2,%ymm0,%ymm3
  121469:	c4 a2 7d 5a 64 57 d0 	vbroadcasti128 -0x30(%rdi,%r10,2),%ymm4
  121470:	c4 e2 5d 00 d2       	vpshufb %ymm2,%ymm4,%ymm2
  121475:	c5 ad db eb          	vpand  %ymm3,%ymm10,%ymm5
  121479:	c5 8d db fe          	vpand  %ymm6,%ymm14,%ymm7
  12147d:	c4 e2 7d 00 c7       	vpshufb %ymm7,%ymm0,%ymm0
  121482:	c4 e2 5d 00 e7       	vpshufb %ymm7,%ymm4,%ymm4
  121487:	c5 f5 71 d1 04       	vpsrlw $0x4,%ymm1,%ymm1
  12148c:	c5 8d db c9          	vpand  %ymm1,%ymm14,%ymm1
  121490:	c4 a2 7d 5a 7c 57 f0 	vbroadcasti128 -0x10(%rdi,%r10,2),%ymm7
  121497:	c4 62 45 00 c9       	vpshufb %ymm1,%ymm7,%ymm9
  12149c:	c5 b5 fc d2          	vpaddb %ymm2,%ymm9,%ymm2
  1214a0:	c4 22 7d 5a 4c 57 e0 	vbroadcasti128 -0x20(%rdi,%r10,2),%ymm9
  1214a7:	c4 e2 35 00 c9       	vpshufb %ymm1,%ymm9,%ymm1
  1214ac:	c5 2d db c1          	vpand  %ymm1,%ymm10,%ymm8
  1214b0:	c5 bd fd ed          	vpaddw %ymm5,%ymm8,%ymm5
  1214b4:	c5 e5 71 d3 08       	vpsrlw $0x8,%ymm3,%ymm3
  1214b9:	c5 f5 71 d1 08       	vpsrlw $0x8,%ymm1,%ymm1
  1214be:	c5 e5 fd c9          	vpaddw %ymm1,%ymm3,%ymm1
  1214c2:	c4 81 7e 6f 1c 11    	vmovdqu (%r9,%r10,1),%ymm3
  1214c8:	c5 cd 71 d6 04       	vpsrlw $0x4,%ymm6,%ymm6
  1214cd:	c5 8d db f6          	vpand  %ymm6,%ymm14,%ymm6
  1214d1:	c4 62 35 00 c6       	vpshufb %ymm6,%ymm9,%ymm8
  1214d6:	c4 e2 45 00 f6       	vpshufb %ymm6,%ymm7,%ymm6
  1214db:	c5 ad db f8          	vpand  %ymm0,%ymm10,%ymm7
  1214df:	c5 fd 71 d0 08       	vpsrlw $0x8,%ymm0,%ymm0
  1214e4:	c5 dd fc e6          	vpaddb %ymm6,%ymm4,%ymm4
  1214e8:	c4 c1 3d db f2       	vpand  %ymm10,%ymm8,%ymm6
  1214ed:	c5 c5 fd f6          	vpaddw %ymm6,%ymm7,%ymm6
  1214f1:	c4 c1 45 71 d0 08    	vpsrlw $0x8,%ymm8,%ymm7
  1214f7:	c5 fd fd c7          	vpaddw %ymm7,%ymm0,%ymm0
  1214fb:	c5 8d db fb          	vpand  %ymm3,%ymm14,%ymm7
  1214ff:	c4 22 7d 5a 44 57 10 	vbroadcasti128 0x10(%rdi,%r10,2),%ymm8
  121506:	c4 62 3d 00 cf       	vpshufb %ymm7,%ymm8,%ymm9
  12150b:	c5 b5 fc d2          	vpaddb %ymm2,%ymm9,%ymm2
  12150f:	c4 22 7d 5a 0c 57    	vbroadcasti128 (%rdi,%r10,2),%ymm9
  121515:	c5 ed fc 94 24 80 02 	vpaddb 0x280(%rsp),%ymm2,%ymm2
  12151c:	00 00 
  12151e:	c4 e2 35 00 ff       	vpshufb %ymm7,%ymm9,%ymm7
  121523:	c5 2d db df          	vpand  %ymm7,%ymm10,%ymm11
  121527:	c5 a5 fd ed          	vpaddw %ymm5,%ymm11,%ymm5
  12152b:	c5 d5 fd ac 24 60 02 	vpaddw 0x260(%rsp),%ymm5,%ymm5
  121532:	00 00 
  121534:	c5 c5 71 d7 08       	vpsrlw $0x8,%ymm7,%ymm7
  121539:	c5 f5 fd cf          	vpaddw %ymm7,%ymm1,%ymm1
  12153d:	c4 81 7e 6f 3c 16    	vmovdqu (%r14,%r10,1),%ymm7
  121543:	c5 9d fd c9          	vpaddw %ymm1,%ymm12,%ymm1
  121547:	c5 0d db df          	vpand  %ymm7,%ymm14,%ymm11
  12154b:	c4 42 35 00 cb       	vpshufb %ymm11,%ymm9,%ymm9
  121550:	c4 42 3d 00 c3       	vpshufb %ymm11,%ymm8,%ymm8
  121555:	c5 bd fc e4          	vpaddb %ymm4,%ymm8,%ymm4
  121559:	c5 95 fc e4          	vpaddb %ymm4,%ymm13,%ymm4
  12155d:	c4 41 35 db c2       	vpand  %ymm10,%ymm9,%ymm8
  121562:	c5 bd fd f6          	vpaddw %ymm6,%ymm8,%ymm6
  121566:	c5 cd fd b4 24 40 02 	vpaddw 0x240(%rsp),%ymm6,%ymm6
  12156d:	00 00 
  12156f:	c4 c1 3d 71 d1 08    	vpsrlw $0x8,%ymm9,%ymm8
  121575:	c5 bd fd c0          	vpaddw %ymm0,%ymm8,%ymm0
  121579:	c5 85 fd c0          	vpaddw %ymm0,%ymm15,%ymm0
  12157d:	c5 e5 71 d3 04       	vpsrlw $0x4,%ymm3,%ymm3
  121582:	c4 22 7d 5a 44 57 20 	vbroadcasti128 0x20(%rdi,%r10,2),%ymm8
  121589:	c5 8d db db          	vpand  %ymm3,%ymm14,%ymm3
  12158d:	c4 62 3d 00 cb       	vpshufb %ymm3,%ymm8,%ymm9
  121592:	c4 22 7d 5a 5c 57 30 	vbroadcasti128 0x30(%rdi,%r10,2),%ymm11
  121599:	c4 e2 25 00 db       	vpshufb %ymm3,%ymm11,%ymm3
  12159e:	c5 6d fc eb          	vpaddb %ymm3,%ymm2,%ymm13
  1215a2:	c4 c1 35 db d2       	vpand  %ymm10,%ymm9,%ymm2
  1215a7:	c5 55 fd e2          	vpaddw %ymm2,%ymm5,%ymm12
  1215ab:	c5 7d 7f f5          	vmovdqa %ymm14,%ymm5
  1215af:	c4 c1 6d 71 d1 08    	vpsrlw $0x8,%ymm9,%ymm2
  1215b5:	c5 75 fd fa          	vpaddw %ymm2,%ymm1,%ymm15
  1215b9:	c5 f5 71 d7 04       	vpsrlw $0x4,%ymm7,%ymm1
  1215be:	c5 8d db c9          	vpand  %ymm1,%ymm14,%ymm1
  1215c2:	c4 e2 3d 00 d1       	vpshufb %ymm1,%ymm8,%ymm2
  1215c7:	c4 e2 25 00 c9       	vpshufb %ymm1,%ymm11,%ymm1
  1215cc:	c5 5d fc c1          	vpaddb %ymm1,%ymm4,%ymm8
  1215d0:	c5 ad db ca          	vpand  %ymm2,%ymm10,%ymm1
  1215d4:	c5 4d fd c9          	vpaddw %ymm1,%ymm6,%ymm9
  1215d8:	c5 f5 71 d2 08       	vpsrlw $0x8,%ymm2,%ymm1
  1215dd:	c5 fd fd c9          	vpaddw %ymm1,%ymm0,%ymm1
  1215e1:	49 83 ea 80          	sub    $0xffffffffffffff80,%r10
  1215e5:	48 ff cd             	dec    %rbp
  1215e8:	0f 85 92 fc ff ff    	jne    121280 <apeiron::engine::kern::nq::lut::code_select_64rows_entries_avx2+0x490>
  1215ee:	e9 4a fa ff ff       	jmp    12103d <apeiron::engine::kern::nq::lut::code_select_64rows_entries_avx2+0x24d>
  1215f3:	c5 fc 10 54 24 10    	vmovups 0x10(%rsp),%ymm2
  1215f9:	c5 fc 11 54 24 60    	vmovups %ymm2,0x60(%rsp)
  1215ff:	c5 fc 10 54 24 30    	vmovups 0x30(%rsp),%ymm2
  121605:	c5 fc 11 94 24 80 00 	vmovups %ymm2,0x80(%rsp)
  12160c:	00 00 
  12160e:	c5 fe 7f bc 24 a0 00 	vmovdqu %ymm7,0xa0(%rsp)
  121615:	00 00 
  121617:	c5 fe 7f b4 24 c0 00 	vmovdqu %ymm6,0xc0(%rsp)
  12161e:	00 00 
  121620:	c5 7e 7f 8c 24 e0 00 	vmovdqu %ymm9,0xe0(%rsp)
  121627:	00 00 
  121629:	c5 fe 7f a4 24 00 01 	vmovdqu %ymm4,0x100(%rsp)
  121630:	00 00 
  121632:	c5 fe 7f 8c 24 20 01 	vmovdqu %ymm1,0x120(%rsp)
  121639:	00 00 
  12163b:	c5 fe 7f 84 24 40 01 	vmovdqu %ymm0,0x140(%rsp)
  121642:	00 00 
  121644:	48 8b 94 24 f8 02 00 	mov    0x2f8(%rsp),%rdx
  12164b:	00 
  12164c:	41 83 e0 7f          	and    $0x7f,%r8d
  121650:	31 f6                	xor    %esi,%esi
  121652:	48 bf 00 00 00 00 00 	movabs $0x8000000000000000,%rdi
  121659:	00 00 80 
  12165c:	0f 1f 40 00          	nopl   0x0(%rax)
  121660:	4c 63 54 b4 60       	movslq 0x60(%rsp,%rsi,4),%r10
  121665:	4d 89 d3             	mov    %r10,%r11
  121668:	49 c1 fb 3f          	sar    $0x3f,%r11
  12166c:	44 89 c1             	mov    %r8d,%ecx
  12166f:	4d 0f a5 d3          	shld   %cl,%r10,%r11
  121673:	49 d3 e2             	shl    %cl,%r10
  121676:	31 c0                	xor    %eax,%eax
  121678:	41 f6 c0 40          	test   $0x40,%r8b
  12167c:	4d 0f 45 da          	cmovne %r10,%r11
  121680:	41 b9 00 00 00 00    	mov    $0x0,%r9d
  121686:	4d 0f 44 ca          	cmove  %r10,%r9
  12168a:	4c 89 c9             	mov    %r9,%rcx
  12168d:	48 01 f9             	add    %rdi,%rcx
  121690:	49 83 d3 00          	adc    $0x0,%r11
  121694:	0f 85 e5 f7 ff ff    	jne    120e7f <apeiron::engine::kern::nq::lut::code_select_64rows_entries_avx2+0x8f>
  12169a:	4c 63 54 b4 64       	movslq 0x64(%rsp,%rsi,4),%r10
  12169f:	4d 89 d3             	mov    %r10,%r11
  1216a2:	49 c1 fb 3f          	sar    $0x3f,%r11
  1216a6:	44 89 c1             	mov    %r8d,%ecx
  1216a9:	4d 0f a5 d3          	shld   %cl,%r10,%r11
  1216ad:	49 d3 e2             	shl    %cl,%r10
  1216b0:	31 c0                	xor    %eax,%eax
  1216b2:	41 f6 c0 40          	test   $0x40,%r8b
  1216b6:	4d 0f 45 da          	cmovne %r10,%r11
  1216ba:	4c 89 0c f2          	mov    %r9,(%rdx,%rsi,8)
  1216be:	b9 00 00 00 00       	mov    $0x0,%ecx
  1216c3:	49 0f 44 ca          	cmove  %r10,%rcx
  1216c7:	49 89 c9             	mov    %rcx,%r9
  1216ca:	49 01 f9             	add    %rdi,%r9
  1216cd:	49 83 d3 00          	adc    $0x0,%r11
  1216d1:	0f 85 a8 f7 ff ff    	jne    120e7f <apeiron::engine::kern::nq::lut::code_select_64rows_entries_avx2+0x8f>
  1216d7:	48 89 4c f2 08       	mov    %rcx,0x8(%rdx,%rsi,8)
  1216dc:	48 83 c6 02          	add    $0x2,%rsi
  1216e0:	48 83 fe 40          	cmp    $0x40,%rsi
  1216e4:	0f 85 76 ff ff ff    	jne    121660 <apeiron::engine::kern::nq::lut::code_select_64rows_entries_avx2+0x870>
  1216ea:	b0 01                	mov    $0x1,%al
  1216ec:	e9 8e f7 ff ff       	jmp    120e7f <apeiron::engine::kern::nq::lut::code_select_64rows_entries_avx2+0x8f>
  1216f1:	48 8d 15 58 eb 10 00 	lea    0x10eb58(%rip),%rdx        # 230250 <anon.79ec5300fdca0ab7fe63a68aaafc3478.102.llvm.161837911877889781+0x270>
  1216f8:	48 89 f7             	mov    %rsi,%rdi
  1216fb:	48 8b 34 24          	mov    (%rsp),%rsi
  1216ff:	c5 f8 77             	vzeroupper
  121702:	ff 15 90 79 11 00    	call   *0x117990(%rip)        # 239098 <_DYNAMIC+0x578>
  121708:	cc                   	int3
  121709:	cc                   	int3
  12170a:	cc                   	int3
  12170b:	cc                   	int3
  12170c:	cc                   	int3
  12170d:	cc                   	int3
  12170e:	cc                   	int3
  12170f:	cc                   	int3

