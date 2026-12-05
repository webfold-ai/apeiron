000000000017eec0 <apeiron::engine::attn::i8::attn_core_i8_group_avx2_inner>:
  17eec0:	55                   	push   %rbp
  17eec1:	48 89 e5             	mov    %rsp,%rbp
  17eec4:	41 57                	push   %r15
  17eec6:	41 56                	push   %r14
  17eec8:	41 55                	push   %r13
  17eeca:	41 54                	push   %r12
  17eecc:	53                   	push   %rbx
  17eecd:	48 83 e4 e0          	and    $0xffffffffffffffe0,%rsp
  17eed1:	48 81 ec e0 0f 00 00 	sub    $0xfe0,%rsp
  17eed8:	48 c7 04 24 00 00 00 	movq   $0x0,(%rsp)
  17eedf:	00 
  17eee0:	48 81 ec 40 0d 00 00 	sub    $0xd40,%rsp
  17eee7:	4d 89 c5             	mov    %r8,%r13
  17eeea:	49 89 cf             	mov    %rcx,%r15
  17eeed:	48 89 d1             	mov    %rdx,%rcx
  17eef0:	4c 8b 45 40          	mov    0x40(%rbp),%r8
  17eef4:	4c 89 f8             	mov    %r15,%rax
  17eef7:	49 f7 e0             	mul    %r8
  17eefa:	70 12                	jo     17ef0e <apeiron::engine::attn::i8::attn_core_i8_group_avx2_inner+0x4e>
  17eefc:	48 89 f3             	mov    %rsi,%rbx
  17eeff:	48 89 c6             	mov    %rax,%rsi
  17ef02:	4c 8b 55 48          	mov    0x48(%rbp),%r10
  17ef06:	4c 89 d0             	mov    %r10,%rax
  17ef09:	49 f7 e0             	mul    %r8
  17ef0c:	71 1d                	jno    17ef2b <apeiron::engine::attn::i8::attn_core_i8_group_avx2_inner+0x6b>
  17ef0e:	48 c7 07 08 00 00 00 	movq   $0x8,(%rdi)
  17ef15:	48 89 47 08          	mov    %rax,0x8(%rdi)
  17ef19:	48 8d 65 d8          	lea    -0x28(%rbp),%rsp
  17ef1d:	5b                   	pop    %rbx
  17ef1e:	41 5c                	pop    %r12
  17ef20:	41 5d                	pop    %r13
  17ef22:	41 5e                	pop    %r14
  17ef24:	41 5f                	pop    %r15
  17ef26:	5d                   	pop    %rbp
  17ef27:	c5 f8 77             	vzeroupper
  17ef2a:	c3                   	ret
  17ef2b:	49 89 fe             	mov    %rdi,%r14
  17ef2e:	4d 85 c0             	test   %r8,%r8
  17ef31:	0f 95 c2             	setne  %dl
  17ef34:	4d 85 ff             	test   %r15,%r15
  17ef37:	40 0f 95 c7          	setne  %dil
  17ef3b:	40 20 d7             	and    %dl,%dil
  17ef3e:	41 f6 c0 07          	test   $0x7,%r8b
  17ef42:	0f 94 c2             	sete   %dl
  17ef45:	40 84 d7             	test   %dl,%dil
  17ef48:	74 37                	je     17ef81 <apeiron::engine::attn::i8::attn_core_i8_group_avx2_inner+0xc1>
  17ef4a:	48 39 45 18          	cmp    %rax,0x18(%rbp)
  17ef4e:	4c 89 f2             	mov    %r14,%rdx
  17ef51:	72 25                	jb     17ef78 <apeiron::engine::attn::i8::attn_core_i8_group_avx2_inner+0xb8>
  17ef53:	49 39 c1             	cmp    %rax,%r9
  17ef56:	72 20                	jb     17ef78 <apeiron::engine::attn::i8::attn_core_i8_group_avx2_inner+0xb8>
  17ef58:	48 39 f1             	cmp    %rsi,%rcx
  17ef5b:	75 1b                	jne    17ef78 <apeiron::engine::attn::i8::attn_core_i8_group_avx2_inner+0xb8>
  17ef5d:	4c 8b 65 60          	mov    0x60(%rbp),%r12
  17ef61:	49 39 f4             	cmp    %rsi,%r12
  17ef64:	75 12                	jne    17ef78 <apeiron::engine::attn::i8::attn_core_i8_group_avx2_inner+0xb8>
  17ef66:	4c 39 55 28          	cmp    %r10,0x28(%rbp)
  17ef6a:	0f 93 c0             	setae  %al
  17ef6d:	4c 39 55 38          	cmp    %r10,0x38(%rbp)
  17ef71:	0f 93 c1             	setae  %cl
  17ef74:	84 c8                	test   %cl,%al
  17ef76:	75 12                	jne    17ef8a <apeiron::engine::attn::i8::attn_core_i8_group_avx2_inner+0xca>
  17ef78:	48 c7 02 00 00 00 00 	movq   $0x0,(%rdx)
  17ef7f:	eb 98                	jmp    17ef19 <apeiron::engine::attn::i8::attn_core_i8_group_avx2_inner+0x59>
  17ef81:	49 c7 06 00 00 00 00 	movq   $0x0,(%r14)
  17ef88:	eb 8f                	jmp    17ef19 <apeiron::engine::attn::i8::attn_core_i8_group_avx2_inner+0x59>
  17ef8a:	48 8d bc 24 08 0d 00 	lea    0xd08(%rsp),%rdi
  17ef91:	00 
  17ef92:	ba 00 10 00 00       	mov    $0x1000,%edx
  17ef97:	48 89 7c 24 28       	mov    %rdi,0x28(%rsp)
  17ef9c:	31 f6                	xor    %esi,%esi
  17ef9e:	ff 15 24 a1 0b 00    	call   *0xba124(%rip)        # 2390c8 <memset@GLIBC_2.2.5>
  17efa4:	c5 f8 57 c0          	vxorps %xmm0,%xmm0,%xmm0
  17efa8:	c5 fc 29 84 24 a0 0c 	vmovaps %ymm0,0xca0(%rsp)
  17efaf:	00 00 
  17efb1:	c5 fc 29 84 24 80 0c 	vmovaps %ymm0,0xc80(%rsp)
  17efb8:	00 00 
  17efba:	c5 fc 29 84 24 e0 0c 	vmovaps %ymm0,0xce0(%rsp)
  17efc1:	00 00 
  17efc3:	c5 fc 29 84 24 c0 0c 	vmovaps %ymm0,0xcc0(%rsp)
  17efca:	00 00 
  17efcc:	48 c7 84 24 e8 01 00 	movq   $0x0,0x1e8(%rsp)
  17efd3:	00 00 00 00 00 
  17efd8:	48 c7 84 24 f0 01 00 	movq   $0x4,0x1f0(%rsp)
  17efdf:	00 04 00 00 00 
  17efe4:	48 c7 84 24 f8 01 00 	movq   $0x0,0x1f8(%rsp)
  17efeb:	00 00 00 00 00 
  17eff0:	48 c7 84 24 98 01 00 	movq   $0x0,0x198(%rsp)
  17eff7:	00 00 00 00 00 
  17effc:	48 c7 84 24 a0 01 00 	movq   $0x4,0x1a0(%rsp)
  17f003:	00 04 00 00 00 
  17f008:	48 c7 84 24 a8 01 00 	movq   $0x0,0x1a8(%rsp)
  17f00f:	00 00 00 00 00 
  17f014:	48 c7 84 24 b0 01 00 	movq   $0x0,0x1b0(%rsp)
  17f01b:	00 00 00 00 00 
  17f020:	48 c7 84 24 b8 01 00 	movq   $0x4,0x1b8(%rsp)
  17f027:	00 04 00 00 00 
  17f02c:	48 c7 84 24 c0 01 00 	movq   $0x0,0x1c0(%rsp)
  17f033:	00 00 00 00 00 
  17f038:	49 81 fc 01 04 00 00 	cmp    $0x401,%r12
  17f03f:	72 22                	jb     17f063 <apeiron::engine::attn::i8::attn_core_i8_group_avx2_inner+0x1a3>
  17f041:	48 8d bc 24 e8 01 00 	lea    0x1e8(%rsp),%rdi
  17f048:	00 
  17f049:	4c 89 e6             	mov    %r12,%rsi
  17f04c:	31 d2                	xor    %edx,%edx
  17f04e:	c5 f8 77             	vzeroupper
  17f051:	e8 da 95 f8 ff       	call   108630 <<alloc::vec::Vec<apeiron::engine::num::fp::F32>>::resize>
  17f056:	48 8b 84 24 f0 01 00 	mov    0x1f0(%rsp),%rax
  17f05d:	00 
  17f05e:	48 89 44 24 28       	mov    %rax,0x28(%rsp)
  17f063:	49 83 ff 11          	cmp    $0x11,%r15
  17f067:	73 1d                	jae    17f086 <apeiron::engine::attn::i8::attn_core_i8_group_avx2_inner+0x1c6>
  17f069:	48 8d 84 24 80 0c 00 	lea    0xc80(%rsp),%rax
  17f070:	00 
  17f071:	48 89 44 24 38       	mov    %rax,0x38(%rsp)
  17f076:	4c 8d 9c 24 c0 0c 00 	lea    0xcc0(%rsp),%r11
  17f07d:	00 
  17f07e:	4d 89 fa             	mov    %r15,%r10
  17f081:	4d 89 fc             	mov    %r15,%r12
  17f084:	eb 4c                	jmp    17f0d2 <apeiron::engine::attn::i8::attn_core_i8_group_avx2_inner+0x212>
  17f086:	48 8d bc 24 98 01 00 	lea    0x198(%rsp),%rdi
  17f08d:	00 
  17f08e:	4c 89 fe             	mov    %r15,%rsi
  17f091:	31 d2                	xor    %edx,%edx
  17f093:	c5 f8 77             	vzeroupper
  17f096:	e8 95 95 f8 ff       	call   108630 <<alloc::vec::Vec<apeiron::engine::num::fp::F32>>::resize>
  17f09b:	48 8b 84 24 a0 01 00 	mov    0x1a0(%rsp),%rax
  17f0a2:	00 
  17f0a3:	48 89 44 24 38       	mov    %rax,0x38(%rsp)
  17f0a8:	4c 8b a4 24 a8 01 00 	mov    0x1a8(%rsp),%r12
  17f0af:	00 
  17f0b0:	48 8d bc 24 b0 01 00 	lea    0x1b0(%rsp),%rdi
  17f0b7:	00 
  17f0b8:	4c 89 fe             	mov    %r15,%rsi
  17f0bb:	31 d2                	xor    %edx,%edx
  17f0bd:	e8 6e 95 f8 ff       	call   108630 <<alloc::vec::Vec<apeiron::engine::num::fp::F32>>::resize>
  17f0c2:	4c 8b 9c 24 b8 01 00 	mov    0x1b8(%rsp),%r11
  17f0c9:	00 
  17f0ca:	4c 8b 94 24 c0 01 00 	mov    0x1c0(%rsp),%r10
  17f0d1:	00 
  17f0d2:	48 83 7d 28 00       	cmpq   $0x0,0x28(%rbp)
  17f0d7:	0f 84 50 3a 00 00    	je     182b2d <apeiron::engine::attn::i8::attn_core_i8_group_avx2_inner+0x3c6d>
  17f0dd:	48 8b 45 20          	mov    0x20(%rbp),%rax
  17f0e1:	48 8b 4d 40          	mov    0x40(%rbp),%rcx
  17f0e5:	48 89 ca             	mov    %rcx,%rdx
  17f0e8:	48 c1 ea 03          	shr    $0x3,%rdx
  17f0ec:	c5 fa 10 6d 50       	vmovss 0x50(%rbp),%xmm5
  17f0f1:	c5 d2 59 00          	vmulss (%rax),%xmm5,%xmm0
  17f0f5:	48 83 fa 01          	cmp    $0x1,%rdx
  17f0f9:	48 89 d6             	mov    %rdx,%rsi
  17f0fc:	48 83 d6 00          	adc    $0x0,%rsi
  17f100:	48 83 7d 38 00       	cmpq   $0x0,0x38(%rbp)
  17f105:	0f 84 0a 02 00 00    	je     17f315 <apeiron::engine::attn::i8::attn_core_i8_group_avx2_inner+0x455>
  17f10b:	48 89 94 24 90 01 00 	mov    %rdx,0x190(%rsp)
  17f112:	00 
  17f113:	48 89 d8             	mov    %rbx,%rax
  17f116:	48 bb fe ff ff ff ff 	movabs $0x1ffffffffffffffe,%rbx
  17f11d:	ff ff 1f 
  17f120:	48 8d 56 ff          	lea    -0x1(%rsi),%rdx
  17f124:	48 89 94 24 d8 00 00 	mov    %rdx,0xd8(%rsp)
  17f12b:	00 
  17f12c:	48 89 74 24 40       	mov    %rsi,0x40(%rsp)
  17f131:	48 21 f3             	and    %rsi,%rbx
  17f134:	48 89 44 24 48       	mov    %rax,0x48(%rsp)
  17f139:	48 83 c0 20          	add    $0x20,%rax
  17f13d:	48 8d 0c 8d 00 00 00 	lea    0x0(,%rcx,4),%rcx
  17f144:	00 
  17f145:	48 89 4c 24 50       	mov    %rcx,0x50(%rsp)
  17f14a:	48 8b 4c 24 28       	mov    0x28(%rsp),%rcx
  17f14f:	48 83 c1 20          	add    $0x20,%rcx
  17f153:	31 f6                	xor    %esi,%esi
  17f155:	48 8d 15 bc 36 0b 00 	lea    0xb36bc(%rip),%rdx        # 232818 <anon.663774b463541892a8f46efe3b691bd7.51.llvm.15923113548639754880+0x2d0>
  17f15c:	48 89 54 24 20       	mov    %rdx,0x20(%rsp)
  17f161:	eb 3f                	jmp    17f1a2 <apeiron::engine::attn::i8::attn_core_i8_group_avx2_inner+0x2e2>
  17f163:	45 31 c0             	xor    %r8d,%r8d
  17f166:	4c 8b 4c 24 28       	mov    0x28(%rsp),%r9
  17f16b:	49 8d 3c b9          	lea    (%r9,%rdi,4),%rdi
  17f16f:	48 8b 55 10          	mov    0x10(%rbp),%rdx
  17f173:	c4 a2 7d 21 14 c2    	vpmovsxbd (%rdx,%r8,8),%ymm2
  17f179:	c5 fc 5b d2          	vcvtdq2ps %ymm2,%ymm2
  17f17d:	49 c1 e0 05          	shl    $0x5,%r8
  17f181:	c5 f4 59 ca          	vmulps %ymm2,%ymm1,%ymm1
  17f185:	c4 a1 7c 11 0c 07    	vmovups %ymm1,(%rdi,%r8,1)
  17f18b:	48 ff c6             	inc    %rsi
  17f18e:	48 8b 7c 24 50       	mov    0x50(%rsp),%rdi
  17f193:	48 01 f8             	add    %rdi,%rax
  17f196:	48 01 f9             	add    %rdi,%rcx
  17f199:	4c 39 fe             	cmp    %r15,%rsi
  17f19c:	0f 84 88 01 00 00    	je     17f32a <apeiron::engine::attn::i8::attn_core_i8_group_avx2_inner+0x46a>
  17f1a2:	48 89 f7             	mov    %rsi,%rdi
  17f1a5:	48 0f af 7d 40       	imul   0x40(%rbp),%rdi
  17f1aa:	48 83 bc 24 d8 00 00 	cmpq   $0x0,0xd8(%rsp)
  17f1b1:	00 00 
  17f1b3:	74 4a                	je     17f1ff <apeiron::engine::attn::i8::attn_core_i8_group_avx2_inner+0x33f>
  17f1b5:	c5 f0 57 c9          	vxorps %xmm1,%xmm1,%xmm1
  17f1b9:	49 89 c1             	mov    %rax,%r9
  17f1bc:	45 31 c0             	xor    %r8d,%r8d
  17f1bf:	90                   	nop
  17f1c0:	c4 82 7d 21 54 c5 00 	vpmovsxbd 0x0(%r13,%r8,8),%ymm2
  17f1c7:	c5 fc 5b d2          	vcvtdq2ps %ymm2,%ymm2
  17f1cb:	c4 c1 6c 59 51 e0    	vmulps -0x20(%r9),%ymm2,%ymm2
  17f1d1:	c4 82 7d 21 5c c5 08 	vpmovsxbd 0x8(%r13,%r8,8),%ymm3
  17f1d8:	c5 f4 58 ca          	vaddps %ymm2,%ymm1,%ymm1
  17f1dc:	c5 fc 5b d3          	vcvtdq2ps %ymm3,%ymm2
  17f1e0:	c4 c1 6c 59 11       	vmulps (%r9),%ymm2,%ymm2
  17f1e5:	c5 f4 58 ca          	vaddps %ymm2,%ymm1,%ymm1
  17f1e9:	49 83 c0 02          	add    $0x2,%r8
  17f1ed:	49 83 c1 40          	add    $0x40,%r9
  17f1f1:	4c 39 c3             	cmp    %r8,%rbx
  17f1f4:	75 ca                	jne    17f1c0 <apeiron::engine::attn::i8::attn_core_i8_group_avx2_inner+0x300>
  17f1f6:	f6 44 24 40 01       	testb  $0x1,0x40(%rsp)
  17f1fb:	75 09                	jne    17f206 <apeiron::engine::attn::i8::attn_core_i8_group_avx2_inner+0x346>
  17f1fd:	eb 29                	jmp    17f228 <apeiron::engine::attn::i8::attn_core_i8_group_avx2_inner+0x368>
  17f1ff:	c5 f0 57 c9          	vxorps %xmm1,%xmm1,%xmm1
  17f203:	45 31 c0             	xor    %r8d,%r8d
  17f206:	4c 8b 4c 24 48       	mov    0x48(%rsp),%r9
  17f20b:	4d 8d 0c b9          	lea    (%r9,%rdi,4),%r9
  17f20f:	c4 82 7d 21 54 c5 00 	vpmovsxbd 0x0(%r13,%r8,8),%ymm2
  17f216:	49 c1 e0 05          	shl    $0x5,%r8
  17f21a:	c5 fc 5b d2          	vcvtdq2ps %ymm2,%ymm2
  17f21e:	c4 81 6c 59 14 01    	vmulps (%r9,%r8,1),%ymm2,%ymm2
  17f224:	c5 f4 58 ca          	vaddps %ymm2,%ymm1,%ymm1
  17f228:	c4 e3 7d 19 ca 01    	vextractf128 $0x1,%ymm1,%xmm2
  17f22e:	c5 fa 16 d9          	vmovshdup %xmm1,%xmm3
  17f232:	c5 e2 58 d9          	vaddss %xmm1,%xmm3,%xmm3
  17f236:	c5 f1 c6 e1 01       	vshufpd $0x1,%xmm1,%xmm1,%xmm4
  17f23b:	c5 e2 58 dc          	vaddss %xmm4,%xmm3,%xmm3
  17f23f:	c5 f0 c6 c9 ff       	vshufps $0xff,%xmm1,%xmm1,%xmm1
  17f244:	c5 e2 58 c9          	vaddss %xmm1,%xmm3,%xmm1
  17f248:	c5 f2 58 ca          	vaddss %xmm2,%xmm1,%xmm1
  17f24c:	c5 fa 16 da          	vmovshdup %xmm2,%xmm3
  17f250:	c5 f2 58 cb          	vaddss %xmm3,%xmm1,%xmm1
  17f254:	c5 e9 c6 da 01       	vshufpd $0x1,%xmm2,%xmm2,%xmm3
  17f259:	c5 f2 58 cb          	vaddss %xmm3,%xmm1,%xmm1
  17f25d:	c5 e8 c6 d2 ff       	vshufps $0xff,%xmm2,%xmm2,%xmm2
  17f262:	c5 f2 58 ca          	vaddss %xmm2,%xmm1,%xmm1
  17f266:	c5 fa 59 c9          	vmulss %xmm1,%xmm0,%xmm1
  17f26a:	c4 c1 79 7e c8       	vmovd  %xmm1,%r8d
  17f26f:	45 01 c0             	add    %r8d,%r8d
  17f272:	41 81 f8 00 00 00 ff 	cmp    $0xff000000,%r8d
  17f279:	0f 83 bf 37 00 00    	jae    182a3e <apeiron::engine::attn::i8::attn_core_i8_group_avx2_inner+0x3b7e>
  17f27f:	4c 39 e6             	cmp    %r12,%rsi
  17f282:	0f 84 55 38 00 00    	je     182add <apeiron::engine::attn::i8::attn_core_i8_group_avx2_inner+0x3c1d>
  17f288:	4c 8b 44 24 38       	mov    0x38(%rsp),%r8
  17f28d:	c4 c1 7a 11 0c b0    	vmovss %xmm1,(%r8,%rsi,4)
  17f293:	4c 39 d6             	cmp    %r10,%rsi
  17f296:	0f 84 4b 38 00 00    	je     182ae7 <apeiron::engine::attn::i8::attn_core_i8_group_avx2_inner+0x3c27>
  17f29c:	41 c7 04 b3 00 00 80 	movl   $0x3f800000,(%r11,%rsi,4)
  17f2a3:	3f 
  17f2a4:	4c 8b 45 30          	mov    0x30(%rbp),%r8
  17f2a8:	c4 c2 7d 18 08       	vbroadcastss (%r8),%ymm1
  17f2ad:	48 83 bc 24 d8 00 00 	cmpq   $0x0,0xd8(%rsp)
  17f2b4:	00 00 
  17f2b6:	0f 84 a7 fe ff ff    	je     17f163 <apeiron::engine::attn::i8::attn_core_i8_group_avx2_inner+0x2a3>
  17f2bc:	49 89 c9             	mov    %rcx,%r9
  17f2bf:	45 31 c0             	xor    %r8d,%r8d
  17f2c2:	48 8b 55 10          	mov    0x10(%rbp),%rdx
  17f2c6:	66 2e 0f 1f 84 00 00 	cs nopw 0x0(%rax,%rax,1)
  17f2cd:	00 00 00 
  17f2d0:	c4 a2 7d 21 14 c2    	vpmovsxbd (%rdx,%r8,8),%ymm2
  17f2d6:	c5 fc 5b d2          	vcvtdq2ps %ymm2,%ymm2
  17f2da:	c5 f4 59 d2          	vmulps %ymm2,%ymm1,%ymm2
  17f2de:	c4 c1 7c 11 51 e0    	vmovups %ymm2,-0x20(%r9)
  17f2e4:	c4 a2 7d 21 54 c2 08 	vpmovsxbd 0x8(%rdx,%r8,8),%ymm2
  17f2eb:	c5 fc 5b d2          	vcvtdq2ps %ymm2,%ymm2
  17f2ef:	c5 f4 59 d2          	vmulps %ymm2,%ymm1,%ymm2
  17f2f3:	c4 c1 7c 11 11       	vmovups %ymm2,(%r9)
  17f2f8:	49 83 c0 02          	add    $0x2,%r8
  17f2fc:	49 83 c1 40          	add    $0x40,%r9
  17f300:	4c 39 c3             	cmp    %r8,%rbx
  17f303:	75 cb                	jne    17f2d0 <apeiron::engine::attn::i8::attn_core_i8_group_avx2_inner+0x410>
  17f305:	f6 44 24 40 01       	testb  $0x1,0x40(%rsp)
  17f30a:	0f 85 56 fe ff ff    	jne    17f166 <apeiron::engine::attn::i8::attn_core_i8_group_avx2_inner+0x2a6>
  17f310:	e9 76 fe ff ff       	jmp    17f18b <apeiron::engine::attn::i8::attn_core_i8_group_avx2_inner+0x2cb>
  17f315:	48 83 f9 10          	cmp    $0x10,%rcx
  17f319:	0f 83 63 36 00 00    	jae    182982 <apeiron::engine::attn::i8::attn_core_i8_group_avx2_inner+0x3ac2>
  17f31f:	c5 f0 57 c9          	vxorps %xmm1,%xmm1,%xmm1
  17f323:	31 c0                	xor    %eax,%eax
  17f325:	e9 a9 36 00 00       	jmp    1829d3 <apeiron::engine::attn::i8::attn_core_i8_group_avx2_inner+0x3b13>
  17f32a:	4c 89 9c 24 c8 00 00 	mov    %r11,0xc8(%rsp)
  17f331:	00 
  17f332:	48 8b 45 48          	mov    0x48(%rbp),%rax
  17f336:	48 83 c0 f7          	add    $0xfffffffffffffff7,%rax
  17f33a:	ba 01 00 00 00       	mov    $0x1,%edx
  17f33f:	48 83 f8 f7          	cmp    $0xfffffffffffffff7,%rax
  17f343:	4c 89 74 24 58       	mov    %r14,0x58(%rsp)
  17f348:	4c 89 bc 24 d0 00 00 	mov    %r15,0xd0(%rsp)
  17f34f:	00 
  17f350:	4c 8b 5d 10          	mov    0x10(%rbp),%r11
  17f354:	4c 89 64 24 18       	mov    %r12,0x18(%rsp)
  17f359:	0f 87 29 30 00 00    	ja     182388 <apeiron::engine::attn::i8::attn_core_i8_group_avx2_inner+0x34c8>
  17f35f:	48 8b 44 24 50       	mov    0x50(%rsp),%rax
  17f364:	48 8d 14 40          	lea    (%rax,%rax,2),%rdx
  17f368:	48 8b 44 24 48       	mov    0x48(%rsp),%rax
  17f36d:	48 8d 0c 10          	lea    (%rax,%rdx,1),%rcx
  17f371:	48 89 8c 24 10 06 00 	mov    %rcx,0x610(%rsp)
  17f378:	00 
  17f379:	48 8b 4d 40          	mov    0x40(%rbp),%rcx
  17f37d:	48 89 ce             	mov    %rcx,%rsi
  17f380:	48 c1 e6 04          	shl    $0x4,%rsi
  17f384:	48 89 b4 24 b8 05 00 	mov    %rsi,0x5b8(%rsp)
  17f38b:	00 
  17f38c:	48 8d 34 cd 00 00 00 	lea    0x0(,%rcx,8),%rsi
  17f393:	00 
  17f394:	48 89 b4 24 e8 05 00 	mov    %rsi,0x5e8(%rsp)
  17f39b:	00 
  17f39c:	48 8d 34 c8          	lea    (%rax,%rcx,8),%rsi
  17f3a0:	48 89 b4 24 08 06 00 	mov    %rsi,0x608(%rsp)
  17f3a7:	00 
  17f3a8:	48 8d 04 88          	lea    (%rax,%rcx,4),%rax
  17f3ac:	48 89 84 24 00 06 00 	mov    %rax,0x600(%rsp)
  17f3b3:	00 
  17f3b4:	48 8d 04 09          	lea    (%rcx,%rcx,1),%rax
  17f3b8:	48 89 84 24 78 02 00 	mov    %rax,0x278(%rsp)
  17f3bf:	00 
  17f3c0:	49 8d 44 4d 00       	lea    0x0(%r13,%rcx,2),%rax
  17f3c5:	48 89 84 24 70 02 00 	mov    %rax,0x270(%rsp)
  17f3cc:	00 
  17f3cd:	49 8d 34 cb          	lea    (%r11,%rcx,8),%rsi
  17f3d1:	48 89 f0             	mov    %rsi,%rax
  17f3d4:	48 29 c8             	sub    %rcx,%rax
  17f3d7:	48 89 84 24 80 00 00 	mov    %rax,0x80(%rsp)
  17f3de:	00 
  17f3df:	48 8d 04 49          	lea    (%rcx,%rcx,2),%rax
  17f3e3:	4d 8d 04 43          	lea    (%r11,%rax,2),%r8
  17f3e7:	4c 89 44 24 70       	mov    %r8,0x70(%rsp)
  17f3ec:	4c 8d 04 89          	lea    (%rcx,%rcx,4),%r8
  17f3f0:	4d 01 d8             	add    %r11,%r8
  17f3f3:	4c 89 84 24 b8 00 00 	mov    %r8,0xb8(%rsp)
  17f3fa:	00 
  17f3fb:	4c 01 d8             	add    %r11,%rax
  17f3fe:	48 89 44 24 78       	mov    %rax,0x78(%rsp)
  17f403:	48 8b 44 24 28       	mov    0x28(%rsp),%rax
  17f408:	48 01 c2             	add    %rax,%rdx
  17f40b:	48 89 94 24 18 06 00 	mov    %rdx,0x618(%rsp)
  17f412:	00 
  17f413:	4a 8d 14 29          	lea    (%rcx,%r13,1),%rdx
  17f417:	48 89 94 24 88 01 00 	mov    %rdx,0x188(%rsp)
  17f41e:	00 
  17f41f:	49 8d 14 0b          	lea    (%r11,%rcx,1),%rdx
  17f423:	48 83 c2 08          	add    $0x8,%rdx
  17f427:	48 89 94 24 60 02 00 	mov    %rdx,0x260(%rsp)
  17f42e:	00 
  17f42f:	49 8d 14 8b          	lea    (%r11,%rcx,4),%rdx
  17f433:	48 89 94 24 b0 00 00 	mov    %rdx,0xb0(%rsp)
  17f43a:	00 
  17f43b:	49 8d 14 4b          	lea    (%r11,%rcx,2),%rdx
  17f43f:	48 89 54 24 68       	mov    %rdx,0x68(%rsp)
  17f444:	49 8d 14 0b          	lea    (%r11,%rcx,1),%rdx
  17f448:	48 89 54 24 60       	mov    %rdx,0x60(%rsp)
  17f44d:	48 8d 14 c8          	lea    (%rax,%rcx,8),%rdx
  17f451:	48 89 94 24 f8 05 00 	mov    %rdx,0x5f8(%rsp)
  17f458:	00 
  17f459:	48 8d 0c 88          	lea    (%rax,%rcx,4),%rcx
  17f45d:	48 89 8c 24 f0 05 00 	mov    %rcx,0x5f0(%rsp)
  17f464:	00 
  17f465:	48 83 c0 60          	add    $0x60,%rax
  17f469:	48 89 84 24 e0 05 00 	mov    %rax,0x5e0(%rsp)
  17f470:	00 
  17f471:	ba 01 00 00 00       	mov    $0x1,%edx
  17f476:	48 8d 05 6b 33 0b 00 	lea    0xb336b(%rip),%rax        # 2327e8 <anon.663774b463541892a8f46efe3b691bd7.51.llvm.15923113548639754880+0x2a0>
  17f47d:	48 89 44 24 20       	mov    %rax,0x20(%rsp)
  17f482:	4c 89 54 24 30       	mov    %r10,0x30(%rsp)
  17f487:	48 89 b4 24 c0 00 00 	mov    %rsi,0xc0(%rsp)
  17f48e:	00 
  17f48f:	4c 8b 4d 28          	mov    0x28(%rbp),%r9
  17f493:	4c 39 ca             	cmp    %r9,%rdx
  17f496:	0f 83 ff 36 00 00    	jae    182b9b <apeiron::engine::attn::i8::attn_core_i8_group_avx2_inner+0x3cdb>
  17f49c:	48 8b 45 20          	mov    0x20(%rbp),%rax
  17f4a0:	c5 d2 59 04 90       	vmulss (%rax,%rdx,4),%xmm5,%xmm0
  17f4a5:	c5 fa 11 84 24 e4 01 	vmovss %xmm0,0x1e4(%rsp)
  17f4ac:	00 00 
  17f4ae:	c5 fa 11 84 24 40 04 	vmovss %xmm0,0x440(%rsp)
  17f4b5:	00 00 
  17f4b7:	4c 8b 4d 38          	mov    0x38(%rbp),%r9
  17f4bb:	4c 39 ca             	cmp    %r9,%rdx
  17f4be:	4c 8b 44 24 40       	mov    0x40(%rsp),%r8
  17f4c3:	48 8b 45 30          	mov    0x30(%rbp),%rax
  17f4c7:	0f 83 d3 36 00 00    	jae    182ba0 <apeiron::engine::attn::i8::attn_core_i8_group_avx2_inner+0x3ce0>
  17f4cd:	4c 8d 72 01          	lea    0x1(%rdx),%r14
  17f4d1:	48 8b 4d 28          	mov    0x28(%rbp),%rcx
  17f4d5:	49 39 ce             	cmp    %rcx,%r14
  17f4d8:	0f 83 c7 36 00 00    	jae    182ba5 <apeiron::engine::attn::i8::attn_core_i8_group_avx2_inner+0x3ce5>
  17f4de:	c5 fa 10 04 90       	vmovss (%rax,%rdx,4),%xmm0
  17f4e3:	c5 f8 29 84 24 50 07 	vmovaps %xmm0,0x750(%rsp)
  17f4ea:	00 00 
  17f4ec:	48 8b 75 20          	mov    0x20(%rbp),%rsi
  17f4f0:	c5 d2 59 44 96 04    	vmulss 0x4(%rsi,%rdx,4),%xmm5,%xmm0
  17f4f6:	c5 fa 11 84 24 e0 01 	vmovss %xmm0,0x1e0(%rsp)
  17f4fd:	00 00 
  17f4ff:	c5 fa 11 84 24 44 04 	vmovss %xmm0,0x444(%rsp)
  17f506:	00 00 
  17f508:	4d 39 ce             	cmp    %r9,%r14
  17f50b:	0f 83 a1 36 00 00    	jae    182bb2 <apeiron::engine::attn::i8::attn_core_i8_group_avx2_inner+0x3cf2>
  17f511:	48 8d 7a 02          	lea    0x2(%rdx),%rdi
  17f515:	48 39 cf             	cmp    %rcx,%rdi
  17f518:	0f 83 99 36 00 00    	jae    182bb7 <apeiron::engine::attn::i8::attn_core_i8_group_avx2_inner+0x3cf7>
  17f51e:	c5 fa 10 44 90 04    	vmovss 0x4(%rax,%rdx,4),%xmm0
  17f524:	c5 f8 29 84 24 40 07 	vmovaps %xmm0,0x740(%rsp)
  17f52b:	00 00 
  17f52d:	c5 d2 59 44 96 08    	vmulss 0x8(%rsi,%rdx,4),%xmm5,%xmm0
  17f533:	c5 fa 11 84 24 dc 01 	vmovss %xmm0,0x1dc(%rsp)
  17f53a:	00 00 
  17f53c:	c5 fa 11 84 24 48 04 	vmovss %xmm0,0x448(%rsp)
  17f543:	00 00 
  17f545:	48 89 bc 24 a8 00 00 	mov    %rdi,0xa8(%rsp)
  17f54c:	00 
  17f54d:	4c 39 cf             	cmp    %r9,%rdi
  17f550:	0f 83 6b 36 00 00    	jae    182bc1 <apeiron::engine::attn::i8::attn_core_i8_group_avx2_inner+0x3d01>
  17f556:	48 8d 72 03          	lea    0x3(%rdx),%rsi
  17f55a:	48 39 ce             	cmp    %rcx,%rsi
  17f55d:	0f 83 68 36 00 00    	jae    182bcb <apeiron::engine::attn::i8::attn_core_i8_group_avx2_inner+0x3d0b>
  17f563:	c5 fa 10 44 90 08    	vmovss 0x8(%rax,%rdx,4),%xmm0
  17f569:	c5 f8 29 84 24 30 07 	vmovaps %xmm0,0x730(%rsp)
  17f570:	00 00 
  17f572:	48 8b 7d 20          	mov    0x20(%rbp),%rdi
  17f576:	c5 d2 59 44 97 0c    	vmulss 0xc(%rdi,%rdx,4),%xmm5,%xmm0
  17f57c:	c5 fa 11 84 24 d8 01 	vmovss %xmm0,0x1d8(%rsp)
  17f583:	00 00 
  17f585:	c5 fa 11 84 24 4c 04 	vmovss %xmm0,0x44c(%rsp)
  17f58c:	00 00 
  17f58e:	4c 39 ce             	cmp    %r9,%rsi
  17f591:	0f 83 39 36 00 00    	jae    182bd0 <apeiron::engine::attn::i8::attn_core_i8_group_avx2_inner+0x3d10>
  17f597:	48 8d 7a 04          	lea    0x4(%rdx),%rdi
  17f59b:	48 3b 7d 28          	cmp    0x28(%rbp),%rdi
  17f59f:	0f 83 42 36 00 00    	jae    182be7 <apeiron::engine::attn::i8::attn_core_i8_group_avx2_inner+0x3d27>
  17f5a5:	4c 89 d9             	mov    %r11,%rcx
  17f5a8:	4d 89 d3             	mov    %r10,%r11
  17f5ab:	c5 fa 10 44 90 0c    	vmovss 0xc(%rax,%rdx,4),%xmm0
  17f5b1:	c5 f8 29 84 24 20 07 	vmovaps %xmm0,0x720(%rsp)
  17f5b8:	00 00 
  17f5ba:	4c 8b 55 20          	mov    0x20(%rbp),%r10
  17f5be:	c4 c1 52 59 44 92 10 	vmulss 0x10(%r10,%rdx,4),%xmm5,%xmm0
  17f5c5:	c5 fa 11 84 24 d4 01 	vmovss %xmm0,0x1d4(%rsp)
  17f5cc:	00 00 
  17f5ce:	c5 fa 11 84 24 50 04 	vmovss %xmm0,0x450(%rsp)
  17f5d5:	00 00 
  17f5d7:	48 89 bc 24 a0 00 00 	mov    %rdi,0xa0(%rsp)
  17f5de:	00 
  17f5df:	4c 39 cf             	cmp    %r9,%rdi
  17f5e2:	0f 83 ed 35 00 00    	jae    182bd5 <apeiron::engine::attn::i8::attn_core_i8_group_avx2_inner+0x3d15>
  17f5e8:	48 8d 7a 05          	lea    0x5(%rdx),%rdi
  17f5ec:	48 3b 7d 28          	cmp    0x28(%rbp),%rdi
  17f5f0:	0f 83 f1 35 00 00    	jae    182be7 <apeiron::engine::attn::i8::attn_core_i8_group_avx2_inner+0x3d27>
  17f5f6:	c5 fa 10 44 90 10    	vmovss 0x10(%rax,%rdx,4),%xmm0
  17f5fc:	c5 f8 29 84 24 10 07 	vmovaps %xmm0,0x710(%rsp)
  17f603:	00 00 
  17f605:	c4 c1 52 59 44 92 14 	vmulss 0x14(%r10,%rdx,4),%xmm5,%xmm0
  17f60c:	c5 fa 11 84 24 d0 01 	vmovss %xmm0,0x1d0(%rsp)
  17f613:	00 00 
  17f615:	c5 fa 11 84 24 54 04 	vmovss %xmm0,0x454(%rsp)
  17f61c:	00 00 
  17f61e:	48 3b 7d 38          	cmp    0x38(%rbp),%rdi
  17f622:	0f 83 d5 35 00 00    	jae    182bfd <apeiron::engine::attn::i8::attn_core_i8_group_avx2_inner+0x3d3d>
  17f628:	4c 8d 52 06          	lea    0x6(%rdx),%r10
  17f62c:	4c 3b 55 28          	cmp    0x28(%rbp),%r10
  17f630:	0f 83 ae 35 00 00    	jae    182be4 <apeiron::engine::attn::i8::attn_core_i8_group_avx2_inner+0x3d24>
  17f636:	c5 fa 10 44 90 14    	vmovss 0x14(%rax,%rdx,4),%xmm0
  17f63c:	c5 f8 29 84 24 00 07 	vmovaps %xmm0,0x700(%rsp)
  17f643:	00 00 
  17f645:	48 8b 45 20          	mov    0x20(%rbp),%rax
  17f649:	c5 d2 59 44 90 18    	vmulss 0x18(%rax,%rdx,4),%xmm5,%xmm0
  17f64f:	c5 fa 11 84 24 cc 01 	vmovss %xmm0,0x1cc(%rsp)
  17f656:	00 00 
  17f658:	c5 fa 11 84 24 58 04 	vmovss %xmm0,0x458(%rsp)
  17f65f:	00 00 
  17f661:	4c 89 94 24 98 00 00 	mov    %r10,0x98(%rsp)
  17f668:	00 
  17f669:	4c 3b 55 38          	cmp    0x38(%rbp),%r10
  17f66d:	0f 83 82 35 00 00    	jae    182bf5 <apeiron::engine::attn::i8::attn_core_i8_group_avx2_inner+0x3d35>
  17f673:	4c 8d 52 07          	lea    0x7(%rdx),%r10
  17f677:	48 8b 45 28          	mov    0x28(%rbp),%rax
  17f67b:	49 39 c2             	cmp    %rax,%r10
  17f67e:	0f 83 7f 35 00 00    	jae    182c03 <apeiron::engine::attn::i8::attn_core_i8_group_avx2_inner+0x3d43>
  17f684:	4c 8b 4d 30          	mov    0x30(%rbp),%r9
  17f688:	c4 c1 7a 10 44 91 18 	vmovss 0x18(%r9,%rdx,4),%xmm0
  17f68f:	c5 f8 29 84 24 f0 06 	vmovaps %xmm0,0x6f0(%rsp)
  17f696:	00 00 
  17f698:	48 8b 45 20          	mov    0x20(%rbp),%rax
  17f69c:	c5 d2 59 44 90 1c    	vmulss 0x1c(%rax,%rdx,4),%xmm5,%xmm0
  17f6a2:	c5 fa 11 84 24 c8 01 	vmovss %xmm0,0x1c8(%rsp)
  17f6a9:	00 00 
  17f6ab:	c5 fa 11 84 24 5c 04 	vmovss %xmm0,0x45c(%rsp)
  17f6b2:	00 00 
  17f6b4:	4c 89 94 24 90 00 00 	mov    %r10,0x90(%rsp)
  17f6bb:	00 
  17f6bc:	48 8b 45 38          	mov    0x38(%rbp),%rax
  17f6c0:	49 39 c2             	cmp    %rax,%r10
  17f6c3:	0f 83 47 35 00 00    	jae    182c10 <apeiron::engine::attn::i8::attn_core_i8_group_avx2_inner+0x3d50>
  17f6c9:	c4 c1 7a 10 4c 91 1c 	vmovss 0x1c(%r9,%rdx,4),%xmm1
  17f6d0:	49 83 ff 04          	cmp    $0x4,%r15
  17f6d4:	4c 8b 8c 24 78 02 00 	mov    0x278(%rsp),%r9
  17f6db:	00 
  17f6dc:	c5 f8 29 8c 24 d0 08 	vmovaps %xmm1,0x8d0(%rsp)
  17f6e3:	00 00 
  17f6e5:	48 89 94 24 80 01 00 	mov    %rdx,0x180(%rsp)
  17f6ec:	00 
  17f6ed:	0f 83 70 10 00 00    	jae    180763 <apeiron::engine::attn::i8::attn_core_i8_group_avx2_inner+0x18a3>
  17f6f3:	4d 89 da             	mov    %r11,%r10
  17f6f6:	31 d2                	xor    %edx,%edx
  17f6f8:	4c 8b bc 24 d0 00 00 	mov    0xd0(%rsp),%r15
  17f6ff:	00 
  17f700:	4c 39 fa             	cmp    %r15,%rdx
  17f703:	0f 83 fd 2b 00 00    	jae    182306 <apeiron::engine::attn::i8::attn_core_i8_group_avx2_inner+0x3446>
  17f709:	49 89 d4             	mov    %rdx,%r12
  17f70c:	48 8b 44 24 18       	mov    0x18(%rsp),%rax
  17f711:	48 39 c2             	cmp    %rax,%rdx
  17f714:	48 0f 47 c2          	cmova  %rdx,%rax
  17f718:	48 89 84 24 a0 03 00 	mov    %rax,0x3a0(%rsp)
  17f71f:	00 
  17f720:	4c 39 d2             	cmp    %r10,%rdx
  17f723:	4c 89 d0             	mov    %r10,%rax
  17f726:	48 0f 47 c2          	cmova  %rdx,%rax
  17f72a:	48 89 84 24 80 03 00 	mov    %rax,0x380(%rsp)
  17f731:	00 
  17f732:	48 8b 4c 24 50       	mov    0x50(%rsp),%rcx
  17f737:	48 0f af ca          	imul   %rdx,%rcx
  17f73b:	48 8b 44 24 48       	mov    0x48(%rsp),%rax
  17f740:	4c 8d 1c 08          	lea    (%rax,%rcx,1),%r11
  17f744:	48 8b 84 24 e0 05 00 	mov    0x5e0(%rsp),%rax
  17f74b:	00 
  17f74c:	48 01 c8             	add    %rcx,%rax
  17f74f:	48 89 84 24 c0 03 00 	mov    %rax,0x3c0(%rsp)
  17f756:	00 
  17f757:	48 03 4c 24 28       	add    0x28(%rsp),%rcx
  17f75c:	48 89 8c 24 e0 03 00 	mov    %rcx,0x3e0(%rsp)
  17f763:	00 
  17f764:	eb 52                	jmp    17f7b8 <apeiron::engine::attn::i8::attn_core_i8_group_avx2_inner+0x8f8>
  17f766:	48 8b 44 24 38       	mov    0x38(%rsp),%rax
  17f76b:	c5 f8 28 84 24 80 05 	vmovaps 0x580(%rsp),%xmm0
  17f772:	00 00 
  17f774:	c4 a1 7a 11 04 a0    	vmovss %xmm0,(%rax,%r12,4)
  17f77a:	49 ff c4             	inc    %r12
  17f77d:	48 8b 44 24 50       	mov    0x50(%rsp),%rax
  17f782:	4c 8b 9c 24 40 03 00 	mov    0x340(%rsp),%r11
  17f789:	00 
  17f78a:	49 01 c3             	add    %rax,%r11
  17f78d:	48 01 84 24 c0 03 00 	add    %rax,0x3c0(%rsp)
  17f794:	00 
  17f795:	48 01 84 24 e0 03 00 	add    %rax,0x3e0(%rsp)
  17f79c:	00 
  17f79d:	4c 8b bc 24 d0 00 00 	mov    0xd0(%rsp),%r15
  17f7a4:	00 
  17f7a5:	4d 39 fc             	cmp    %r15,%r12
  17f7a8:	4c 8b 54 24 30       	mov    0x30(%rsp),%r10
  17f7ad:	4c 8b 44 24 40       	mov    0x40(%rsp),%r8
  17f7b2:	0f 84 4e 2b 00 00    	je     182306 <apeiron::engine::attn::i8::attn_core_i8_group_avx2_inner+0x3446>
  17f7b8:	c5 f8 57 c0          	vxorps %xmm0,%xmm0,%xmm0
  17f7bc:	4c 89 d8             	mov    %r11,%rax
  17f7bf:	c5 f0 57 c9          	vxorps %xmm1,%xmm1,%xmm1
  17f7c3:	c5 e8 57 d2          	vxorps %xmm2,%xmm2,%xmm2
  17f7c7:	c5 e0 57 db          	vxorps %xmm3,%xmm3,%xmm3
  17f7cb:	c5 d0 57 ed          	vxorps %xmm5,%xmm5,%xmm5
  17f7cf:	c5 c0 57 ff          	vxorps %xmm7,%xmm7,%xmm7
  17f7d3:	c5 c8 57 f6          	vxorps %xmm6,%xmm6,%xmm6
  17f7d7:	c5 d8 57 e4          	vxorps %xmm4,%xmm4,%xmm4
  17f7db:	31 c9                	xor    %ecx,%ecx
  17f7dd:	48 8b 7d 40          	mov    0x40(%rbp),%rdi
  17f7e1:	4c 8b b4 24 b8 00 00 	mov    0xb8(%rsp),%r14
  17f7e8:	00 
  17f7e9:	4c 8b 8c 24 88 01 00 	mov    0x188(%rsp),%r9
  17f7f0:	00 
  17f7f1:	66 66 66 66 66 66 2e 	data16 data16 data16 data16 data16 cs nopw 0x0(%rax,%rax,1)
  17f7f8:	0f 1f 84 00 00 00 00 
  17f7ff:	00 
  17f800:	c5 7c 10 00          	vmovups (%rax),%ymm8
  17f804:	c4 42 7d 21 0c c9    	vpmovsxbd (%r9,%rcx,8),%ymm9
  17f80a:	49 8d 14 c9          	lea    (%r9,%rcx,8),%rdx
  17f80e:	c4 41 7c 5b c9       	vcvtdq2ps %ymm9,%ymm9
  17f813:	c4 41 3c 59 c9       	vmulps %ymm9,%ymm8,%ymm9
  17f818:	c5 b4 58 e4          	vaddps %ymm4,%ymm9,%ymm4
  17f81c:	c4 62 7d 21 0c 17    	vpmovsxbd (%rdi,%rdx,1),%ymm9
  17f822:	48 01 fa             	add    %rdi,%rdx
  17f825:	c4 41 7c 5b c9       	vcvtdq2ps %ymm9,%ymm9
  17f82a:	c4 41 3c 59 c9       	vmulps %ymm9,%ymm8,%ymm9
  17f82f:	c5 b4 58 f6          	vaddps %ymm6,%ymm9,%ymm6
  17f833:	c4 62 7d 21 0c 17    	vpmovsxbd (%rdi,%rdx,1),%ymm9
  17f839:	48 01 fa             	add    %rdi,%rdx
  17f83c:	c4 41 7c 5b c9       	vcvtdq2ps %ymm9,%ymm9
  17f841:	c4 41 3c 59 c9       	vmulps %ymm9,%ymm8,%ymm9
  17f846:	c5 b4 58 ff          	vaddps %ymm7,%ymm9,%ymm7
  17f84a:	c4 62 7d 21 0c 17    	vpmovsxbd (%rdi,%rdx,1),%ymm9
  17f850:	48 01 fa             	add    %rdi,%rdx
  17f853:	c4 41 7c 5b c9       	vcvtdq2ps %ymm9,%ymm9
  17f858:	c4 41 3c 59 c9       	vmulps %ymm9,%ymm8,%ymm9
  17f85d:	c5 b4 58 ed          	vaddps %ymm5,%ymm9,%ymm5
  17f861:	c4 62 7d 21 0c 17    	vpmovsxbd (%rdi,%rdx,1),%ymm9
  17f867:	48 01 fa             	add    %rdi,%rdx
  17f86a:	c4 41 7c 5b c9       	vcvtdq2ps %ymm9,%ymm9
  17f86f:	c4 41 3c 59 c9       	vmulps %ymm9,%ymm8,%ymm9
  17f874:	c5 b4 58 db          	vaddps %ymm3,%ymm9,%ymm3
  17f878:	c4 62 7d 21 0c 17    	vpmovsxbd (%rdi,%rdx,1),%ymm9
  17f87e:	48 01 fa             	add    %rdi,%rdx
  17f881:	c4 41 7c 5b c9       	vcvtdq2ps %ymm9,%ymm9
  17f886:	c4 41 3c 59 c9       	vmulps %ymm9,%ymm8,%ymm9
  17f88b:	c5 b4 58 d2          	vaddps %ymm2,%ymm9,%ymm2
  17f88f:	c4 62 7d 21 0c 17    	vpmovsxbd (%rdi,%rdx,1),%ymm9
  17f895:	48 01 fa             	add    %rdi,%rdx
  17f898:	c4 41 7c 5b c9       	vcvtdq2ps %ymm9,%ymm9
  17f89d:	c4 41 3c 59 c9       	vmulps %ymm9,%ymm8,%ymm9
  17f8a2:	c5 b4 58 c9          	vaddps %ymm1,%ymm9,%ymm1
  17f8a6:	c4 62 7d 21 0c 17    	vpmovsxbd (%rdi,%rdx,1),%ymm9
  17f8ac:	c4 41 7c 5b c9       	vcvtdq2ps %ymm9,%ymm9
  17f8b1:	c4 41 3c 59 c1       	vmulps %ymm9,%ymm8,%ymm8
  17f8b6:	c5 bc 58 c0          	vaddps %ymm0,%ymm8,%ymm0
  17f8ba:	48 ff c1             	inc    %rcx
  17f8bd:	48 83 c0 20          	add    $0x20,%rax
  17f8c1:	49 39 c8             	cmp    %rcx,%r8
  17f8c4:	0f 85 36 ff ff ff    	jne    17f800 <apeiron::engine::attn::i8::attn_core_i8_group_avx2_inner+0x940>
  17f8ca:	4c 3b a4 24 a0 03 00 	cmp    0x3a0(%rsp),%r12
  17f8d1:	00 
  17f8d2:	4c 8b bc 24 b0 00 00 	mov    0xb0(%rsp),%r15
  17f8d9:	00 
  17f8da:	0f 84 a7 32 00 00    	je     182b87 <apeiron::engine::attn::i8::attn_core_i8_group_avx2_inner+0x3cc7>
  17f8e0:	c4 c3 7d 19 e0 01    	vextractf128 $0x1,%ymm4,%xmm8
  17f8e6:	c5 7a 16 cc          	vmovshdup %xmm4,%xmm9
  17f8ea:	c5 32 58 cc          	vaddss %xmm4,%xmm9,%xmm9
  17f8ee:	c5 59 c6 d4 01       	vshufpd $0x1,%xmm4,%xmm4,%xmm10
  17f8f3:	c4 41 32 58 ca       	vaddss %xmm10,%xmm9,%xmm9
  17f8f8:	c5 d8 c6 e4 ff       	vshufps $0xff,%xmm4,%xmm4,%xmm4
  17f8fd:	c5 b2 58 e4          	vaddss %xmm4,%xmm9,%xmm4
  17f901:	c5 ba 58 e4          	vaddss %xmm4,%xmm8,%xmm4
  17f905:	c4 41 7a 16 c8       	vmovshdup %xmm8,%xmm9
  17f90a:	c5 b2 58 e4          	vaddss %xmm4,%xmm9,%xmm4
  17f90e:	c4 41 39 c6 c8 01    	vshufpd $0x1,%xmm8,%xmm8,%xmm9
  17f914:	c5 b2 58 e4          	vaddss %xmm4,%xmm9,%xmm4
  17f918:	c4 41 38 c6 c0 ff    	vshufps $0xff,%xmm8,%xmm8,%xmm8
  17f91e:	c5 ba 58 e4          	vaddss %xmm4,%xmm8,%xmm4
  17f922:	c5 da 59 a4 24 e4 01 	vmulss 0x1e4(%rsp),%xmm4,%xmm4
  17f929:	00 00 
  17f92b:	c5 f9 7e e0          	vmovd  %xmm4,%eax
  17f92f:	01 c0                	add    %eax,%eax
  17f931:	3d ff ff ff fe       	cmp    $0xfeffffff,%eax
  17f936:	0f 87 35 30 00 00    	ja     182971 <apeiron::engine::attn::i8::attn_core_i8_group_avx2_inner+0x3ab1>
  17f93c:	c4 c3 7d 19 f0 01    	vextractf128 $0x1,%ymm6,%xmm8
  17f942:	c5 7a 16 ce          	vmovshdup %xmm6,%xmm9
  17f946:	c5 32 58 ce          	vaddss %xmm6,%xmm9,%xmm9
  17f94a:	c5 49 c6 d6 01       	vshufpd $0x1,%xmm6,%xmm6,%xmm10
  17f94f:	c4 41 32 58 ca       	vaddss %xmm10,%xmm9,%xmm9
  17f954:	c5 c8 c6 f6 ff       	vshufps $0xff,%xmm6,%xmm6,%xmm6
  17f959:	c5 b2 58 f6          	vaddss %xmm6,%xmm9,%xmm6
  17f95d:	c5 ba 58 f6          	vaddss %xmm6,%xmm8,%xmm6
  17f961:	c4 41 7a 16 c8       	vmovshdup %xmm8,%xmm9
  17f966:	c5 b2 58 f6          	vaddss %xmm6,%xmm9,%xmm6
  17f96a:	c4 41 39 c6 c8 01    	vshufpd $0x1,%xmm8,%xmm8,%xmm9
  17f970:	c5 b2 58 f6          	vaddss %xmm6,%xmm9,%xmm6
  17f974:	c4 41 38 c6 c0 ff    	vshufps $0xff,%xmm8,%xmm8,%xmm8
  17f97a:	c5 ba 58 f6          	vaddss %xmm6,%xmm8,%xmm6
  17f97e:	c5 ca 59 b4 24 e0 01 	vmulss 0x1e0(%rsp),%xmm6,%xmm6
  17f985:	00 00 
  17f987:	c5 f9 7e f0          	vmovd  %xmm6,%eax
  17f98b:	01 c0                	add    %eax,%eax
  17f98d:	3d ff ff ff fe       	cmp    $0xfeffffff,%eax
  17f992:	0f 87 d9 2f 00 00    	ja     182971 <apeiron::engine::attn::i8::attn_core_i8_group_avx2_inner+0x3ab1>
  17f998:	c4 c3 7d 19 f8 01    	vextractf128 $0x1,%ymm7,%xmm8
  17f99e:	c5 7a 16 cf          	vmovshdup %xmm7,%xmm9
  17f9a2:	c5 32 58 cf          	vaddss %xmm7,%xmm9,%xmm9
  17f9a6:	c5 41 c6 d7 01       	vshufpd $0x1,%xmm7,%xmm7,%xmm10
  17f9ab:	c4 41 32 58 ca       	vaddss %xmm10,%xmm9,%xmm9
  17f9b0:	c5 c0 c6 ff ff       	vshufps $0xff,%xmm7,%xmm7,%xmm7
  17f9b5:	c5 b2 58 ff          	vaddss %xmm7,%xmm9,%xmm7
  17f9b9:	c5 ba 58 ff          	vaddss %xmm7,%xmm8,%xmm7
  17f9bd:	c4 41 7a 16 c8       	vmovshdup %xmm8,%xmm9
  17f9c2:	c5 b2 58 ff          	vaddss %xmm7,%xmm9,%xmm7
  17f9c6:	c4 41 39 c6 c8 01    	vshufpd $0x1,%xmm8,%xmm8,%xmm9
  17f9cc:	c5 b2 58 ff          	vaddss %xmm7,%xmm9,%xmm7
  17f9d0:	c4 41 38 c6 c0 ff    	vshufps $0xff,%xmm8,%xmm8,%xmm8
  17f9d6:	c5 ba 58 ff          	vaddss %xmm7,%xmm8,%xmm7
  17f9da:	c5 c2 59 bc 24 dc 01 	vmulss 0x1dc(%rsp),%xmm7,%xmm7
  17f9e1:	00 00 
  17f9e3:	c5 f9 7e f8          	vmovd  %xmm7,%eax
  17f9e7:	01 c0                	add    %eax,%eax
  17f9e9:	3d ff ff ff fe       	cmp    $0xfeffffff,%eax
  17f9ee:	0f 87 7d 2f 00 00    	ja     182971 <apeiron::engine::attn::i8::attn_core_i8_group_avx2_inner+0x3ab1>
  17f9f4:	c4 c3 7d 19 e8 01    	vextractf128 $0x1,%ymm5,%xmm8
  17f9fa:	c5 7a 16 cd          	vmovshdup %xmm5,%xmm9
  17f9fe:	c5 32 58 cd          	vaddss %xmm5,%xmm9,%xmm9
  17fa02:	c5 51 c6 d5 01       	vshufpd $0x1,%xmm5,%xmm5,%xmm10
  17fa07:	c4 41 32 58 ca       	vaddss %xmm10,%xmm9,%xmm9
  17fa0c:	c5 d0 c6 ed ff       	vshufps $0xff,%xmm5,%xmm5,%xmm5
  17fa11:	c5 b2 58 ed          	vaddss %xmm5,%xmm9,%xmm5
  17fa15:	c5 ba 58 ed          	vaddss %xmm5,%xmm8,%xmm5
  17fa19:	c4 41 7a 16 c8       	vmovshdup %xmm8,%xmm9
  17fa1e:	c5 b2 58 ed          	vaddss %xmm5,%xmm9,%xmm5
  17fa22:	c4 41 39 c6 c8 01    	vshufpd $0x1,%xmm8,%xmm8,%xmm9
  17fa28:	c5 b2 58 ed          	vaddss %xmm5,%xmm9,%xmm5
  17fa2c:	c4 41 38 c6 c0 ff    	vshufps $0xff,%xmm8,%xmm8,%xmm8
  17fa32:	c5 ba 58 ed          	vaddss %xmm5,%xmm8,%xmm5
  17fa36:	c5 d2 59 ac 24 d8 01 	vmulss 0x1d8(%rsp),%xmm5,%xmm5
  17fa3d:	00 00 
  17fa3f:	c5 f9 7e e8          	vmovd  %xmm5,%eax
  17fa43:	01 c0                	add    %eax,%eax
  17fa45:	3d ff ff ff fe       	cmp    $0xfeffffff,%eax
  17fa4a:	0f 87 21 2f 00 00    	ja     182971 <apeiron::engine::attn::i8::attn_core_i8_group_avx2_inner+0x3ab1>
  17fa50:	c4 c3 7d 19 d8 01    	vextractf128 $0x1,%ymm3,%xmm8
  17fa56:	c5 7a 16 cb          	vmovshdup %xmm3,%xmm9
  17fa5a:	c5 32 58 cb          	vaddss %xmm3,%xmm9,%xmm9
  17fa5e:	c5 61 c6 d3 01       	vshufpd $0x1,%xmm3,%xmm3,%xmm10
  17fa63:	c4 41 32 58 ca       	vaddss %xmm10,%xmm9,%xmm9
  17fa68:	c5 e0 c6 db ff       	vshufps $0xff,%xmm3,%xmm3,%xmm3
  17fa6d:	c5 b2 58 db          	vaddss %xmm3,%xmm9,%xmm3
  17fa71:	c5 ba 58 db          	vaddss %xmm3,%xmm8,%xmm3
  17fa75:	c4 41 7a 16 c8       	vmovshdup %xmm8,%xmm9
  17fa7a:	c5 b2 58 db          	vaddss %xmm3,%xmm9,%xmm3
  17fa7e:	c4 41 39 c6 c8 01    	vshufpd $0x1,%xmm8,%xmm8,%xmm9
  17fa84:	c5 b2 58 db          	vaddss %xmm3,%xmm9,%xmm3
  17fa88:	c4 41 38 c6 c0 ff    	vshufps $0xff,%xmm8,%xmm8,%xmm8
  17fa8e:	c5 ba 58 db          	vaddss %xmm3,%xmm8,%xmm3
  17fa92:	c5 e2 59 9c 24 d4 01 	vmulss 0x1d4(%rsp),%xmm3,%xmm3
  17fa99:	00 00 
  17fa9b:	c5 f9 7e d8          	vmovd  %xmm3,%eax
  17fa9f:	01 c0                	add    %eax,%eax
  17faa1:	3d ff ff ff fe       	cmp    $0xfeffffff,%eax
  17faa6:	0f 87 c5 2e 00 00    	ja     182971 <apeiron::engine::attn::i8::attn_core_i8_group_avx2_inner+0x3ab1>
  17faac:	c4 c3 7d 19 d0 01    	vextractf128 $0x1,%ymm2,%xmm8
  17fab2:	c5 7a 16 ca          	vmovshdup %xmm2,%xmm9
  17fab6:	c5 32 58 ca          	vaddss %xmm2,%xmm9,%xmm9
  17faba:	c5 69 c6 d2 01       	vshufpd $0x1,%xmm2,%xmm2,%xmm10
  17fabf:	c4 41 32 58 ca       	vaddss %xmm10,%xmm9,%xmm9
  17fac4:	c5 e8 c6 d2 ff       	vshufps $0xff,%xmm2,%xmm2,%xmm2
  17fac9:	c5 b2 58 d2          	vaddss %xmm2,%xmm9,%xmm2
  17facd:	c5 ba 58 d2          	vaddss %xmm2,%xmm8,%xmm2
  17fad1:	c4 41 7a 16 c8       	vmovshdup %xmm8,%xmm9
  17fad6:	c5 b2 58 d2          	vaddss %xmm2,%xmm9,%xmm2
  17fada:	c4 41 39 c6 c8 01    	vshufpd $0x1,%xmm8,%xmm8,%xmm9
  17fae0:	c5 b2 58 d2          	vaddss %xmm2,%xmm9,%xmm2
  17fae4:	c4 41 38 c6 c0 ff    	vshufps $0xff,%xmm8,%xmm8,%xmm8
  17faea:	c5 ba 58 d2          	vaddss %xmm2,%xmm8,%xmm2
  17faee:	c5 ea 59 94 24 d0 01 	vmulss 0x1d0(%rsp),%xmm2,%xmm2
  17faf5:	00 00 
  17faf7:	c5 f9 7e d0          	vmovd  %xmm2,%eax
  17fafb:	01 c0                	add    %eax,%eax
  17fafd:	3d ff ff ff fe       	cmp    $0xfeffffff,%eax
  17fb02:	0f 87 69 2e 00 00    	ja     182971 <apeiron::engine::attn::i8::attn_core_i8_group_avx2_inner+0x3ab1>
  17fb08:	c4 c3 7d 19 c8 01    	vextractf128 $0x1,%ymm1,%xmm8
  17fb0e:	c5 7a 16 c9          	vmovshdup %xmm1,%xmm9
  17fb12:	c5 32 58 c9          	vaddss %xmm1,%xmm9,%xmm9
  17fb16:	c5 71 c6 d1 01       	vshufpd $0x1,%xmm1,%xmm1,%xmm10
  17fb1b:	c4 41 32 58 ca       	vaddss %xmm10,%xmm9,%xmm9
  17fb20:	c5 f0 c6 c9 ff       	vshufps $0xff,%xmm1,%xmm1,%xmm1
  17fb25:	c5 b2 58 c9          	vaddss %xmm1,%xmm9,%xmm1
  17fb29:	c5 ba 58 c9          	vaddss %xmm1,%xmm8,%xmm1
  17fb2d:	c4 41 7a 16 c8       	vmovshdup %xmm8,%xmm9
  17fb32:	c5 b2 58 c9          	vaddss %xmm1,%xmm9,%xmm1
  17fb36:	c4 41 39 c6 c8 01    	vshufpd $0x1,%xmm8,%xmm8,%xmm9
  17fb3c:	c5 b2 58 c9          	vaddss %xmm1,%xmm9,%xmm1
  17fb40:	c4 41 38 c6 c0 ff    	vshufps $0xff,%xmm8,%xmm8,%xmm8
  17fb46:	c5 ba 58 c9          	vaddss %xmm1,%xmm8,%xmm1
  17fb4a:	c5 f2 59 8c 24 cc 01 	vmulss 0x1cc(%rsp),%xmm1,%xmm1
  17fb51:	00 00 
  17fb53:	c5 f9 7e c8          	vmovd  %xmm1,%eax
  17fb57:	01 c0                	add    %eax,%eax
  17fb59:	3d ff ff ff fe       	cmp    $0xfeffffff,%eax
  17fb5e:	0f 87 0d 2e 00 00    	ja     182971 <apeiron::engine::attn::i8::attn_core_i8_group_avx2_inner+0x3ab1>
  17fb64:	c4 c3 7d 19 c0 01    	vextractf128 $0x1,%ymm0,%xmm8
  17fb6a:	c5 7a 16 c8          	vmovshdup %xmm0,%xmm9
  17fb6e:	c5 32 58 c8          	vaddss %xmm0,%xmm9,%xmm9
  17fb72:	c5 79 c6 d0 01       	vshufpd $0x1,%xmm0,%xmm0,%xmm10
  17fb77:	c4 41 32 58 ca       	vaddss %xmm10,%xmm9,%xmm9
  17fb7c:	c5 f8 c6 c0 ff       	vshufps $0xff,%xmm0,%xmm0,%xmm0
  17fb81:	c5 b2 58 c0          	vaddss %xmm0,%xmm9,%xmm0
  17fb85:	c5 ba 58 c0          	vaddss %xmm0,%xmm8,%xmm0
  17fb89:	c4 41 7a 16 c8       	vmovshdup %xmm8,%xmm9
  17fb8e:	c5 b2 58 c0          	vaddss %xmm0,%xmm9,%xmm0
  17fb92:	c4 41 39 c6 c8 01    	vshufpd $0x1,%xmm8,%xmm8,%xmm9
  17fb98:	c5 b2 58 c0          	vaddss %xmm0,%xmm9,%xmm0
  17fb9c:	c4 41 38 c6 c0 ff    	vshufps $0xff,%xmm8,%xmm8,%xmm8
  17fba2:	c5 ba 58 c0          	vaddss %xmm0,%xmm8,%xmm0
  17fba6:	c5 fa 59 84 24 c8 01 	vmulss 0x1c8(%rsp),%xmm0,%xmm0
  17fbad:	00 00 
  17fbaf:	c5 f9 7e c0          	vmovd  %xmm0,%eax
  17fbb3:	01 c0                	add    %eax,%eax
  17fbb5:	3d ff ff ff fe       	cmp    $0xfeffffff,%eax
  17fbba:	0f 87 b1 2d 00 00    	ja     182971 <apeiron::engine::attn::i8::attn_core_i8_group_avx2_inner+0x3ab1>
  17fbc0:	4c 89 9c 24 40 03 00 	mov    %r11,0x340(%rsp)
  17fbc7:	00 
  17fbc8:	c4 63 61 21 c2 10    	vinsertps $0x10,%xmm2,%xmm3,%xmm8
  17fbce:	c4 63 39 21 c1 20    	vinsertps $0x20,%xmm1,%xmm8,%xmm8
  17fbd4:	c4 63 39 21 c0 30    	vinsertps $0x30,%xmm0,%xmm8,%xmm8
  17fbda:	c4 63 59 21 ce 10    	vinsertps $0x10,%xmm6,%xmm4,%xmm9
  17fbe0:	c4 63 31 21 cf 20    	vinsertps $0x20,%xmm7,%xmm9,%xmm9
  17fbe6:	c4 63 31 21 cd 30    	vinsertps $0x30,%xmm5,%xmm9,%xmm9
  17fbec:	c4 43 35 18 c0 01    	vinsertf128 $0x1,%xmm8,%ymm9,%ymm8
  17fbf2:	c5 7c 29 84 24 a0 02 	vmovaps %ymm8,0x2a0(%rsp)
  17fbf9:	00 00 
  17fbfb:	48 8b 44 24 38       	mov    0x38(%rsp),%rax
  17fc00:	c4 21 7a 10 04 a0    	vmovss (%rax,%r12,4),%xmm8
  17fc06:	c4 c1 5a 5f e0       	vmaxss %xmm8,%xmm4,%xmm4
  17fc0b:	c5 ca 5f f4          	vmaxss %xmm4,%xmm6,%xmm6
  17fc0f:	c5 c2 5f fe          	vmaxss %xmm6,%xmm7,%xmm7
  17fc13:	c5 d2 5f ef          	vmaxss %xmm7,%xmm5,%xmm5
  17fc17:	c5 e2 5f dd          	vmaxss %xmm5,%xmm3,%xmm3
  17fc1b:	c5 ea 5f d3          	vmaxss %xmm3,%xmm2,%xmm2
  17fc1f:	c5 f2 5f ca          	vmaxss %xmm2,%xmm1,%xmm1
  17fc23:	c4 63 39 21 c4 10    	vinsertps $0x10,%xmm4,%xmm8,%xmm8
  17fc29:	c4 63 39 21 c6 20    	vinsertps $0x20,%xmm6,%xmm8,%xmm8
  17fc2f:	c4 63 39 21 c7 30    	vinsertps $0x30,%xmm7,%xmm8,%xmm8
  17fc35:	c4 63 51 21 cb 10    	vinsertps $0x10,%xmm3,%xmm5,%xmm9
  17fc3b:	c4 63 31 21 ca 20    	vinsertps $0x20,%xmm2,%xmm9,%xmm9
  17fc41:	c4 63 31 21 c9 30    	vinsertps $0x30,%xmm1,%xmm9,%xmm9
  17fc47:	c4 43 3d 18 c1 01    	vinsertf128 $0x1,%xmm9,%ymm8,%ymm8
  17fc4d:	c5 7a 5f c9          	vmaxss %xmm1,%xmm0,%xmm9
  17fc51:	c4 e3 59 21 c6 10    	vinsertps $0x10,%xmm6,%xmm4,%xmm0
  17fc57:	c4 e3 79 21 c7 20    	vinsertps $0x20,%xmm7,%xmm0,%xmm0
  17fc5d:	c4 e3 79 21 c5 30    	vinsertps $0x30,%xmm5,%xmm0,%xmm0
  17fc63:	c4 e3 61 21 d2 10    	vinsertps $0x10,%xmm2,%xmm3,%xmm2
  17fc69:	c4 e3 69 21 c9 20    	vinsertps $0x20,%xmm1,%xmm2,%xmm1
  17fc6f:	c5 78 29 8c 24 80 05 	vmovaps %xmm9,0x580(%rsp)
  17fc76:	00 00 
  17fc78:	c4 c3 71 21 c9 30    	vinsertps $0x30,%xmm9,%xmm1,%xmm1
  17fc7e:	c4 e3 7d 18 c1 01    	vinsertf128 $0x1,%xmm1,%ymm0,%ymm0
  17fc84:	c5 fc 29 84 24 00 02 	vmovaps %ymm0,0x200(%rsp)
  17fc8b:	00 00 
  17fc8d:	c5 bc 5c c0          	vsubps %ymm0,%ymm8,%ymm0
  17fc91:	4c 89 a4 24 78 01 00 	mov    %r12,0x178(%rsp)
  17fc98:	00 
  17fc99:	4c 8d a4 24 e0 00 00 	lea    0xe0(%rsp),%r12
  17fca0:	00 
  17fca1:	4c 89 e7             	mov    %r12,%rdi
  17fca4:	e8 37 bc 01 00       	call   19b8e0 <apeiron::engine::mixer::f32_carrier::exp_f32_avx2>
  17fca9:	c5 fc 28 84 24 e0 00 	vmovaps 0xe0(%rsp),%ymm0
  17fcb0:	00 00 
  17fcb2:	c5 fc 29 84 24 80 02 	vmovaps %ymm0,0x280(%rsp)
  17fcb9:	00 00 
  17fcbb:	c5 fc 28 84 24 a0 02 	vmovaps 0x2a0(%rsp),%ymm0
  17fcc2:	00 00 
  17fcc4:	c5 fc 5c 84 24 00 02 	vsubps 0x200(%rsp),%ymm0,%ymm0
  17fccb:	00 00 
  17fccd:	4c 89 e7             	mov    %r12,%rdi
  17fcd0:	4c 8b a4 24 78 01 00 	mov    0x178(%rsp),%r12
  17fcd7:	00 
  17fcd8:	e8 03 bc 01 00       	call   19b8e0 <apeiron::engine::mixer::f32_carrier::exp_f32_avx2>
  17fcdd:	4c 3b a4 24 80 03 00 	cmp    0x380(%rsp),%r12
  17fce4:	00 
  17fce5:	0f 84 58 2f 00 00    	je     182c43 <apeiron::engine::attn::i8::attn_core_i8_group_avx2_inner+0x3d83>
  17fceb:	48 8b 84 24 c8 00 00 	mov    0xc8(%rsp),%rax
  17fcf2:	00 
  17fcf3:	c5 7c 28 ac 24 80 02 	vmovaps 0x280(%rsp),%ymm13
  17fcfa:	00 00 
  17fcfc:	c4 a1 12 59 0c a0    	vmulss (%rax,%r12,4),%xmm13,%xmm1
  17fd02:	c5 fc 28 84 24 e0 00 	vmovaps 0xe0(%rsp),%ymm0
  17fd09:	00 00 
  17fd0b:	c5 fa 58 c9          	vaddss %xmm1,%xmm0,%xmm1
  17fd0f:	c4 c1 7a 16 d5       	vmovshdup %xmm13,%xmm2
  17fd14:	c5 ea 59 d1          	vmulss %xmm1,%xmm2,%xmm2
  17fd18:	c5 fa 16 c8          	vmovshdup %xmm0,%xmm1
  17fd1c:	c5 f2 58 d2          	vaddss %xmm2,%xmm1,%xmm2
  17fd20:	c4 c1 11 c6 dd 01    	vshufpd $0x1,%xmm13,%xmm13,%xmm3
  17fd26:	c5 e2 59 d2          	vmulss %xmm2,%xmm3,%xmm2
  17fd2a:	c5 f9 c6 d8 01       	vshufpd $0x1,%xmm0,%xmm0,%xmm3
  17fd2f:	c5 e2 58 d2          	vaddss %xmm2,%xmm3,%xmm2
  17fd33:	c4 c1 10 c6 e5 ff    	vshufps $0xff,%xmm13,%xmm13,%xmm4
  17fd39:	c5 da 59 d2          	vmulss %xmm2,%xmm4,%xmm2
  17fd3d:	c5 f8 c6 e0 ff       	vshufps $0xff,%xmm0,%xmm0,%xmm4
  17fd42:	c5 da 58 d2          	vaddss %xmm2,%xmm4,%xmm2
  17fd46:	c4 43 7d 19 e9 01    	vextractf128 $0x1,%ymm13,%xmm9
  17fd4c:	c5 b2 59 d2          	vmulss %xmm2,%xmm9,%xmm2
  17fd50:	c4 e3 7d 19 c5 01    	vextractf128 $0x1,%ymm0,%xmm5
  17fd56:	c5 d2 58 d2          	vaddss %xmm2,%xmm5,%xmm2
  17fd5a:	c4 c1 7a 16 f1       	vmovshdup %xmm9,%xmm6
  17fd5f:	c5 ca 59 d2          	vmulss %xmm2,%xmm6,%xmm2
  17fd63:	c5 fa 16 f5          	vmovshdup %xmm5,%xmm6
  17fd67:	c5 ca 58 d2          	vaddss %xmm2,%xmm6,%xmm2
  17fd6b:	c4 c1 31 c6 f9 01    	vshufpd $0x1,%xmm9,%xmm9,%xmm7
  17fd71:	c5 c2 59 d2          	vmulss %xmm2,%xmm7,%xmm2
  17fd75:	c5 d1 c6 fd 01       	vshufpd $0x1,%xmm5,%xmm5,%xmm7
  17fd7a:	c5 c2 58 d2          	vaddss %xmm2,%xmm7,%xmm2
  17fd7e:	c4 41 30 c6 c1 ff    	vshufps $0xff,%xmm9,%xmm9,%xmm8
  17fd84:	c5 ba 59 d2          	vmulss %xmm2,%xmm8,%xmm2
  17fd88:	c5 50 c6 c5 ff       	vshufps $0xff,%xmm5,%xmm5,%xmm8
  17fd8d:	c5 ba 58 d2          	vaddss %xmm2,%xmm8,%xmm2
  17fd91:	c4 a1 7a 11 14 a0    	vmovss %xmm2,(%rax,%r12,4)
  17fd97:	c5 7a 59 94 24 50 07 	vmulss 0x750(%rsp),%xmm0,%xmm10
  17fd9e:	00 00 
  17fda0:	c5 72 59 a4 24 40 07 	vmulss 0x740(%rsp),%xmm1,%xmm12
  17fda7:	00 00 
  17fda9:	c5 62 59 9c 24 30 07 	vmulss 0x730(%rsp),%xmm3,%xmm11
  17fdb0:	00 00 
  17fdb2:	c5 da 59 8c 24 20 07 	vmulss 0x720(%rsp),%xmm4,%xmm1
  17fdb9:	00 00 
  17fdbb:	c5 d2 59 9c 24 10 07 	vmulss 0x710(%rsp),%xmm5,%xmm3
  17fdc2:	00 00 
  17fdc4:	c5 ca 59 ac 24 00 07 	vmulss 0x700(%rsp),%xmm6,%xmm5
  17fdcb:	00 00 
  17fdcd:	c5 c2 59 b4 24 f0 06 	vmulss 0x6f0(%rsp),%xmm7,%xmm6
  17fdd4:	00 00 
  17fdd6:	c5 ba 59 a4 24 d0 08 	vmulss 0x8d0(%rsp),%xmm8,%xmm4
  17fddd:	00 00 
  17fddf:	48 83 7d 40 20       	cmpq   $0x20,0x40(%rbp)
  17fde4:	48 8b bc 24 90 01 00 	mov    0x190(%rsp),%rdi
  17fdeb:	00 
  17fdec:	4c 8b 84 24 c0 00 00 	mov    0xc0(%rsp),%r8
  17fdf3:	00 
  17fdf4:	4c 8b 8c 24 80 00 00 	mov    0x80(%rsp),%r9
  17fdfb:	00 
  17fdfc:	4c 8b 54 24 78       	mov    0x78(%rsp),%r10
  17fe01:	4c 8b 5c 24 70       	mov    0x70(%rsp),%r11
  17fe06:	c5 78 29 8c 24 60 05 	vmovaps %xmm9,0x560(%rsp)
  17fe0d:	00 00 
  17fe0f:	c5 f8 29 a4 24 40 05 	vmovaps %xmm4,0x540(%rsp)
  17fe16:	00 00 
  17fe18:	c5 f8 29 b4 24 20 05 	vmovaps %xmm6,0x520(%rsp)
  17fe1f:	00 00 
  17fe21:	c5 f8 29 ac 24 00 05 	vmovaps %xmm5,0x500(%rsp)
  17fe28:	00 00 
  17fe2a:	c5 f8 29 9c 24 e0 04 	vmovaps %xmm3,0x4e0(%rsp)
  17fe31:	00 00 
  17fe33:	c5 f8 29 8c 24 c0 04 	vmovaps %xmm1,0x4c0(%rsp)
  17fe3a:	00 00 
  17fe3c:	c5 78 29 9c 24 a0 04 	vmovaps %xmm11,0x4a0(%rsp)
  17fe43:	00 00 
  17fe45:	c5 78 29 a4 24 80 04 	vmovaps %xmm12,0x480(%rsp)
  17fe4c:	00 00 
  17fe4e:	c5 78 29 94 24 60 04 	vmovaps %xmm10,0x460(%rsp)
  17fe55:	00 00 
  17fe57:	0f 83 00 02 00 00    	jae    18005d <apeiron::engine::attn::i8::attn_core_i8_group_avx2_inner+0x119d>
  17fe5d:	31 f6                	xor    %esi,%esi
  17fe5f:	48 89 f8             	mov    %rdi,%rax
  17fe62:	48 29 f0             	sub    %rsi,%rax
  17fe65:	0f 86 fb f8 ff ff    	jbe    17f766 <apeiron::engine::attn::i8::attn_core_i8_group_avx2_inner+0x8a6>
  17fe6b:	c5 fc 28 84 24 80 02 	vmovaps 0x280(%rsp),%ymm0
  17fe72:	00 00 
  17fe74:	c4 e2 7d 18 c8       	vbroadcastss %xmm0,%ymm1
  17fe79:	c5 fc 29 8c 24 a0 02 	vmovaps %ymm1,0x2a0(%rsp)
  17fe80:	00 00 
  17fe82:	c4 e2 7d 18 8c 24 60 	vbroadcastss 0x460(%rsp),%ymm1
  17fe89:	04 00 00 
  17fe8c:	c5 fc 29 8c 24 00 02 	vmovaps %ymm1,0x200(%rsp)
  17fe93:	00 00 
  17fe95:	c5 fa 16 d0          	vmovshdup %xmm0,%xmm2
  17fe99:	c4 e2 7d 18 d2       	vbroadcastss %xmm2,%ymm2
  17fe9e:	c4 e2 7d 18 9c 24 80 	vbroadcastss 0x480(%rsp),%ymm3
  17fea5:	04 00 00 
  17fea8:	c5 f9 c6 e0 01       	vshufpd $0x1,%xmm0,%xmm0,%xmm4
  17fead:	c4 e2 7d 18 e4       	vbroadcastss %xmm4,%ymm4
  17feb2:	c4 e2 7d 18 ac 24 a0 	vbroadcastss 0x4a0(%rsp),%ymm5
  17feb9:	04 00 00 
  17febc:	c5 f8 c6 f0 ff       	vshufps $0xff,%xmm0,%xmm0,%xmm6
  17fec1:	c4 e2 7d 18 f6       	vbroadcastss %xmm6,%ymm6
  17fec6:	c4 e2 7d 18 bc 24 c0 	vbroadcastss 0x4c0(%rsp),%ymm7
  17fecd:	04 00 00 
  17fed0:	c4 62 7d 18 84 24 60 	vbroadcastss 0x560(%rsp),%ymm8
  17fed7:	05 00 00 
  17feda:	c4 62 7d 18 8c 24 e0 	vbroadcastss 0x4e0(%rsp),%ymm9
  17fee1:	04 00 00 
  17fee4:	c5 7e 16 d0          	vmovshdup %ymm0,%ymm10
  17fee8:	c4 43 fd 01 d2 aa    	vpermpd $0xaa,%ymm10,%ymm10
  17feee:	c4 62 7d 18 9c 24 00 	vbroadcastss 0x500(%rsp),%ymm11
  17fef5:	05 00 00 
  17fef8:	c5 7c c6 e0 aa       	vshufps $0xaa,%ymm0,%ymm0,%ymm12
  17fefd:	c4 43 fd 01 e4 aa    	vpermpd $0xaa,%ymm12,%ymm12
  17ff03:	c4 62 7d 18 ac 24 20 	vbroadcastss 0x520(%rsp),%ymm13
  17ff0a:	05 00 00 
  17ff0d:	c5 7c c6 f0 ff       	vshufps $0xff,%ymm0,%ymm0,%ymm14
  17ff12:	c4 43 fd 01 f6 aa    	vpermpd $0xaa,%ymm14,%ymm14
  17ff18:	c4 62 7d 18 bc 24 40 	vbroadcastss 0x540(%rsp),%ymm15
  17ff1f:	05 00 00 
  17ff22:	48 8b 8c 24 c0 00 00 	mov    0xc0(%rsp),%rcx
  17ff29:	00 
  17ff2a:	48 8d 0c f1          	lea    (%rcx,%rsi,8),%rcx
  17ff2e:	48 8b 94 24 80 00 00 	mov    0x80(%rsp),%rdx
  17ff35:	00 
  17ff36:	48 8d 14 f2          	lea    (%rdx,%rsi,8),%rdx
  17ff3a:	48 8b 7c 24 70       	mov    0x70(%rsp),%rdi
  17ff3f:	48 8d 3c f7          	lea    (%rdi,%rsi,8),%rdi
  17ff43:	4c 8b 84 24 b8 00 00 	mov    0xb8(%rsp),%r8
  17ff4a:	00 
  17ff4b:	4d 8d 04 f0          	lea    (%r8,%rsi,8),%r8
  17ff4f:	4c 8b 8c 24 b0 00 00 	mov    0xb0(%rsp),%r9
  17ff56:	00 
  17ff57:	4d 8d 0c f1          	lea    (%r9,%rsi,8),%r9
  17ff5b:	4c 8b 54 24 78       	mov    0x78(%rsp),%r10
  17ff60:	4d 8d 14 f2          	lea    (%r10,%rsi,8),%r10
  17ff64:	4c 8b 5c 24 68       	mov    0x68(%rsp),%r11
  17ff69:	4d 8d 1c f3          	lea    (%r11,%rsi,8),%r11
  17ff6d:	4c 8b 74 24 60       	mov    0x60(%rsp),%r14
  17ff72:	4d 8d 34 f6          	lea    (%r14,%rsi,8),%r14
  17ff76:	48 c1 e6 05          	shl    $0x5,%rsi
  17ff7a:	48 03 b4 24 e0 03 00 	add    0x3e0(%rsp),%rsi
  17ff81:	00 
  17ff82:	45 31 ff             	xor    %r15d,%r15d
  17ff85:	c4 82 7d 21 04 3e    	vpmovsxbd (%r14,%r15,1),%ymm0
  17ff8b:	c5 fc 5b c0          	vcvtdq2ps %ymm0,%ymm0
  17ff8f:	c5 fc 59 84 24 00 02 	vmulps 0x200(%rsp),%ymm0,%ymm0
  17ff96:	00 00 
  17ff98:	c5 fc 28 8c 24 a0 02 	vmovaps 0x2a0(%rsp),%ymm1
  17ff9f:	00 00 
  17ffa1:	c4 a1 74 59 0c be    	vmulps (%rsi,%r15,4),%ymm1,%ymm1
  17ffa7:	c5 f4 58 c0          	vaddps %ymm0,%ymm1,%ymm0
  17ffab:	c5 ec 59 c0          	vmulps %ymm0,%ymm2,%ymm0
  17ffaf:	c4 82 7d 21 0c 3b    	vpmovsxbd (%r11,%r15,1),%ymm1
  17ffb5:	c5 fc 5b c9          	vcvtdq2ps %ymm1,%ymm1
  17ffb9:	c5 e4 59 c9          	vmulps %ymm1,%ymm3,%ymm1
  17ffbd:	c5 f4 58 c0          	vaddps %ymm0,%ymm1,%ymm0
  17ffc1:	c5 dc 59 c0          	vmulps %ymm0,%ymm4,%ymm0
  17ffc5:	c4 82 7d 21 0c 3a    	vpmovsxbd (%r10,%r15,1),%ymm1
  17ffcb:	c5 fc 5b c9          	vcvtdq2ps %ymm1,%ymm1
  17ffcf:	c5 d4 59 c9          	vmulps %ymm1,%ymm5,%ymm1
  17ffd3:	c5 f4 58 c0          	vaddps %ymm0,%ymm1,%ymm0
  17ffd7:	c5 cc 59 c0          	vmulps %ymm0,%ymm6,%ymm0
  17ffdb:	c4 82 7d 21 0c 39    	vpmovsxbd (%r9,%r15,1),%ymm1
  17ffe1:	c5 fc 5b c9          	vcvtdq2ps %ymm1,%ymm1
  17ffe5:	c5 c4 59 c9          	vmulps %ymm1,%ymm7,%ymm1
  17ffe9:	c5 f4 58 c0          	vaddps %ymm0,%ymm1,%ymm0
  17ffed:	c5 bc 59 c0          	vmulps %ymm0,%ymm8,%ymm0
  17fff1:	c4 82 7d 21 0c 38    	vpmovsxbd (%r8,%r15,1),%ymm1
  17fff7:	c5 fc 5b c9          	vcvtdq2ps %ymm1,%ymm1
  17fffb:	c5 b4 59 c9          	vmulps %ymm1,%ymm9,%ymm1
  17ffff:	c5 f4 58 c0          	vaddps %ymm0,%ymm1,%ymm0
  180003:	c5 ac 59 c0          	vmulps %ymm0,%ymm10,%ymm0
  180007:	c4 a2 7d 21 0c 3f    	vpmovsxbd (%rdi,%r15,1),%ymm1
  18000d:	c5 fc 5b c9          	vcvtdq2ps %ymm1,%ymm1
  180011:	c5 a4 59 c9          	vmulps %ymm1,%ymm11,%ymm1
  180015:	c5 f4 58 c0          	vaddps %ymm0,%ymm1,%ymm0
  180019:	c5 9c 59 c0          	vmulps %ymm0,%ymm12,%ymm0
  18001d:	c4 a2 7d 21 0c 3a    	vpmovsxbd (%rdx,%r15,1),%ymm1
  180023:	c5 fc 5b c9          	vcvtdq2ps %ymm1,%ymm1
  180027:	c5 94 59 c9          	vmulps %ymm1,%ymm13,%ymm1
  18002b:	c5 f4 58 c0          	vaddps %ymm0,%ymm1,%ymm0
  18002f:	c5 8c 59 c0          	vmulps %ymm0,%ymm14,%ymm0
  180033:	c4 a2 7d 21 0c 39    	vpmovsxbd (%rcx,%r15,1),%ymm1
  180039:	c5 fc 5b c9          	vcvtdq2ps %ymm1,%ymm1
  18003d:	c5 84 59 c9          	vmulps %ymm1,%ymm15,%ymm1
  180041:	c5 f4 58 c0          	vaddps %ymm0,%ymm1,%ymm0
  180045:	c4 a1 7c 11 04 be    	vmovups %ymm0,(%rsi,%r15,4)
  18004b:	49 83 c7 08          	add    $0x8,%r15
  18004f:	48 ff c8             	dec    %rax
  180052:	0f 85 2d ff ff ff    	jne    17ff85 <apeiron::engine::attn::i8::attn_core_i8_group_avx2_inner+0x10c5>
  180058:	e9 09 f7 ff ff       	jmp    17f766 <apeiron::engine::attn::i8::attn_core_i8_group_avx2_inner+0x8a6>
  18005d:	c5 7c 29 ea          	vmovaps %ymm13,%ymm2
  180061:	c4 e2 7d 18 05 ae 4a 	vbroadcastss -0x15b552(%rip),%ymm0        # 24b18 <GCC_except_table0+0x42c>
  180068:	ea ff 
  18006a:	c5 94 c2 c0 00       	vcmpeqps %ymm0,%ymm13,%ymm0
  18006f:	c5 fc 50 c0          	vmovmskps %ymm0,%eax
  180073:	f6 d0                	not    %al
  180075:	c4 e2 7d 18 c2       	vbroadcastss %xmm2,%ymm0
  18007a:	c5 fc 29 84 24 a0 02 	vmovaps %ymm0,0x2a0(%rsp)
  180081:	00 00 
  180083:	c4 42 7d 18 d2       	vbroadcastss %xmm10,%ymm10
  180088:	c5 fa 16 c2          	vmovshdup %xmm2,%xmm0
  18008c:	c4 e2 7d 18 c0       	vbroadcastss %xmm0,%ymm0
  180091:	c5 fc 29 84 24 00 02 	vmovaps %ymm0,0x200(%rsp)
  180098:	00 00 
  18009a:	c4 42 7d 18 e4       	vbroadcastss %xmm12,%ymm12
  18009f:	c5 e9 c6 c2 01       	vshufpd $0x1,%xmm2,%xmm2,%xmm0
  1800a4:	c4 e2 7d 18 c0       	vbroadcastss %xmm0,%ymm0
  1800a9:	c5 fd 29 84 24 20 04 	vmovapd %ymm0,0x420(%rsp)
  1800b0:	00 00 
  1800b2:	c4 42 7d 18 f3       	vbroadcastss %xmm11,%ymm14
  1800b7:	c5 e8 c6 c2 ff       	vshufps $0xff,%xmm2,%xmm2,%xmm0
  1800bc:	c4 e2 7d 18 c0       	vbroadcastss %xmm0,%ymm0
  1800c1:	c5 fc 29 84 24 c0 06 	vmovaps %ymm0,0x6c0(%rsp)
  1800c8:	00 00 
  1800ca:	c4 e2 7d 18 c9       	vbroadcastss %xmm1,%ymm1
  1800cf:	c4 c2 7d 18 c1       	vbroadcastss %xmm9,%ymm0
  1800d4:	c5 fc 29 84 24 a0 06 	vmovaps %ymm0,0x6a0(%rsp)
  1800db:	00 00 
  1800dd:	c4 e2 7d 18 db       	vbroadcastss %xmm3,%ymm3
  1800e2:	c4 c1 7e 16 c5       	vmovshdup %ymm13,%ymm0
  1800e7:	c4 e3 fd 01 c0 aa    	vpermpd $0xaa,%ymm0,%ymm0
  1800ed:	c5 fc 29 84 24 00 04 	vmovaps %ymm0,0x400(%rsp)
  1800f4:	00 00 
  1800f6:	c4 e2 7d 18 ed       	vbroadcastss %xmm5,%ymm5
  1800fb:	c4 c1 14 c6 c5 aa    	vshufps $0xaa,%ymm13,%ymm13,%ymm0
  180101:	c4 e3 fd 01 c0 aa    	vpermpd $0xaa,%ymm0,%ymm0
  180107:	c5 fc 29 84 24 60 03 	vmovaps %ymm0,0x360(%rsp)
  18010e:	00 00 
  180110:	c4 e2 7d 18 fe       	vbroadcastss %xmm6,%ymm7
  180115:	c4 c1 14 c6 c5 ff    	vshufps $0xff,%ymm13,%ymm13,%ymm0
  18011b:	c4 63 fd 01 c0 aa    	vpermpd $0xaa,%ymm0,%ymm8
  180121:	c4 e2 7d 18 c4       	vbroadcastss %xmm4,%ymm0
  180126:	48 8b 8c 24 c0 03 00 	mov    0x3c0(%rsp),%rcx
  18012d:	00 
  18012e:	31 d2                	xor    %edx,%edx
  180130:	e9 c0 02 00 00       	jmp    1803f5 <apeiron::engine::attn::i8::attn_core_i8_group_avx2_inner+0x1535>
  180135:	48 8b 74 24 60       	mov    0x60(%rsp),%rsi
  18013a:	c4 e2 7d 21 14 d6    	vpmovsxbd (%rsi,%rdx,8),%ymm2
  180140:	c5 fc 5b d2          	vcvtdq2ps %ymm2,%ymm2
  180144:	c5 ac 59 d2          	vmulps %ymm2,%ymm10,%ymm2
  180148:	c5 84 58 d2          	vaddps %ymm2,%ymm15,%ymm2
  18014c:	c4 e2 7d 21 64 d6 08 	vpmovsxbd 0x8(%rsi,%rdx,8),%ymm4
  180153:	c5 fc 5b e4          	vcvtdq2ps %ymm4,%ymm4
  180157:	c5 ac 59 e4          	vmulps %ymm4,%ymm10,%ymm4
  18015b:	c4 62 7d 21 7c d6 10 	vpmovsxbd 0x10(%rsi,%rdx,8),%ymm15
  180162:	c5 94 58 e4          	vaddps %ymm4,%ymm13,%ymm4
  180166:	c4 41 7c 5b ef       	vcvtdq2ps %ymm15,%ymm13
  18016b:	c4 41 2c 59 ed       	vmulps %ymm13,%ymm10,%ymm13
  180170:	c4 41 24 58 dd       	vaddps %ymm13,%ymm11,%ymm11
  180175:	c4 62 7d 21 6c d6 18 	vpmovsxbd 0x18(%rsi,%rdx,8),%ymm13
  18017c:	c4 41 7c 5b ed       	vcvtdq2ps %ymm13,%ymm13
  180181:	c4 41 2c 59 ed       	vmulps %ymm13,%ymm10,%ymm13
  180186:	c4 41 34 58 cd       	vaddps %ymm13,%ymm9,%ymm9
  18018b:	48 8b 74 24 68       	mov    0x68(%rsp),%rsi
  180190:	c4 62 7d 21 2c d6    	vpmovsxbd (%rsi,%rdx,8),%ymm13
  180196:	c4 41 7c 5b ed       	vcvtdq2ps %ymm13,%ymm13
  18019b:	c4 41 1c 59 ed       	vmulps %ymm13,%ymm12,%ymm13
  1801a0:	c5 94 58 d2          	vaddps %ymm2,%ymm13,%ymm2
  1801a4:	c4 62 7d 21 6c d6 08 	vpmovsxbd 0x8(%rsi,%rdx,8),%ymm13
  1801ab:	c4 41 7c 5b ed       	vcvtdq2ps %ymm13,%ymm13
  1801b0:	c4 41 1c 59 ed       	vmulps %ymm13,%ymm12,%ymm13
  1801b5:	c4 62 7d 21 7c d6 10 	vpmovsxbd 0x10(%rsi,%rdx,8),%ymm15
  1801bc:	c5 94 58 e4          	vaddps %ymm4,%ymm13,%ymm4
  1801c0:	c4 41 7c 5b ef       	vcvtdq2ps %ymm15,%ymm13
  1801c5:	c4 41 1c 59 ed       	vmulps %ymm13,%ymm12,%ymm13
  1801ca:	c4 41 24 58 dd       	vaddps %ymm13,%ymm11,%ymm11
  1801cf:	c4 62 7d 21 6c d6 18 	vpmovsxbd 0x18(%rsi,%rdx,8),%ymm13
  1801d6:	c4 41 7c 5b ed       	vcvtdq2ps %ymm13,%ymm13
  1801db:	c4 41 1c 59 ed       	vmulps %ymm13,%ymm12,%ymm13
  1801e0:	c4 41 34 58 cd       	vaddps %ymm13,%ymm9,%ymm9
  1801e5:	c4 42 7d 21 2c d2    	vpmovsxbd (%r10,%rdx,8),%ymm13
  1801eb:	c4 41 7c 5b ed       	vcvtdq2ps %ymm13,%ymm13
  1801f0:	c4 41 0c 59 ed       	vmulps %ymm13,%ymm14,%ymm13
  1801f5:	c5 94 58 d2          	vaddps %ymm2,%ymm13,%ymm2
  1801f9:	c4 42 7d 21 6c d2 08 	vpmovsxbd 0x8(%r10,%rdx,8),%ymm13
  180200:	c4 41 7c 5b ed       	vcvtdq2ps %ymm13,%ymm13
  180205:	c4 41 0c 59 ed       	vmulps %ymm13,%ymm14,%ymm13
  18020a:	c4 42 7d 21 7c d2 10 	vpmovsxbd 0x10(%r10,%rdx,8),%ymm15
  180211:	c5 94 58 e4          	vaddps %ymm4,%ymm13,%ymm4
  180215:	c4 41 7c 5b ef       	vcvtdq2ps %ymm15,%ymm13
  18021a:	c4 41 0c 59 ed       	vmulps %ymm13,%ymm14,%ymm13
  18021f:	c4 41 24 58 dd       	vaddps %ymm13,%ymm11,%ymm11
  180224:	c4 42 7d 21 6c d2 18 	vpmovsxbd 0x18(%r10,%rdx,8),%ymm13
  18022b:	c4 41 7c 5b ed       	vcvtdq2ps %ymm13,%ymm13
  180230:	c4 41 0c 59 ed       	vmulps %ymm13,%ymm14,%ymm13
  180235:	c4 41 34 58 cd       	vaddps %ymm13,%ymm9,%ymm9
  18023a:	c4 42 7d 21 2c d7    	vpmovsxbd (%r15,%rdx,8),%ymm13
  180240:	c4 41 7c 5b ed       	vcvtdq2ps %ymm13,%ymm13
  180245:	c5 14 59 e9          	vmulps %ymm1,%ymm13,%ymm13
  180249:	c5 94 58 d2          	vaddps %ymm2,%ymm13,%ymm2
  18024d:	c4 42 7d 21 6c d7 08 	vpmovsxbd 0x8(%r15,%rdx,8),%ymm13
  180254:	c4 41 7c 5b ed       	vcvtdq2ps %ymm13,%ymm13
  180259:	c5 14 59 e9          	vmulps %ymm1,%ymm13,%ymm13
  18025d:	c4 42 7d 21 7c d7 10 	vpmovsxbd 0x10(%r15,%rdx,8),%ymm15
  180264:	c5 94 58 e4          	vaddps %ymm4,%ymm13,%ymm4
  180268:	c4 41 7c 5b ef       	vcvtdq2ps %ymm15,%ymm13
  18026d:	c5 14 59 e9          	vmulps %ymm1,%ymm13,%ymm13
  180271:	c4 41 24 58 dd       	vaddps %ymm13,%ymm11,%ymm11
  180276:	c4 42 7d 21 6c d7 18 	vpmovsxbd 0x18(%r15,%rdx,8),%ymm13
  18027d:	c4 41 7c 5b ed       	vcvtdq2ps %ymm13,%ymm13
  180282:	c5 14 59 e9          	vmulps %ymm1,%ymm13,%ymm13
  180286:	c4 41 34 58 cd       	vaddps %ymm13,%ymm9,%ymm9
  18028b:	c4 42 7d 21 2c d6    	vpmovsxbd (%r14,%rdx,8),%ymm13
  180291:	c4 41 7c 5b ed       	vcvtdq2ps %ymm13,%ymm13
  180296:	c5 14 59 eb          	vmulps %ymm3,%ymm13,%ymm13
  18029a:	c5 94 58 d2          	vaddps %ymm2,%ymm13,%ymm2
  18029e:	c4 42 7d 21 6c d6 08 	vpmovsxbd 0x8(%r14,%rdx,8),%ymm13
  1802a5:	c4 41 7c 5b ed       	vcvtdq2ps %ymm13,%ymm13
  1802aa:	c5 14 59 eb          	vmulps %ymm3,%ymm13,%ymm13
  1802ae:	c4 42 7d 21 7c d6 10 	vpmovsxbd 0x10(%r14,%rdx,8),%ymm15
  1802b5:	c5 94 58 e4          	vaddps %ymm4,%ymm13,%ymm4
  1802b9:	c4 41 7c 5b ef       	vcvtdq2ps %ymm15,%ymm13
  1802be:	c5 14 59 eb          	vmulps %ymm3,%ymm13,%ymm13
  1802c2:	c4 41 24 58 dd       	vaddps %ymm13,%ymm11,%ymm11
  1802c7:	c4 42 7d 21 6c d6 18 	vpmovsxbd 0x18(%r14,%rdx,8),%ymm13
  1802ce:	c4 41 7c 5b ed       	vcvtdq2ps %ymm13,%ymm13
  1802d3:	c5 14 59 eb          	vmulps %ymm3,%ymm13,%ymm13
  1802d7:	c4 41 34 58 cd       	vaddps %ymm13,%ymm9,%ymm9
  1802dc:	c4 42 7d 21 2c d3    	vpmovsxbd (%r11,%rdx,8),%ymm13
  1802e2:	c4 41 7c 5b ed       	vcvtdq2ps %ymm13,%ymm13
  1802e7:	c5 14 59 ed          	vmulps %ymm5,%ymm13,%ymm13
  1802eb:	c5 94 58 d2          	vaddps %ymm2,%ymm13,%ymm2
  1802ef:	c4 42 7d 21 6c d3 08 	vpmovsxbd 0x8(%r11,%rdx,8),%ymm13
  1802f6:	c4 41 7c 5b ed       	vcvtdq2ps %ymm13,%ymm13
  1802fb:	c5 14 59 ed          	vmulps %ymm5,%ymm13,%ymm13
  1802ff:	c4 42 7d 21 7c d3 10 	vpmovsxbd 0x10(%r11,%rdx,8),%ymm15
  180306:	c5 94 58 e4          	vaddps %ymm4,%ymm13,%ymm4
  18030a:	c4 41 7c 5b ef       	vcvtdq2ps %ymm15,%ymm13
  18030f:	c5 14 59 ed          	vmulps %ymm5,%ymm13,%ymm13
  180313:	c4 41 24 58 dd       	vaddps %ymm13,%ymm11,%ymm11
  180318:	c4 42 7d 21 6c d3 18 	vpmovsxbd 0x18(%r11,%rdx,8),%ymm13
  18031f:	c4 41 7c 5b ed       	vcvtdq2ps %ymm13,%ymm13
  180324:	c5 14 59 ed          	vmulps %ymm5,%ymm13,%ymm13
  180328:	c4 41 34 58 cd       	vaddps %ymm13,%ymm9,%ymm9
  18032d:	c4 42 7d 21 2c d1    	vpmovsxbd (%r9,%rdx,8),%ymm13
  180333:	c4 41 7c 5b ed       	vcvtdq2ps %ymm13,%ymm13
  180338:	c5 14 59 ef          	vmulps %ymm7,%ymm13,%ymm13
  18033c:	c5 94 58 d2          	vaddps %ymm2,%ymm13,%ymm2
  180340:	c4 42 7d 21 6c d1 08 	vpmovsxbd 0x8(%r9,%rdx,8),%ymm13
  180347:	c4 41 7c 5b ed       	vcvtdq2ps %ymm13,%ymm13
  18034c:	c5 14 59 ef          	vmulps %ymm7,%ymm13,%ymm13
  180350:	c4 42 7d 21 7c d1 10 	vpmovsxbd 0x10(%r9,%rdx,8),%ymm15
  180357:	c5 94 58 e4          	vaddps %ymm4,%ymm13,%ymm4
  18035b:	c4 41 7c 5b ef       	vcvtdq2ps %ymm15,%ymm13
  180360:	c5 14 59 ef          	vmulps %ymm7,%ymm13,%ymm13
  180364:	c4 41 24 58 fd       	vaddps %ymm13,%ymm11,%ymm15
  180369:	c4 42 7d 21 5c d1 18 	vpmovsxbd 0x18(%r9,%rdx,8),%ymm11
  180370:	c4 41 7c 5b db       	vcvtdq2ps %ymm11,%ymm11
  180375:	c5 24 59 df          	vmulps %ymm7,%ymm11,%ymm11
  180379:	c4 41 34 58 db       	vaddps %ymm11,%ymm9,%ymm11
  18037e:	c4 42 7d 21 0c d0    	vpmovsxbd (%r8,%rdx,8),%ymm9
  180384:	c4 41 7c 5b c9       	vcvtdq2ps %ymm9,%ymm9
  180389:	c5 34 59 c8          	vmulps %ymm0,%ymm9,%ymm9
  18038d:	c5 34 58 ca          	vaddps %ymm2,%ymm9,%ymm9
  180391:	c4 c2 7d 21 54 d0 08 	vpmovsxbd 0x8(%r8,%rdx,8),%ymm2
  180398:	c5 fc 5b d2          	vcvtdq2ps %ymm2,%ymm2
  18039c:	c5 fc 59 d2          	vmulps %ymm2,%ymm0,%ymm2
  1803a0:	c4 c2 7d 21 74 d0 10 	vpmovsxbd 0x10(%r8,%rdx,8),%ymm6
  1803a7:	c5 5c 58 ea          	vaddps %ymm2,%ymm4,%ymm13
  1803ab:	c5 fc 5b d6          	vcvtdq2ps %ymm6,%ymm2
  1803af:	c5 fc 59 d2          	vmulps %ymm2,%ymm0,%ymm2
  1803b3:	c5 04 58 fa          	vaddps %ymm2,%ymm15,%ymm15
  1803b7:	c4 c2 7d 21 54 d0 18 	vpmovsxbd 0x18(%r8,%rdx,8),%ymm2
  1803be:	c5 fc 5b d2          	vcvtdq2ps %ymm2,%ymm2
  1803c2:	c5 fc 59 d2          	vmulps %ymm2,%ymm0,%ymm2
  1803c6:	c5 a4 58 d2          	vaddps %ymm2,%ymm11,%ymm2
  1803ca:	c5 7c 11 49 a0       	vmovups %ymm9,-0x60(%rcx)
  1803cf:	c5 7c 11 69 c0       	vmovups %ymm13,-0x40(%rcx)
  1803d4:	c5 7c 11 79 e0       	vmovups %ymm15,-0x20(%rcx)
  1803d9:	c5 fc 11 11          	vmovups %ymm2,(%rcx)
  1803dd:	48 8d 72 04          	lea    0x4(%rdx),%rsi
  1803e1:	48 83 c2 08          	add    $0x8,%rdx
  1803e5:	48 83 e9 80          	sub    $0xffffffffffffff80,%rcx
  1803e9:	48 39 fa             	cmp    %rdi,%rdx
  1803ec:	48 89 f2             	mov    %rsi,%rdx
  1803ef:	0f 87 6a fa ff ff    	ja     17fe5f <apeiron::engine::attn::i8::attn_core_i8_group_avx2_inner+0xf9f>
  1803f5:	c5 7c 10 79 a0       	vmovups -0x60(%rcx),%ymm15
  1803fa:	c5 7c 10 69 c0       	vmovups -0x40(%rcx),%ymm13
  1803ff:	c5 7c 10 59 e0       	vmovups -0x20(%rcx),%ymm11
  180404:	c5 7c 10 09          	vmovups (%rcx),%ymm9
  180408:	84 c0                	test   %al,%al
  18040a:	0f 84 25 fd ff ff    	je     180135 <apeiron::engine::attn::i8::attn_core_i8_group_avx2_inner+0x1275>
  180410:	c5 fc 28 a4 24 a0 02 	vmovaps 0x2a0(%rsp),%ymm4
  180417:	00 00 
  180419:	c5 04 59 fc          	vmulps %ymm4,%ymm15,%ymm15
  18041d:	48 8b 74 24 60       	mov    0x60(%rsp),%rsi
  180422:	c4 e2 7d 21 14 d6    	vpmovsxbd (%rsi,%rdx,8),%ymm2
  180428:	c5 fc 5b d2          	vcvtdq2ps %ymm2,%ymm2
  18042c:	c5 ac 59 d2          	vmulps %ymm2,%ymm10,%ymm2
  180430:	c5 84 58 d2          	vaddps %ymm2,%ymm15,%ymm2
  180434:	c5 14 59 ec          	vmulps %ymm4,%ymm13,%ymm13
  180438:	c4 62 7d 21 7c d6 08 	vpmovsxbd 0x8(%rsi,%rdx,8),%ymm15
  18043f:	c4 41 7c 5b ff       	vcvtdq2ps %ymm15,%ymm15
  180444:	c4 41 2c 59 ff       	vmulps %ymm15,%ymm10,%ymm15
  180449:	c4 41 14 58 ef       	vaddps %ymm15,%ymm13,%ymm13
  18044e:	c5 24 59 dc          	vmulps %ymm4,%ymm11,%ymm11
  180452:	c4 62 7d 21 7c d6 10 	vpmovsxbd 0x10(%rsi,%rdx,8),%ymm15
  180459:	c4 41 7c 5b ff       	vcvtdq2ps %ymm15,%ymm15
  18045e:	c4 41 2c 59 ff       	vmulps %ymm15,%ymm10,%ymm15
  180463:	c4 41 24 58 df       	vaddps %ymm15,%ymm11,%ymm11
  180468:	c5 34 59 cc          	vmulps %ymm4,%ymm9,%ymm9
  18046c:	c4 62 7d 21 7c d6 18 	vpmovsxbd 0x18(%rsi,%rdx,8),%ymm15
  180473:	c4 41 7c 5b ff       	vcvtdq2ps %ymm15,%ymm15
  180478:	c4 41 2c 59 ff       	vmulps %ymm15,%ymm10,%ymm15
  18047d:	c4 41 34 58 cf       	vaddps %ymm15,%ymm9,%ymm9
  180482:	c5 fc 28 a4 24 00 02 	vmovaps 0x200(%rsp),%ymm4
  180489:	00 00 
  18048b:	c5 dc 59 d2          	vmulps %ymm2,%ymm4,%ymm2
  18048f:	48 8b 74 24 68       	mov    0x68(%rsp),%rsi
  180494:	c4 62 7d 21 3c d6    	vpmovsxbd (%rsi,%rdx,8),%ymm15
  18049a:	c4 41 7c 5b ff       	vcvtdq2ps %ymm15,%ymm15
  18049f:	c4 41 1c 59 ff       	vmulps %ymm15,%ymm12,%ymm15
  1804a4:	c5 84 58 d2          	vaddps %ymm2,%ymm15,%ymm2
  1804a8:	c5 14 59 ec          	vmulps %ymm4,%ymm13,%ymm13
  1804ac:	c4 62 7d 21 7c d6 08 	vpmovsxbd 0x8(%rsi,%rdx,8),%ymm15
  1804b3:	c4 41 7c 5b ff       	vcvtdq2ps %ymm15,%ymm15
  1804b8:	c4 41 1c 59 ff       	vmulps %ymm15,%ymm12,%ymm15
  1804bd:	c4 41 14 58 ef       	vaddps %ymm15,%ymm13,%ymm13
  1804c2:	c5 24 59 dc          	vmulps %ymm4,%ymm11,%ymm11
  1804c6:	c4 62 7d 21 7c d6 10 	vpmovsxbd 0x10(%rsi,%rdx,8),%ymm15
  1804cd:	c4 41 7c 5b ff       	vcvtdq2ps %ymm15,%ymm15
  1804d2:	c4 41 1c 59 ff       	vmulps %ymm15,%ymm12,%ymm15
  1804d7:	c4 41 24 58 df       	vaddps %ymm15,%ymm11,%ymm11
  1804dc:	c5 34 59 cc          	vmulps %ymm4,%ymm9,%ymm9
  1804e0:	c4 62 7d 21 7c d6 18 	vpmovsxbd 0x18(%rsi,%rdx,8),%ymm15
  1804e7:	c4 41 7c 5b ff       	vcvtdq2ps %ymm15,%ymm15
  1804ec:	c4 41 1c 59 ff       	vmulps %ymm15,%ymm12,%ymm15
  1804f1:	c4 41 34 58 cf       	vaddps %ymm15,%ymm9,%ymm9
  1804f6:	c5 fc 28 a4 24 20 04 	vmovaps 0x420(%rsp),%ymm4
  1804fd:	00 00 
  1804ff:	c5 dc 59 d2          	vmulps %ymm2,%ymm4,%ymm2
  180503:	c4 42 7d 21 3c d2    	vpmovsxbd (%r10,%rdx,8),%ymm15
  180509:	c4 41 7c 5b ff       	vcvtdq2ps %ymm15,%ymm15
  18050e:	c4 41 0c 59 ff       	vmulps %ymm15,%ymm14,%ymm15
  180513:	c5 84 58 d2          	vaddps %ymm2,%ymm15,%ymm2
  180517:	c5 14 59 ec          	vmulps %ymm4,%ymm13,%ymm13
  18051b:	c4 42 7d 21 7c d2 08 	vpmovsxbd 0x8(%r10,%rdx,8),%ymm15
  180522:	c4 41 7c 5b ff       	vcvtdq2ps %ymm15,%ymm15
  180527:	c4 41 0c 59 ff       	vmulps %ymm15,%ymm14,%ymm15
  18052c:	c4 41 14 58 ef       	vaddps %ymm15,%ymm13,%ymm13
  180531:	c5 24 59 dc          	vmulps %ymm4,%ymm11,%ymm11
  180535:	c4 42 7d 21 7c d2 10 	vpmovsxbd 0x10(%r10,%rdx,8),%ymm15
  18053c:	c4 41 7c 5b ff       	vcvtdq2ps %ymm15,%ymm15
  180541:	c4 41 0c 59 ff       	vmulps %ymm15,%ymm14,%ymm15
  180546:	c4 41 24 58 df       	vaddps %ymm15,%ymm11,%ymm11
  18054b:	c5 34 59 cc          	vmulps %ymm4,%ymm9,%ymm9
  18054f:	c4 42 7d 21 7c d2 18 	vpmovsxbd 0x18(%r10,%rdx,8),%ymm15
  180556:	c4 41 7c 5b ff       	vcvtdq2ps %ymm15,%ymm15
  18055b:	c4 41 0c 59 ff       	vmulps %ymm15,%ymm14,%ymm15
  180560:	c4 41 34 58 cf       	vaddps %ymm15,%ymm9,%ymm9
  180565:	c5 fc 28 a4 24 c0 06 	vmovaps 0x6c0(%rsp),%ymm4
  18056c:	00 00 
  18056e:	c5 dc 59 d2          	vmulps %ymm2,%ymm4,%ymm2
  180572:	c4 42 7d 21 3c d7    	vpmovsxbd (%r15,%rdx,8),%ymm15
  180578:	c4 41 7c 5b ff       	vcvtdq2ps %ymm15,%ymm15
  18057d:	c5 04 59 f9          	vmulps %ymm1,%ymm15,%ymm15
  180581:	c5 84 58 d2          	vaddps %ymm2,%ymm15,%ymm2
  180585:	c5 14 59 ec          	vmulps %ymm4,%ymm13,%ymm13
  180589:	c4 42 7d 21 7c d7 08 	vpmovsxbd 0x8(%r15,%rdx,8),%ymm15
  180590:	c4 41 7c 5b ff       	vcvtdq2ps %ymm15,%ymm15
  180595:	c5 04 59 f9          	vmulps %ymm1,%ymm15,%ymm15
  180599:	c4 41 14 58 ef       	vaddps %ymm15,%ymm13,%ymm13
  18059e:	c5 24 59 dc          	vmulps %ymm4,%ymm11,%ymm11
  1805a2:	c4 42 7d 21 7c d7 10 	vpmovsxbd 0x10(%r15,%rdx,8),%ymm15
  1805a9:	c4 41 7c 5b ff       	vcvtdq2ps %ymm15,%ymm15
  1805ae:	c5 04 59 f9          	vmulps %ymm1,%ymm15,%ymm15
  1805b2:	c4 41 24 58 df       	vaddps %ymm15,%ymm11,%ymm11
  1805b7:	c5 34 59 cc          	vmulps %ymm4,%ymm9,%ymm9
  1805bb:	c4 42 7d 21 7c d7 18 	vpmovsxbd 0x18(%r15,%rdx,8),%ymm15
  1805c2:	c4 41 7c 5b ff       	vcvtdq2ps %ymm15,%ymm15
  1805c7:	c5 04 59 f9          	vmulps %ymm1,%ymm15,%ymm15
  1805cb:	c4 41 34 58 cf       	vaddps %ymm15,%ymm9,%ymm9
  1805d0:	c5 fc 28 a4 24 a0 06 	vmovaps 0x6a0(%rsp),%ymm4
  1805d7:	00 00 
  1805d9:	c5 dc 59 d2          	vmulps %ymm2,%ymm4,%ymm2
  1805dd:	c4 42 7d 21 3c d6    	vpmovsxbd (%r14,%rdx,8),%ymm15
  1805e3:	c4 41 7c 5b ff       	vcvtdq2ps %ymm15,%ymm15
  1805e8:	c5 04 59 fb          	vmulps %ymm3,%ymm15,%ymm15
  1805ec:	c5 84 58 d2          	vaddps %ymm2,%ymm15,%ymm2
  1805f0:	c5 14 59 ec          	vmulps %ymm4,%ymm13,%ymm13
  1805f4:	c4 42 7d 21 7c d6 08 	vpmovsxbd 0x8(%r14,%rdx,8),%ymm15
  1805fb:	c4 41 7c 5b ff       	vcvtdq2ps %ymm15,%ymm15
  180600:	c5 04 59 fb          	vmulps %ymm3,%ymm15,%ymm15
  180604:	c4 41 14 58 ef       	vaddps %ymm15,%ymm13,%ymm13
  180609:	c5 24 59 dc          	vmulps %ymm4,%ymm11,%ymm11
  18060d:	c4 42 7d 21 7c d6 10 	vpmovsxbd 0x10(%r14,%rdx,8),%ymm15
  180614:	c4 41 7c 5b ff       	vcvtdq2ps %ymm15,%ymm15
  180619:	c5 04 59 fb          	vmulps %ymm3,%ymm15,%ymm15
  18061d:	c4 41 24 58 df       	vaddps %ymm15,%ymm11,%ymm11
  180622:	c5 34 59 cc          	vmulps %ymm4,%ymm9,%ymm9
  180626:	c4 42 7d 21 7c d6 18 	vpmovsxbd 0x18(%r14,%rdx,8),%ymm15
  18062d:	c4 41 7c 5b ff       	vcvtdq2ps %ymm15,%ymm15
  180632:	c5 04 59 fb          	vmulps %ymm3,%ymm15,%ymm15
  180636:	c4 41 34 58 cf       	vaddps %ymm15,%ymm9,%ymm9
  18063b:	c5 fc 28 a4 24 00 04 	vmovaps 0x400(%rsp),%ymm4
  180642:	00 00 
  180644:	c5 dc 59 d2          	vmulps %ymm2,%ymm4,%ymm2
  180648:	c4 42 7d 21 3c d3    	vpmovsxbd (%r11,%rdx,8),%ymm15
  18064e:	c4 41 7c 5b ff       	vcvtdq2ps %ymm15,%ymm15
  180653:	c5 04 59 fd          	vmulps %ymm5,%ymm15,%ymm15
  180657:	c5 84 58 d2          	vaddps %ymm2,%ymm15,%ymm2
  18065b:	c5 14 59 ec          	vmulps %ymm4,%ymm13,%ymm13
  18065f:	c4 42 7d 21 7c d3 08 	vpmovsxbd 0x8(%r11,%rdx,8),%ymm15
  180666:	c4 41 7c 5b ff       	vcvtdq2ps %ymm15,%ymm15
  18066b:	c5 04 59 fd          	vmulps %ymm5,%ymm15,%ymm15
  18066f:	c4 41 14 58 ef       	vaddps %ymm15,%ymm13,%ymm13
  180674:	c5 24 59 dc          	vmulps %ymm4,%ymm11,%ymm11
  180678:	c4 42 7d 21 7c d3 10 	vpmovsxbd 0x10(%r11,%rdx,8),%ymm15
  18067f:	c4 41 7c 5b ff       	vcvtdq2ps %ymm15,%ymm15
  180684:	c5 04 59 fd          	vmulps %ymm5,%ymm15,%ymm15
  180688:	c4 41 24 58 df       	vaddps %ymm15,%ymm11,%ymm11
  18068d:	c5 34 59 cc          	vmulps %ymm4,%ymm9,%ymm9
  180691:	c4 42 7d 21 7c d3 18 	vpmovsxbd 0x18(%r11,%rdx,8),%ymm15
  180698:	c4 41 7c 5b ff       	vcvtdq2ps %ymm15,%ymm15
  18069d:	c5 04 59 fd          	vmulps %ymm5,%ymm15,%ymm15
  1806a1:	c4 41 34 58 cf       	vaddps %ymm15,%ymm9,%ymm9
  1806a6:	c5 fc 28 a4 24 60 03 	vmovaps 0x360(%rsp),%ymm4
  1806ad:	00 00 
  1806af:	c5 dc 59 d2          	vmulps %ymm2,%ymm4,%ymm2
  1806b3:	c4 42 7d 21 3c d1    	vpmovsxbd (%r9,%rdx,8),%ymm15
  1806b9:	c4 41 7c 5b ff       	vcvtdq2ps %ymm15,%ymm15
  1806be:	c5 04 59 ff          	vmulps %ymm7,%ymm15,%ymm15
  1806c2:	c5 84 58 d2          	vaddps %ymm2,%ymm15,%ymm2
  1806c6:	c5 14 59 ec          	vmulps %ymm4,%ymm13,%ymm13
  1806ca:	c4 42 7d 21 7c d1 08 	vpmovsxbd 0x8(%r9,%rdx,8),%ymm15
  1806d1:	c4 41 7c 5b ff       	vcvtdq2ps %ymm15,%ymm15
  1806d6:	c5 04 59 ff          	vmulps %ymm7,%ymm15,%ymm15
  1806da:	c4 41 14 58 ef       	vaddps %ymm15,%ymm13,%ymm13
  1806df:	c5 24 59 dc          	vmulps %ymm4,%ymm11,%ymm11
  1806e3:	c4 42 7d 21 7c d1 10 	vpmovsxbd 0x10(%r9,%rdx,8),%ymm15
  1806ea:	c4 41 7c 5b ff       	vcvtdq2ps %ymm15,%ymm15
  1806ef:	c5 04 59 ff          	vmulps %ymm7,%ymm15,%ymm15
  1806f3:	c4 41 24 58 df       	vaddps %ymm15,%ymm11,%ymm11
  1806f8:	c5 34 59 cc          	vmulps %ymm4,%ymm9,%ymm9
  1806fc:	c4 42 7d 21 7c d1 18 	vpmovsxbd 0x18(%r9,%rdx,8),%ymm15
  180703:	c4 41 7c 5b ff       	vcvtdq2ps %ymm15,%ymm15
  180708:	c5 04 59 ff          	vmulps %ymm7,%ymm15,%ymm15
  18070c:	c4 c1 34 58 e7       	vaddps %ymm15,%ymm9,%ymm4
  180711:	c5 bc 59 d2          	vmulps %ymm2,%ymm8,%ymm2
  180715:	c4 42 7d 21 0c d0    	vpmovsxbd (%r8,%rdx,8),%ymm9
  18071b:	c4 41 7c 5b c9       	vcvtdq2ps %ymm9,%ymm9
  180720:	c5 34 59 c8          	vmulps %ymm0,%ymm9,%ymm9
  180724:	c5 34 58 ca          	vaddps %ymm2,%ymm9,%ymm9
  180728:	c4 c1 3c 59 d5       	vmulps %ymm13,%ymm8,%ymm2
  18072d:	c4 42 7d 21 6c d0 08 	vpmovsxbd 0x8(%r8,%rdx,8),%ymm13
  180734:	c4 41 7c 5b ed       	vcvtdq2ps %ymm13,%ymm13
  180739:	c5 14 59 e8          	vmulps %ymm0,%ymm13,%ymm13
  18073d:	c5 14 58 ea          	vaddps %ymm2,%ymm13,%ymm13
  180741:	c4 c1 3c 59 d3       	vmulps %ymm11,%ymm8,%ymm2
  180746:	c4 42 7d 21 5c d0 10 	vpmovsxbd 0x10(%r8,%rdx,8),%ymm11
  18074d:	c4 41 7c 5b db       	vcvtdq2ps %ymm11,%ymm11
  180752:	c5 24 59 d8          	vmulps %ymm0,%ymm11,%ymm11
  180756:	c5 24 58 fa          	vaddps %ymm2,%ymm11,%ymm15
  18075a:	c5 3c 59 dc          	vmulps %ymm4,%ymm8,%ymm11
  18075e:	e9 54 fc ff ff       	jmp    1803b7 <apeiron::engine::attn::i8::attn_core_i8_group_avx2_inner+0x14f7>
  180763:	48 8b 45 40          	mov    0x40(%rbp),%rax
  180767:	48 0f af d0          	imul   %rax,%rdx
  18076b:	49 89 cf             	mov    %rcx,%r15
  18076e:	48 01 ca             	add    %rcx,%rdx
  180771:	48 89 94 24 c0 05 00 	mov    %rdx,0x5c0(%rsp)
  180778:	00 
  180779:	4c 0f af f0          	imul   %rax,%r14
  18077d:	49 01 ce             	add    %rcx,%r14
  180780:	4c 89 b4 24 d8 05 00 	mov    %r14,0x5d8(%rsp)
  180787:	00 
  180788:	48 8b 8c 24 a8 00 00 	mov    0xa8(%rsp),%rcx
  18078f:	00 
  180790:	48 0f af c8          	imul   %rax,%rcx
  180794:	4c 01 f9             	add    %r15,%rcx
  180797:	48 89 8c 24 a8 00 00 	mov    %rcx,0xa8(%rsp)
  18079e:	00 
  18079f:	48 0f af f0          	imul   %rax,%rsi
  1807a3:	4c 01 fe             	add    %r15,%rsi
  1807a6:	48 89 b4 24 d0 05 00 	mov    %rsi,0x5d0(%rsp)
  1807ad:	00 
  1807ae:	48 8b 8c 24 a0 00 00 	mov    0xa0(%rsp),%rcx
  1807b5:	00 
  1807b6:	48 0f af c8          	imul   %rax,%rcx
  1807ba:	4c 01 f9             	add    %r15,%rcx
  1807bd:	48 89 8c 24 a0 00 00 	mov    %rcx,0xa0(%rsp)
  1807c4:	00 
  1807c5:	48 0f af f8          	imul   %rax,%rdi
  1807c9:	4c 01 ff             	add    %r15,%rdi
  1807cc:	48 89 bc 24 c8 05 00 	mov    %rdi,0x5c8(%rsp)
  1807d3:	00 
  1807d4:	48 8b 8c 24 98 00 00 	mov    0x98(%rsp),%rcx
  1807db:	00 
  1807dc:	48 0f af c8          	imul   %rax,%rcx
  1807e0:	4c 01 f9             	add    %r15,%rcx
  1807e3:	48 89 8c 24 98 00 00 	mov    %rcx,0x98(%rsp)
  1807ea:	00 
  1807eb:	4c 8b 9c 24 90 00 00 	mov    0x90(%rsp),%r11
  1807f2:	00 
  1807f3:	4c 0f af d8          	imul   %rax,%r11
  1807f7:	4d 01 fb             	add    %r15,%r11
  1807fa:	4c 89 9c 24 90 00 00 	mov    %r11,0x90(%rsp)
  180801:	00 
  180802:	c5 f8 28 84 24 10 07 	vmovaps 0x710(%rsp),%xmm0
  180809:	00 00 
  18080b:	c4 e3 79 21 84 24 00 	vinsertps $0x10,0x700(%rsp),%xmm0,%xmm0
  180812:	07 00 00 10 
  180816:	c4 e3 79 21 84 24 f0 	vinsertps $0x20,0x6f0(%rsp),%xmm0,%xmm0
  18081d:	06 00 00 20 
  180821:	c4 e3 79 21 c1 30    	vinsertps $0x30,%xmm1,%xmm0,%xmm0
  180827:	c5 f8 28 8c 24 50 07 	vmovaps 0x750(%rsp),%xmm1
  18082e:	00 00 
  180830:	c4 e3 71 21 8c 24 40 	vinsertps $0x10,0x740(%rsp),%xmm1,%xmm1
  180837:	07 00 00 10 
  18083b:	c4 e3 71 21 8c 24 30 	vinsertps $0x20,0x730(%rsp),%xmm1,%xmm1
  180842:	07 00 00 20 
  180846:	c4 e3 71 21 8c 24 20 	vinsertps $0x30,0x720(%rsp),%xmm1,%xmm1
  18084d:	07 00 00 30 
  180851:	c4 e3 75 18 c0 01    	vinsertf128 $0x1,%xmm0,%ymm1,%ymm0
  180857:	c5 fc 29 84 24 e0 08 	vmovaps %ymm0,0x8e0(%rsp)
  18085e:	00 00 
  180860:	b8 04 00 00 00       	mov    $0x4,%eax
  180865:	48 8b 4c 24 28       	mov    0x28(%rsp),%rcx
  18086a:	48 89 8c 24 58 02 00 	mov    %rcx,0x258(%rsp)
  180871:	00 
  180872:	48 8b 8c 24 f0 05 00 	mov    0x5f0(%rsp),%rcx
  180879:	00 
  18087a:	48 89 8c 24 50 02 00 	mov    %rcx,0x250(%rsp)
  180881:	00 
  180882:	48 8b 8c 24 f8 05 00 	mov    0x5f8(%rsp),%rcx
  180889:	00 
  18088a:	48 89 8c 24 48 02 00 	mov    %rcx,0x248(%rsp)
  180891:	00 
  180892:	48 8b 8c 24 18 06 00 	mov    0x618(%rsp),%rcx
  180899:	00 
  18089a:	48 89 8c 24 40 02 00 	mov    %rcx,0x240(%rsp)
  1808a1:	00 
  1808a2:	48 8b 4c 24 38       	mov    0x38(%rsp),%rcx
  1808a7:	48 89 8c 24 c0 06 00 	mov    %rcx,0x6c0(%rsp)
  1808ae:	00 
  1808af:	48 8b bc 24 c8 00 00 	mov    0xc8(%rsp),%rdi
  1808b6:	00 
  1808b7:	48 89 bc 24 a0 06 00 	mov    %rdi,0x6a0(%rsp)
  1808be:	00 
  1808bf:	31 f6                	xor    %esi,%esi
  1808c1:	48 8b 4c 24 48       	mov    0x48(%rsp),%rcx
  1808c6:	48 89 8c 24 a0 02 00 	mov    %rcx,0x2a0(%rsp)
  1808cd:	00 
  1808ce:	4c 8b bc 24 00 06 00 	mov    0x600(%rsp),%r15
  1808d5:	00 
  1808d6:	4c 8b a4 24 08 06 00 	mov    0x608(%rsp),%r12
  1808dd:	00 
  1808de:	4c 8b b4 24 10 06 00 	mov    0x610(%rsp),%r14
  1808e5:	00 
  1808e6:	48 89 84 24 78 01 00 	mov    %rax,0x178(%rsp)
  1808ed:	00 
  1808ee:	48 89 f1             	mov    %rsi,%rcx
  1808f1:	48 8b 45 40          	mov    0x40(%rbp),%rax
  1808f5:	48 0f af c8          	imul   %rax,%rcx
  1808f9:	48 89 8c 24 60 06 00 	mov    %rcx,0x660(%rsp)
  180900:	00 
  180901:	48 8d 4e 01          	lea    0x1(%rsi),%rcx
  180905:	48 0f af c8          	imul   %rax,%rcx
  180909:	48 89 8c 24 40 06 00 	mov    %rcx,0x640(%rsp)
  180910:	00 
  180911:	48 8d 4e 02          	lea    0x2(%rsi),%rcx
  180915:	48 0f af c8          	imul   %rax,%rcx
  180919:	48 89 8c 24 20 06 00 	mov    %rcx,0x620(%rsp)
  180920:	00 
  180921:	48 89 b4 24 68 02 00 	mov    %rsi,0x268(%rsp)
  180928:	00 
  180929:	48 8d 4e 03          	lea    0x3(%rsi),%rcx
  18092d:	48 0f af c8          	imul   %rax,%rcx
  180931:	48 89 8c 24 80 06 00 	mov    %rcx,0x680(%rsp)
  180938:	00 
  180939:	c5 f8 57 c0          	vxorps %xmm0,%xmm0,%xmm0
  18093d:	c5 fc 29 84 24 c0 07 	vmovaps %ymm0,0x7c0(%rsp)
  180944:	00 00 
  180946:	c5 fc 29 84 24 a0 07 	vmovaps %ymm0,0x7a0(%rsp)
  18094d:	00 00 
  18094f:	c5 fc 29 84 24 80 07 	vmovaps %ymm0,0x780(%rsp)
  180956:	00 00 
  180958:	c5 fc 29 84 24 60 07 	vmovaps %ymm0,0x760(%rsp)
  18095f:	00 00 
  180961:	48 8b 84 24 88 01 00 	mov    0x188(%rsp),%rax
  180968:	00 
  180969:	48 8b 8c 24 70 02 00 	mov    0x270(%rsp),%rcx
  180970:	00 
  180971:	31 d2                	xor    %edx,%edx
  180973:	c5 c0 57 ff          	vxorps %xmm7,%xmm7,%xmm7
  180977:	31 f6                	xor    %esi,%esi
  180979:	4c 89 c7             	mov    %r8,%rdi
  18097c:	c5 d8 57 e4          	vxorps %xmm4,%xmm4,%xmm4
  180980:	c5 e8 57 d2          	vxorps %xmm2,%xmm2,%xmm2
  180984:	c5 f8 57 c0          	vxorps %xmm0,%xmm0,%xmm0
  180988:	c4 41 38 57 c0       	vxorps %xmm8,%xmm8,%xmm8
  18098d:	c5 d0 57 ed          	vxorps %xmm5,%xmm5,%xmm5
  180991:	c5 e0 57 db          	vxorps %xmm3,%xmm3,%xmm3
  180995:	c5 f0 57 c9          	vxorps %xmm1,%xmm1,%xmm1
  180999:	4c 8b 9c 24 a0 02 00 	mov    0x2a0(%rsp),%r11
  1809a0:	00 
  1809a1:	66 66 66 66 66 66 2e 	data16 data16 data16 data16 data16 cs nopw 0x0(%rax,%rax,1)
  1809a8:	0f 1f 84 00 00 00 00 
  1809af:	00 
  1809b0:	c4 e2 7d 21 34 30    	vpmovsxbd (%rax,%rsi,1),%ymm6
  1809b6:	c4 62 7d 21 0c 31    	vpmovsxbd (%rcx,%rsi,1),%ymm9
  1809bc:	c5 fc 5b f6          	vcvtdq2ps %ymm6,%ymm6
  1809c0:	c4 41 7c 5b c9       	vcvtdq2ps %ymm9,%ymm9
  1809c5:	c4 41 7c 10 14 b3    	vmovups (%r11,%rsi,4),%ymm10
  1809cb:	c5 2c 59 de          	vmulps %ymm6,%ymm10,%ymm11
  1809cf:	c5 a4 58 ff          	vaddps %ymm7,%ymm11,%ymm7
  1809d3:	c4 41 2c 59 d1       	vmulps %ymm9,%ymm10,%ymm10
  1809d8:	c4 41 3c 58 c2       	vaddps %ymm10,%ymm8,%ymm8
  1809dd:	c4 41 7c 10 14 b7    	vmovups (%r15,%rsi,4),%ymm10
  1809e3:	c5 2c 59 de          	vmulps %ymm6,%ymm10,%ymm11
  1809e7:	c5 a4 58 e4          	vaddps %ymm4,%ymm11,%ymm4
  1809eb:	c4 41 2c 59 d1       	vmulps %ymm9,%ymm10,%ymm10
  1809f0:	c5 ac 58 ed          	vaddps %ymm5,%ymm10,%ymm5
  1809f4:	c4 41 7c 10 14 b4    	vmovups (%r12,%rsi,4),%ymm10
  1809fa:	c5 2c 59 de          	vmulps %ymm6,%ymm10,%ymm11
  1809fe:	c5 a4 58 d2          	vaddps %ymm2,%ymm11,%ymm2
  180a02:	c4 41 2c 59 d1       	vmulps %ymm9,%ymm10,%ymm10
  180a07:	c5 ac 58 db          	vaddps %ymm3,%ymm10,%ymm3
  180a0b:	c4 41 7c 10 14 b6    	vmovups (%r14,%rsi,4),%ymm10
  180a11:	c5 ac 59 f6          	vmulps %ymm6,%ymm10,%ymm6
  180a15:	c5 fc 58 c6          	vaddps %ymm6,%ymm0,%ymm0
  180a19:	c4 c1 2c 59 f1       	vmulps %ymm9,%ymm10,%ymm6
  180a1e:	c5 f4 58 ce          	vaddps %ymm6,%ymm1,%ymm1
  180a22:	48 83 c6 08          	add    $0x8,%rsi
  180a26:	48 ff cf             	dec    %rdi
  180a29:	75 85                	jne    1809b0 <apeiron::engine::attn::i8::attn_core_i8_group_avx2_inner+0x1af0>
  180a2b:	c4 41 43 7c c8       	vhaddps %xmm8,%xmm7,%xmm9
  180a30:	c5 fb 10 b4 94 40 04 	vmovsd 0x440(%rsp,%rdx,4),%xmm6
  180a37:	00 00 
  180a39:	c4 41 30 c6 c9 e8    	vshufps $0xe8,%xmm9,%xmm9,%xmm9
  180a3f:	c5 41 c6 d7 01       	vshufpd $0x1,%xmm7,%xmm7,%xmm10
  180a44:	c4 43 29 21 d0 9c    	vinsertps $0x9c,%xmm8,%xmm10,%xmm10
  180a4a:	c4 41 28 58 c9       	vaddps %xmm9,%xmm10,%xmm9
  180a4f:	c4 41 39 c6 d0 01    	vshufpd $0x1,%xmm8,%xmm8,%xmm10
  180a55:	c4 63 29 21 d7 cc    	vinsertps $0xcc,%xmm7,%xmm10,%xmm10
  180a5b:	c4 41 28 58 c9       	vaddps %xmm9,%xmm10,%xmm9
  180a60:	c4 43 7d 19 c0 01    	vextractf128 $0x1,%ymm8,%xmm8
  180a66:	c4 e3 7d 19 ff 01    	vextractf128 $0x1,%ymm7,%xmm7
  180a6c:	c4 43 41 21 d0 1c    	vinsertps $0x1c,%xmm8,%xmm7,%xmm10
  180a72:	c4 41 28 58 c9       	vaddps %xmm9,%xmm10,%xmm9
  180a77:	c4 63 39 21 d7 4c    	vinsertps $0x4c,%xmm7,%xmm8,%xmm10
  180a7d:	c4 41 28 58 c9       	vaddps %xmm9,%xmm10,%xmm9
  180a82:	c4 41 40 15 d0       	vunpckhps %xmm8,%xmm7,%xmm10
  180a87:	c4 41 28 58 c9       	vaddps %xmm9,%xmm10,%xmm9
  180a8c:	c4 41 39 c6 c0 01    	vshufpd $0x1,%xmm8,%xmm8,%xmm8
  180a92:	c4 e3 39 21 ff cc    	vinsertps $0xcc,%xmm7,%xmm8,%xmm7
  180a98:	c5 b0 58 ff          	vaddps %xmm7,%xmm9,%xmm7
  180a9c:	c5 c0 59 fe          	vmulps %xmm6,%xmm7,%xmm7
  180aa0:	c5 5b 7c c5          	vhaddps %xmm5,%xmm4,%xmm8
  180aa4:	c5 f8 13 bc 94 60 07 	vmovlps %xmm7,0x760(%rsp,%rdx,4)
  180aab:	00 00 
  180aad:	c4 c1 38 c6 f8 e8    	vshufps $0xe8,%xmm8,%xmm8,%xmm7
  180ab3:	c5 59 c6 c4 01       	vshufpd $0x1,%xmm4,%xmm4,%xmm8
  180ab8:	c4 63 39 21 c5 9c    	vinsertps $0x9c,%xmm5,%xmm8,%xmm8
  180abe:	c5 b8 58 ff          	vaddps %xmm7,%xmm8,%xmm7
  180ac2:	c5 51 c6 c5 01       	vshufpd $0x1,%xmm5,%xmm5,%xmm8
  180ac7:	c4 63 39 21 c4 cc    	vinsertps $0xcc,%xmm4,%xmm8,%xmm8
  180acd:	c5 b8 58 ff          	vaddps %xmm7,%xmm8,%xmm7
  180ad1:	c4 e3 7d 19 ed 01    	vextractf128 $0x1,%ymm5,%xmm5
  180ad7:	c4 e3 7d 19 e4 01    	vextractf128 $0x1,%ymm4,%xmm4
  180add:	c4 63 59 21 c5 1c    	vinsertps $0x1c,%xmm5,%xmm4,%xmm8
  180ae3:	c5 b8 58 ff          	vaddps %xmm7,%xmm8,%xmm7
  180ae7:	c4 63 51 21 c4 4c    	vinsertps $0x4c,%xmm4,%xmm5,%xmm8
  180aed:	c5 b8 58 ff          	vaddps %xmm7,%xmm8,%xmm7
  180af1:	c5 58 15 c5          	vunpckhps %xmm5,%xmm4,%xmm8
  180af5:	c5 b8 58 ff          	vaddps %xmm7,%xmm8,%xmm7
  180af9:	c5 d1 c6 ed 01       	vshufpd $0x1,%xmm5,%xmm5,%xmm5
  180afe:	c4 e3 51 21 e4 cc    	vinsertps $0xcc,%xmm4,%xmm5,%xmm4
  180b04:	c5 d8 58 e7          	vaddps %xmm7,%xmm4,%xmm4
  180b08:	c5 d8 59 e6          	vmulps %xmm6,%xmm4,%xmm4
  180b0c:	c5 f8 13 a4 94 80 07 	vmovlps %xmm4,0x780(%rsp,%rdx,4)
  180b13:	00 00 
  180b15:	c5 eb 7c e3          	vhaddps %xmm3,%xmm2,%xmm4
  180b19:	c5 d8 c6 e4 e8       	vshufps $0xe8,%xmm4,%xmm4,%xmm4
  180b1e:	c5 e9 c6 ea 01       	vshufpd $0x1,%xmm2,%xmm2,%xmm5
  180b23:	c4 e3 51 21 eb 9c    	vinsertps $0x9c,%xmm3,%xmm5,%xmm5
  180b29:	c5 d0 58 e4          	vaddps %xmm4,%xmm5,%xmm4
  180b2d:	c5 e1 c6 eb 01       	vshufpd $0x1,%xmm3,%xmm3,%xmm5
  180b32:	c4 e3 51 21 ea cc    	vinsertps $0xcc,%xmm2,%xmm5,%xmm5
  180b38:	c5 d0 58 e4          	vaddps %xmm4,%xmm5,%xmm4
  180b3c:	c4 e3 7d 19 db 01    	vextractf128 $0x1,%ymm3,%xmm3
  180b42:	c4 e3 7d 19 d2 01    	vextractf128 $0x1,%ymm2,%xmm2
  180b48:	c4 e3 69 21 eb 1c    	vinsertps $0x1c,%xmm3,%xmm2,%xmm5
  180b4e:	c5 d0 58 e4          	vaddps %xmm4,%xmm5,%xmm4
  180b52:	c4 e3 61 21 ea 4c    	vinsertps $0x4c,%xmm2,%xmm3,%xmm5
  180b58:	c5 d0 58 e4          	vaddps %xmm4,%xmm5,%xmm4
  180b5c:	c5 e8 15 eb          	vunpckhps %xmm3,%xmm2,%xmm5
  180b60:	c5 d0 58 e4          	vaddps %xmm4,%xmm5,%xmm4
  180b64:	c5 e1 c6 db 01       	vshufpd $0x1,%xmm3,%xmm3,%xmm3
  180b69:	c4 e3 61 21 d2 cc    	vinsertps $0xcc,%xmm2,%xmm3,%xmm2
  180b6f:	c5 e8 58 d4          	vaddps %xmm4,%xmm2,%xmm2
  180b73:	c5 e8 59 d6          	vmulps %xmm6,%xmm2,%xmm2
  180b77:	c5 f8 13 94 94 a0 07 	vmovlps %xmm2,0x7a0(%rsp,%rdx,4)
  180b7e:	00 00 
  180b80:	c5 fb 7c d1          	vhaddps %xmm1,%xmm0,%xmm2
  180b84:	c5 e8 c6 d2 e8       	vshufps $0xe8,%xmm2,%xmm2,%xmm2
  180b89:	c5 f9 c6 d8 01       	vshufpd $0x1,%xmm0,%xmm0,%xmm3
  180b8e:	c4 e3 61 21 d9 9c    	vinsertps $0x9c,%xmm1,%xmm3,%xmm3
  180b94:	c5 e0 58 d2          	vaddps %xmm2,%xmm3,%xmm2
  180b98:	c5 f1 c6 d9 01       	vshufpd $0x1,%xmm1,%xmm1,%xmm3
  180b9d:	c4 e3 61 21 d8 cc    	vinsertps $0xcc,%xmm0,%xmm3,%xmm3
  180ba3:	c5 e0 58 d2          	vaddps %xmm2,%xmm3,%xmm2
  180ba7:	c4 e3 7d 19 c9 01    	vextractf128 $0x1,%ymm1,%xmm1
  180bad:	c4 e3 7d 19 c0 01    	vextractf128 $0x1,%ymm0,%xmm0
  180bb3:	c4 e3 79 21 d9 1c    	vinsertps $0x1c,%xmm1,%xmm0,%xmm3
  180bb9:	c5 e0 58 d2          	vaddps %xmm2,%xmm3,%xmm2
  180bbd:	c4 e3 71 21 d8 4c    	vinsertps $0x4c,%xmm0,%xmm1,%xmm3
  180bc3:	c5 e0 58 d2          	vaddps %xmm2,%xmm3,%xmm2
  180bc7:	c5 f8 15 d9          	vunpckhps %xmm1,%xmm0,%xmm3
  180bcb:	c5 e0 58 d2          	vaddps %xmm2,%xmm3,%xmm2
  180bcf:	c5 f1 c6 c9 01       	vshufpd $0x1,%xmm1,%xmm1,%xmm1
  180bd4:	c4 e3 71 21 c0 cc    	vinsertps $0xcc,%xmm0,%xmm1,%xmm0
  180bda:	c5 f8 58 c2          	vaddps %xmm2,%xmm0,%xmm0
  180bde:	c5 f8 59 c6          	vmulps %xmm6,%xmm0,%xmm0
  180be2:	c5 f8 13 84 94 c0 07 	vmovlps %xmm0,0x7c0(%rsp,%rdx,4)
  180be9:	00 00 
  180beb:	4c 01 c9             	add    %r9,%rcx
  180bee:	4c 01 c8             	add    %r9,%rax
  180bf1:	48 83 fa 06          	cmp    $0x6,%rdx
  180bf5:	48 8d 52 02          	lea    0x2(%rdx),%rdx
  180bf9:	0f 82 74 fd ff ff    	jb     180973 <apeiron::engine::attn::i8::attn_core_i8_group_avx2_inner+0x1ab3>
  180bff:	c5 f8 57 c0          	vxorps %xmm0,%xmm0,%xmm0
  180c03:	c5 fc 29 84 24 20 03 	vmovaps %ymm0,0x320(%rsp)
  180c0a:	00 00 
  180c0c:	c5 fc 29 84 24 00 03 	vmovaps %ymm0,0x300(%rsp)
  180c13:	00 00 
  180c15:	c5 fc 29 84 24 e0 02 	vmovaps %ymm0,0x2e0(%rsp)
  180c1c:	00 00 
  180c1e:	c5 fc 29 84 24 c0 02 	vmovaps %ymm0,0x2c0(%rsp)
  180c25:	00 00 
  180c27:	c5 fc 29 84 24 40 01 	vmovaps %ymm0,0x140(%rsp)
  180c2e:	00 00 
  180c30:	c5 fc 29 84 24 20 01 	vmovaps %ymm0,0x120(%rsp)
  180c37:	00 00 
  180c39:	c5 fc 29 84 24 00 01 	vmovaps %ymm0,0x100(%rsp)
  180c40:	00 00 
  180c42:	c5 fc 29 84 24 e0 00 	vmovaps %ymm0,0xe0(%rsp)
  180c49:	00 00 
  180c4b:	c6 84 24 88 00 00 00 	movb   $0x1,0x88(%rsp)
  180c52:	01 
  180c53:	48 8b 94 24 68 02 00 	mov    0x268(%rsp),%rdx
  180c5a:	00 
  180c5b:	31 f6                	xor    %esi,%esi
  180c5d:	e9 83 01 00 00       	jmp    180de5 <apeiron::engine::attn::i8::attn_core_i8_group_avx2_inner+0x1f25>
  180c62:	c4 c3 49 21 c0 10    	vinsertps $0x10,%xmm8,%xmm6,%xmm0
  180c68:	c4 c3 79 21 c1 20    	vinsertps $0x20,%xmm9,%xmm0,%xmm0
  180c6e:	c4 c3 79 21 c2 30    	vinsertps $0x30,%xmm10,%xmm0,%xmm0
  180c74:	c4 c3 41 21 cb 10    	vinsertps $0x10,%xmm11,%xmm7,%xmm1
  180c7a:	c4 c3 71 21 cc 20    	vinsertps $0x20,%xmm12,%xmm1,%xmm1
  180c80:	c4 c3 71 21 cd 30    	vinsertps $0x30,%xmm13,%xmm1,%xmm1
  180c86:	c4 e3 7d 18 c1 01    	vinsertf128 $0x1,%xmm1,%ymm0,%ymm0
  180c8c:	c5 fc 5c 84 24 80 03 	vsubps 0x380(%rsp),%ymm0,%ymm0
  180c93:	00 00 
  180c95:	48 8d bc 24 20 02 00 	lea    0x220(%rsp),%rdi
  180c9c:	00 
  180c9d:	c5 fc 29 a4 24 80 02 	vmovaps %ymm4,0x280(%rsp)
  180ca4:	00 00 
  180ca6:	c5 f8 29 ac 24 60 03 	vmovaps %xmm5,0x360(%rsp)
  180cad:	00 00 
  180caf:	c5 7a 11 bc 24 40 03 	vmovss %xmm15,0x340(%rsp)
  180cb6:	00 00 
  180cb8:	e8 23 ac 01 00       	call   19b8e0 <apeiron::engine::mixer::f32_carrier::exp_f32_avx2>
  180cbd:	48 8b b4 24 20 04 00 	mov    0x420(%rsp),%rsi
  180cc4:	00 
  180cc5:	48 8b 94 24 00 02 00 	mov    0x200(%rsp),%rdx
  180ccc:	00 
  180ccd:	c5 fa 10 84 24 40 03 	vmovss 0x340(%rsp),%xmm0
  180cd4:	00 00 
  180cd6:	c5 fa 59 84 24 20 02 	vmulss 0x220(%rsp),%xmm0,%xmm0
  180cdd:	00 00 
  180cdf:	c5 fc 28 8c 24 20 02 	vmovaps 0x220(%rsp),%ymm1
  180ce6:	00 00 
  180ce8:	c5 fc 28 9c 24 80 02 	vmovaps 0x280(%rsp),%ymm3
  180cef:	00 00 
  180cf1:	c5 e2 58 c0          	vaddss %xmm0,%xmm3,%xmm0
  180cf5:	c5 fa 59 84 24 24 02 	vmulss 0x224(%rsp),%xmm0,%xmm0
  180cfc:	00 00 
  180cfe:	c5 fa 16 d3          	vmovshdup %xmm3,%xmm2
  180d02:	c5 ea 58 c0          	vaddss %xmm0,%xmm2,%xmm0
  180d06:	c5 fa 59 84 24 28 02 	vmulss 0x228(%rsp),%xmm0,%xmm0
  180d0d:	00 00 
  180d0f:	c5 e1 c6 d3 01       	vshufpd $0x1,%xmm3,%xmm3,%xmm2
  180d14:	c5 ea 58 c0          	vaddss %xmm0,%xmm2,%xmm0
  180d18:	c5 fa 59 84 24 2c 02 	vmulss 0x22c(%rsp),%xmm0,%xmm0
  180d1f:	00 00 
  180d21:	c5 e0 c6 d3 ff       	vshufps $0xff,%xmm3,%xmm3,%xmm2
  180d26:	c5 ea 58 c0          	vaddss %xmm0,%xmm2,%xmm0
  180d2a:	c5 fa 59 84 24 30 02 	vmulss 0x230(%rsp),%xmm0,%xmm0
  180d31:	00 00 
  180d33:	c5 f8 28 a4 24 60 03 	vmovaps 0x360(%rsp),%xmm4
  180d3a:	00 00 
  180d3c:	c5 da 58 c0          	vaddss %xmm0,%xmm4,%xmm0
  180d40:	c5 fa 59 84 24 34 02 	vmulss 0x234(%rsp),%xmm0,%xmm0
  180d47:	00 00 
  180d49:	c5 fa 16 d4          	vmovshdup %xmm4,%xmm2
  180d4d:	c5 ea 58 c0          	vaddss %xmm0,%xmm2,%xmm0
  180d51:	c5 fa 59 84 24 38 02 	vmulss 0x238(%rsp),%xmm0,%xmm0
  180d58:	00 00 
  180d5a:	c5 d9 c6 d4 01       	vshufpd $0x1,%xmm4,%xmm4,%xmm2
  180d5f:	c5 ea 58 c0          	vaddss %xmm0,%xmm2,%xmm0
  180d63:	c5 fa 59 84 24 3c 02 	vmulss 0x23c(%rsp),%xmm0,%xmm0
  180d6a:	00 00 
  180d6c:	c5 fc 11 8c f4 c0 02 	vmovups %ymm1,0x2c0(%rsp,%rsi,8)
  180d73:	00 00 
  180d75:	c5 d8 c6 d4 ff       	vshufps $0xff,%xmm4,%xmm4,%xmm2
  180d7a:	c5 ea 58 c0          	vaddss %xmm0,%xmm2,%xmm0
  180d7e:	c5 e4 59 94 24 e0 08 	vmulps 0x8e0(%rsp),%ymm3,%ymm2
  180d85:	00 00 
  180d87:	c5 fc 11 94 f4 e0 00 	vmovups %ymm2,0xe0(%rsp,%rsi,8)
  180d8e:	00 00 
  180d90:	c4 e2 7d 18 15 7f 3d 	vbroadcastss -0x15c281(%rip),%ymm2        # 24b18 <GCC_except_table0+0x42c>
  180d97:	ea ff 
  180d99:	c5 f4 c2 ca 00       	vcmpeqps %ymm2,%ymm1,%ymm1
  180d9e:	c5 ed 76 d2          	vpcmpeqd %ymm2,%ymm2,%ymm2
  180da2:	c4 e2 7d 0e ca       	vtestps %ymm2,%ymm1
  180da7:	0f 92 c0             	setb   %al
  180daa:	20 84 24 88 00 00 00 	and    %al,0x88(%rsp)
  180db1:	c5 f8 28 8c 24 00 04 	vmovaps 0x400(%rsp),%xmm1
  180db8:	00 00 
  180dba:	48 8b 84 24 a0 06 00 	mov    0x6a0(%rsp),%rax
  180dc1:	00 
  180dc2:	c5 fa 11 04 30       	vmovss %xmm0,(%rax,%rsi,1)
  180dc7:	48 8b 84 24 c0 06 00 	mov    0x6c0(%rsp),%rax
  180dce:	00 
  180dcf:	c5 fa 11 0c 30       	vmovss %xmm1,(%rax,%rsi,1)
  180dd4:	48 83 c6 04          	add    $0x4,%rsi
  180dd8:	48 ff c2             	inc    %rdx
  180ddb:	48 83 fe 10          	cmp    $0x10,%rsi
  180ddf:	0f 84 83 03 00 00    	je     181168 <apeiron::engine::attn::i8::attn_core_i8_group_avx2_inner+0x22a8>
  180de5:	48 3b 54 24 18       	cmp    0x18(%rsp),%rdx
  180dea:	0f 83 65 1d 00 00    	jae    182b55 <apeiron::engine::attn::i8::attn_core_i8_group_avx2_inner+0x3c95>
  180df0:	c5 f9 6e 84 f4 60 07 	vmovd  0x760(%rsp,%rsi,8),%xmm0
  180df7:	00 00 
  180df9:	c5 f9 7e c0          	vmovd  %xmm0,%eax
  180dfd:	01 c0                	add    %eax,%eax
  180dff:	3d ff ff ff fe       	cmp    $0xfeffffff,%eax
  180e04:	0f 87 67 1b 00 00    	ja     182971 <apeiron::engine::attn::i8::attn_core_i8_group_avx2_inner+0x3ab1>
  180e0a:	c5 f9 6e 8c f4 64 07 	vmovd  0x764(%rsp,%rsi,8),%xmm1
  180e11:	00 00 
  180e13:	c5 f9 7e c8          	vmovd  %xmm1,%eax
  180e17:	01 c0                	add    %eax,%eax
  180e19:	3d ff ff ff fe       	cmp    $0xfeffffff,%eax
  180e1e:	0f 87 4d 1b 00 00    	ja     182971 <apeiron::engine::attn::i8::attn_core_i8_group_avx2_inner+0x3ab1>
  180e24:	c5 f9 6e 94 f4 68 07 	vmovd  0x768(%rsp,%rsi,8),%xmm2
  180e2b:	00 00 
  180e2d:	c5 f9 7e d0          	vmovd  %xmm2,%eax
  180e31:	01 c0                	add    %eax,%eax
  180e33:	3d ff ff ff fe       	cmp    $0xfeffffff,%eax
  180e38:	0f 87 33 1b 00 00    	ja     182971 <apeiron::engine::attn::i8::attn_core_i8_group_avx2_inner+0x3ab1>
  180e3e:	c5 f9 6e 9c f4 6c 07 	vmovd  0x76c(%rsp,%rsi,8),%xmm3
  180e45:	00 00 
  180e47:	c5 f9 7e d8          	vmovd  %xmm3,%eax
  180e4b:	01 c0                	add    %eax,%eax
  180e4d:	3d ff ff ff fe       	cmp    $0xfeffffff,%eax
  180e52:	0f 87 19 1b 00 00    	ja     182971 <apeiron::engine::attn::i8::attn_core_i8_group_avx2_inner+0x3ab1>
  180e58:	c5 f9 6e a4 f4 70 07 	vmovd  0x770(%rsp,%rsi,8),%xmm4
  180e5f:	00 00 
  180e61:	c5 f9 7e e0          	vmovd  %xmm4,%eax
  180e65:	01 c0                	add    %eax,%eax
  180e67:	3d ff ff ff fe       	cmp    $0xfeffffff,%eax
  180e6c:	0f 87 ff 1a 00 00    	ja     182971 <apeiron::engine::attn::i8::attn_core_i8_group_avx2_inner+0x3ab1>
  180e72:	c5 f9 6e bc f4 74 07 	vmovd  0x774(%rsp,%rsi,8),%xmm7
  180e79:	00 00 
  180e7b:	c5 f9 7e f8          	vmovd  %xmm7,%eax
  180e7f:	01 c0                	add    %eax,%eax
  180e81:	3d ff ff ff fe       	cmp    $0xfeffffff,%eax
  180e86:	0f 87 e5 1a 00 00    	ja     182971 <apeiron::engine::attn::i8::attn_core_i8_group_avx2_inner+0x3ab1>
  180e8c:	c5 79 6e 84 f4 78 07 	vmovd  0x778(%rsp,%rsi,8),%xmm8
  180e93:	00 00 
  180e95:	c5 79 7e c0          	vmovd  %xmm8,%eax
  180e99:	01 c0                	add    %eax,%eax
  180e9b:	3d ff ff ff fe       	cmp    $0xfeffffff,%eax
  180ea0:	0f 87 cb 1a 00 00    	ja     182971 <apeiron::engine::attn::i8::attn_core_i8_group_avx2_inner+0x3ab1>
  180ea6:	c5 79 6e 8c f4 7c 07 	vmovd  0x77c(%rsp,%rsi,8),%xmm9
  180ead:	00 00 
  180eaf:	c5 79 7e c8          	vmovd  %xmm9,%eax
  180eb3:	01 c0                	add    %eax,%eax
  180eb5:	3d ff ff ff fe       	cmp    $0xfeffffff,%eax
  180eba:	0f 87 b1 1a 00 00    	ja     182971 <apeiron::engine::attn::i8::attn_core_i8_group_avx2_inner+0x3ab1>
  180ec0:	48 8b 84 24 c0 06 00 	mov    0x6c0(%rsp),%rax
  180ec7:	00 
  180ec8:	c5 fa 10 2c 30       	vmovss (%rax,%rsi,1),%xmm5
  180ecd:	c5 f9 7e 84 24 60 03 	vmovd  %xmm0,0x360(%rsp)
  180ed4:	00 00 
  180ed6:	c5 f8 29 ac 24 e0 03 	vmovaps %xmm5,0x3e0(%rsp)
  180edd:	00 00 
  180edf:	c5 fa 5f c5          	vmaxss %xmm5,%xmm0,%xmm0
  180ee3:	c5 f9 7e 8c 24 80 02 	vmovd  %xmm1,0x280(%rsp)
  180eea:	00 00 
  180eec:	c5 f2 5f e8          	vmaxss %xmm0,%xmm1,%xmm5
  180ef0:	c5 f9 7e 94 24 40 03 	vmovd  %xmm2,0x340(%rsp)
  180ef7:	00 00 
  180ef9:	c5 ea 5f f5          	vmaxss %xmm5,%xmm2,%xmm6
  180efd:	c5 f9 7e 9c 24 80 05 	vmovd  %xmm3,0x580(%rsp)
  180f04:	00 00 
  180f06:	c5 e2 5f ce          	vmaxss %xmm6,%xmm3,%xmm1
  180f0a:	c5 f9 7e a4 24 60 04 	vmovd  %xmm4,0x460(%rsp)
  180f11:	00 00 
  180f13:	c5 da 5f d9          	vmaxss %xmm1,%xmm4,%xmm3
  180f17:	c5 f9 7e bc 24 a0 04 	vmovd  %xmm7,0x4a0(%rsp)
  180f1e:	00 00 
  180f20:	c5 c2 5f e3          	vmaxss %xmm3,%xmm7,%xmm4
  180f24:	c5 79 7e 84 24 80 04 	vmovd  %xmm8,0x480(%rsp)
  180f2b:	00 00 
  180f2d:	c5 ba 5f fc          	vmaxss %xmm4,%xmm8,%xmm7
  180f31:	c5 79 7e 8c 24 e0 04 	vmovd  %xmm9,0x4e0(%rsp)
  180f38:	00 00 
  180f3a:	c5 b2 5f d7          	vmaxss %xmm7,%xmm9,%xmm2
  180f3e:	c5 f8 29 84 24 a0 03 	vmovaps %xmm0,0x3a0(%rsp)
  180f45:	00 00 
  180f47:	c5 f8 29 ac 24 60 05 	vmovaps %xmm5,0x560(%rsp)
  180f4e:	00 00 
  180f50:	c4 e3 79 21 c5 10    	vinsertps $0x10,%xmm5,%xmm0,%xmm0
  180f56:	c5 f8 29 b4 24 40 05 	vmovaps %xmm6,0x540(%rsp)
  180f5d:	00 00 
  180f5f:	c4 e3 79 21 c6 20    	vinsertps $0x20,%xmm6,%xmm0,%xmm0
  180f65:	c5 f8 29 8c 24 c0 03 	vmovaps %xmm1,0x3c0(%rsp)
  180f6c:	00 00 
  180f6e:	c4 e3 79 21 c1 30    	vinsertps $0x30,%xmm1,%xmm0,%xmm0
  180f74:	c5 f8 29 9c 24 20 05 	vmovaps %xmm3,0x520(%rsp)
  180f7b:	00 00 
  180f7d:	c5 f8 29 a4 24 00 05 	vmovaps %xmm4,0x500(%rsp)
  180f84:	00 00 
  180f86:	c4 e3 61 21 cc 10    	vinsertps $0x10,%xmm4,%xmm3,%xmm1
  180f8c:	c5 f8 29 bc 24 c0 04 	vmovaps %xmm7,0x4c0(%rsp)
  180f93:	00 00 
  180f95:	c4 e3 71 21 cf 20    	vinsertps $0x20,%xmm7,%xmm1,%xmm1
  180f9b:	c5 f8 29 94 24 00 04 	vmovaps %xmm2,0x400(%rsp)
  180fa2:	00 00 
  180fa4:	c4 e3 71 21 ca 30    	vinsertps $0x30,%xmm2,%xmm1,%xmm1
  180faa:	c4 e3 7d 18 c9 01    	vinsertf128 $0x1,%xmm1,%ymm0,%ymm1
  180fb0:	c5 fc 10 84 f4 60 07 	vmovups 0x760(%rsp,%rsi,8),%ymm0
  180fb7:	00 00 
  180fb9:	c5 fc 29 8c 24 80 03 	vmovaps %ymm1,0x380(%rsp)
  180fc0:	00 00 
  180fc2:	c5 fc 5c c1          	vsubps %ymm1,%ymm0,%ymm0
  180fc6:	48 8d bc 24 20 02 00 	lea    0x220(%rsp),%rdi
  180fcd:	00 
  180fce:	48 89 94 24 00 02 00 	mov    %rdx,0x200(%rsp)
  180fd5:	00 
  180fd6:	48 89 b4 24 20 04 00 	mov    %rsi,0x420(%rsp)
  180fdd:	00 
  180fde:	e8 fd a8 01 00       	call   19b8e0 <apeiron::engine::mixer::f32_carrier::exp_f32_avx2>
  180fe3:	48 8b 94 24 00 02 00 	mov    0x200(%rsp),%rdx
  180fea:	00 
  180feb:	4c 8b 54 24 30       	mov    0x30(%rsp),%r10
  180ff0:	4c 39 d2             	cmp    %r10,%rdx
  180ff3:	0f 83 7a 1b 00 00    	jae    182b73 <apeiron::engine::attn::i8::attn_core_i8_group_avx2_inner+0x3cb3>
  180ff9:	c5 fc 28 a4 24 20 02 	vmovaps 0x220(%rsp),%ymm4
  181000:	00 00 
  181002:	c5 fa 10 84 24 e0 04 	vmovss 0x4e0(%rsp),%xmm0
  181009:	00 00 
  18100b:	c5 78 28 ac 24 c0 04 	vmovaps 0x4c0(%rsp),%xmm13
  181012:	00 00 
  181014:	c4 c1 78 2e c5       	vucomiss %xmm13,%xmm0
  181019:	48 8b 84 24 a0 06 00 	mov    0x6a0(%rsp),%rax
  181020:	00 
  181021:	48 8b b4 24 20 04 00 	mov    0x420(%rsp),%rsi
  181028:	00 
  181029:	c5 7a 10 3c 30       	vmovss (%rax,%rsi,1),%xmm15
  18102e:	c4 e3 7d 19 e5 01    	vextractf128 $0x1,%ymm4,%xmm5
  181034:	c5 fa 10 84 24 60 03 	vmovss 0x360(%rsp),%xmm0
  18103b:	00 00 
  18103d:	c5 fa 10 8c 24 80 02 	vmovss 0x280(%rsp),%xmm1
  181044:	00 00 
  181046:	c5 fa 10 94 24 40 03 	vmovss 0x340(%rsp),%xmm2
  18104d:	00 00 
  18104f:	c5 fa 10 9c 24 80 05 	vmovss 0x580(%rsp),%xmm3
  181056:	00 00 
  181058:	c5 f8 28 b4 24 e0 03 	vmovaps 0x3e0(%rsp),%xmm6
  18105f:	00 00 
  181061:	c5 f8 28 bc 24 c0 03 	vmovaps 0x3c0(%rsp),%xmm7
  181068:	00 00 
  18106a:	c5 78 28 84 24 a0 03 	vmovaps 0x3a0(%rsp),%xmm8
  181071:	00 00 
  181073:	c5 78 28 8c 24 60 05 	vmovaps 0x560(%rsp),%xmm9
  18107a:	00 00 
  18107c:	c5 78 28 94 24 40 05 	vmovaps 0x540(%rsp),%xmm10
  181083:	00 00 
  181085:	c5 78 28 9c 24 20 05 	vmovaps 0x520(%rsp),%xmm11
  18108c:	00 00 
  18108e:	c5 78 28 a4 24 00 05 	vmovaps 0x500(%rsp),%xmm12
  181095:	00 00 
  181097:	0f 87 c5 fb ff ff    	ja     180c62 <apeiron::engine::attn::i8::attn_core_i8_group_avx2_inner+0x1da2>
  18109d:	c5 7a 10 b4 24 a0 04 	vmovss 0x4a0(%rsp),%xmm14
  1810a4:	00 00 
  1810a6:	c4 41 78 2e f3       	vucomiss %xmm11,%xmm14
  1810ab:	0f 87 b1 fb ff ff    	ja     180c62 <apeiron::engine::attn::i8::attn_core_i8_group_avx2_inner+0x1da2>
  1810b1:	c5 7a 10 b4 24 80 04 	vmovss 0x480(%rsp),%xmm14
  1810b8:	00 00 
  1810ba:	c4 41 78 2e f4       	vucomiss %xmm12,%xmm14
  1810bf:	0f 87 9d fb ff ff    	ja     180c62 <apeiron::engine::attn::i8::attn_core_i8_group_avx2_inner+0x1da2>
  1810c5:	c5 f8 2e c6          	vucomiss %xmm6,%xmm0
  1810c9:	0f 87 93 fb ff ff    	ja     180c62 <apeiron::engine::attn::i8::attn_core_i8_group_avx2_inner+0x1da2>
  1810cf:	c4 c1 78 2e c8       	vucomiss %xmm8,%xmm1
  1810d4:	0f 87 88 fb ff ff    	ja     180c62 <apeiron::engine::attn::i8::attn_core_i8_group_avx2_inner+0x1da2>
  1810da:	c4 c1 78 2e d1       	vucomiss %xmm9,%xmm2
  1810df:	0f 87 7d fb ff ff    	ja     180c62 <apeiron::engine::attn::i8::attn_core_i8_group_avx2_inner+0x1da2>
  1810e5:	c4 c1 78 2e da       	vucomiss %xmm10,%xmm3
  1810ea:	0f 87 72 fb ff ff    	ja     180c62 <apeiron::engine::attn::i8::attn_core_i8_group_avx2_inner+0x1da2>
  1810f0:	c5 fa 10 84 24 60 04 	vmovss 0x460(%rsp),%xmm0
  1810f7:	00 00 
  1810f9:	c5 f8 2e c7          	vucomiss %xmm7,%xmm0
  1810fd:	0f 87 5f fb ff ff    	ja     180c62 <apeiron::engine::attn::i8::attn_core_i8_group_avx2_inner+0x1da2>
  181103:	c4 e2 7d 18 05 0c 3a 	vbroadcastss -0x15c5f4(%rip),%ymm0        # 24b18 <GCC_except_table0+0x42c>
  18110a:	ea ff 
  18110c:	c5 fc 11 84 f4 c0 02 	vmovups %ymm0,0x2c0(%rsp,%rsi,8)
  181113:	00 00 
  181115:	c5 82 58 c4          	vaddss %xmm4,%xmm15,%xmm0
  181119:	c5 fa 16 cc          	vmovshdup %xmm4,%xmm1
  18111d:	c5 f2 58 c0          	vaddss %xmm0,%xmm1,%xmm0
  181121:	c5 d9 c6 cc 01       	vshufpd $0x1,%xmm4,%xmm4,%xmm1
  181126:	c5 f2 58 c0          	vaddss %xmm0,%xmm1,%xmm0
  18112a:	c5 d8 c6 cc ff       	vshufps $0xff,%xmm4,%xmm4,%xmm1
  18112f:	c5 f2 58 c0          	vaddss %xmm0,%xmm1,%xmm0
  181133:	c5 d2 58 c0          	vaddss %xmm0,%xmm5,%xmm0
  181137:	c5 fa 16 cd          	vmovshdup %xmm5,%xmm1
  18113b:	c5 f2 58 c0          	vaddss %xmm0,%xmm1,%xmm0
  18113f:	c5 d1 c6 cd 01       	vshufpd $0x1,%xmm5,%xmm5,%xmm1
  181144:	c5 f2 58 c0          	vaddss %xmm0,%xmm1,%xmm0
  181148:	c5 d0 c6 cd ff       	vshufps $0xff,%xmm5,%xmm5,%xmm1
  18114d:	c5 f2 58 c0          	vaddss %xmm0,%xmm1,%xmm0
  181151:	c5 dc 59 8c 24 e0 08 	vmulps 0x8e0(%rsp),%ymm4,%ymm1
  181158:	00 00 
  18115a:	c5 fc 11 8c f4 e0 00 	vmovups %ymm1,0xe0(%rsp,%rsi,8)
  181161:	00 00 
  181163:	e9 49 fc ff ff       	jmp    180db1 <apeiron::engine::attn::i8::attn_core_i8_group_avx2_inner+0x1ef1>
  181168:	48 83 7d 40 10       	cmpq   $0x10,0x40(%rbp)
  18116d:	0f 83 1a 09 00 00    	jae    181a8d <apeiron::engine::attn::i8::attn_core_i8_group_avx2_inner+0x2bcd>
  181173:	45 31 db             	xor    %r11d,%r11d
  181176:	48 8b 8c 24 90 01 00 	mov    0x190(%rsp),%rcx
  18117d:	00 
  18117e:	4c 29 d9             	sub    %r11,%rcx
  181181:	0f 86 7e 08 00 00    	jbe    181a05 <apeiron::engine::attn::i8::attn_core_i8_group_avx2_inner+0x2b45>
  181187:	4d 89 da             	mov    %r11,%r10
  18118a:	c4 e2 7d 18 84 24 c0 	vbroadcastss 0x2c0(%rsp),%ymm0
  181191:	02 00 00 
  181194:	c5 fc 29 84 24 00 02 	vmovaps %ymm0,0x200(%rsp)
  18119b:	00 00 
  18119d:	c4 e2 7d 18 84 24 e0 	vbroadcastss 0x2e0(%rsp),%ymm0
  1811a4:	02 00 00 
  1811a7:	c5 fc 29 84 24 20 04 	vmovaps %ymm0,0x420(%rsp)
  1811ae:	00 00 
  1811b0:	c4 e2 7d 18 84 24 00 	vbroadcastss 0x300(%rsp),%ymm0
  1811b7:	03 00 00 
  1811ba:	c5 fc 29 84 24 00 04 	vmovaps %ymm0,0x400(%rsp)
  1811c1:	00 00 
  1811c3:	c4 e2 7d 18 84 24 20 	vbroadcastss 0x320(%rsp),%ymm0
  1811ca:	03 00 00 
  1811cd:	c5 fc 29 84 24 60 03 	vmovaps %ymm0,0x360(%rsp)
  1811d4:	00 00 
  1811d6:	c4 e2 7d 18 84 24 c4 	vbroadcastss 0x2c4(%rsp),%ymm0
  1811dd:	02 00 00 
  1811e0:	c5 fc 29 84 24 80 02 	vmovaps %ymm0,0x280(%rsp)
  1811e7:	00 00 
  1811e9:	c4 e2 7d 18 84 24 e4 	vbroadcastss 0x2e4(%rsp),%ymm0
  1811f0:	02 00 00 
  1811f3:	c5 fc 29 84 24 40 03 	vmovaps %ymm0,0x340(%rsp)
  1811fa:	00 00 
  1811fc:	c4 e2 7d 18 84 24 04 	vbroadcastss 0x304(%rsp),%ymm0
  181203:	03 00 00 
  181206:	c5 fc 29 84 24 80 05 	vmovaps %ymm0,0x580(%rsp)
  18120d:	00 00 
  18120f:	c5 fb 10 84 24 24 03 	vmovsd 0x324(%rsp),%xmm0
  181216:	00 00 
  181218:	c4 e2 7d 18 c0       	vbroadcastss %xmm0,%ymm0
  18121d:	c5 fc 29 84 24 e0 03 	vmovaps %ymm0,0x3e0(%rsp)
  181224:	00 00 
  181226:	c4 e2 7d 18 84 24 c8 	vbroadcastss 0x2c8(%rsp),%ymm0
  18122d:	02 00 00 
  181230:	c5 fc 29 84 24 c0 03 	vmovaps %ymm0,0x3c0(%rsp)
  181237:	00 00 
  181239:	c4 e2 7d 18 84 24 e8 	vbroadcastss 0x2e8(%rsp),%ymm0
  181240:	02 00 00 
  181243:	c5 fc 29 84 24 a0 03 	vmovaps %ymm0,0x3a0(%rsp)
  18124a:	00 00 
  18124c:	c4 e2 7d 18 84 24 08 	vbroadcastss 0x308(%rsp),%ymm0
  181253:	03 00 00 
  181256:	c5 fc 29 84 24 60 05 	vmovaps %ymm0,0x560(%rsp)
  18125d:	00 00 
  18125f:	c5 fb 12 84 24 28 03 	vmovddup 0x328(%rsp),%xmm0
  181266:	00 00 
  181268:	c4 e2 7d 18 c0       	vbroadcastss %xmm0,%ymm0
  18126d:	c5 fc 29 84 24 40 05 	vmovaps %ymm0,0x540(%rsp)
  181274:	00 00 
  181276:	c4 e2 7d 18 84 24 cc 	vbroadcastss 0x2cc(%rsp),%ymm0
  18127d:	02 00 00 
  181280:	c5 fc 29 84 24 20 05 	vmovaps %ymm0,0x520(%rsp)
  181287:	00 00 
  181289:	c4 e2 7d 18 84 24 ec 	vbroadcastss 0x2ec(%rsp),%ymm0
  181290:	02 00 00 
  181293:	c5 fc 29 84 24 00 05 	vmovaps %ymm0,0x500(%rsp)
  18129a:	00 00 
  18129c:	c5 fb 10 84 24 44 01 	vmovsd 0x144(%rsp),%xmm0
  1812a3:	00 00 
  1812a5:	c4 e2 7d 18 c0       	vbroadcastss %xmm0,%ymm0
  1812aa:	c5 fc 29 84 24 e0 04 	vmovaps %ymm0,0x4e0(%rsp)
  1812b1:	00 00 
  1812b3:	c5 fb 12 84 24 48 01 	vmovddup 0x148(%rsp),%xmm0
  1812ba:	00 00 
  1812bc:	c4 e2 7d 18 c0       	vbroadcastss %xmm0,%ymm0
  1812c1:	c5 fc 29 84 24 c0 04 	vmovaps %ymm0,0x4c0(%rsp)
  1812c8:	00 00 
  1812ca:	48 8b 84 24 c0 00 00 	mov    0xc0(%rsp),%rax
  1812d1:	00 
  1812d2:	4e 8d 0c d8          	lea    (%rax,%r11,8),%r9
  1812d6:	48 8b 84 24 80 00 00 	mov    0x80(%rsp),%rax
  1812dd:	00 
  1812de:	4a 8d 04 d8          	lea    (%rax,%r11,8),%rax
  1812e2:	48 89 84 24 a0 04 00 	mov    %rax,0x4a0(%rsp)
  1812e9:	00 
  1812ea:	48 8b 44 24 70       	mov    0x70(%rsp),%rax
  1812ef:	4a 8d 04 d8          	lea    (%rax,%r11,8),%rax
  1812f3:	48 89 84 24 80 04 00 	mov    %rax,0x480(%rsp)
  1812fa:	00 
  1812fb:	48 8b 84 24 b8 00 00 	mov    0xb8(%rsp),%rax
  181302:	00 
  181303:	4a 8d 04 d8          	lea    (%rax,%r11,8),%rax
  181307:	48 89 84 24 60 04 00 	mov    %rax,0x460(%rsp)
  18130e:	00 
  18130f:	48 8b 84 24 b0 00 00 	mov    0xb0(%rsp),%rax
  181316:	00 
  181317:	4a 8d 04 d8          	lea    (%rax,%r11,8),%rax
  18131b:	48 89 84 24 80 03 00 	mov    %rax,0x380(%rsp)
  181322:	00 
  181323:	48 8b 44 24 78       	mov    0x78(%rsp),%rax
  181328:	4a 8d 04 d8          	lea    (%rax,%r11,8),%rax
  18132c:	48 89 84 24 88 00 00 	mov    %rax,0x88(%rsp)
  181333:	00 
  181334:	48 8b 44 24 68       	mov    0x68(%rsp),%rax
  181339:	4a 8d 04 d8          	lea    (%rax,%r11,8),%rax
  18133d:	48 89 84 24 80 06 00 	mov    %rax,0x680(%rsp)
  181344:	00 
  181345:	48 8b 44 24 60       	mov    0x60(%rsp),%rax
  18134a:	4a 8d 14 d8          	lea    (%rax,%r11,8),%rdx
  18134e:	49 c1 e2 05          	shl    $0x5,%r10
  181352:	48 8b 84 24 40 02 00 	mov    0x240(%rsp),%rax
  181359:	00 
  18135a:	4a 8d 34 10          	lea    (%rax,%r10,1),%rsi
  18135e:	48 8b 84 24 48 02 00 	mov    0x248(%rsp),%rax
  181365:	00 
  181366:	4a 8d 3c 10          	lea    (%rax,%r10,1),%rdi
  18136a:	48 8b 84 24 50 02 00 	mov    0x250(%rsp),%rax
  181371:	00 
  181372:	4e 8d 04 10          	lea    (%rax,%r10,1),%r8
  181376:	4c 89 c8             	mov    %r9,%rax
  181379:	4c 03 94 24 58 02 00 	add    0x258(%rsp),%r10
  181380:	00 
  181381:	45 31 c9             	xor    %r9d,%r9d
  181384:	c4 e2 7d 18 84 24 0c 	vbroadcastss 0x30c(%rsp),%ymm0
  18138b:	03 00 00 
  18138e:	c5 fc 29 84 24 60 06 	vmovaps %ymm0,0x660(%rsp)
  181395:	00 00 
  181397:	c4 e2 7d 18 84 24 2c 	vbroadcastss 0x32c(%rsp),%ymm0
  18139e:	03 00 00 
  1813a1:	c5 fc 29 84 24 40 06 	vmovaps %ymm0,0x640(%rsp)
  1813a8:	00 00 
  1813aa:	c4 e2 7d 18 84 24 d0 	vbroadcastss 0x2d0(%rsp),%ymm0
  1813b1:	02 00 00 
  1813b4:	c5 fc 29 84 24 20 06 	vmovaps %ymm0,0x620(%rsp)
  1813bb:	00 00 
  1813bd:	c4 e2 7d 18 84 24 f0 	vbroadcastss 0x2f0(%rsp),%ymm0
  1813c4:	02 00 00 
  1813c7:	c5 fc 29 84 24 a0 08 	vmovaps %ymm0,0x8a0(%rsp)
  1813ce:	00 00 
  1813d0:	c4 e2 7d 18 84 24 10 	vbroadcastss 0x310(%rsp),%ymm0
  1813d7:	03 00 00 
  1813da:	c5 fc 29 84 24 80 08 	vmovaps %ymm0,0x880(%rsp)
  1813e1:	00 00 
  1813e3:	c4 e2 7d 18 84 24 30 	vbroadcastss 0x330(%rsp),%ymm0
  1813ea:	03 00 00 
  1813ed:	c5 fc 29 84 24 60 08 	vmovaps %ymm0,0x860(%rsp)
  1813f4:	00 00 
  1813f6:	c4 e2 7d 18 84 24 d4 	vbroadcastss 0x2d4(%rsp),%ymm0
  1813fd:	02 00 00 
  181400:	c5 fc 29 84 24 40 08 	vmovaps %ymm0,0x840(%rsp)
  181407:	00 00 
  181409:	c4 e2 7d 18 84 24 f4 	vbroadcastss 0x2f4(%rsp),%ymm0
  181410:	02 00 00 
  181413:	c5 fc 29 84 24 20 08 	vmovaps %ymm0,0x820(%rsp)
  18141a:	00 00 
  18141c:	c4 e2 7d 18 84 24 14 	vbroadcastss 0x314(%rsp),%ymm0
  181423:	03 00 00 
  181426:	c5 fc 29 84 24 00 08 	vmovaps %ymm0,0x800(%rsp)
  18142d:	00 00 
  18142f:	c4 e2 7d 18 84 24 34 	vbroadcastss 0x334(%rsp),%ymm0
  181436:	03 00 00 
  181439:	c5 fc 29 84 24 e0 07 	vmovaps %ymm0,0x7e0(%rsp)
  181440:	00 00 
  181442:	c4 e2 7d 18 84 24 d8 	vbroadcastss 0x2d8(%rsp),%ymm0
  181449:	02 00 00 
  18144c:	c5 fc 29 84 24 60 0c 	vmovaps %ymm0,0xc60(%rsp)
  181453:	00 00 
  181455:	c4 e2 7d 18 84 24 f8 	vbroadcastss 0x2f8(%rsp),%ymm0
  18145c:	02 00 00 
  18145f:	c5 fc 29 84 24 40 0c 	vmovaps %ymm0,0xc40(%rsp)
  181466:	00 00 
  181468:	c4 e2 7d 18 84 24 18 	vbroadcastss 0x318(%rsp),%ymm0
  18146f:	03 00 00 
  181472:	c5 fc 29 84 24 20 0c 	vmovaps %ymm0,0xc20(%rsp)
  181479:	00 00 
  18147b:	c4 e2 7d 18 84 24 38 	vbroadcastss 0x338(%rsp),%ymm0
  181482:	03 00 00 
  181485:	c5 fc 29 84 24 00 0c 	vmovaps %ymm0,0xc00(%rsp)
  18148c:	00 00 
  18148e:	c4 e2 7d 18 84 24 dc 	vbroadcastss 0x2dc(%rsp),%ymm0
  181495:	02 00 00 
  181498:	c5 fc 29 84 24 e0 0b 	vmovaps %ymm0,0xbe0(%rsp)
  18149f:	00 00 
  1814a1:	c4 e2 7d 18 84 24 fc 	vbroadcastss 0x2fc(%rsp),%ymm0
  1814a8:	02 00 00 
  1814ab:	c5 fc 29 84 24 c0 0b 	vmovaps %ymm0,0xbc0(%rsp)
  1814b2:	00 00 
  1814b4:	c4 e2 7d 18 84 24 1c 	vbroadcastss 0x31c(%rsp),%ymm0
  1814bb:	03 00 00 
  1814be:	c5 fc 29 84 24 a0 0b 	vmovaps %ymm0,0xba0(%rsp)
  1814c5:	00 00 
  1814c7:	c4 e2 7d 18 84 24 3c 	vbroadcastss 0x33c(%rsp),%ymm0
  1814ce:	03 00 00 
  1814d1:	c5 fc 29 84 24 80 0b 	vmovaps %ymm0,0xb80(%rsp)
  1814d8:	00 00 
  1814da:	c4 e2 7d 18 84 24 e0 	vbroadcastss 0xe0(%rsp),%ymm0
  1814e1:	00 00 00 
  1814e4:	c5 fc 29 84 24 60 0b 	vmovaps %ymm0,0xb60(%rsp)
  1814eb:	00 00 
  1814ed:	c4 e2 7d 18 84 24 00 	vbroadcastss 0x100(%rsp),%ymm0
  1814f4:	01 00 00 
  1814f7:	c5 fc 29 84 24 40 0b 	vmovaps %ymm0,0xb40(%rsp)
  1814fe:	00 00 
  181500:	c4 e2 7d 18 84 24 20 	vbroadcastss 0x120(%rsp),%ymm0
  181507:	01 00 00 
  18150a:	c5 fc 29 84 24 20 0b 	vmovaps %ymm0,0xb20(%rsp)
  181511:	00 00 
  181513:	c4 e2 7d 18 84 24 40 	vbroadcastss 0x140(%rsp),%ymm0
  18151a:	01 00 00 
  18151d:	c5 fc 29 84 24 00 0b 	vmovaps %ymm0,0xb00(%rsp)
  181524:	00 00 
  181526:	c4 e2 7d 18 84 24 e4 	vbroadcastss 0xe4(%rsp),%ymm0
  18152d:	00 00 00 
  181530:	c5 fc 29 84 24 e0 0a 	vmovaps %ymm0,0xae0(%rsp)
  181537:	00 00 
  181539:	c4 e2 7d 18 84 24 04 	vbroadcastss 0x104(%rsp),%ymm0
  181540:	01 00 00 
  181543:	c5 fc 29 84 24 c0 0a 	vmovaps %ymm0,0xac0(%rsp)
  18154a:	00 00 
  18154c:	c4 e2 7d 18 84 24 24 	vbroadcastss 0x124(%rsp),%ymm0
  181553:	01 00 00 
  181556:	c5 fc 29 84 24 a0 0a 	vmovaps %ymm0,0xaa0(%rsp)
  18155d:	00 00 
  18155f:	c4 e2 7d 18 84 24 e8 	vbroadcastss 0xe8(%rsp),%ymm0
  181566:	00 00 00 
  181569:	c5 fc 29 84 24 80 0a 	vmovaps %ymm0,0xa80(%rsp)
  181570:	00 00 
  181572:	c4 e2 7d 18 84 24 08 	vbroadcastss 0x108(%rsp),%ymm0
  181579:	01 00 00 
  18157c:	c5 fc 29 84 24 60 0a 	vmovaps %ymm0,0xa60(%rsp)
  181583:	00 00 
  181585:	c4 e2 7d 18 84 24 28 	vbroadcastss 0x128(%rsp),%ymm0
  18158c:	01 00 00 
  18158f:	c5 fc 29 84 24 40 0a 	vmovaps %ymm0,0xa40(%rsp)
  181596:	00 00 
  181598:	c4 e2 7d 18 84 24 ec 	vbroadcastss 0xec(%rsp),%ymm0
  18159f:	00 00 00 
  1815a2:	c5 fc 29 84 24 20 0a 	vmovaps %ymm0,0xa20(%rsp)
  1815a9:	00 00 
  1815ab:	c4 e2 7d 18 84 24 0c 	vbroadcastss 0x10c(%rsp),%ymm0
  1815b2:	01 00 00 
  1815b5:	c5 fc 29 84 24 00 0a 	vmovaps %ymm0,0xa00(%rsp)
  1815bc:	00 00 
  1815be:	c4 e2 7d 18 84 24 2c 	vbroadcastss 0x12c(%rsp),%ymm0
  1815c5:	01 00 00 
  1815c8:	c5 fc 29 84 24 e0 09 	vmovaps %ymm0,0x9e0(%rsp)
  1815cf:	00 00 
  1815d1:	c4 e2 7d 18 84 24 4c 	vbroadcastss 0x14c(%rsp),%ymm0
  1815d8:	01 00 00 
  1815db:	c5 fc 29 84 24 c0 09 	vmovaps %ymm0,0x9c0(%rsp)
  1815e2:	00 00 
  1815e4:	c4 e2 7d 18 84 24 f0 	vbroadcastss 0xf0(%rsp),%ymm0
  1815eb:	00 00 00 
  1815ee:	c5 fc 29 84 24 a0 09 	vmovaps %ymm0,0x9a0(%rsp)
  1815f5:	00 00 
  1815f7:	c4 e2 7d 18 84 24 10 	vbroadcastss 0x110(%rsp),%ymm0
  1815fe:	01 00 00 
  181601:	c5 fc 29 84 24 80 09 	vmovaps %ymm0,0x980(%rsp)
  181608:	00 00 
  18160a:	c4 e2 7d 18 84 24 30 	vbroadcastss 0x130(%rsp),%ymm0
  181611:	01 00 00 
  181614:	c5 fc 29 84 24 60 09 	vmovaps %ymm0,0x960(%rsp)
  18161b:	00 00 
  18161d:	c4 e2 7d 18 84 24 50 	vbroadcastss 0x150(%rsp),%ymm0
  181624:	01 00 00 
  181627:	c5 fc 29 84 24 40 09 	vmovaps %ymm0,0x940(%rsp)
  18162e:	00 00 
  181630:	c4 e2 7d 18 84 24 f4 	vbroadcastss 0xf4(%rsp),%ymm0
  181637:	00 00 00 
  18163a:	c5 fc 29 84 24 20 09 	vmovaps %ymm0,0x920(%rsp)
  181641:	00 00 
  181643:	c4 e2 7d 18 84 24 14 	vbroadcastss 0x114(%rsp),%ymm0
  18164a:	01 00 00 
  18164d:	c5 fc 29 84 24 00 09 	vmovaps %ymm0,0x900(%rsp)
  181654:	00 00 
  181656:	c4 e2 7d 18 b4 24 34 	vbroadcastss 0x134(%rsp),%ymm6
  18165d:	01 00 00 
  181660:	c4 e2 7d 18 bc 24 54 	vbroadcastss 0x154(%rsp),%ymm7
  181667:	01 00 00 
  18166a:	c4 62 7d 18 84 24 f8 	vbroadcastss 0xf8(%rsp),%ymm8
  181671:	00 00 00 
  181674:	c4 62 7d 18 8c 24 18 	vbroadcastss 0x118(%rsp),%ymm9
  18167b:	01 00 00 
  18167e:	c4 62 7d 18 94 24 38 	vbroadcastss 0x138(%rsp),%ymm10
  181685:	01 00 00 
  181688:	c4 62 7d 18 9c 24 58 	vbroadcastss 0x158(%rsp),%ymm11
  18168f:	01 00 00 
  181692:	c4 62 7d 18 a4 24 fc 	vbroadcastss 0xfc(%rsp),%ymm12
  181699:	00 00 00 
  18169c:	c4 62 7d 18 ac 24 1c 	vbroadcastss 0x11c(%rsp),%ymm13
  1816a3:	01 00 00 
  1816a6:	c4 62 7d 18 b4 24 3c 	vbroadcastss 0x13c(%rsp),%ymm14
  1816ad:	01 00 00 
  1816b0:	c4 62 7d 18 bc 24 5c 	vbroadcastss 0x15c(%rsp),%ymm15
  1816b7:	01 00 00 
  1816ba:	c4 a2 7d 21 04 0a    	vpmovsxbd (%rdx,%r9,1),%ymm0
  1816c0:	c5 fc 5b c0          	vcvtdq2ps %ymm0,%ymm0
  1816c4:	c5 fc 28 8c 24 00 02 	vmovaps 0x200(%rsp),%ymm1
  1816cb:	00 00 
  1816cd:	c4 81 74 59 0c 8a    	vmulps (%r10,%r9,4),%ymm1,%ymm1
  1816d3:	c5 fc 59 94 24 60 0b 	vmulps 0xb60(%rsp),%ymm0,%ymm2
  1816da:	00 00 
  1816dc:	c5 f4 58 ca          	vaddps %ymm2,%ymm1,%ymm1
  1816e0:	c5 f4 59 8c 24 80 02 	vmulps 0x280(%rsp),%ymm1,%ymm1
  1816e7:	00 00 
  1816e9:	c5 fc 28 94 24 20 04 	vmovaps 0x420(%rsp),%ymm2
  1816f0:	00 00 
  1816f2:	c4 81 6c 59 14 88    	vmulps (%r8,%r9,4),%ymm2,%ymm2
  1816f8:	c5 fc 59 9c 24 40 0b 	vmulps 0xb40(%rsp),%ymm0,%ymm3
  1816ff:	00 00 
  181701:	c5 ec 58 d3          	vaddps %ymm3,%ymm2,%ymm2
  181705:	c5 fc 28 9c 24 00 04 	vmovaps 0x400(%rsp),%ymm3
  18170c:	00 00 
  18170e:	c4 a1 64 59 1c 8f    	vmulps (%rdi,%r9,4),%ymm3,%ymm3
  181714:	c5 ec 59 94 24 40 03 	vmulps 0x340(%rsp),%ymm2,%ymm2
  18171b:	00 00 
  18171d:	c5 fc 59 a4 24 20 0b 	vmulps 0xb20(%rsp),%ymm0,%ymm4
  181724:	00 00 
  181726:	c5 e4 58 dc          	vaddps %ymm4,%ymm3,%ymm3
  18172a:	c5 e4 59 9c 24 80 05 	vmulps 0x580(%rsp),%ymm3,%ymm3
  181731:	00 00 
  181733:	c5 fc 28 a4 24 60 03 	vmovaps 0x360(%rsp),%ymm4
  18173a:	00 00 
  18173c:	c4 a1 5c 59 24 8e    	vmulps (%rsi,%r9,4),%ymm4,%ymm4
  181742:	c5 fc 59 84 24 00 0b 	vmulps 0xb00(%rsp),%ymm0,%ymm0
  181749:	00 00 
  18174b:	c5 dc 58 c0          	vaddps %ymm0,%ymm4,%ymm0
  18174f:	c5 fc 59 84 24 e0 03 	vmulps 0x3e0(%rsp),%ymm0,%ymm0
  181756:	00 00 
  181758:	4c 8b 9c 24 80 06 00 	mov    0x680(%rsp),%r11
  18175f:	00 
  181760:	c4 82 7d 21 24 0b    	vpmovsxbd (%r11,%r9,1),%ymm4
  181766:	c5 fc 5b e4          	vcvtdq2ps %ymm4,%ymm4
  18176a:	c5 dc 59 ac 24 e0 0a 	vmulps 0xae0(%rsp),%ymm4,%ymm5
  181771:	00 00 
  181773:	c5 f4 58 cd          	vaddps %ymm5,%ymm1,%ymm1
  181777:	c5 f4 59 8c 24 c0 03 	vmulps 0x3c0(%rsp),%ymm1,%ymm1
  18177e:	00 00 
  181780:	c5 dc 59 ac 24 c0 0a 	vmulps 0xac0(%rsp),%ymm4,%ymm5
  181787:	00 00 
  181789:	c5 ec 58 d5          	vaddps %ymm5,%ymm2,%ymm2
  18178d:	c5 ec 59 94 24 a0 03 	vmulps 0x3a0(%rsp),%ymm2,%ymm2
  181794:	00 00 
  181796:	c5 dc 59 ac 24 a0 0a 	vmulps 0xaa0(%rsp),%ymm4,%ymm5
  18179d:	00 00 
  18179f:	c5 e4 58 dd          	vaddps %ymm5,%ymm3,%ymm3
  1817a3:	c5 e4 59 9c 24 60 05 	vmulps 0x560(%rsp),%ymm3,%ymm3
  1817aa:	00 00 
  1817ac:	c5 dc 59 a4 24 e0 04 	vmulps 0x4e0(%rsp),%ymm4,%ymm4
  1817b3:	00 00 
  1817b5:	c5 fc 58 c4          	vaddps %ymm4,%ymm0,%ymm0
  1817b9:	c5 fc 59 84 24 40 05 	vmulps 0x540(%rsp),%ymm0,%ymm0
  1817c0:	00 00 
  1817c2:	4c 8b 9c 24 88 00 00 	mov    0x88(%rsp),%r11
  1817c9:	00 
  1817ca:	c4 82 7d 21 24 0b    	vpmovsxbd (%r11,%r9,1),%ymm4
  1817d0:	c5 fc 5b e4          	vcvtdq2ps %ymm4,%ymm4
  1817d4:	c5 dc 59 ac 24 80 0a 	vmulps 0xa80(%rsp),%ymm4,%ymm5
  1817db:	00 00 
  1817dd:	c5 f4 58 cd          	vaddps %ymm5,%ymm1,%ymm1
  1817e1:	c5 f4 59 8c 24 20 05 	vmulps 0x520(%rsp),%ymm1,%ymm1
  1817e8:	00 00 
  1817ea:	c5 dc 59 ac 24 60 0a 	vmulps 0xa60(%rsp),%ymm4,%ymm5
  1817f1:	00 00 
  1817f3:	c5 ec 58 d5          	vaddps %ymm5,%ymm2,%ymm2
  1817f7:	c5 ec 59 94 24 00 05 	vmulps 0x500(%rsp),%ymm2,%ymm2
  1817fe:	00 00 
  181800:	c5 dc 59 ac 24 40 0a 	vmulps 0xa40(%rsp),%ymm4,%ymm5
  181807:	00 00 
  181809:	c5 e4 58 dd          	vaddps %ymm5,%ymm3,%ymm3
  18180d:	c5 e4 59 9c 24 60 06 	vmulps 0x660(%rsp),%ymm3,%ymm3
  181814:	00 00 
  181816:	c5 dc 59 a4 24 c0 04 	vmulps 0x4c0(%rsp),%ymm4,%ymm4
  18181d:	00 00 
  18181f:	c5 dc 58 c0          	vaddps %ymm0,%ymm4,%ymm0
  181823:	4c 8b 9c 24 80 03 00 	mov    0x380(%rsp),%r11
  18182a:	00 
  18182b:	c4 82 7d 21 24 0b    	vpmovsxbd (%r11,%r9,1),%ymm4
  181831:	c5 fc 59 84 24 40 06 	vmulps 0x640(%rsp),%ymm0,%ymm0
  181838:	00 00 
  18183a:	c5 fc 5b e4          	vcvtdq2ps %ymm4,%ymm4
  18183e:	c5 dc 59 ac 24 20 0a 	vmulps 0xa20(%rsp),%ymm4,%ymm5
  181845:	00 00 
  181847:	c5 f4 58 cd          	vaddps %ymm5,%ymm1,%ymm1
  18184b:	c5 f4 59 8c 24 20 06 	vmulps 0x620(%rsp),%ymm1,%ymm1
  181852:	00 00 
  181854:	c5 dc 59 ac 24 00 0a 	vmulps 0xa00(%rsp),%ymm4,%ymm5
  18185b:	00 00 
  18185d:	c5 ec 58 d5          	vaddps %ymm5,%ymm2,%ymm2
  181861:	c5 ec 59 94 24 a0 08 	vmulps 0x8a0(%rsp),%ymm2,%ymm2
  181868:	00 00 
  18186a:	c5 dc 59 ac 24 e0 09 	vmulps 0x9e0(%rsp),%ymm4,%ymm5
  181871:	00 00 
  181873:	c5 e4 58 dd          	vaddps %ymm5,%ymm3,%ymm3
  181877:	c5 e4 59 9c 24 80 08 	vmulps 0x880(%rsp),%ymm3,%ymm3
  18187e:	00 00 
  181880:	c5 dc 59 a4 24 c0 09 	vmulps 0x9c0(%rsp),%ymm4,%ymm4
  181887:	00 00 
  181889:	c5 fc 58 c4          	vaddps %ymm4,%ymm0,%ymm0
  18188d:	c5 fc 59 84 24 60 08 	vmulps 0x860(%rsp),%ymm0,%ymm0
  181894:	00 00 
  181896:	4c 8b 9c 24 60 04 00 	mov    0x460(%rsp),%r11
  18189d:	00 
  18189e:	c4 82 7d 21 24 0b    	vpmovsxbd (%r11,%r9,1),%ymm4
  1818a4:	c5 fc 5b e4          	vcvtdq2ps %ymm4,%ymm4
  1818a8:	c5 dc 59 ac 24 a0 09 	vmulps 0x9a0(%rsp),%ymm4,%ymm5
  1818af:	00 00 
  1818b1:	c5 f4 58 cd          	vaddps %ymm5,%ymm1,%ymm1
  1818b5:	c5 f4 59 8c 24 40 08 	vmulps 0x840(%rsp),%ymm1,%ymm1
  1818bc:	00 00 
  1818be:	c5 dc 59 ac 24 80 09 	vmulps 0x980(%rsp),%ymm4,%ymm5
  1818c5:	00 00 
  1818c7:	c5 ec 58 d5          	vaddps %ymm5,%ymm2,%ymm2
  1818cb:	c5 ec 59 94 24 20 08 	vmulps 0x820(%rsp),%ymm2,%ymm2
  1818d2:	00 00 
  1818d4:	c5 dc 59 ac 24 60 09 	vmulps 0x960(%rsp),%ymm4,%ymm5
  1818db:	00 00 
  1818dd:	c5 e4 58 dd          	vaddps %ymm5,%ymm3,%ymm3
  1818e1:	c5 e4 59 9c 24 00 08 	vmulps 0x800(%rsp),%ymm3,%ymm3
  1818e8:	00 00 
  1818ea:	c5 dc 59 a4 24 40 09 	vmulps 0x940(%rsp),%ymm4,%ymm4
  1818f1:	00 00 
  1818f3:	c5 fc 58 c4          	vaddps %ymm4,%ymm0,%ymm0
  1818f7:	c5 fc 59 84 24 e0 07 	vmulps 0x7e0(%rsp),%ymm0,%ymm0
  1818fe:	00 00 
  181900:	4c 8b 9c 24 80 04 00 	mov    0x480(%rsp),%r11
  181907:	00 
  181908:	c4 82 7d 21 24 0b    	vpmovsxbd (%r11,%r9,1),%ymm4
  18190e:	c5 fc 5b e4          	vcvtdq2ps %ymm4,%ymm4
  181912:	c5 dc 59 ac 24 20 09 	vmulps 0x920(%rsp),%ymm4,%ymm5
  181919:	00 00 
  18191b:	c5 f4 58 cd          	vaddps %ymm5,%ymm1,%ymm1
  18191f:	c5 f4 59 8c 24 60 0c 	vmulps 0xc60(%rsp),%ymm1,%ymm1
  181926:	00 00 
  181928:	c5 dc 59 ac 24 00 09 	vmulps 0x900(%rsp),%ymm4,%ymm5
  18192f:	00 00 
  181931:	c5 ec 58 d5          	vaddps %ymm5,%ymm2,%ymm2
  181935:	c5 ec 59 94 24 40 0c 	vmulps 0xc40(%rsp),%ymm2,%ymm2
  18193c:	00 00 
  18193e:	c5 cc 59 ec          	vmulps %ymm4,%ymm6,%ymm5
  181942:	c5 e4 58 dd          	vaddps %ymm5,%ymm3,%ymm3
  181946:	c5 e4 59 9c 24 20 0c 	vmulps 0xc20(%rsp),%ymm3,%ymm3
  18194d:	00 00 
  18194f:	c5 c4 59 e4          	vmulps %ymm4,%ymm7,%ymm4
  181953:	c5 dc 58 c0          	vaddps %ymm0,%ymm4,%ymm0
  181957:	c5 fc 59 84 24 00 0c 	vmulps 0xc00(%rsp),%ymm0,%ymm0
  18195e:	00 00 
  181960:	4c 8b 9c 24 a0 04 00 	mov    0x4a0(%rsp),%r11
  181967:	00 
  181968:	c4 82 7d 21 24 0b    	vpmovsxbd (%r11,%r9,1),%ymm4
  18196e:	c5 fc 5b e4          	vcvtdq2ps %ymm4,%ymm4
  181972:	c5 bc 59 ec          	vmulps %ymm4,%ymm8,%ymm5
  181976:	c5 f4 58 cd          	vaddps %ymm5,%ymm1,%ymm1
  18197a:	c5 f4 59 8c 24 e0 0b 	vmulps 0xbe0(%rsp),%ymm1,%ymm1
  181981:	00 00 
  181983:	c5 b4 59 ec          	vmulps %ymm4,%ymm9,%ymm5
  181987:	c5 ec 58 d5          	vaddps %ymm5,%ymm2,%ymm2
  18198b:	c5 ec 59 94 24 c0 0b 	vmulps 0xbc0(%rsp),%ymm2,%ymm2
  181992:	00 00 
  181994:	c5 ac 59 ec          	vmulps %ymm4,%ymm10,%ymm5
  181998:	c5 e4 58 dd          	vaddps %ymm5,%ymm3,%ymm3
  18199c:	c5 e4 59 9c 24 a0 0b 	vmulps 0xba0(%rsp),%ymm3,%ymm3
  1819a3:	00 00 
  1819a5:	c5 a4 59 e4          	vmulps %ymm4,%ymm11,%ymm4
  1819a9:	c5 fc 58 c4          	vaddps %ymm4,%ymm0,%ymm0
  1819ad:	c4 a2 7d 21 24 08    	vpmovsxbd (%rax,%r9,1),%ymm4
  1819b3:	c5 fc 5b e4          	vcvtdq2ps %ymm4,%ymm4
  1819b7:	c5 9c 59 ec          	vmulps %ymm4,%ymm12,%ymm5
  1819bb:	c5 f4 58 cd          	vaddps %ymm5,%ymm1,%ymm1
  1819bf:	c5 94 59 ec          	vmulps %ymm4,%ymm13,%ymm5
  1819c3:	c5 ec 58 d5          	vaddps %ymm5,%ymm2,%ymm2
  1819c7:	c5 8c 59 ec          	vmulps %ymm4,%ymm14,%ymm5
  1819cb:	c5 e4 58 dd          	vaddps %ymm5,%ymm3,%ymm3
  1819cf:	c5 fc 59 84 24 80 0b 	vmulps 0xb80(%rsp),%ymm0,%ymm0
  1819d6:	00 00 
  1819d8:	c5 84 59 e4          	vmulps %ymm4,%ymm15,%ymm4
  1819dc:	c5 fc 58 c4          	vaddps %ymm4,%ymm0,%ymm0
  1819e0:	c4 81 7c 11 0c 8a    	vmovups %ymm1,(%r10,%r9,4)
  1819e6:	c4 81 7c 11 14 88    	vmovups %ymm2,(%r8,%r9,4)
  1819ec:	c4 a1 7c 11 1c 8f    	vmovups %ymm3,(%rdi,%r9,4)
  1819f2:	c4 a1 7c 11 04 8e    	vmovups %ymm0,(%rsi,%r9,4)
  1819f8:	49 83 c1 08          	add    $0x8,%r9
  1819fc:	48 ff c9             	dec    %rcx
  1819ff:	0f 85 b5 fc ff ff    	jne    1816ba <apeiron::engine::attn::i8::attn_core_i8_group_avx2_inner+0x27fa>
  181a05:	48 8b 94 24 78 01 00 	mov    0x178(%rsp),%rdx
  181a0c:	00 
  181a0d:	48 8d 42 04          	lea    0x4(%rdx),%rax
  181a11:	48 8b 8c 24 b8 05 00 	mov    0x5b8(%rsp),%rcx
  181a18:	00 
  181a19:	49 01 ce             	add    %rcx,%r14
  181a1c:	49 01 cc             	add    %rcx,%r12
  181a1f:	49 01 cf             	add    %rcx,%r15
  181a22:	48 01 8c 24 a0 02 00 	add    %rcx,0x2a0(%rsp)
  181a29:	00 
  181a2a:	48 8b b4 24 68 02 00 	mov    0x268(%rsp),%rsi
  181a31:	00 
  181a32:	48 83 c6 04          	add    $0x4,%rsi
  181a36:	48 83 84 24 a0 06 00 	addq   $0x10,0x6a0(%rsp)
  181a3d:	00 10 
  181a3f:	48 83 84 24 c0 06 00 	addq   $0x10,0x6c0(%rsp)
  181a46:	00 10 
  181a48:	48 01 8c 24 40 02 00 	add    %rcx,0x240(%rsp)
  181a4f:	00 
  181a50:	48 01 8c 24 48 02 00 	add    %rcx,0x248(%rsp)
  181a57:	00 
  181a58:	48 01 8c 24 50 02 00 	add    %rcx,0x250(%rsp)
  181a5f:	00 
  181a60:	48 01 8c 24 58 02 00 	add    %rcx,0x258(%rsp)
  181a67:	00 
  181a68:	48 3b 84 24 d0 00 00 	cmp    0xd0(%rsp),%rax
  181a6f:	00 
  181a70:	4c 8b 54 24 30       	mov    0x30(%rsp),%r10
  181a75:	4c 8b 44 24 40       	mov    0x40(%rsp),%r8
  181a7a:	4c 8b 8c 24 78 02 00 	mov    0x278(%rsp),%r9
  181a81:	00 
  181a82:	0f 86 5e ee ff ff    	jbe    1808e6 <apeiron::engine::attn::i8::attn_core_i8_group_avx2_inner+0x1a26>
  181a88:	e9 6b dc ff ff       	jmp    17f6f8 <apeiron::engine::attn::i8::attn_core_i8_group_avx2_inner+0x838>
  181a8d:	48 8b 44 24 28       	mov    0x28(%rsp),%rax
  181a92:	48 8b 8c 24 60 06 00 	mov    0x660(%rsp),%rcx
  181a99:	00 
  181a9a:	4c 8d 04 88          	lea    (%rax,%rcx,4),%r8
  181a9e:	48 8b 8c 24 40 06 00 	mov    0x640(%rsp),%rcx
  181aa5:	00 
  181aa6:	48 8d 14 88          	lea    (%rax,%rcx,4),%rdx
  181aaa:	48 8b 8c 24 20 06 00 	mov    0x620(%rsp),%rcx
  181ab1:	00 
  181ab2:	48 8d 34 88          	lea    (%rax,%rcx,4),%rsi
  181ab6:	c4 e2 7d 18 84 24 e0 	vbroadcastss 0xe0(%rsp),%ymm0
  181abd:	00 00 00 
  181ac0:	c5 fc 29 84 24 00 04 	vmovaps %ymm0,0x400(%rsp)
  181ac7:	00 00 
  181ac9:	c4 e2 7d 18 84 24 00 	vbroadcastss 0x100(%rsp),%ymm0
  181ad0:	01 00 00 
  181ad3:	c5 fc 29 84 24 60 03 	vmovaps %ymm0,0x360(%rsp)
  181ada:	00 00 
  181adc:	c4 e2 7d 18 84 24 20 	vbroadcastss 0x120(%rsp),%ymm0
  181ae3:	01 00 00 
  181ae6:	c5 fc 29 84 24 80 02 	vmovaps %ymm0,0x280(%rsp)
  181aed:	00 00 
  181aef:	c4 e2 7d 18 84 24 40 	vbroadcastss 0x140(%rsp),%ymm0
  181af6:	01 00 00 
  181af9:	c5 fc 29 84 24 40 03 	vmovaps %ymm0,0x340(%rsp)
  181b00:	00 00 
  181b02:	c4 e2 7d 18 84 24 e4 	vbroadcastss 0xe4(%rsp),%ymm0
  181b09:	00 00 00 
  181b0c:	c5 fc 29 84 24 80 05 	vmovaps %ymm0,0x580(%rsp)
  181b13:	00 00 
  181b15:	c4 e2 7d 18 84 24 04 	vbroadcastss 0x104(%rsp),%ymm0
  181b1c:	01 00 00 
  181b1f:	c5 fc 29 84 24 e0 03 	vmovaps %ymm0,0x3e0(%rsp)
  181b26:	00 00 
  181b28:	48 8b 8c 24 80 06 00 	mov    0x680(%rsp),%rcx
  181b2f:	00 
  181b30:	48 8d 3c 88          	lea    (%rax,%rcx,4),%rdi
  181b34:	4c 89 c1             	mov    %r8,%rcx
  181b37:	c4 e2 7d 18 84 24 24 	vbroadcastss 0x124(%rsp),%ymm0
  181b3e:	01 00 00 
  181b41:	c5 fc 29 84 24 c0 03 	vmovaps %ymm0,0x3c0(%rsp)
  181b48:	00 00 
  181b4a:	c5 fb 10 84 24 44 01 	vmovsd 0x144(%rsp),%xmm0
  181b51:	00 00 
  181b53:	c4 e2 7d 18 8c 24 e8 	vbroadcastss 0xe8(%rsp),%ymm1
  181b5a:	00 00 00 
  181b5d:	c5 fc 29 8c 24 a0 03 	vmovaps %ymm1,0x3a0(%rsp)
  181b64:	00 00 
  181b66:	c4 e2 7d 18 8c 24 08 	vbroadcastss 0x108(%rsp),%ymm1
  181b6d:	01 00 00 
  181b70:	c5 fc 29 8c 24 60 05 	vmovaps %ymm1,0x560(%rsp)
  181b77:	00 00 
  181b79:	c4 e2 7d 18 c0       	vbroadcastss %xmm0,%ymm0
  181b7e:	c5 fc 29 84 24 40 05 	vmovaps %ymm0,0x540(%rsp)
  181b85:	00 00 
  181b87:	c4 e2 7d 18 84 24 28 	vbroadcastss 0x128(%rsp),%ymm0
  181b8e:	01 00 00 
  181b91:	c5 fc 29 84 24 20 05 	vmovaps %ymm0,0x520(%rsp)
  181b98:	00 00 
  181b9a:	c5 fb 12 84 24 48 01 	vmovddup 0x148(%rsp),%xmm0
  181ba1:	00 00 
  181ba3:	c4 e2 7d 18 8c 24 ec 	vbroadcastss 0xec(%rsp),%ymm1
  181baa:	00 00 00 
  181bad:	c5 fc 29 8c 24 00 05 	vmovaps %ymm1,0x500(%rsp)
  181bb4:	00 00 
  181bb6:	c4 e2 7d 18 8c 24 0c 	vbroadcastss 0x10c(%rsp),%ymm1
  181bbd:	01 00 00 
  181bc0:	c5 fc 29 8c 24 e0 04 	vmovaps %ymm1,0x4e0(%rsp)
  181bc7:	00 00 
  181bc9:	c4 e2 7d 18 8c 24 2c 	vbroadcastss 0x12c(%rsp),%ymm1
  181bd0:	01 00 00 
  181bd3:	c5 fc 29 8c 24 c0 04 	vmovaps %ymm1,0x4c0(%rsp)
  181bda:	00 00 
  181bdc:	c4 e2 7d 18 8c 24 4c 	vbroadcastss 0x14c(%rsp),%ymm1
  181be3:	01 00 00 
  181be6:	c5 fc 29 8c 24 a0 04 	vmovaps %ymm1,0x4a0(%rsp)
  181bed:	00 00 
  181bef:	c4 e2 7d 18 c0       	vbroadcastss %xmm0,%ymm0
  181bf4:	c5 fc 29 84 24 80 04 	vmovaps %ymm0,0x480(%rsp)
  181bfb:	00 00 
  181bfd:	41 b8 02 00 00 00    	mov    $0x2,%r8d
  181c03:	48 8b 84 24 60 02 00 	mov    0x260(%rsp),%rax
  181c0a:	00 
  181c0b:	45 31 db             	xor    %r11d,%r11d
  181c0e:	c4 e2 7d 18 84 24 f0 	vbroadcastss 0xf0(%rsp),%ymm0
  181c15:	00 00 00 
  181c18:	c5 fc 29 84 24 60 04 	vmovaps %ymm0,0x460(%rsp)
  181c1f:	00 00 
  181c21:	c4 e2 7d 18 84 24 10 	vbroadcastss 0x110(%rsp),%ymm0
  181c28:	01 00 00 
  181c2b:	c5 fc 29 84 24 80 03 	vmovaps %ymm0,0x380(%rsp)
  181c32:	00 00 
  181c34:	c4 e2 7d 18 84 24 30 	vbroadcastss 0x130(%rsp),%ymm0
  181c3b:	01 00 00 
  181c3e:	c5 fc 29 84 24 80 06 	vmovaps %ymm0,0x680(%rsp)
  181c45:	00 00 
  181c47:	c4 e2 7d 18 84 24 50 	vbroadcastss 0x150(%rsp),%ymm0
  181c4e:	01 00 00 
  181c51:	c5 fc 29 84 24 60 06 	vmovaps %ymm0,0x660(%rsp)
  181c58:	00 00 
  181c5a:	c4 e2 7d 18 84 24 f4 	vbroadcastss 0xf4(%rsp),%ymm0
  181c61:	00 00 00 
  181c64:	c5 fc 29 84 24 40 06 	vmovaps %ymm0,0x640(%rsp)
  181c6b:	00 00 
  181c6d:	c4 e2 7d 18 84 24 14 	vbroadcastss 0x114(%rsp),%ymm0
  181c74:	01 00 00 
  181c77:	c5 fc 29 84 24 20 06 	vmovaps %ymm0,0x620(%rsp)
  181c7e:	00 00 
  181c80:	c4 e2 7d 18 84 24 34 	vbroadcastss 0x134(%rsp),%ymm0
  181c87:	01 00 00 
  181c8a:	c5 fc 29 84 24 a0 08 	vmovaps %ymm0,0x8a0(%rsp)
  181c91:	00 00 
  181c93:	c4 e2 7d 18 84 24 54 	vbroadcastss 0x154(%rsp),%ymm0
  181c9a:	01 00 00 
  181c9d:	c5 fc 29 84 24 80 08 	vmovaps %ymm0,0x880(%rsp)
  181ca4:	00 00 
  181ca6:	c4 e2 7d 18 84 24 f8 	vbroadcastss 0xf8(%rsp),%ymm0
  181cad:	00 00 00 
  181cb0:	c5 fc 29 84 24 60 08 	vmovaps %ymm0,0x860(%rsp)
  181cb7:	00 00 
  181cb9:	c4 e2 7d 18 84 24 18 	vbroadcastss 0x118(%rsp),%ymm0
  181cc0:	01 00 00 
  181cc3:	c5 fc 29 84 24 40 08 	vmovaps %ymm0,0x840(%rsp)
  181cca:	00 00 
  181ccc:	c4 e2 7d 18 84 24 38 	vbroadcastss 0x138(%rsp),%ymm0
  181cd3:	01 00 00 
  181cd6:	c5 fc 29 84 24 20 08 	vmovaps %ymm0,0x820(%rsp)
  181cdd:	00 00 
  181cdf:	c4 e2 7d 18 84 24 58 	vbroadcastss 0x158(%rsp),%ymm0
  181ce6:	01 00 00 
  181ce9:	c5 fc 29 84 24 00 08 	vmovaps %ymm0,0x800(%rsp)
  181cf0:	00 00 
  181cf2:	c4 e2 7d 18 84 24 fc 	vbroadcastss 0xfc(%rsp),%ymm0
  181cf9:	00 00 00 
  181cfc:	c5 fc 29 84 24 e0 07 	vmovaps %ymm0,0x7e0(%rsp)
  181d03:	00 00 
  181d05:	c4 62 7d 18 ac 24 1c 	vbroadcastss 0x11c(%rsp),%ymm13
  181d0c:	01 00 00 
  181d0f:	c4 62 7d 18 b4 24 3c 	vbroadcastss 0x13c(%rsp),%ymm14
  181d16:	01 00 00 
  181d19:	c4 62 7d 18 bc 24 5c 	vbroadcastss 0x15c(%rsp),%ymm15
  181d20:	01 00 00 
  181d23:	48 89 8c 24 20 04 00 	mov    %rcx,0x420(%rsp)
  181d2a:	00 
  181d2b:	e9 8b 04 00 00       	jmp    1821bb <apeiron::engine::attn::i8::attn_core_i8_group_avx2_inner+0x32fb>
  181d30:	48 8b 8c 24 c0 05 00 	mov    0x5c0(%rsp),%rcx
  181d37:	00 
  181d38:	c4 22 7d 21 04 09    	vpmovsxbd (%rcx,%r9,1),%ymm8
  181d3e:	c4 22 7d 21 0c 11    	vpmovsxbd (%rcx,%r10,1),%ymm9
  181d44:	c4 41 7c 5b c0       	vcvtdq2ps %ymm8,%ymm8
  181d49:	c4 41 7c 5b c9       	vcvtdq2ps %ymm9,%ymm9
  181d4e:	c5 7c 28 9c 24 00 04 	vmovaps 0x400(%rsp),%ymm11
  181d55:	00 00 
  181d57:	c4 41 24 59 d0       	vmulps %ymm8,%ymm11,%ymm10
  181d5c:	c5 ac 58 db          	vaddps %ymm3,%ymm10,%ymm3
  181d60:	c4 41 24 59 d1       	vmulps %ymm9,%ymm11,%ymm10
  181d65:	c5 ac 58 ff          	vaddps %ymm7,%ymm10,%ymm7
  181d69:	c5 7c 28 9c 24 60 03 	vmovaps 0x360(%rsp),%ymm11
  181d70:	00 00 
  181d72:	c4 41 24 59 d0       	vmulps %ymm8,%ymm11,%ymm10
  181d77:	c5 ac 58 d2          	vaddps %ymm2,%ymm10,%ymm2
  181d7b:	c4 41 24 59 d1       	vmulps %ymm9,%ymm11,%ymm10
  181d80:	c5 ac 58 f6          	vaddps %ymm6,%ymm10,%ymm6
  181d84:	c5 7c 28 9c 24 80 02 	vmovaps 0x280(%rsp),%ymm11
  181d8b:	00 00 
  181d8d:	c4 41 24 59 d0       	vmulps %ymm8,%ymm11,%ymm10
  181d92:	c5 ac 58 c9          	vaddps %ymm1,%ymm10,%ymm1
  181d96:	c4 41 24 59 d1       	vmulps %ymm9,%ymm11,%ymm10
  181d9b:	c5 ac 58 ed          	vaddps %ymm5,%ymm10,%ymm5
  181d9f:	c5 7c 28 94 24 40 03 	vmovaps 0x340(%rsp),%ymm10
  181da6:	00 00 
  181da8:	c4 41 2c 59 c0       	vmulps %ymm8,%ymm10,%ymm8
  181dad:	c5 bc 58 c0          	vaddps %ymm0,%ymm8,%ymm0
  181db1:	c4 41 2c 59 c1       	vmulps %ymm9,%ymm10,%ymm8
  181db6:	c5 bc 58 e4          	vaddps %ymm4,%ymm8,%ymm4
  181dba:	48 8b 8c 24 d8 05 00 	mov    0x5d8(%rsp),%rcx
  181dc1:	00 
  181dc2:	c4 22 7d 21 04 09    	vpmovsxbd (%rcx,%r9,1),%ymm8
  181dc8:	c4 41 7c 5b c0       	vcvtdq2ps %ymm8,%ymm8
  181dcd:	c4 22 7d 21 0c 11    	vpmovsxbd (%rcx,%r10,1),%ymm9
  181dd3:	c4 41 7c 5b c9       	vcvtdq2ps %ymm9,%ymm9
  181dd8:	c5 7c 28 9c 24 80 05 	vmovaps 0x580(%rsp),%ymm11
  181ddf:	00 00 
  181de1:	c4 41 24 59 d0       	vmulps %ymm8,%ymm11,%ymm10
  181de6:	c5 ac 58 db          	vaddps %ymm3,%ymm10,%ymm3
  181dea:	c4 41 24 59 d1       	vmulps %ymm9,%ymm11,%ymm10
  181def:	c5 ac 58 ff          	vaddps %ymm7,%ymm10,%ymm7
  181df3:	c5 7c 28 9c 24 e0 03 	vmovaps 0x3e0(%rsp),%ymm11
  181dfa:	00 00 
  181dfc:	c4 41 24 59 d0       	vmulps %ymm8,%ymm11,%ymm10
  181e01:	c5 ac 58 d2          	vaddps %ymm2,%ymm10,%ymm2
  181e05:	c4 41 24 59 d1       	vmulps %ymm9,%ymm11,%ymm10
  181e0a:	c5 ac 58 f6          	vaddps %ymm6,%ymm10,%ymm6
  181e0e:	c5 7c 28 9c 24 c0 03 	vmovaps 0x3c0(%rsp),%ymm11
  181e15:	00 00 
  181e17:	c4 41 24 59 d0       	vmulps %ymm8,%ymm11,%ymm10
  181e1c:	c5 ac 58 c9          	vaddps %ymm1,%ymm10,%ymm1
  181e20:	c4 41 24 59 d1       	vmulps %ymm9,%ymm11,%ymm10
  181e25:	c5 ac 58 ed          	vaddps %ymm5,%ymm10,%ymm5
  181e29:	c5 7c 28 94 24 40 05 	vmovaps 0x540(%rsp),%ymm10
  181e30:	00 00 
  181e32:	c4 41 2c 59 c0       	vmulps %ymm8,%ymm10,%ymm8
  181e37:	c5 bc 58 c0          	vaddps %ymm0,%ymm8,%ymm0
  181e3b:	c4 41 2c 59 c1       	vmulps %ymm9,%ymm10,%ymm8
  181e40:	c5 bc 58 e4          	vaddps %ymm4,%ymm8,%ymm4
  181e44:	48 8b 8c 24 a8 00 00 	mov    0xa8(%rsp),%rcx
  181e4b:	00 
  181e4c:	c4 22 7d 21 04 09    	vpmovsxbd (%rcx,%r9,1),%ymm8
  181e52:	c4 22 7d 21 0c 11    	vpmovsxbd (%rcx,%r10,1),%ymm9
  181e58:	c4 41 7c 5b c0       	vcvtdq2ps %ymm8,%ymm8
  181e5d:	c4 41 7c 5b c9       	vcvtdq2ps %ymm9,%ymm9
  181e62:	c5 7c 28 9c 24 a0 03 	vmovaps 0x3a0(%rsp),%ymm11
  181e69:	00 00 
  181e6b:	c4 41 24 59 d0       	vmulps %ymm8,%ymm11,%ymm10
  181e70:	c5 ac 58 db          	vaddps %ymm3,%ymm10,%ymm3
  181e74:	c4 41 24 59 d1       	vmulps %ymm9,%ymm11,%ymm10
  181e79:	c5 ac 58 ff          	vaddps %ymm7,%ymm10,%ymm7
  181e7d:	c5 7c 28 9c 24 60 05 	vmovaps 0x560(%rsp),%ymm11
  181e84:	00 00 
  181e86:	c4 41 24 59 d0       	vmulps %ymm8,%ymm11,%ymm10
  181e8b:	c5 ac 58 d2          	vaddps %ymm2,%ymm10,%ymm2
  181e8f:	c4 41 24 59 d1       	vmulps %ymm9,%ymm11,%ymm10
  181e94:	c5 ac 58 f6          	vaddps %ymm6,%ymm10,%ymm6
  181e98:	c5 7c 28 9c 24 20 05 	vmovaps 0x520(%rsp),%ymm11
  181e9f:	00 00 
  181ea1:	c4 41 24 59 d0       	vmulps %ymm8,%ymm11,%ymm10
  181ea6:	c5 ac 58 c9          	vaddps %ymm1,%ymm10,%ymm1
  181eaa:	c4 41 24 59 d1       	vmulps %ymm9,%ymm11,%ymm10
  181eaf:	c5 ac 58 ed          	vaddps %ymm5,%ymm10,%ymm5
  181eb3:	c5 7c 28 94 24 80 04 	vmovaps 0x480(%rsp),%ymm10
  181eba:	00 00 
  181ebc:	c4 41 2c 59 c0       	vmulps %ymm8,%ymm10,%ymm8
  181ec1:	c5 bc 58 c0          	vaddps %ymm0,%ymm8,%ymm0
  181ec5:	c4 41 2c 59 c1       	vmulps %ymm9,%ymm10,%ymm8
  181eca:	c5 bc 58 e4          	vaddps %ymm4,%ymm8,%ymm4
  181ece:	48 8b 8c 24 d0 05 00 	mov    0x5d0(%rsp),%rcx
  181ed5:	00 
  181ed6:	c4 22 7d 21 04 09    	vpmovsxbd (%rcx,%r9,1),%ymm8
  181edc:	c4 41 7c 5b c0       	vcvtdq2ps %ymm8,%ymm8
  181ee1:	c4 22 7d 21 0c 11    	vpmovsxbd (%rcx,%r10,1),%ymm9
  181ee7:	c4 41 7c 5b c9       	vcvtdq2ps %ymm9,%ymm9
  181eec:	c5 7c 28 9c 24 00 05 	vmovaps 0x500(%rsp),%ymm11
  181ef3:	00 00 
  181ef5:	c4 41 24 59 d0       	vmulps %ymm8,%ymm11,%ymm10
  181efa:	c5 ac 58 db          	vaddps %ymm3,%ymm10,%ymm3
  181efe:	c4 41 24 59 d1       	vmulps %ymm9,%ymm11,%ymm10
  181f03:	c5 ac 58 ff          	vaddps %ymm7,%ymm10,%ymm7
  181f07:	c5 7c 28 9c 24 e0 04 	vmovaps 0x4e0(%rsp),%ymm11
  181f0e:	00 00 
  181f10:	c4 41 24 59 d0       	vmulps %ymm8,%ymm11,%ymm10
  181f15:	c5 ac 58 d2          	vaddps %ymm2,%ymm10,%ymm2
  181f19:	c4 41 24 59 d1       	vmulps %ymm9,%ymm11,%ymm10
  181f1e:	c5 ac 58 f6          	vaddps %ymm6,%ymm10,%ymm6
  181f22:	c5 7c 28 9c 24 c0 04 	vmovaps 0x4c0(%rsp),%ymm11
  181f29:	00 00 
  181f2b:	c4 41 24 59 d0       	vmulps %ymm8,%ymm11,%ymm10
  181f30:	c5 ac 58 c9          	vaddps %ymm1,%ymm10,%ymm1
  181f34:	c4 41 24 59 d1       	vmulps %ymm9,%ymm11,%ymm10
  181f39:	c5 ac 58 ed          	vaddps %ymm5,%ymm10,%ymm5
  181f3d:	c5 7c 28 94 24 a0 04 	vmovaps 0x4a0(%rsp),%ymm10
  181f44:	00 00 
  181f46:	c4 41 2c 59 c0       	vmulps %ymm8,%ymm10,%ymm8
  181f4b:	c5 bc 58 c0          	vaddps %ymm0,%ymm8,%ymm0
  181f4f:	c4 41 2c 59 c1       	vmulps %ymm9,%ymm10,%ymm8
  181f54:	c5 bc 58 e4          	vaddps %ymm4,%ymm8,%ymm4
  181f58:	48 8b 8c 24 a0 00 00 	mov    0xa0(%rsp),%rcx
  181f5f:	00 
  181f60:	c4 22 7d 21 04 09    	vpmovsxbd (%rcx,%r9,1),%ymm8
  181f66:	c4 22 7d 21 0c 11    	vpmovsxbd (%rcx,%r10,1),%ymm9
  181f6c:	c4 41 7c 5b c0       	vcvtdq2ps %ymm8,%ymm8
  181f71:	c4 41 7c 5b c9       	vcvtdq2ps %ymm9,%ymm9
  181f76:	c5 7c 28 9c 24 60 04 	vmovaps 0x460(%rsp),%ymm11
  181f7d:	00 00 
  181f7f:	c4 41 24 59 d0       	vmulps %ymm8,%ymm11,%ymm10
  181f84:	c5 ac 58 db          	vaddps %ymm3,%ymm10,%ymm3
  181f88:	c4 41 24 59 d1       	vmulps %ymm9,%ymm11,%ymm10
  181f8d:	c5 ac 58 ff          	vaddps %ymm7,%ymm10,%ymm7
  181f91:	c5 7c 28 9c 24 80 03 	vmovaps 0x380(%rsp),%ymm11
  181f98:	00 00 
  181f9a:	c4 41 24 59 d0       	vmulps %ymm8,%ymm11,%ymm10
  181f9f:	c5 ac 58 d2          	vaddps %ymm2,%ymm10,%ymm2
  181fa3:	c4 41 24 59 d1       	vmulps %ymm9,%ymm11,%ymm10
  181fa8:	c5 ac 58 f6          	vaddps %ymm6,%ymm10,%ymm6
  181fac:	c5 7c 28 9c 24 80 06 	vmovaps 0x680(%rsp),%ymm11
  181fb3:	00 00 
  181fb5:	c4 41 24 59 d0       	vmulps %ymm8,%ymm11,%ymm10
  181fba:	c5 ac 58 c9          	vaddps %ymm1,%ymm10,%ymm1
  181fbe:	c4 41 24 59 d1       	vmulps %ymm9,%ymm11,%ymm10
  181fc3:	c5 ac 58 ed          	vaddps %ymm5,%ymm10,%ymm5
  181fc7:	c5 7c 28 94 24 60 06 	vmovaps 0x660(%rsp),%ymm10
  181fce:	00 00 
  181fd0:	c4 41 2c 59 c0       	vmulps %ymm8,%ymm10,%ymm8
  181fd5:	c5 bc 58 c0          	vaddps %ymm0,%ymm8,%ymm0
  181fd9:	c4 41 2c 59 c1       	vmulps %ymm9,%ymm10,%ymm8
  181fde:	c5 bc 58 e4          	vaddps %ymm4,%ymm8,%ymm4
  181fe2:	48 8b 8c 24 c8 05 00 	mov    0x5c8(%rsp),%rcx
  181fe9:	00 
  181fea:	c4 22 7d 21 04 09    	vpmovsxbd (%rcx,%r9,1),%ymm8
  181ff0:	c4 41 7c 5b c0       	vcvtdq2ps %ymm8,%ymm8
  181ff5:	c4 22 7d 21 0c 11    	vpmovsxbd (%rcx,%r10,1),%ymm9
  181ffb:	c4 41 7c 5b c9       	vcvtdq2ps %ymm9,%ymm9
  182000:	c5 7c 28 9c 24 40 06 	vmovaps 0x640(%rsp),%ymm11
  182007:	00 00 
  182009:	c4 41 24 59 d0       	vmulps %ymm8,%ymm11,%ymm10
  18200e:	c5 ac 58 db          	vaddps %ymm3,%ymm10,%ymm3
  182012:	c4 41 24 59 d1       	vmulps %ymm9,%ymm11,%ymm10
  182017:	c5 ac 58 ff          	vaddps %ymm7,%ymm10,%ymm7
  18201b:	c5 7c 28 9c 24 20 06 	vmovaps 0x620(%rsp),%ymm11
  182022:	00 00 
  182024:	c4 41 24 59 d0       	vmulps %ymm8,%ymm11,%ymm10
  182029:	c5 ac 58 d2          	vaddps %ymm2,%ymm10,%ymm2
  18202d:	c4 41 24 59 d1       	vmulps %ymm9,%ymm11,%ymm10
  182032:	c5 ac 58 f6          	vaddps %ymm6,%ymm10,%ymm6
  182036:	c5 7c 28 9c 24 a0 08 	vmovaps 0x8a0(%rsp),%ymm11
  18203d:	00 00 
  18203f:	c4 41 24 59 d0       	vmulps %ymm8,%ymm11,%ymm10
  182044:	c5 ac 58 c9          	vaddps %ymm1,%ymm10,%ymm1
  182048:	c4 41 24 59 d1       	vmulps %ymm9,%ymm11,%ymm10
  18204d:	c5 ac 58 ed          	vaddps %ymm5,%ymm10,%ymm5
  182051:	c5 7c 28 94 24 80 08 	vmovaps 0x880(%rsp),%ymm10
  182058:	00 00 
  18205a:	c4 41 2c 59 c0       	vmulps %ymm8,%ymm10,%ymm8
  18205f:	c5 bc 58 c0          	vaddps %ymm0,%ymm8,%ymm0
  182063:	c4 41 2c 59 c1       	vmulps %ymm9,%ymm10,%ymm8
  182068:	c5 bc 58 e4          	vaddps %ymm4,%ymm8,%ymm4
  18206c:	48 8b 8c 24 98 00 00 	mov    0x98(%rsp),%rcx
  182073:	00 
  182074:	c4 22 7d 21 04 09    	vpmovsxbd (%rcx,%r9,1),%ymm8
  18207a:	c4 22 7d 21 0c 11    	vpmovsxbd (%rcx,%r10,1),%ymm9
  182080:	c4 41 7c 5b c0       	vcvtdq2ps %ymm8,%ymm8
  182085:	c4 41 7c 5b c9       	vcvtdq2ps %ymm9,%ymm9
  18208a:	c5 7c 28 9c 24 60 08 	vmovaps 0x860(%rsp),%ymm11
  182091:	00 00 
  182093:	c4 41 24 59 d0       	vmulps %ymm8,%ymm11,%ymm10
  182098:	c5 ac 58 db          	vaddps %ymm3,%ymm10,%ymm3
  18209c:	c4 41 24 59 d1       	vmulps %ymm9,%ymm11,%ymm10
  1820a1:	c5 ac 58 ff          	vaddps %ymm7,%ymm10,%ymm7
  1820a5:	c5 7c 28 9c 24 40 08 	vmovaps 0x840(%rsp),%ymm11
  1820ac:	00 00 
  1820ae:	c4 41 24 59 d0       	vmulps %ymm8,%ymm11,%ymm10
  1820b3:	c5 ac 58 d2          	vaddps %ymm2,%ymm10,%ymm2
  1820b7:	c4 41 24 59 d1       	vmulps %ymm9,%ymm11,%ymm10
  1820bc:	c5 ac 58 f6          	vaddps %ymm6,%ymm10,%ymm6
  1820c0:	c5 7c 28 9c 24 20 08 	vmovaps 0x820(%rsp),%ymm11
  1820c7:	00 00 
  1820c9:	c4 41 24 59 d0       	vmulps %ymm8,%ymm11,%ymm10
  1820ce:	c5 ac 58 c9          	vaddps %ymm1,%ymm10,%ymm1
  1820d2:	c4 41 24 59 d1       	vmulps %ymm9,%ymm11,%ymm10
  1820d7:	c5 ac 58 ed          	vaddps %ymm5,%ymm10,%ymm5
  1820db:	c5 7c 28 94 24 00 08 	vmovaps 0x800(%rsp),%ymm10
  1820e2:	00 00 
  1820e4:	c4 41 2c 59 c0       	vmulps %ymm8,%ymm10,%ymm8
  1820e9:	c5 bc 58 c0          	vaddps %ymm0,%ymm8,%ymm0
  1820ed:	c4 41 2c 59 c1       	vmulps %ymm9,%ymm10,%ymm8
  1820f2:	c5 bc 58 e4          	vaddps %ymm4,%ymm8,%ymm4
  1820f6:	48 8b 8c 24 90 00 00 	mov    0x90(%rsp),%rcx
  1820fd:	00 
  1820fe:	c4 22 7d 21 04 09    	vpmovsxbd (%rcx,%r9,1),%ymm8
  182104:	c4 41 7c 5b c0       	vcvtdq2ps %ymm8,%ymm8
  182109:	c4 22 7d 21 0c 11    	vpmovsxbd (%rcx,%r10,1),%ymm9
  18210f:	c4 41 7c 5b c9       	vcvtdq2ps %ymm9,%ymm9
  182114:	c5 7c 28 9c 24 e0 07 	vmovaps 0x7e0(%rsp),%ymm11
  18211b:	00 00 
  18211d:	c4 41 24 59 d0       	vmulps %ymm8,%ymm11,%ymm10
  182122:	c5 ac 58 db          	vaddps %ymm3,%ymm10,%ymm3
  182126:	c4 41 24 59 d1       	vmulps %ymm9,%ymm11,%ymm10
  18212b:	c5 ac 58 ff          	vaddps %ymm7,%ymm10,%ymm7
  18212f:	c4 41 14 59 d0       	vmulps %ymm8,%ymm13,%ymm10
  182134:	c5 ac 58 d2          	vaddps %ymm2,%ymm10,%ymm2
  182138:	c4 41 14 59 d1       	vmulps %ymm9,%ymm13,%ymm10
  18213d:	c5 ac 58 f6          	vaddps %ymm6,%ymm10,%ymm6
  182141:	c4 41 0c 59 d0       	vmulps %ymm8,%ymm14,%ymm10
  182146:	c5 ac 58 c9          	vaddps %ymm1,%ymm10,%ymm1
  18214a:	c4 41 0c 59 d1       	vmulps %ymm9,%ymm14,%ymm10
  18214f:	c5 ac 58 ed          	vaddps %ymm5,%ymm10,%ymm5
  182153:	c4 41 04 59 c0       	vmulps %ymm8,%ymm15,%ymm8
  182158:	c5 bc 58 c0          	vaddps %ymm0,%ymm8,%ymm0
  18215c:	c4 41 04 59 c1       	vmulps %ymm9,%ymm15,%ymm8
  182161:	c5 bc 58 e4          	vaddps %ymm4,%ymm8,%ymm4
  182165:	48 8b 8c 24 20 04 00 	mov    0x420(%rsp),%rcx
  18216c:	00 
  18216d:	c4 a1 7c 11 1c 89    	vmovups %ymm3,(%rcx,%r9,4)
  182173:	c4 a1 7c 11 3c 91    	vmovups %ymm7,(%rcx,%r10,4)
  182179:	c4 a1 7c 11 14 8a    	vmovups %ymm2,(%rdx,%r9,4)
  18217f:	c4 a1 7c 11 34 92    	vmovups %ymm6,(%rdx,%r10,4)
  182185:	c4 a1 7c 11 0c 8e    	vmovups %ymm1,(%rsi,%r9,4)
  18218b:	c4 a1 7c 11 2c 96    	vmovups %ymm5,(%rsi,%r10,4)
  182191:	c4 a1 7c 11 04 8f    	vmovups %ymm0,(%rdi,%r9,4)
  182197:	c4 a1 7c 11 24 97    	vmovups %ymm4,(%rdi,%r10,4)
  18219d:	4c 8b 9c 24 00 02 00 	mov    0x200(%rsp),%r11
  1821a4:	00 
  1821a5:	4d 8d 43 02          	lea    0x2(%r11),%r8
  1821a9:	48 83 c0 10          	add    $0x10,%rax
  1821ad:	4c 3b 84 24 90 01 00 	cmp    0x190(%rsp),%r8
  1821b4:	00 
  1821b5:	0f 87 bb ef ff ff    	ja     181176 <apeiron::engine::attn::i8::attn_core_i8_group_avx2_inner+0x22b6>
  1821bb:	4e 8d 0c dd 00 00 00 	lea    0x0(,%r11,8),%r9
  1821c2:	00 
  1821c3:	4e 8d 14 dd 08 00 00 	lea    0x8(,%r11,8),%r10
  1821ca:	00 
  1821cb:	49 c1 e3 05          	shl    $0x5,%r11
  1821cf:	c4 a1 7c 10 1c 19    	vmovups (%rcx,%r11,1),%ymm3
  1821d5:	c4 a1 7c 10 14 1a    	vmovups (%rdx,%r11,1),%ymm2
  1821db:	c4 a1 7c 10 0c 1e    	vmovups (%rsi,%r11,1),%ymm1
  1821e1:	c4 a1 7c 10 04 1f    	vmovups (%rdi,%r11,1),%ymm0
  1821e7:	4c 89 84 24 00 02 00 	mov    %r8,0x200(%rsp)
  1821ee:	00 
  1821ef:	c4 a1 7c 10 7c 89 20 	vmovups 0x20(%rcx,%r9,4),%ymm7
  1821f6:	c4 a1 7c 10 74 8a 20 	vmovups 0x20(%rdx,%r9,4),%ymm6
  1821fd:	c4 a1 7c 10 6c 8e 20 	vmovups 0x20(%rsi,%r9,4),%ymm5
  182204:	c4 a1 7c 10 64 8f 20 	vmovups 0x20(%rdi,%r9,4),%ymm4
  18220b:	f6 84 24 88 00 00 00 	testb  $0x1,0x88(%rsp)
  182212:	01 
  182213:	0f 85 17 fb ff ff    	jne    181d30 <apeiron::engine::attn::i8::attn_core_i8_group_avx2_inner+0x2e70>
  182219:	49 c7 c3 e0 ff ff ff 	mov    $0xffffffffffffffe0,%r11
  182220:	49 89 c0             	mov    %rax,%r8
  182223:	48 8b 4d 40          	mov    0x40(%rbp),%rcx
  182227:	c4 42 7d 21 40 f8    	vpmovsxbd -0x8(%r8),%ymm8
  18222d:	c4 42 7d 21 08       	vpmovsxbd (%r8),%ymm9
  182232:	c4 41 7c 5b c0       	vcvtdq2ps %ymm8,%ymm8
  182237:	c4 41 7c 5b c9       	vcvtdq2ps %ymm9,%ymm9
  18223c:	c4 22 7d 18 94 1c e0 	vbroadcastss 0x2e0(%rsp,%r11,1),%ymm10
  182243:	02 00 00 
  182246:	c4 22 7d 18 9c 1c 00 	vbroadcastss 0x100(%rsp,%r11,1),%ymm11
  18224d:	01 00 00 
  182250:	c5 ac 59 db          	vmulps %ymm3,%ymm10,%ymm3
  182254:	c4 41 24 59 e0       	vmulps %ymm8,%ymm11,%ymm12
  182259:	c5 9c 58 db          	vaddps %ymm3,%ymm12,%ymm3
  18225d:	c5 ac 59 ff          	vmulps %ymm7,%ymm10,%ymm7
  182261:	c4 41 24 59 d1       	vmulps %ymm9,%ymm11,%ymm10
  182266:	c5 ac 58 ff          	vaddps %ymm7,%ymm10,%ymm7
  18226a:	c4 22 7d 18 94 1c 00 	vbroadcastss 0x300(%rsp,%r11,1),%ymm10
  182271:	03 00 00 
  182274:	c4 22 7d 18 9c 1c 20 	vbroadcastss 0x120(%rsp,%r11,1),%ymm11
  18227b:	01 00 00 
  18227e:	c5 ac 59 d2          	vmulps %ymm2,%ymm10,%ymm2
  182282:	c4 41 24 59 e0       	vmulps %ymm8,%ymm11,%ymm12
  182287:	c5 9c 58 d2          	vaddps %ymm2,%ymm12,%ymm2
  18228b:	c5 ac 59 f6          	vmulps %ymm6,%ymm10,%ymm6
  18228f:	c4 41 24 59 d1       	vmulps %ymm9,%ymm11,%ymm10
  182294:	c5 ac 58 f6          	vaddps %ymm6,%ymm10,%ymm6
  182298:	c4 22 7d 18 94 1c 20 	vbroadcastss 0x320(%rsp,%r11,1),%ymm10
  18229f:	03 00 00 
  1822a2:	c4 22 7d 18 9c 1c 40 	vbroadcastss 0x140(%rsp,%r11,1),%ymm11
  1822a9:	01 00 00 
  1822ac:	c5 ac 59 c9          	vmulps %ymm1,%ymm10,%ymm1
  1822b0:	c4 41 24 59 e0       	vmulps %ymm8,%ymm11,%ymm12
  1822b5:	c5 9c 58 c9          	vaddps %ymm1,%ymm12,%ymm1
  1822b9:	c5 ac 59 ed          	vmulps %ymm5,%ymm10,%ymm5
  1822bd:	c4 41 24 59 d1       	vmulps %ymm9,%ymm11,%ymm10
  1822c2:	c5 ac 58 ed          	vaddps %ymm5,%ymm10,%ymm5
  1822c6:	c4 22 7d 18 94 1c 40 	vbroadcastss 0x340(%rsp,%r11,1),%ymm10
  1822cd:	03 00 00 
  1822d0:	c4 22 7d 18 9c 1c 60 	vbroadcastss 0x160(%rsp,%r11,1),%ymm11
  1822d7:	01 00 00 
  1822da:	c5 ac 59 c0          	vmulps %ymm0,%ymm10,%ymm0
  1822de:	c4 41 24 59 c0       	vmulps %ymm8,%ymm11,%ymm8
  1822e3:	c5 bc 58 c0          	vaddps %ymm0,%ymm8,%ymm0
  1822e7:	c5 ac 59 e4          	vmulps %ymm4,%ymm10,%ymm4
  1822eb:	c4 41 24 59 c1       	vmulps %ymm9,%ymm11,%ymm8
  1822f0:	c5 bc 58 e4          	vaddps %ymm4,%ymm8,%ymm4
  1822f4:	49 01 c8             	add    %rcx,%r8
  1822f7:	49 83 c3 04          	add    $0x4,%r11
  1822fb:	0f 85 26 ff ff ff    	jne    182227 <apeiron::engine::attn::i8::attn_core_i8_group_avx2_inner+0x3367>
  182301:	e9 5f fe ff ff       	jmp    182165 <apeiron::engine::attn::i8::attn_core_i8_group_avx2_inner+0x32a5>
  182306:	48 8b 94 24 80 01 00 	mov    0x180(%rsp),%rdx
  18230d:	00 
  18230e:	48 83 c2 08          	add    $0x8,%rdx
  182312:	48 8b 45 48          	mov    0x48(%rbp),%rax
  182316:	48 29 d0             	sub    %rdx,%rax
  182319:	48 8b 8c 24 e8 05 00 	mov    0x5e8(%rsp),%rcx
  182320:	00 
  182321:	48 01 8c 24 70 02 00 	add    %rcx,0x270(%rsp)
  182328:	00 
  182329:	48 01 8c 24 88 01 00 	add    %rcx,0x188(%rsp)
  182330:	00 
  182331:	48 01 8c 24 60 02 00 	add    %rcx,0x260(%rsp)
  182338:	00 
  182339:	48 8b b4 24 c0 00 00 	mov    0xc0(%rsp),%rsi
  182340:	00 
  182341:	48 01 ce             	add    %rcx,%rsi
  182344:	48 01 8c 24 80 00 00 	add    %rcx,0x80(%rsp)
  18234b:	00 
  18234c:	48 01 4c 24 70       	add    %rcx,0x70(%rsp)
  182351:	48 01 8c 24 b8 00 00 	add    %rcx,0xb8(%rsp)
  182358:	00 
  182359:	48 01 8c 24 b0 00 00 	add    %rcx,0xb0(%rsp)
  182360:	00 
  182361:	48 01 4c 24 78       	add    %rcx,0x78(%rsp)
  182366:	48 01 4c 24 68       	add    %rcx,0x68(%rsp)
  18236b:	48 01 4c 24 60       	add    %rcx,0x60(%rsp)
  182370:	48 83 f8 07          	cmp    $0x7,%rax
  182374:	4c 8b 74 24 58       	mov    0x58(%rsp),%r14
  182379:	c5 fa 10 6d 50       	vmovss 0x50(%rbp),%xmm5
  18237e:	4c 8b 5d 10          	mov    0x10(%rbp),%r11
  182382:	0f 87 ff d0 ff ff    	ja     17f487 <apeiron::engine::attn::i8::attn_core_i8_group_avx2_inner+0x5c7>
  182388:	48 3b 55 48          	cmp    0x48(%rbp),%rdx
  18238c:	48 8b 75 40          	mov    0x40(%rbp),%rsi
  182390:	0f 83 e6 04 00 00    	jae    18287c <apeiron::engine::attn::i8::attn_core_i8_group_avx2_inner+0x39bc>
  182396:	49 89 d1             	mov    %rdx,%r9
  182399:	48 8b 44 24 48       	mov    0x48(%rsp),%rax
  18239e:	4c 8d 60 20          	lea    0x20(%rax),%r12
  1823a2:	48 89 d0             	mov    %rdx,%rax
  1823a5:	48 0f af c6          	imul   %rsi,%rax
  1823a9:	4a 8d 0c 28          	lea    (%rax,%r13,1),%rcx
  1823ad:	48 83 c1 08          	add    $0x8,%rcx
  1823b1:	49 8d 54 03 08       	lea    0x8(%r11,%rax,1),%rdx
  1823b6:	48 8b 44 24 28       	mov    0x28(%rsp),%rax
  1823bb:	48 8d 78 20          	lea    0x20(%rax),%rdi
  1823bf:	48 8d 05 92 03 0b 00 	lea    0xb0392(%rip),%rax        # 232758 <anon.663774b463541892a8f46efe3b691bd7.51.llvm.15923113548639754880+0x210>
  1823c6:	48 89 44 24 20       	mov    %rax,0x20(%rsp)
  1823cb:	c5 fa 10 35 c5 29 ea 	vmovss -0x15d63b(%rip),%xmm6        # 24d98 <GCC_except_table0+0x6ac>
  1823d2:	ff 
  1823d3:	c5 fa 10 0d 95 27 ea 	vmovss -0x15d86b(%rip),%xmm1        # 24b70 <GCC_except_table0+0x484>
  1823da:	ff 
  1823db:	c5 fa 10 15 7d 28 ea 	vmovss -0x15d783(%rip),%xmm2        # 24c60 <GCC_except_table0+0x574>
  1823e2:	ff 
  1823e3:	c5 fa 10 1d fd 28 ea 	vmovss -0x15d703(%rip),%xmm3        # 24ce8 <GCC_except_table0+0x5fc>
  1823ea:	ff 
  1823eb:	c5 7a 10 15 75 28 ea 	vmovss -0x15d78b(%rip),%xmm10        # 24c68 <GCC_except_table0+0x57c>
  1823f2:	ff 
  1823f3:	c5 7a 10 1d 7d 29 ea 	vmovss -0x15d683(%rip),%xmm11        # 24d78 <GCC_except_table0+0x68c>
  1823fa:	ff 
  1823fb:	c5 7a 10 25 6d 29 ea 	vmovss -0x15d693(%rip),%xmm12        # 24d70 <GCC_except_table0+0x684>
  182402:	ff 
  182403:	c5 7a 10 2d e5 27 ea 	vmovss -0x15d81b(%rip),%xmm13        # 24bf0 <GCC_except_table0+0x504>
  18240a:	ff 
  18240b:	c5 7a 10 35 05 27 ea 	vmovss -0x15d8fb(%rip),%xmm14        # 24b18 <GCC_except_table0+0x42c>
  182412:	ff 
  182413:	4c 89 54 24 30       	mov    %r10,0x30(%rsp)
  182418:	48 89 bc 24 a0 02 00 	mov    %rdi,0x2a0(%rsp)
  18241f:	00 
  182420:	4c 8b 84 24 c8 00 00 	mov    0xc8(%rsp),%r8
  182427:	00 
  182428:	4d 89 ca             	mov    %r9,%r10
  18242b:	4c 0f af d6          	imul   %rsi,%r10
  18242f:	48 8b 45 20          	mov    0x20(%rbp),%rax
  182433:	c4 21 52 59 3c 88    	vmulss (%rax,%r9,4),%xmm5,%xmm15
  182439:	48 8b 45 30          	mov    0x30(%rbp),%rax
  18243d:	4c 89 8c 24 80 01 00 	mov    %r9,0x180(%rsp)
  182444:	00 
  182445:	c4 a1 7a 10 24 88    	vmovss (%rax,%r9,4),%xmm4
  18244b:	4f 8d 0c 2a          	lea    (%r10,%r13,1),%r9
  18244f:	4d 01 da             	add    %r11,%r10
  182452:	49 89 fe             	mov    %rdi,%r14
  182455:	4d 89 e3             	mov    %r12,%r11
  182458:	4c 89 e6             	mov    %r12,%rsi
  18245b:	45 31 e4             	xor    %r12d,%r12d
  18245e:	eb 56                	jmp    1824b6 <apeiron::engine::attn::i8::attn_core_i8_group_avx2_inner+0x35f6>
  182460:	31 c0                	xor    %eax,%eax
  182462:	c4 42 7d 21 04 c2    	vpmovsxbd (%r10,%rax,8),%ymm8
  182468:	4c 8b 7c 24 28       	mov    0x28(%rsp),%r15
  18246d:	49 8d 3c bf          	lea    (%r15,%rdi,4),%rdi
  182471:	48 c1 e0 05          	shl    $0x5,%rax
  182475:	c5 fc 59 04 07       	vmulps (%rdi,%rax,1),%ymm0,%ymm0
  18247a:	c4 41 7c 5b c0       	vcvtdq2ps %ymm8,%ymm8
  18247f:	c5 bc 59 ff          	vmulps %ymm7,%ymm8,%ymm7
  182483:	c5 fc 58 c7          	vaddps %ymm7,%ymm0,%ymm0
  182487:	c5 fc 11 04 07       	vmovups %ymm0,(%rdi,%rax,1)
  18248c:	48 8b 44 24 38       	mov    0x38(%rsp),%rax
  182491:	c4 a1 7a 11 2c a0    	vmovss %xmm5,(%rax,%r12,4)
  182497:	49 ff c4             	inc    %r12
  18249a:	48 8b 44 24 50       	mov    0x50(%rsp),%rax
  18249f:	48 01 c6             	add    %rax,%rsi
  1824a2:	49 01 c6             	add    %rax,%r14
  1824a5:	4c 8b bc 24 d0 00 00 	mov    0xd0(%rsp),%r15
  1824ac:	00 
  1824ad:	4d 39 fc             	cmp    %r15,%r12
  1824b0:	0f 84 86 03 00 00    	je     18283c <apeiron::engine::attn::i8::attn_core_i8_group_avx2_inner+0x397c>
  1824b6:	4c 89 e7             	mov    %r12,%rdi
  1824b9:	48 0f af 7d 40       	imul   0x40(%rbp),%rdi
  1824be:	48 83 bc 24 d8 00 00 	cmpq   $0x0,0xd8(%rsp)
  1824c5:	00 00 
  1824c7:	74 55                	je     18251e <apeiron::engine::attn::i8::attn_core_i8_group_avx2_inner+0x365e>
  1824c9:	c5 f8 57 c0          	vxorps %xmm0,%xmm0,%xmm0
  1824cd:	49 89 f7             	mov    %rsi,%r15
  1824d0:	31 c0                	xor    %eax,%eax
  1824d2:	66 66 66 66 66 2e 0f 	data16 data16 data16 data16 cs nopw 0x0(%rax,%rax,1)
  1824d9:	1f 84 00 00 00 00 00 
  1824e0:	c4 e2 7d 21 6c c1 f8 	vpmovsxbd -0x8(%rcx,%rax,8),%ymm5
  1824e7:	c5 fc 5b ed          	vcvtdq2ps %ymm5,%ymm5
  1824eb:	c4 c1 54 59 6f e0    	vmulps -0x20(%r15),%ymm5,%ymm5
  1824f1:	c4 e2 7d 21 3c c1    	vpmovsxbd (%rcx,%rax,8),%ymm7
  1824f7:	c5 fc 58 c5          	vaddps %ymm5,%ymm0,%ymm0
  1824fb:	c5 fc 5b ef          	vcvtdq2ps %ymm7,%ymm5
  1824ff:	c4 c1 54 59 2f       	vmulps (%r15),%ymm5,%ymm5
  182504:	c5 fc 58 c5          	vaddps %ymm5,%ymm0,%ymm0
  182508:	48 83 c0 02          	add    $0x2,%rax
  18250c:	49 83 c7 40          	add    $0x40,%r15
  182510:	48 39 c3             	cmp    %rax,%rbx
  182513:	75 cb                	jne    1824e0 <apeiron::engine::attn::i8::attn_core_i8_group_avx2_inner+0x3620>
  182515:	f6 44 24 40 01       	testb  $0x1,0x40(%rsp)
  18251a:	75 08                	jne    182524 <apeiron::engine::attn::i8::attn_core_i8_group_avx2_inner+0x3664>
  18251c:	eb 27                	jmp    182545 <apeiron::engine::attn::i8::attn_core_i8_group_avx2_inner+0x3685>
  18251e:	c5 f8 57 c0          	vxorps %xmm0,%xmm0,%xmm0
  182522:	31 c0                	xor    %eax,%eax
  182524:	4c 8b 7c 24 48       	mov    0x48(%rsp),%r15
  182529:	4d 8d 3c bf          	lea    (%r15,%rdi,4),%r15
  18252d:	c4 c2 7d 21 2c c1    	vpmovsxbd (%r9,%rax,8),%ymm5
  182533:	48 c1 e0 05          	shl    $0x5,%rax
  182537:	c5 fc 5b ed          	vcvtdq2ps %ymm5,%ymm5
  18253b:	c4 c1 54 59 2c 07    	vmulps (%r15,%rax,1),%ymm5,%ymm5
  182541:	c5 fc 58 c5          	vaddps %ymm5,%ymm0,%ymm0
  182545:	c4 e3 7d 19 c5 01    	vextractf128 $0x1,%ymm0,%xmm5
  18254b:	c5 fa 16 f8          	vmovshdup %xmm0,%xmm7
  18254f:	c5 c2 58 f8          	vaddss %xmm0,%xmm7,%xmm7
  182553:	c5 79 c6 c0 01       	vshufpd $0x1,%xmm0,%xmm0,%xmm8
  182558:	c5 ba 58 ff          	vaddss %xmm7,%xmm8,%xmm7
  18255c:	c5 f8 c6 c0 ff       	vshufps $0xff,%xmm0,%xmm0,%xmm0
  182561:	c5 c2 58 c0          	vaddss %xmm0,%xmm7,%xmm0
  182565:	c5 fa 58 c5          	vaddss %xmm5,%xmm0,%xmm0
  182569:	c5 fa 16 fd          	vmovshdup %xmm5,%xmm7
  18256d:	c5 fa 58 c7          	vaddss %xmm7,%xmm0,%xmm0
  182571:	c5 d1 c6 fd 01       	vshufpd $0x1,%xmm5,%xmm5,%xmm7
  182576:	c5 fa 58 c7          	vaddss %xmm7,%xmm0,%xmm0
  18257a:	c5 d0 c6 ed ff       	vshufps $0xff,%xmm5,%xmm5,%xmm5
  18257f:	c5 fa 58 c5          	vaddss %xmm5,%xmm0,%xmm0
  182583:	c5 82 59 f8          	vmulss %xmm0,%xmm15,%xmm7
  182587:	c5 f9 7e f8          	vmovd  %xmm7,%eax
  18258b:	01 c0                	add    %eax,%eax
  18258d:	3d ff ff ff fe       	cmp    $0xfeffffff,%eax
  182592:	0f 87 d9 03 00 00    	ja     182971 <apeiron::engine::attn::i8::attn_core_i8_group_avx2_inner+0x3ab1>
  182598:	4c 3b 64 24 18       	cmp    0x18(%rsp),%r12
  18259d:	0f 84 6d 05 00 00    	je     182b10 <apeiron::engine::attn::i8::attn_core_i8_group_avx2_inner+0x3c50>
  1825a3:	48 8b 44 24 38       	mov    0x38(%rsp),%rax
  1825a8:	c4 a1 7a 10 04 a0    	vmovss (%rax,%r12,4),%xmm0
  1825ae:	c5 c2 5f e8          	vmaxss %xmm0,%xmm7,%xmm5
  1825b2:	c5 7a 5c c5          	vsubss %xmm5,%xmm0,%xmm8
  1825b6:	c5 79 7e c0          	vmovd  %xmm8,%eax
  1825ba:	25 ff ff ff 7f       	and    $0x7fffffff,%eax
  1825bf:	c5 f8 28 c6          	vmovaps %xmm6,%xmm0
  1825c3:	3d 00 00 80 7f       	cmp    $0x7f800000,%eax
  1825c8:	0f 87 da 00 00 00    	ja     1826a8 <apeiron::engine::attn::i8::attn_core_i8_group_avx2_inner+0x37e8>
  1825ce:	c5 f8 57 c0          	vxorps %xmm0,%xmm0,%xmm0
  1825d2:	c4 c1 78 2e c8       	vucomiss %xmm8,%xmm1
  1825d7:	0f 87 cb 00 00 00    	ja     1826a8 <apeiron::engine::attn::i8::attn_core_i8_group_avx2_inner+0x37e8>
  1825dd:	c5 78 2e c3          	vucomiss %xmm3,%xmm8
  1825e1:	c5 f8 28 c2          	vmovaps %xmm2,%xmm0
  1825e5:	0f 87 bd 00 00 00    	ja     1826a8 <apeiron::engine::attn::i8::attn_core_i8_group_avx2_inner+0x37e8>
  1825eb:	c5 ba 59 05 5d 27 ea 	vmulss -0x15d8a3(%rip),%xmm8,%xmm0        # 24d50 <GCC_except_table0+0x664>
  1825f2:	ff 
  1825f3:	c4 e3 79 0a c0 04    	vroundss $0x4,%xmm0,%xmm0,%xmm0
  1825f9:	c5 fa 2c c0          	vcvttss2si %xmm0,%eax
  1825fd:	c5 f8 2e 05 9b 27 ea 	vucomiss -0x15d865(%rip),%xmm0        # 24da0 <GCC_except_table0+0x6b4>
  182604:	ff 
  182605:	41 bf ff ff ff 7f    	mov    $0x7fffffff,%r15d
  18260b:	41 0f 47 c7          	cmova  %r15d,%eax
  18260f:	c5 f8 2e c0          	vucomiss %xmm0,%xmm0
  182613:	41 bf 00 00 00 00    	mov    $0x0,%r15d
  182619:	41 0f 4a c7          	cmovp  %r15d,%eax
  18261d:	c5 7a 59 0d eb 26 ea 	vmulss -0x15d915(%rip),%xmm0,%xmm9        # 24d10 <GCC_except_table0+0x624>
  182624:	ff 
  182625:	c4 41 3a 58 c1       	vaddss %xmm9,%xmm8,%xmm8
  18262a:	c5 fa 59 05 fe 26 ea 	vmulss -0x15d902(%rip),%xmm0,%xmm0        # 24d30 <GCC_except_table0+0x644>
  182631:	ff 
  182632:	c5 ba 58 c0          	vaddss %xmm0,%xmm8,%xmm0
  182636:	c5 7a 59 c0          	vmulss %xmm0,%xmm0,%xmm8
  18263a:	c5 7a 59 0d 7e 27 ea 	vmulss -0x15d882(%rip),%xmm0,%xmm9        # 24dc0 <GCC_except_table0+0x6d4>
  182641:	ff 
  182642:	c5 32 58 0d ee 24 ea 	vaddss -0x15db12(%rip),%xmm9,%xmm9        # 24b38 <GCC_except_table0+0x44c>
  182649:	ff 
  18264a:	c5 32 59 c8          	vmulss %xmm0,%xmm9,%xmm9
  18264e:	c4 41 32 58 ca       	vaddss %xmm10,%xmm9,%xmm9
  182653:	c5 32 59 c8          	vmulss %xmm0,%xmm9,%xmm9
  182657:	c4 41 32 58 cb       	vaddss %xmm11,%xmm9,%xmm9
  18265c:	c5 32 59 c8          	vmulss %xmm0,%xmm9,%xmm9
  182660:	c4 41 32 58 cc       	vaddss %xmm12,%xmm9,%xmm9
  182665:	c5 32 59 c8          	vmulss %xmm0,%xmm9,%xmm9
  182669:	c4 41 32 58 cd       	vaddss %xmm13,%xmm9,%xmm9
  18266e:	c4 41 3a 59 c1       	vmulss %xmm9,%xmm8,%xmm8
  182673:	c5 8a 58 c0          	vaddss %xmm0,%xmm14,%xmm0
  182677:	c5 ba 58 c0          	vaddss %xmm0,%xmm8,%xmm0
  18267b:	41 89 c7             	mov    %eax,%r15d
  18267e:	41 d1 ff             	sar    $1,%r15d
  182681:	44 29 f8             	sub    %r15d,%eax
  182684:	41 c1 e7 17          	shl    $0x17,%r15d
  182688:	41 81 c7 00 00 80 3f 	add    $0x3f800000,%r15d
  18268f:	c1 e0 17             	shl    $0x17,%eax
  182692:	05 00 00 80 3f       	add    $0x3f800000,%eax
  182697:	c4 41 79 6e c7       	vmovd  %r15d,%xmm8
  18269c:	c5 ba 59 c0          	vmulss %xmm0,%xmm8,%xmm0
  1826a0:	c5 79 6e c0          	vmovd  %eax,%xmm8
  1826a4:	c5 ba 59 c0          	vmulss %xmm0,%xmm8,%xmm0
  1826a8:	c5 c2 5c fd          	vsubss %xmm5,%xmm7,%xmm7
  1826ac:	c5 f9 7e f8          	vmovd  %xmm7,%eax
  1826b0:	25 ff ff ff 7f       	and    $0x7fffffff,%eax
  1826b5:	c5 78 28 c6          	vmovaps %xmm6,%xmm8
  1826b9:	3d 00 00 80 7f       	cmp    $0x7f800000,%eax
  1826be:	0f 87 db 00 00 00    	ja     18279f <apeiron::engine::attn::i8::attn_core_i8_group_avx2_inner+0x38df>
  1826c4:	c4 41 38 57 c0       	vxorps %xmm8,%xmm8,%xmm8
  1826c9:	c5 f8 2e cf          	vucomiss %xmm7,%xmm1
  1826cd:	0f 87 cc 00 00 00    	ja     18279f <apeiron::engine::attn::i8::attn_core_i8_group_avx2_inner+0x38df>
  1826d3:	c5 f8 2e fb          	vucomiss %xmm3,%xmm7
  1826d7:	c5 78 28 c2          	vmovaps %xmm2,%xmm8
  1826db:	0f 87 be 00 00 00    	ja     18279f <apeiron::engine::attn::i8::attn_core_i8_group_avx2_inner+0x38df>
  1826e1:	c5 42 59 05 67 26 ea 	vmulss -0x15d999(%rip),%xmm7,%xmm8        # 24d50 <GCC_except_table0+0x664>
  1826e8:	ff 
  1826e9:	c4 43 39 0a c0 04    	vroundss $0x4,%xmm8,%xmm8,%xmm8
  1826ef:	c4 c1 7a 2c c0       	vcvttss2si %xmm8,%eax
  1826f4:	c5 78 2e 05 a4 26 ea 	vucomiss -0x15d95c(%rip),%xmm8        # 24da0 <GCC_except_table0+0x6b4>
  1826fb:	ff 
  1826fc:	41 bf ff ff ff 7f    	mov    $0x7fffffff,%r15d
  182702:	41 0f 47 c7          	cmova  %r15d,%eax
  182706:	c4 41 78 2e c0       	vucomiss %xmm8,%xmm8
  18270b:	41 bf 00 00 00 00    	mov    $0x0,%r15d
  182711:	41 0f 4a c7          	cmovp  %r15d,%eax
  182715:	c5 3a 59 0d f3 25 ea 	vmulss -0x15da0d(%rip),%xmm8,%xmm9        # 24d10 <GCC_except_table0+0x624>
  18271c:	ff 
  18271d:	c5 b2 58 ff          	vaddss %xmm7,%xmm9,%xmm7
  182721:	c5 3a 59 05 07 26 ea 	vmulss -0x15d9f9(%rip),%xmm8,%xmm8        # 24d30 <GCC_except_table0+0x644>
  182728:	ff 
  182729:	c5 ba 58 ff          	vaddss %xmm7,%xmm8,%xmm7
  18272d:	c5 42 59 c7          	vmulss %xmm7,%xmm7,%xmm8
  182731:	c5 42 59 0d 87 26 ea 	vmulss -0x15d979(%rip),%xmm7,%xmm9        # 24dc0 <GCC_except_table0+0x6d4>
  182738:	ff 
  182739:	c5 32 58 0d f7 23 ea 	vaddss -0x15dc09(%rip),%xmm9,%xmm9        # 24b38 <GCC_except_table0+0x44c>
  182740:	ff 
  182741:	c5 32 59 cf          	vmulss %xmm7,%xmm9,%xmm9
  182745:	c4 41 32 58 ca       	vaddss %xmm10,%xmm9,%xmm9
  18274a:	c5 32 59 cf          	vmulss %xmm7,%xmm9,%xmm9
  18274e:	c4 41 32 58 cb       	vaddss %xmm11,%xmm9,%xmm9
  182753:	c5 32 59 cf          	vmulss %xmm7,%xmm9,%xmm9
  182757:	c4 41 32 58 cc       	vaddss %xmm12,%xmm9,%xmm9
  18275c:	c5 32 59 cf          	vmulss %xmm7,%xmm9,%xmm9
  182760:	c4 41 32 58 cd       	vaddss %xmm13,%xmm9,%xmm9
  182765:	c4 41 3a 59 c1       	vmulss %xmm9,%xmm8,%xmm8
  18276a:	c5 8a 58 ff          	vaddss %xmm7,%xmm14,%xmm7
  18276e:	c5 ba 58 ff          	vaddss %xmm7,%xmm8,%xmm7
  182772:	41 89 c7             	mov    %eax,%r15d
  182775:	41 d1 ff             	sar    $1,%r15d
  182778:	44 29 f8             	sub    %r15d,%eax
  18277b:	41 c1 e7 17          	shl    $0x17,%r15d
  18277f:	41 81 c7 00 00 80 3f 	add    $0x3f800000,%r15d
  182786:	c1 e0 17             	shl    $0x17,%eax
  182789:	05 00 00 80 3f       	add    $0x3f800000,%eax
  18278e:	c4 41 79 6e c7       	vmovd  %r15d,%xmm8
  182793:	c5 ba 59 ff          	vmulss %xmm7,%xmm8,%xmm7
  182797:	c5 79 6e c0          	vmovd  %eax,%xmm8
  18279b:	c5 3a 59 c7          	vmulss %xmm7,%xmm8,%xmm8
  18279f:	4c 3b 64 24 30       	cmp    0x30(%rsp),%r12
  1827a4:	0f 84 6d 03 00 00    	je     182b17 <apeiron::engine::attn::i8::attn_core_i8_group_avx2_inner+0x3c57>
  1827aa:	c4 81 7a 59 3c a0    	vmulss (%r8,%r12,4),%xmm0,%xmm7
  1827b0:	c5 ba 58 ff          	vaddss %xmm7,%xmm8,%xmm7
  1827b4:	c4 81 7a 11 3c a0    	vmovss %xmm7,(%r8,%r12,4)
  1827ba:	c4 e2 7d 18 c0       	vbroadcastss %xmm0,%ymm0
  1827bf:	c5 ba 59 fc          	vmulss %xmm4,%xmm8,%xmm7
  1827c3:	c4 e2 7d 18 ff       	vbroadcastss %xmm7,%ymm7
  1827c8:	48 83 bc 24 d8 00 00 	cmpq   $0x0,0xd8(%rsp)
  1827cf:	00 00 
  1827d1:	0f 84 89 fc ff ff    	je     182460 <apeiron::engine::attn::i8::attn_core_i8_group_avx2_inner+0x35a0>
  1827d7:	4d 89 f7             	mov    %r14,%r15
  1827da:	31 c0                	xor    %eax,%eax
  1827dc:	0f 1f 40 00          	nopl   0x0(%rax)
  1827e0:	c4 62 7d 21 44 c2 f8 	vpmovsxbd -0x8(%rdx,%rax,8),%ymm8
  1827e7:	c4 41 7c 5b c0       	vcvtdq2ps %ymm8,%ymm8
  1827ec:	c4 41 7c 59 4f e0    	vmulps -0x20(%r15),%ymm0,%ymm9
  1827f2:	c5 3c 59 c7          	vmulps %ymm7,%ymm8,%ymm8
  1827f6:	c4 41 34 58 c0       	vaddps %ymm8,%ymm9,%ymm8
  1827fb:	c4 41 7c 11 47 e0    	vmovups %ymm8,-0x20(%r15)
  182801:	c4 62 7d 21 04 c2    	vpmovsxbd (%rdx,%rax,8),%ymm8
  182807:	c4 41 7c 5b c0       	vcvtdq2ps %ymm8,%ymm8
  18280c:	c4 41 7c 59 0f       	vmulps (%r15),%ymm0,%ymm9
  182811:	c5 3c 59 c7          	vmulps %ymm7,%ymm8,%ymm8
  182815:	c4 41 34 58 c0       	vaddps %ymm8,%ymm9,%ymm8
  18281a:	c4 41 7c 11 07       	vmovups %ymm8,(%r15)
  18281f:	48 83 c0 02          	add    $0x2,%rax
  182823:	49 83 c7 40          	add    $0x40,%r15
  182827:	48 39 c3             	cmp    %rax,%rbx
  18282a:	75 b4                	jne    1827e0 <apeiron::engine::attn::i8::attn_core_i8_group_avx2_inner+0x3920>
  18282c:	f6 44 24 40 01       	testb  $0x1,0x40(%rsp)
  182831:	0f 85 2b fc ff ff    	jne    182462 <apeiron::engine::attn::i8::attn_core_i8_group_avx2_inner+0x35a2>
  182837:	e9 50 fc ff ff       	jmp    18248c <apeiron::engine::attn::i8::attn_core_i8_group_avx2_inner+0x35cc>
  18283c:	4c 8b 8c 24 80 01 00 	mov    0x180(%rsp),%r9
  182843:	00 
  182844:	49 ff c1             	inc    %r9
  182847:	48 8b 75 40          	mov    0x40(%rbp),%rsi
  18284b:	48 01 f1             	add    %rsi,%rcx
  18284e:	48 01 f2             	add    %rsi,%rdx
  182851:	4c 3b 4d 48          	cmp    0x48(%rbp),%r9
  182855:	4c 8b 74 24 58       	mov    0x58(%rsp),%r14
  18285a:	4c 8b 54 24 30       	mov    0x30(%rsp),%r10
  18285f:	c5 fa 10 6d 50       	vmovss 0x50(%rbp),%xmm5
  182864:	48 8b 45 10          	mov    0x10(%rbp),%rax
  182868:	48 8b bc 24 a0 02 00 	mov    0x2a0(%rsp),%rdi
  18286f:	00 
  182870:	4d 89 dc             	mov    %r11,%r12
  182873:	49 89 c3             	mov    %rax,%r11
  182876:	0f 85 ac fb ff ff    	jne    182428 <apeiron::engine::attn::i8::attn_core_i8_group_avx2_inner+0x3568>
  18287c:	31 c0                	xor    %eax,%eax
  18287e:	4c 8d 0d bb fe 0a 00 	lea    0xafebb(%rip),%r9        # 232740 <anon.663774b463541892a8f46efe3b691bd7.51.llvm.15923113548639754880+0x1f8>
  182885:	c5 fa 10 05 8b 22 ea 	vmovss -0x15dd75(%rip),%xmm0        # 24b18 <GCC_except_table0+0x42c>
  18288c:	ff 
  18288d:	c4 e2 7d 58 0d 72 22 	vpbroadcastd -0x15dd8e(%rip),%ymm1        # 24b08 <GCC_except_table0+0x41c>
  182894:	ea ff 
  182896:	4c 8b 44 24 28       	mov    0x28(%rsp),%r8
  18289b:	48 8b 5d 58          	mov    0x58(%rbp),%rbx
  18289f:	4c 8b 9c 24 c8 00 00 	mov    0xc8(%rsp),%r11
  1828a6:	00 
  1828a7:	4c 39 d0             	cmp    %r10,%rax
  1828aa:	0f 84 96 02 00 00    	je     182b46 <apeiron::engine::attn::i8::attn_core_i8_group_avx2_inner+0x3c86>
  1828b0:	c4 c1 79 6e 14 83    	vmovd  (%r11,%rax,4),%xmm2
  1828b6:	c5 f9 7e d1          	vmovd  %xmm2,%ecx
  1828ba:	85 c9                	test   %ecx,%ecx
  1828bc:	0f 98 c2             	sets   %dl
  1828bf:	89 ce                	mov    %ecx,%esi
  1828c1:	81 e6 ff ff ff 7f    	and    $0x7fffffff,%esi
  1828c7:	81 c6 00 00 80 ff    	add    $0xff800000,%esi
  1828cd:	81 fe 00 00 00 7f    	cmp    $0x7f000000,%esi
  1828d3:	40 0f 93 c6          	setae  %sil
  1828d7:	40 08 d6             	or     %dl,%sil
  1828da:	ff c9                	dec    %ecx
  1828dc:	81 f9 ff ff 7f 00    	cmp    $0x7fffff,%ecx
  1828e2:	0f 93 c1             	setae  %cl
  1828e5:	40 84 f1             	test   %sil,%cl
  1828e8:	0f 85 d5 01 00 00    	jne    182ac3 <apeiron::engine::attn::i8::attn_core_i8_group_avx2_inner+0x3c03>
  1828ee:	c5 fa 5e d2          	vdivss %xmm2,%xmm0,%xmm2
  1828f2:	c4 e2 7d 18 d2       	vbroadcastss %xmm2,%ymm2
  1828f7:	31 c9                	xor    %ecx,%ecx
  1828f9:	31 d2                	xor    %edx,%edx
  1828fb:	48 8b 74 24 40       	mov    0x40(%rsp),%rsi
  182900:	c4 c1 6c 59 1c 10    	vmulps (%r8,%rdx,1),%ymm2,%ymm3
  182906:	c5 fc 11 1c 13       	vmovups %ymm3,(%rbx,%rdx,1)
  18290b:	c5 e5 fe db          	vpaddd %ymm3,%ymm3,%ymm3
  18290f:	c4 e2 65 3b e1       	vpminud %ymm1,%ymm3,%ymm4
  182914:	c5 e5 76 dc          	vpcmpeqd %ymm4,%ymm3,%ymm3
  182918:	c5 fc 50 fb          	vmovmskps %ymm3,%edi
  18291c:	40 f6 d7             	not    %dil
  18291f:	40 0f b6 ff          	movzbl %dil,%edi
  182923:	69 ff 01 02 04 08    	imul   $0x8040201,%edi,%edi
  182929:	c1 ef 03             	shr    $0x3,%edi
  18292c:	81 e7 11 11 11 11    	and    $0x11111111,%edi
  182932:	69 ff 11 11 11 11    	imul   $0x11111111,%edi,%edi
  182938:	c1 ef 1c             	shr    $0x1c,%edi
  18293b:	01 f9                	add    %edi,%ecx
  18293d:	48 83 c2 20          	add    $0x20,%rdx
  182941:	48 ff ce             	dec    %rsi
  182944:	75 ba                	jne    182900 <apeiron::engine::attn::i8::attn_core_i8_group_avx2_inner+0x3a40>
  182946:	85 c9                	test   %ecx,%ecx
  182948:	0f 85 82 01 00 00    	jne    182ad0 <apeiron::engine::attn::i8::attn_core_i8_group_avx2_inner+0x3c10>
  18294e:	48 ff c0             	inc    %rax
  182951:	48 8b 4c 24 50       	mov    0x50(%rsp),%rcx
  182956:	48 01 cb             	add    %rcx,%rbx
  182959:	49 01 c8             	add    %rcx,%r8
  18295c:	4c 39 f8             	cmp    %r15,%rax
  18295f:	0f 85 42 ff ff ff    	jne    1828a7 <apeiron::engine::attn::i8::attn_core_i8_group_avx2_inner+0x39e7>
  182965:	49 c7 06 ff ff ff ff 	movq   $0xffffffffffffffff,(%r14)
  18296c:	e9 d4 00 00 00       	jmp    182a45 <apeiron::engine::attn::i8::attn_core_i8_group_avx2_inner+0x3b85>
  182971:	48 8b 44 24 58       	mov    0x58(%rsp),%rax
  182976:	48 c7 00 08 00 00 00 	movq   $0x8,(%rax)
  18297d:	e9 c3 00 00 00       	jmp    182a45 <apeiron::engine::attn::i8::attn_core_i8_group_avx2_inner+0x3b85>
  182982:	48 b9 fe ff ff ff ff 	movabs $0x1ffffffffffffffe,%rcx
  182989:	ff ff 1f 
  18298c:	48 21 f1             	and    %rsi,%rcx
  18298f:	48 8d 53 20          	lea    0x20(%rbx),%rdx
  182993:	c5 f0 57 c9          	vxorps %xmm1,%xmm1,%xmm1
  182997:	31 c0                	xor    %eax,%eax
  182999:	c4 c2 7d 21 54 c5 00 	vpmovsxbd 0x0(%r13,%rax,8),%ymm2
  1829a0:	c5 fc 5b d2          	vcvtdq2ps %ymm2,%ymm2
  1829a4:	c5 ec 59 52 e0       	vmulps -0x20(%rdx),%ymm2,%ymm2
  1829a9:	c4 c2 7d 21 5c c5 08 	vpmovsxbd 0x8(%r13,%rax,8),%ymm3
  1829b0:	c5 f4 58 ca          	vaddps %ymm2,%ymm1,%ymm1
  1829b4:	c5 fc 5b d3          	vcvtdq2ps %ymm3,%ymm2
  1829b8:	c5 ec 59 12          	vmulps (%rdx),%ymm2,%ymm2
  1829bc:	c5 f4 58 ca          	vaddps %ymm2,%ymm1,%ymm1
  1829c0:	48 83 c0 02          	add    $0x2,%rax
  1829c4:	48 83 c2 40          	add    $0x40,%rdx
  1829c8:	48 39 c1             	cmp    %rax,%rcx
  1829cb:	75 cc                	jne    182999 <apeiron::engine::attn::i8::attn_core_i8_group_avx2_inner+0x3ad9>
  1829cd:	40 f6 c6 01          	test   $0x1,%sil
  1829d1:	74 18                	je     1829eb <apeiron::engine::attn::i8::attn_core_i8_group_avx2_inner+0x3b2b>
  1829d3:	c4 c2 7d 21 54 c5 00 	vpmovsxbd 0x0(%r13,%rax,8),%ymm2
  1829da:	48 c1 e0 05          	shl    $0x5,%rax
  1829de:	c5 fc 5b d2          	vcvtdq2ps %ymm2,%ymm2
  1829e2:	c5 ec 59 14 03       	vmulps (%rbx,%rax,1),%ymm2,%ymm2
  1829e7:	c5 f4 58 ca          	vaddps %ymm2,%ymm1,%ymm1
  1829eb:	c4 e3 7d 19 ca 01    	vextractf128 $0x1,%ymm1,%xmm2
  1829f1:	c5 fa 16 d9          	vmovshdup %xmm1,%xmm3
  1829f5:	c5 e2 58 d9          	vaddss %xmm1,%xmm3,%xmm3
  1829f9:	c5 f1 c6 e1 01       	vshufpd $0x1,%xmm1,%xmm1,%xmm4
  1829fe:	c5 e2 58 dc          	vaddss %xmm4,%xmm3,%xmm3
  182a02:	c5 f0 c6 c9 ff       	vshufps $0xff,%xmm1,%xmm1,%xmm1
  182a07:	c5 e2 58 c9          	vaddss %xmm1,%xmm3,%xmm1
  182a0b:	c5 f2 58 ca          	vaddss %xmm2,%xmm1,%xmm1
  182a0f:	c5 fa 16 da          	vmovshdup %xmm2,%xmm3
  182a13:	c5 f2 58 cb          	vaddss %xmm3,%xmm1,%xmm1
  182a17:	c5 e9 c6 da 01       	vshufpd $0x1,%xmm2,%xmm2,%xmm3
  182a1c:	c5 f2 58 cb          	vaddss %xmm3,%xmm1,%xmm1
  182a20:	c5 e8 c6 d2 ff       	vshufps $0xff,%xmm2,%xmm2,%xmm2
  182a25:	c5 f2 58 ca          	vaddss %xmm2,%xmm1,%xmm1
  182a29:	c5 fa 59 c1          	vmulss %xmm1,%xmm0,%xmm0
  182a2d:	c5 f9 7e c0          	vmovd  %xmm0,%eax
  182a31:	01 c0                	add    %eax,%eax
  182a33:	3d ff ff ff fe       	cmp    $0xfeffffff,%eax
  182a38:	0f 86 23 01 00 00    	jbe    182b61 <apeiron::engine::attn::i8::attn_core_i8_group_avx2_inner+0x3ca1>
  182a3e:	49 c7 06 08 00 00 00 	movq   $0x8,(%r14)
  182a45:	48 8b b4 24 b0 01 00 	mov    0x1b0(%rsp),%rsi
  182a4c:	00 
  182a4d:	48 85 f6             	test   %rsi,%rsi
  182a50:	74 1a                	je     182a6c <apeiron::engine::attn::i8::attn_core_i8_group_avx2_inner+0x3bac>
  182a52:	48 8b bc 24 b8 01 00 	mov    0x1b8(%rsp),%rdi
  182a59:	00 
  182a5a:	48 c1 e6 02          	shl    $0x2,%rsi
  182a5e:	ba 04 00 00 00       	mov    $0x4,%edx
  182a63:	c5 f8 77             	vzeroupper
  182a66:	ff 15 0c 63 0b 00    	call   *0xb630c(%rip)        # 238d78 <_DYNAMIC+0x258>
  182a6c:	48 8b b4 24 98 01 00 	mov    0x198(%rsp),%rsi
  182a73:	00 
  182a74:	48 85 f6             	test   %rsi,%rsi
  182a77:	74 1a                	je     182a93 <apeiron::engine::attn::i8::attn_core_i8_group_avx2_inner+0x3bd3>
  182a79:	48 8b bc 24 a0 01 00 	mov    0x1a0(%rsp),%rdi
  182a80:	00 
  182a81:	48 c1 e6 02          	shl    $0x2,%rsi
  182a85:	ba 04 00 00 00       	mov    $0x4,%edx
  182a8a:	c5 f8 77             	vzeroupper
  182a8d:	ff 15 e5 62 0b 00    	call   *0xb62e5(%rip)        # 238d78 <_DYNAMIC+0x258>
  182a93:	48 8b b4 24 e8 01 00 	mov    0x1e8(%rsp),%rsi
  182a9a:	00 
  182a9b:	48 85 f6             	test   %rsi,%rsi
  182a9e:	0f 84 75 c4 ff ff    	je     17ef19 <apeiron::engine::attn::i8::attn_core_i8_group_avx2_inner+0x59>
  182aa4:	48 8b bc 24 f0 01 00 	mov    0x1f0(%rsp),%rdi
  182aab:	00 
  182aac:	48 c1 e6 02          	shl    $0x2,%rsi
  182ab0:	ba 04 00 00 00       	mov    $0x4,%edx
  182ab5:	c5 f8 77             	vzeroupper
  182ab8:	ff 15 ba 62 0b 00    	call   *0xb62ba(%rip)        # 238d78 <_DYNAMIC+0x258>
  182abe:	e9 56 c4 ff ff       	jmp    17ef19 <apeiron::engine::attn::i8::attn_core_i8_group_avx2_inner+0x59>
  182ac3:	b8 09 00 00 00       	mov    $0x9,%eax
  182ac8:	49 89 06             	mov    %rax,(%r14)
  182acb:	e9 75 ff ff ff       	jmp    182a45 <apeiron::engine::attn::i8::attn_core_i8_group_avx2_inner+0x3b85>
  182ad0:	b8 08 00 00 00       	mov    $0x8,%eax
  182ad5:	49 89 06             	mov    %rax,(%r14)
  182ad8:	e9 68 ff ff ff       	jmp    182a45 <apeiron::engine::attn::i8::attn_core_i8_group_avx2_inner+0x3b85>
  182add:	4c 89 64 24 18       	mov    %r12,0x18(%rsp)
  182ae2:	4c 89 e7             	mov    %r12,%rdi
  182ae5:	eb 14                	jmp    182afb <apeiron::engine::attn::i8::attn_core_i8_group_avx2_inner+0x3c3b>
  182ae7:	4c 89 d7             	mov    %r10,%rdi
  182aea:	4c 89 54 24 18       	mov    %r10,0x18(%rsp)
  182aef:	48 8d 05 3a fd 0a 00 	lea    0xafd3a(%rip),%rax        # 232830 <anon.663774b463541892a8f46efe3b691bd7.51.llvm.15923113548639754880+0x2e8>
  182af6:	48 89 44 24 20       	mov    %rax,0x20(%rsp)
  182afb:	48 8b 74 24 18       	mov    0x18(%rsp),%rsi
  182b00:	48 8b 54 24 20       	mov    0x20(%rsp),%rdx
  182b05:	c5 f8 77             	vzeroupper
  182b08:	ff 15 8a 65 0b 00    	call   *0xb658a(%rip)        # 239098 <_DYNAMIC+0x578>
  182b0e:	0f 0b                	ud2
  182b10:	48 8b 7c 24 18       	mov    0x18(%rsp),%rdi
  182b15:	eb e4                	jmp    182afb <apeiron::engine::attn::i8::attn_core_i8_group_avx2_inner+0x3c3b>
  182b17:	48 8b 44 24 30       	mov    0x30(%rsp),%rax
  182b1c:	48 89 c7             	mov    %rax,%rdi
  182b1f:	48 89 44 24 18       	mov    %rax,0x18(%rsp)
  182b24:	48 8d 05 45 fc 0a 00 	lea    0xafc45(%rip),%rax        # 232770 <anon.663774b463541892a8f46efe3b691bd7.51.llvm.15923113548639754880+0x228>
  182b2b:	eb c9                	jmp    182af6 <apeiron::engine::attn::i8::attn_core_i8_group_avx2_inner+0x3c36>
  182b2d:	48 8d 05 f4 fb 0a 00 	lea    0xafbf4(%rip),%rax        # 232728 <anon.663774b463541892a8f46efe3b691bd7.51.llvm.15923113548639754880+0x1e0>
  182b34:	48 89 44 24 20       	mov    %rax,0x20(%rsp)
  182b39:	31 ff                	xor    %edi,%edi
  182b3b:	48 c7 44 24 18 00 00 	movq   $0x0,0x18(%rsp)
  182b42:	00 00 
  182b44:	eb b5                	jmp    182afb <apeiron::engine::attn::i8::attn_core_i8_group_avx2_inner+0x3c3b>
  182b46:	4c 89 4c 24 20       	mov    %r9,0x20(%rsp)
  182b4b:	4c 89 d7             	mov    %r10,%rdi
  182b4e:	4c 89 54 24 18       	mov    %r10,0x18(%rsp)
  182b53:	eb a6                	jmp    182afb <apeiron::engine::attn::i8::attn_core_i8_group_avx2_inner+0x3c3b>
  182b55:	48 89 d7             	mov    %rdx,%rdi
  182b58:	48 8d 05 59 fc 0a 00 	lea    0xafc59(%rip),%rax        # 2327b8 <anon.663774b463541892a8f46efe3b691bd7.51.llvm.15923113548639754880+0x270>
  182b5f:	eb 95                	jmp    182af6 <apeiron::engine::attn::i8::attn_core_i8_group_avx2_inner+0x3c36>
  182b61:	4d 85 e4             	test   %r12,%r12
  182b64:	0f 85 bf 00 00 00    	jne    182c29 <apeiron::engine::attn::i8::attn_core_i8_group_avx2_inner+0x3d69>
  182b6a:	48 8d 05 a7 fc 0a 00 	lea    0xafca7(%rip),%rax        # 232818 <anon.663774b463541892a8f46efe3b691bd7.51.llvm.15923113548639754880+0x2d0>
  182b71:	eb c1                	jmp    182b34 <apeiron::engine::attn::i8::attn_core_i8_group_avx2_inner+0x3c74>
  182b73:	48 89 d7             	mov    %rdx,%rdi
  182b76:	4c 89 54 24 18       	mov    %r10,0x18(%rsp)
  182b7b:	48 8d 05 4e fc 0a 00 	lea    0xafc4e(%rip),%rax        # 2327d0 <anon.663774b463541892a8f46efe3b691bd7.51.llvm.15923113548639754880+0x288>
  182b82:	e9 6f ff ff ff       	jmp    182af6 <apeiron::engine::attn::i8::attn_core_i8_group_avx2_inner+0x3c36>
  182b87:	48 8b bc 24 a0 03 00 	mov    0x3a0(%rsp),%rdi
  182b8e:	00 
  182b8f:	48 8d 05 f2 fb 0a 00 	lea    0xafbf2(%rip),%rax        # 232788 <anon.663774b463541892a8f46efe3b691bd7.51.llvm.15923113548639754880+0x240>
  182b96:	e9 5b ff ff ff       	jmp    182af6 <apeiron::engine::attn::i8::attn_core_i8_group_avx2_inner+0x3c36>
  182b9b:	48 89 d7             	mov    %rdx,%rdi
  182b9e:	eb 47                	jmp    182be7 <apeiron::engine::attn::i8::attn_core_i8_group_avx2_inner+0x3d27>
  182ba0:	48 89 d7             	mov    %rdx,%rdi
  182ba3:	eb 38                	jmp    182bdd <apeiron::engine::attn::i8::attn_core_i8_group_avx2_inner+0x3d1d>
  182ba5:	4c 89 f7             	mov    %r14,%rdi
  182ba8:	48 89 4c 24 18       	mov    %rcx,0x18(%rsp)
  182bad:	e9 49 ff ff ff       	jmp    182afb <apeiron::engine::attn::i8::attn_core_i8_group_avx2_inner+0x3c3b>
  182bb2:	4c 89 f7             	mov    %r14,%rdi
  182bb5:	eb 26                	jmp    182bdd <apeiron::engine::attn::i8::attn_core_i8_group_avx2_inner+0x3d1d>
  182bb7:	48 89 4c 24 18       	mov    %rcx,0x18(%rsp)
  182bbc:	e9 3a ff ff ff       	jmp    182afb <apeiron::engine::attn::i8::attn_core_i8_group_avx2_inner+0x3c3b>
  182bc1:	48 8b bc 24 a8 00 00 	mov    0xa8(%rsp),%rdi
  182bc8:	00 
  182bc9:	eb 12                	jmp    182bdd <apeiron::engine::attn::i8::attn_core_i8_group_avx2_inner+0x3d1d>
  182bcb:	48 89 f7             	mov    %rsi,%rdi
  182bce:	eb 17                	jmp    182be7 <apeiron::engine::attn::i8::attn_core_i8_group_avx2_inner+0x3d27>
  182bd0:	48 89 f7             	mov    %rsi,%rdi
  182bd3:	eb 08                	jmp    182bdd <apeiron::engine::attn::i8::attn_core_i8_group_avx2_inner+0x3d1d>
  182bd5:	48 8b bc 24 a0 00 00 	mov    0xa0(%rsp),%rdi
  182bdc:	00 
  182bdd:	4c 89 4c 24 18       	mov    %r9,0x18(%rsp)
  182be2:	eb 39                	jmp    182c1d <apeiron::engine::attn::i8::attn_core_i8_group_avx2_inner+0x3d5d>
  182be4:	4c 89 d7             	mov    %r10,%rdi
  182be7:	48 8b 45 28          	mov    0x28(%rbp),%rax
  182beb:	48 89 44 24 18       	mov    %rax,0x18(%rsp)
  182bf0:	e9 06 ff ff ff       	jmp    182afb <apeiron::engine::attn::i8::attn_core_i8_group_avx2_inner+0x3c3b>
  182bf5:	48 8b bc 24 98 00 00 	mov    0x98(%rsp),%rdi
  182bfc:	00 
  182bfd:	48 8b 45 38          	mov    0x38(%rbp),%rax
  182c01:	eb 15                	jmp    182c18 <apeiron::engine::attn::i8::attn_core_i8_group_avx2_inner+0x3d58>
  182c03:	4c 89 d7             	mov    %r10,%rdi
  182c06:	48 89 44 24 18       	mov    %rax,0x18(%rsp)
  182c0b:	e9 eb fe ff ff       	jmp    182afb <apeiron::engine::attn::i8::attn_core_i8_group_avx2_inner+0x3c3b>
  182c10:	48 8b bc 24 90 00 00 	mov    0x90(%rsp),%rdi
  182c17:	00 
  182c18:	48 89 44 24 18       	mov    %rax,0x18(%rsp)
  182c1d:	48 8d 05 dc fb 0a 00 	lea    0xafbdc(%rip),%rax        # 232800 <anon.663774b463541892a8f46efe3b691bd7.51.llvm.15923113548639754880+0x2b8>
  182c24:	e9 cd fe ff ff       	jmp    182af6 <apeiron::engine::attn::i8::attn_core_i8_group_avx2_inner+0x3c36>
  182c29:	48 8b 44 24 38       	mov    0x38(%rsp),%rax
  182c2e:	c5 fa 11 00          	vmovss %xmm0,(%rax)
  182c32:	4d 85 d2             	test   %r10,%r10
  182c35:	75 2a                	jne    182c61 <apeiron::engine::attn::i8::attn_core_i8_group_avx2_inner+0x3da1>
  182c37:	48 8d 05 f2 fb 0a 00 	lea    0xafbf2(%rip),%rax        # 232830 <anon.663774b463541892a8f46efe3b691bd7.51.llvm.15923113548639754880+0x2e8>
  182c3e:	e9 f1 fe ff ff       	jmp    182b34 <apeiron::engine::attn::i8::attn_core_i8_group_avx2_inner+0x3c74>
  182c43:	48 8b bc 24 80 03 00 	mov    0x380(%rsp),%rdi
  182c4a:	00 
  182c4b:	48 8b 44 24 30       	mov    0x30(%rsp),%rax
  182c50:	48 89 44 24 18       	mov    %rax,0x18(%rsp)
  182c55:	48 8d 05 44 fb 0a 00 	lea    0xafb44(%rip),%rax        # 2327a0 <anon.663774b463541892a8f46efe3b691bd7.51.llvm.15923113548639754880+0x258>
  182c5c:	e9 95 fe ff ff       	jmp    182af6 <apeiron::engine::attn::i8::attn_core_i8_group_avx2_inner+0x3c36>
  182c61:	41 c7 03 00 00 80 3f 	movl   $0x3f800000,(%r11)
  182c68:	48 8d 05 d9 fb 0a 00 	lea    0xafbd9(%rip),%rax        # 232848 <anon.663774b463541892a8f46efe3b691bd7.51.llvm.15923113548639754880+0x300>
  182c6f:	e9 c0 fe ff ff       	jmp    182b34 <apeiron::engine::attn::i8::attn_core_i8_group_avx2_inner+0x3c74>
  182c74:	48 89 c3             	mov    %rax,%rbx
  182c77:	48 8b b4 24 b0 01 00 	mov    0x1b0(%rsp),%rsi
  182c7e:	00 
  182c7f:	48 85 f6             	test   %rsi,%rsi
  182c82:	74 17                	je     182c9b <apeiron::engine::attn::i8::attn_core_i8_group_avx2_inner+0x3ddb>
  182c84:	48 8b bc 24 b8 01 00 	mov    0x1b8(%rsp),%rdi
  182c8b:	00 
  182c8c:	48 c1 e6 02          	shl    $0x2,%rsi
  182c90:	ba 04 00 00 00       	mov    $0x4,%edx
  182c95:	ff 15 dd 60 0b 00    	call   *0xb60dd(%rip)        # 238d78 <_DYNAMIC+0x258>
  182c9b:	48 8b b4 24 98 01 00 	mov    0x198(%rsp),%rsi
  182ca2:	00 
  182ca3:	48 85 f6             	test   %rsi,%rsi
  182ca6:	74 17                	je     182cbf <apeiron::engine::attn::i8::attn_core_i8_group_avx2_inner+0x3dff>
  182ca8:	48 8b bc 24 a0 01 00 	mov    0x1a0(%rsp),%rdi
  182caf:	00 
  182cb0:	48 c1 e6 02          	shl    $0x2,%rsi
  182cb4:	ba 04 00 00 00       	mov    $0x4,%edx
  182cb9:	ff 15 b9 60 0b 00    	call   *0xb60b9(%rip)        # 238d78 <_DYNAMIC+0x258>
  182cbf:	48 8b b4 24 e8 01 00 	mov    0x1e8(%rsp),%rsi
  182cc6:	00 
  182cc7:	48 85 f6             	test   %rsi,%rsi
  182cca:	74 17                	je     182ce3 <apeiron::engine::attn::i8::attn_core_i8_group_avx2_inner+0x3e23>
  182ccc:	48 8b bc 24 f0 01 00 	mov    0x1f0(%rsp),%rdi
  182cd3:	00 
  182cd4:	48 c1 e6 02          	shl    $0x2,%rsi
  182cd8:	ba 04 00 00 00       	mov    $0x4,%edx
  182cdd:	ff 15 95 60 0b 00    	call   *0xb6095(%rip)        # 238d78 <_DYNAMIC+0x258>
  182ce3:	48 89 df             	mov    %rbx,%rdi
  182ce6:	e8 65 90 0a 00       	call   22bd50 <_Unwind_Resume@plt>
  182ceb:	cc                   	int3
  182cec:	cc                   	int3
  182ced:	cc                   	int3
  182cee:	cc                   	int3
  182cef:	cc                   	int3

