0000000000165ea0 <apeiron::engine::chart::x86::q8_0_rows2_avx2>:
  165ea0:	55                   	push   %rbp
  165ea1:	41 57                	push   %r15
  165ea3:	41 56                	push   %r14
  165ea5:	41 55                	push   %r13
  165ea7:	41 54                	push   %r12
  165ea9:	53                   	push   %rbx
  165eaa:	48 81 ec 98 00 00 00 	sub    $0x98,%rsp
  165eb1:	4c 89 4c 24 20       	mov    %r9,0x20(%rsp)
  165eb6:	4c 89 44 24 10       	mov    %r8,0x10(%rsp)
  165ebb:	48 89 4c 24 08       	mov    %rcx,0x8(%rsp)
  165ec0:	48 89 54 24 38       	mov    %rdx,0x38(%rsp)
  165ec5:	48 89 7c 24 48       	mov    %rdi,0x48(%rsp)
  165eca:	48 8b 1d 57 37 0d 00 	mov    0xd3757(%rip),%rbx        # 239628 <_DYNAMIC+0xb08>
  165ed1:	0f b6 03             	movzbl (%rbx),%eax
  165ed4:	3c 01                	cmp    $0x1,%al
  165ed6:	48 89 74 24 40       	mov    %rsi,0x40(%rsp)
  165edb:	0f 84 af 06 00 00    	je     166590 <apeiron::engine::chart::x86::q8_0_rows2_avx2+0x6f0>
  165ee1:	0f b6 c0             	movzbl %al,%eax
  165ee4:	83 f8 02             	cmp    $0x2,%eax
  165ee7:	74 21                	je     165f0a <apeiron::engine::chart::x86::q8_0_rows2_avx2+0x6a>
  165ee9:	48 8b 05 50 32 0d 00 	mov    0xd3250(%rip),%rax        # 239140 <_DYNAMIC+0x620>
  165ef0:	48 8b 00             	mov    (%rax),%rax
  165ef3:	48 85 c0             	test   %rax,%rax
  165ef6:	0f 84 7a 06 00 00    	je     166576 <apeiron::engine::chart::x86::q8_0_rows2_avx2+0x6d6>
  165efc:	48 0f ba e0 28       	bt     $0x28,%rax
  165f01:	0f 82 86 06 00 00    	jb     16658d <apeiron::engine::chart::x86::q8_0_rows2_avx2+0x6ed>
  165f07:	c6 03 02             	movb   $0x2,(%rbx)
  165f0a:	48 8b 4c 24 08       	mov    0x8(%rsp),%rcx
  165f0f:	48 89 c8             	mov    %rcx,%rax
  165f12:	48 d1 e8             	shr    $1,%rax
  165f15:	45 31 d2             	xor    %r10d,%r10d
  165f18:	48 83 e8 01          	sub    $0x1,%rax
  165f1c:	49 0f 42 c2          	cmovb  %r10,%rax
  165f20:	ba 7f 00 00 00       	mov    $0x7f,%edx
  165f25:	48 0f bd d0          	bsr    %rax,%rdx
  165f29:	83 f2 c0             	xor    $0xffffffc0,%edx
  165f2c:	83 c2 41             	add    $0x41,%edx
  165f2f:	b8 20 00 00 00       	mov    $0x20,%eax
  165f34:	29 d0                	sub    %edx,%eax
  165f36:	41 0f 42 c2          	cmovb  %r10d,%eax
  165f3a:	c5 f9 ef c0          	vpxor  %xmm0,%xmm0,%xmm0
  165f3e:	c5 fe 7f 44 24 50    	vmovdqu %ymm0,0x50(%rsp)
  165f44:	48 85 c9             	test   %rcx,%rcx
  165f47:	0f 84 a2 00 00 00    	je     165fef <apeiron::engine::chart::x86::q8_0_rows2_avx2+0x14f>
  165f4d:	31 d2                	xor    %edx,%edx
  165f4f:	49 89 f1             	mov    %rsi,%r9
  165f52:	48 8b 4c 24 20       	mov    0x20(%rsp),%rcx
  165f57:	eb 19                	jmp    165f72 <apeiron::engine::chart::x86::q8_0_rows2_avx2+0xd2>
  165f59:	0f 1f 80 00 00 00 00 	nopl   0x0(%rax)
  165f60:	48 ff c2             	inc    %rdx
  165f63:	49 83 c1 22          	add    $0x22,%r9
  165f67:	48 39 54 24 08       	cmp    %rdx,0x8(%rsp)
  165f6c:	0f 84 9f 00 00 00    	je     166011 <apeiron::engine::chart::x86::q8_0_rows2_avx2+0x171>
  165f72:	4c 8b 04 d1          	mov    (%rcx,%rdx,8),%r8
  165f76:	4d 85 c0             	test   %r8,%r8
  165f79:	7e e5                	jle    165f60 <apeiron::engine::chart::x86::q8_0_rows2_avx2+0xc0>
  165f7b:	49 8d 78 ff          	lea    -0x1(%r8),%rdi
  165f7f:	4c 21 c7             	and    %r8,%rdi
  165f82:	75 dc                	jne    165f60 <apeiron::engine::chart::x86::q8_0_rows2_avx2+0xc0>
  165f84:	41 0f b7 11          	movzwl (%r9),%edx
  165f88:	c1 ea 0a             	shr    $0xa,%edx
  165f8b:	83 e2 1f             	and    $0x1f,%edx
  165f8e:	b9 08 00 00 00       	mov    $0x8,%ecx
  165f93:	66 83 fa 1f          	cmp    $0x1f,%dx
  165f97:	74 2e                	je     165fc7 <apeiron::engine::chart::x86::q8_0_rows2_avx2+0x127>
  165f99:	0f b7 ca             	movzwl %dx,%ecx
  165f9c:	83 c1 07             	add    $0x7,%ecx
  165f9f:	66 85 d2             	test   %dx,%dx
  165fa2:	ba 08 00 00 00       	mov    $0x8,%edx
  165fa7:	0f 45 d1             	cmovne %ecx,%edx
  165faa:	f3 49 0f bc c8       	tzcnt  %r8,%rcx
  165faf:	01 d1                	add    %edx,%ecx
  165fb1:	89 c7                	mov    %eax,%edi
  165fb3:	ba ab aa aa aa       	mov    $0xaaaaaaab,%edx
  165fb8:	48 0f af d7          	imul   %rdi,%rdx
  165fbc:	48 c1 ea 21          	shr    $0x21,%rdx
  165fc0:	31 ff                	xor    %edi,%edi
  165fc2:	29 d1                	sub    %edx,%ecx
  165fc4:	0f 42 cf             	cmovb  %edi,%ecx
  165fc7:	48 83 7c 24 08 01    	cmpq   $0x1,0x8(%rsp)
  165fcd:	75 4f                	jne    16601e <apeiron::engine::chart::x86::q8_0_rows2_avx2+0x17e>
  165fcf:	45 31 c9             	xor    %r9d,%r9d
  165fd2:	31 ff                	xor    %edi,%edi
  165fd4:	31 ed                	xor    %ebp,%ebp
  165fd6:	45 31 e4             	xor    %r12d,%r12d
  165fd9:	45 31 f6             	xor    %r14d,%r14d
  165fdc:	45 31 d2             	xor    %r10d,%r10d
  165fdf:	4c 3b 4c 24 08       	cmp    0x8(%rsp),%r9
  165fe4:	0f 82 b7 03 00 00    	jb     1663a1 <apeiron::engine::chart::x86::q8_0_rows2_avx2+0x501>
  165fea:	e9 77 05 00 00       	jmp    166566 <apeiron::engine::chart::x86::q8_0_rows2_avx2+0x6c6>
  165fef:	b9 08 00 00 00       	mov    $0x8,%ecx
  165ff4:	45 31 c9             	xor    %r9d,%r9d
  165ff7:	31 ff                	xor    %edi,%edi
  165ff9:	31 ed                	xor    %ebp,%ebp
  165ffb:	45 31 e4             	xor    %r12d,%r12d
  165ffe:	45 31 f6             	xor    %r14d,%r14d
  166001:	4c 3b 4c 24 08       	cmp    0x8(%rsp),%r9
  166006:	0f 82 95 03 00 00    	jb     1663a1 <apeiron::engine::chart::x86::q8_0_rows2_avx2+0x501>
  16600c:	e9 55 05 00 00       	jmp    166566 <apeiron::engine::chart::x86::q8_0_rows2_avx2+0x6c6>
  166011:	b9 08 00 00 00       	mov    $0x8,%ecx
  166016:	48 83 7c 24 08 01    	cmpq   $0x1,0x8(%rsp)
  16601c:	74 b1                	je     165fcf <apeiron::engine::chart::x86::q8_0_rows2_avx2+0x12f>
  16601e:	48 89 4c 24 28       	mov    %rcx,0x28(%rsp)
  166023:	c5 f9 6e c1          	vmovd  %ecx,%xmm0
  166027:	c4 e2 79 58 c0       	vpbroadcastd %xmm0,%xmm0
  16602c:	c5 f9 7f 84 24 80 00 	vmovdqa %xmm0,0x80(%rsp)
  166033:	00 00 
  166035:	c5 f9 6e c0          	vmovd  %eax,%xmm0
  166039:	c4 e2 79 58 c0       	vpbroadcastd %xmm0,%xmm0
  16603e:	c5 f9 7f 44 24 70    	vmovdqa %xmm0,0x70(%rsp)
  166044:	48 8b 44 24 10       	mov    0x10(%rsp),%rax
  166049:	48 8d 58 20          	lea    0x20(%rax),%rbx
  16604d:	4c 8d 5e 24          	lea    0x24(%rsi),%r11
  166051:	c5 f9 ef c0          	vpxor  %xmm0,%xmm0,%xmm0
  166055:	c5 fe 7f 44 24 50    	vmovdqu %ymm0,0x50(%rsp)
  16605b:	41 b9 02 00 00 00    	mov    $0x2,%r9d
  166061:	31 ff                	xor    %edi,%edi
  166063:	c4 e2 7d 79 1d ec 5c 	vpbroadcastw -0x13a314(%rip),%ymm3        # 2bd58 <anon.79ec5300fdca0ab7fe63a68aaafc3478.99.llvm.161837911877889781+0x1070>
  16606a:	ec ff 
  16606c:	c5 f9 6f 25 3c f2 eb 	vmovdqa -0x140dc4(%rip),%xmm4        # 252b0 <GCC_except_table0+0xbc4>
  166073:	ff 
  166074:	c5 d1 ef ed          	vpxor  %xmm5,%xmm5,%xmm5
  166078:	c5 f9 6f 35 80 f3 eb 	vmovdqa -0x140c80(%rip),%xmm6        # 25400 <GCC_except_table0+0xd14>
  16607f:	ff 
  166080:	c5 f9 6f 3d d8 fa eb 	vmovdqa -0x140528(%rip),%xmm7        # 25b60 <GCC_except_table0+0x1474>
  166087:	ff 
  166088:	c5 79 6f 05 50 ef eb 	vmovdqa -0x1410b0(%rip),%xmm8        # 24fe0 <GCC_except_table0+0x8f4>
  16608f:	ff 
  166090:	c5 79 6f 0d 58 f7 eb 	vmovdqa -0x1408a8(%rip),%xmm9        # 257f0 <GCC_except_table0+0x1104>
  166097:	ff 
  166098:	c5 79 6f 1d 20 ef eb 	vmovdqa -0x1410e0(%rip),%xmm11        # 24fc0 <GCC_except_table0+0x8d4>
  16609f:	ff 
  1660a0:	c5 79 6f 25 c8 f1 eb 	vmovdqa -0x140e38(%rip),%xmm12        # 25270 <GCC_except_table0+0xb84>
  1660a7:	ff 
  1660a8:	31 ed                	xor    %ebp,%ebp
  1660aa:	45 31 e4             	xor    %r12d,%r12d
  1660ad:	48 c7 44 24 30 00 00 	movq   $0x0,0x30(%rsp)
  1660b4:	00 00 
  1660b6:	45 31 d2             	xor    %r10d,%r10d
  1660b9:	e9 04 01 00 00       	jmp    1661c2 <apeiron::engine::chart::x86::q8_0_rows2_avx2+0x322>
  1660be:	66 90                	xchg   %ax,%ax
  1660c0:	c4 63 79 16 6c 24 18 	vpextrd $0x1,%xmm13,0x18(%rsp)
  1660c7:	01 
  1660c8:	c4 63 79 16 e8 02    	vpextrd $0x2,%xmm13,%eax
  1660ce:	c5 79 7e ee          	vmovd  %xmm13,%esi
  1660d2:	44 88 74 24 1c       	mov    %r14b,0x1c(%rsp)
  1660d7:	c4 43 79 16 ee 03    	vpextrd $0x3,%xmm13,%r14d
  1660dd:	c4 c1 7b 70 c7 e8    	vpshuflw $0xe8,%xmm15,%xmm0
  1660e3:	c4 e2 79 24 c0       	vpmovsxwq %xmm0,%xmm0
  1660e8:	c4 c1 7b 70 ce e8    	vpshuflw $0xe8,%xmm14,%xmm1
  1660ee:	c4 e2 79 34 c9       	vpmovzxwq %xmm1,%xmm1
  1660f3:	c4 e2 f9 47 c1       	vpsllvq %xmm1,%xmm0,%xmm0
  1660f8:	c4 c1 7b 70 cf ed    	vpshuflw $0xed,%xmm15,%xmm1
  1660fe:	c4 e2 79 24 c9       	vpmovsxwq %xmm1,%xmm1
  166103:	c4 c1 7b 70 d6 ed    	vpshuflw $0xed,%xmm14,%xmm2
  166109:	c4 e2 79 34 d2       	vpmovzxwq %xmm2,%xmm2
  16610e:	c4 c1 f9 7e c5       	vmovq  %xmm0,%r13
  166113:	c4 c3 f9 16 c7 01    	vpextrq $0x1,%xmm0,%r15
  166119:	48 63 f6             	movslq %esi,%rsi
  16611c:	48 98                	cltq
  16611e:	48 0f af f2          	imul   %rdx,%rsi
  166122:	48 0f af c2          	imul   %rdx,%rax
  166126:	49 f7 ef             	imul   %r15
  166129:	49 89 d7             	mov    %rdx,%r15
  16612c:	4c 89 d1             	mov    %r10,%rcx
  16612f:	4d 89 e2             	mov    %r12,%r10
  166132:	49 89 ec             	mov    %rbp,%r12
  166135:	48 89 c5             	mov    %rax,%rbp
  166138:	48 89 f0             	mov    %rsi,%rax
  16613b:	49 f7 ed             	imul   %r13
  16613e:	49 89 d5             	mov    %rdx,%r13
  166141:	48 89 c6             	mov    %rax,%rsi
  166144:	4c 01 e6             	add    %r12,%rsi
  166147:	4d 11 d5             	adc    %r10,%r13
  16614a:	c4 e2 f1 47 c2       	vpsllvq %xmm2,%xmm1,%xmm0
  16614f:	48 03 6c 24 30       	add    0x30(%rsp),%rbp
  166154:	49 11 cf             	adc    %rcx,%r15
  166157:	c4 c3 f9 16 c4 01    	vpextrq $0x1,%xmm0,%r12
  16615d:	c4 e1 f9 7e c2       	vmovq  %xmm0,%rdx
  166162:	48 63 44 24 18       	movslq 0x18(%rsp),%rax
  166167:	4d 63 d6             	movslq %r14d,%r10
  16616a:	44 0f b6 74 24 1c    	movzbl 0x1c(%rsp),%r14d
  166170:	49 0f af c0          	imul   %r8,%rax
  166174:	4d 0f af d0          	imul   %r8,%r10
  166178:	48 f7 ea             	imul   %rdx
  16617b:	48 89 c1             	mov    %rax,%rcx
  16617e:	49 89 d0             	mov    %rdx,%r8
  166181:	4c 89 d0             	mov    %r10,%rax
  166184:	49 f7 ec             	imul   %r12
  166187:	4d 89 c4             	mov    %r8,%r12
  16618a:	48 01 e8             	add    %rbp,%rax
  16618d:	48 89 44 24 30       	mov    %rax,0x30(%rsp)
  166192:	48 89 cd             	mov    %rcx,%rbp
  166195:	b9 00 00 00 00       	mov    $0x0,%ecx
  16619a:	49 89 d2             	mov    %rdx,%r10
  16619d:	4d 11 fa             	adc    %r15,%r10
  1661a0:	48 01 f5             	add    %rsi,%rbp
  1661a3:	4d 11 ec             	adc    %r13,%r12
  1661a6:	44 88 f1             	mov    %r14b,%cl
  1661a9:	09 cf                	or     %ecx,%edi
  1661ab:	49 83 c1 02          	add    $0x2,%r9
  1661af:	48 83 c3 40          	add    $0x40,%rbx
  1661b3:	49 83 c3 44          	add    $0x44,%r11
  1661b7:	4c 3b 4c 24 08       	cmp    0x8(%rsp),%r9
  1661bc:	0f 87 bb 01 00 00    	ja     16637d <apeiron::engine::chart::x86::q8_0_rows2_avx2+0x4dd>
  1661c2:	c5 fe 6f 43 e0       	vmovdqu -0x20(%rbx),%ymm0
  1661c7:	c5 fe 6f 0b          	vmovdqu (%rbx),%ymm1
  1661cb:	c4 41 7e 6f 6b de    	vmovdqu -0x22(%r11),%ymm13
  1661d1:	c4 41 7e 6f 33       	vmovdqu (%r11),%ymm14
  1661d6:	48 8b 4c 24 38       	mov    0x38(%rsp),%rcx
  1661db:	c4 41 7e 6f 7c 0b de 	vmovdqu -0x22(%r11,%rcx,1),%ymm15
  1661e2:	c4 c2 7d 1c d5       	vpabsb %ymm13,%ymm2
  1661e7:	c4 42 7d 08 ed       	vpsignb %ymm13,%ymm0,%ymm13
  1661ec:	c4 c2 6d 04 d5       	vpmaddubsw %ymm13,%ymm2,%ymm2
  1661f1:	c5 ed f5 d3          	vpmaddwd %ymm3,%ymm2,%ymm2
  1661f5:	c4 42 7d 1c ee       	vpabsb %ymm14,%ymm13
  1661fa:	c4 42 75 08 f6       	vpsignb %ymm14,%ymm1,%ymm14
  1661ff:	c4 42 15 04 ee       	vpmaddubsw %ymm14,%ymm13,%ymm13
  166204:	c5 15 f5 eb          	vpmaddwd %ymm3,%ymm13,%ymm13
  166208:	c4 c2 6d 02 d5       	vphaddd %ymm13,%ymm2,%ymm2
  16620d:	c4 41 7e 6f 2c 0b    	vmovdqu (%r11,%rcx,1),%ymm13
  166213:	c4 42 7d 1c f7       	vpabsb %ymm15,%ymm14
  166218:	c4 c2 7d 08 c7       	vpsignb %ymm15,%ymm0,%ymm0
  16621d:	c4 e2 0d 04 c0       	vpmaddubsw %ymm0,%ymm14,%ymm0
  166222:	c5 fd f5 c3          	vpmaddwd %ymm3,%ymm0,%ymm0
  166226:	c4 42 7d 1c f5       	vpabsb %ymm13,%ymm14
  16622b:	c4 c2 75 08 cd       	vpsignb %ymm13,%ymm1,%ymm1
  166230:	c4 e2 0d 04 c9       	vpmaddubsw %ymm1,%ymm14,%ymm1
  166235:	c5 f5 f5 cb          	vpmaddwd %ymm3,%ymm1,%ymm1
  166239:	c4 e2 7d 02 c1       	vphaddd %ymm1,%ymm0,%ymm0
  16623e:	c4 e2 6d 02 c0       	vphaddd %ymm0,%ymm2,%ymm0
  166243:	c4 e3 7d 39 c1 01    	vextracti128 $0x1,%ymm0,%xmm1
  166249:	c5 71 fe e8          	vpaddd %xmm0,%xmm1,%xmm13
  16624d:	41 0f b7 43 dc       	movzwl -0x24(%r11),%eax
  166252:	c5 f9 6e c0          	vmovd  %eax,%xmm0
  166256:	c4 c1 79 c4 43 fe 01 	vpinsrw $0x1,-0x2(%r11),%xmm0,%xmm0
  16625d:	c4 c1 79 c4 44 0b dc 	vpinsrw $0x2,-0x24(%r11,%rcx,1),%xmm0,%xmm0
  166264:	02 
  166265:	c4 c1 79 c4 44 0b fe 	vpinsrw $0x3,-0x2(%r11,%rcx,1),%xmm0,%xmm0
  16626c:	03 
  16626d:	c5 f1 71 d0 0a       	vpsrlw $0xa,%xmm0,%xmm1
  166272:	c5 f1 db cc          	vpand  %xmm4,%xmm1,%xmm1
  166276:	c5 f1 75 d5          	vpcmpeqw %xmm5,%xmm1,%xmm2
  16627a:	c5 71 fd f6          	vpaddw %xmm6,%xmm1,%xmm14
  16627e:	c4 63 09 4c f7 20    	vpblendvb %xmm2,%xmm7,%xmm14,%xmm14
  166284:	c5 39 db f8          	vpand  %xmm0,%xmm8,%xmm15
  166288:	c4 41 01 eb d1       	vpor   %xmm9,%xmm15,%xmm10
  16628d:	c5 d1 65 c0          	vpcmpgtw %xmm0,%xmm5,%xmm0
  166291:	c4 c3 29 4c d7 20    	vpblendvb %xmm2,%xmm15,%xmm10,%xmm2
  166297:	c5 51 f9 d2          	vpsubw %xmm2,%xmm5,%xmm10
  16629b:	c4 43 69 4c fa 00    	vpblendvb %xmm0,%xmm10,%xmm2,%xmm15
  1662a1:	c5 f1 75 c4          	vpcmpeqw %xmm4,%xmm1,%xmm0
  1662a5:	c4 e2 79 23 c0       	vpmovsxwd %xmm0,%xmm0
  1662aa:	31 c9                	xor    %ecx,%ecx
  1662ac:	c4 e2 79 0e c0       	vtestps %xmm0,%xmm0
  1662b1:	41 0f 95 c6          	setne  %r14b
  1662b5:	48 8b 44 24 20       	mov    0x20(%rsp),%rax
  1662ba:	c4 a1 7a 6f 44 c8 f0 	vmovdqu -0x10(%rax,%r9,8),%xmm0
  1662c1:	4a 8b 54 c8 f0       	mov    -0x10(%rax,%r9,8),%rdx
  1662c6:	c4 c3 f9 16 c0 01    	vpextrq $0x1,%xmm0,%r8
  1662cc:	48 85 d2             	test   %rdx,%rdx
  1662cf:	0f 8e eb fd ff ff    	jle    1660c0 <apeiron::engine::chart::x86::q8_0_rows2_avx2+0x220>
  1662d5:	4d 85 c0             	test   %r8,%r8
  1662d8:	0f 9f c0             	setg   %al
  1662db:	c5 f1 76 c9          	vpcmpeqd %xmm1,%xmm1,%xmm1
  1662df:	c5 f9 d4 c9          	vpaddq %xmm1,%xmm0,%xmm1
  1662e3:	c5 f9 db d1          	vpand  %xmm1,%xmm0,%xmm2
  1662e7:	c4 e2 69 29 d5       	vpcmpeqq %xmm5,%xmm2,%xmm2
  1662ec:	c5 f9 50 f2          	vmovmskpd %xmm2,%esi
  1662f0:	40 20 f0             	and    %sil,%al
  1662f3:	40 d0 ee             	shr    $1,%sil
  1662f6:	40 84 f0             	test   %sil,%al
  1662f9:	0f 84 c1 fd ff ff    	je     1660c0 <apeiron::engine::chart::x86::q8_0_rows2_avx2+0x220>
  1662ff:	c4 c2 79 33 d6       	vpmovzxwd %xmm14,%xmm2
  166304:	c5 e9 fa 94 24 80 00 	vpsubd 0x80(%rsp),%xmm2,%xmm2
  16630b:	00 00 
  16630d:	c5 f9 df c1          	vpandn %xmm1,%xmm0,%xmm0
  166311:	c5 a1 db c8          	vpand  %xmm0,%xmm11,%xmm1
  166315:	c4 e2 19 00 c9       	vpshufb %xmm1,%xmm12,%xmm1
  16631a:	c5 f9 71 d0 04       	vpsrlw $0x4,%xmm0,%xmm0
  16631f:	c5 a1 db c0          	vpand  %xmm0,%xmm11,%xmm0
  166323:	c4 e2 19 00 c0       	vpshufb %xmm0,%xmm12,%xmm0
  166328:	c5 f9 fc c1          	vpaddb %xmm1,%xmm0,%xmm0
  16632c:	c5 f9 f6 c5          	vpsadbw %xmm5,%xmm0,%xmm0
  166330:	c4 e2 79 2b c0       	vpackusdw %xmm0,%xmm0,%xmm0
  166335:	c5 e9 fe c0          	vpaddd %xmm0,%xmm2,%xmm0
  166339:	c4 e2 79 3b 4c 24 70 	vpminud 0x70(%rsp),%xmm0,%xmm1
  166340:	c5 f9 ef c9          	vpxor  %xmm1,%xmm0,%xmm1
  166344:	c4 e2 79 17 c9       	vptest %xmm1,%xmm1
  166349:	0f 85 71 fd ff ff    	jne    1660c0 <apeiron::engine::chart::x86::q8_0_rows2_avx2+0x220>
  16634f:	c4 c2 7d 35 cd       	vpmovzxdq %xmm13,%ymm1
  166354:	c4 c2 7d 24 d7       	vpmovsxwq %xmm15,%ymm2
  166359:	c4 e2 75 28 ca       	vpmuldq %ymm2,%ymm1,%ymm1
  16635e:	c4 e2 7d 35 c0       	vpmovzxdq %xmm0,%ymm0
  166363:	c4 e2 f5 47 c0       	vpsllvq %ymm0,%ymm1,%ymm0
  166368:	c5 fe 6f 4c 24 50    	vmovdqu 0x50(%rsp),%ymm1
  16636e:	c5 fd d4 c9          	vpaddq %ymm1,%ymm0,%ymm1
  166372:	c5 fe 7f 4c 24 50    	vmovdqu %ymm1,0x50(%rsp)
  166378:	e9 29 fe ff ff       	jmp    1661a6 <apeiron::engine::chart::x86::q8_0_rows2_avx2+0x306>
  16637d:	49 b9 fe ff ff ff ff 	movabs $0x7fffffffffffffe,%r9
  166384:	ff ff 07 
  166387:	4c 23 4c 24 08       	and    0x8(%rsp),%r9
  16638c:	48 8b 4c 24 28       	mov    0x28(%rsp),%rcx
  166391:	4c 8b 74 24 30       	mov    0x30(%rsp),%r14
  166396:	4c 3b 4c 24 08       	cmp    0x8(%rsp),%r9
  16639b:	0f 83 c5 01 00 00    	jae    166566 <apeiron::engine::chart::x86::q8_0_rows2_avx2+0x6c6>
  1663a1:	4c 89 c8             	mov    %r9,%rax
  1663a4:	48 c1 e0 05          	shl    $0x5,%rax
  1663a8:	48 01 44 24 10       	add    %rax,0x10(%rsp)
  1663ad:	4a 8d 04 48          	lea    (%rax,%r9,2),%rax
  1663b1:	48 8b 54 24 40       	mov    0x40(%rsp),%rdx
  1663b6:	48 8d 1c 02          	lea    (%rdx,%rax,1),%rbx
  1663ba:	48 83 c3 02          	add    $0x2,%rbx
  1663be:	c4 e2 7d 79 0d 91 59 	vpbroadcastw -0x13a66f(%rip),%ymm1        # 2bd58 <anon.79ec5300fdca0ab7fe63a68aaafc3478.99.llvm.161837911877889781+0x1070>
  1663c5:	ec ff 
  1663c7:	c5 f9 6f 15 21 f7 eb 	vmovdqa -0x1408df(%rip),%xmm2        # 25af0 <GCC_except_table0+0x1404>
  1663ce:	ff 
  1663cf:	c5 f9 6f 1d 99 ec eb 	vmovdqa -0x141367(%rip),%xmm3        # 25070 <GCC_except_table0+0x984>
  1663d6:	ff 
  1663d7:	c5 d9 ef e4          	vpxor  %xmm4,%xmm4,%xmm4
  1663db:	c5 f9 6f 2d 1d f2 eb 	vmovdqa -0x140de3(%rip),%xmm5        # 25600 <GCC_except_table0+0xf14>
  1663e2:	ff 
  1663e3:	c5 f9 6f 35 c5 ed eb 	vmovdqa -0x14123b(%rip),%xmm6        # 251b0 <GCC_except_table0+0xac4>
  1663ea:	ff 
  1663eb:	c5 f9 6f 3d 1d f2 eb 	vmovdqa -0x140de3(%rip),%xmm7        # 25610 <GCC_except_table0+0xf24>
  1663f2:	ff 
  1663f3:	66 66 66 66 2e 0f 1f 	data16 data16 data16 cs nopw 0x0(%rax,%rax,1)
  1663fa:	84 00 00 00 00 00 
  166400:	4c 8b 5c 24 10       	mov    0x10(%rsp),%r11
  166405:	c4 c1 7e 6f 03       	vmovdqu (%r11),%ymm0
  16640a:	c5 7e 6f 03          	vmovdqu (%rbx),%ymm8
  16640e:	48 8b 54 24 38       	mov    0x38(%rsp),%rdx
  166413:	c5 7e 6f 0c 13       	vmovdqu (%rbx,%rdx,1),%ymm9
  166418:	c4 42 7d 1c d0       	vpabsb %ymm8,%ymm10
  16641d:	c4 42 7d 08 c0       	vpsignb %ymm8,%ymm0,%ymm8
  166422:	c4 42 2d 04 c0       	vpmaddubsw %ymm8,%ymm10,%ymm8
  166427:	c5 3d f5 c1          	vpmaddwd %ymm1,%ymm8,%ymm8
  16642b:	c4 43 7d 39 c2 01    	vextracti128 $0x1,%ymm8,%xmm10
  166431:	c4 41 29 fe c0       	vpaddd %xmm8,%xmm10,%xmm8
  166436:	c4 41 79 70 d0 b1    	vpshufd $0xb1,%xmm8,%xmm10
  16643c:	c4 41 29 fe c0       	vpaddd %xmm8,%xmm10,%xmm8
  166441:	c4 42 7d 1c d1       	vpabsb %ymm9,%ymm10
  166446:	c4 c2 7d 08 c1       	vpsignb %ymm9,%ymm0,%ymm0
  16644b:	c4 e2 2d 04 c0       	vpmaddubsw %ymm0,%ymm10,%ymm0
  166450:	c5 fd f5 c1          	vpmaddwd %ymm1,%ymm0,%ymm0
  166454:	c4 c3 7d 39 c1 01    	vextracti128 $0x1,%ymm0,%xmm9
  16645a:	c5 b1 fe c0          	vpaddd %xmm0,%xmm9,%xmm0
  16645e:	c5 79 70 c8 b1       	vpshufd $0xb1,%xmm0,%xmm9
  166463:	c5 31 fe c8          	vpaddd %xmm0,%xmm9,%xmm9
  166467:	0f b7 43 fe          	movzwl -0x2(%rbx),%eax
  16646b:	c5 f9 6e c0          	vmovd  %eax,%xmm0
  16646f:	c5 f9 c4 44 13 fe 01 	vpinsrw $0x1,-0x2(%rbx,%rdx,1),%xmm0,%xmm0
  166476:	c5 a9 71 d0 0a       	vpsrlw $0xa,%xmm0,%xmm10
  16647b:	c5 29 db d2          	vpand  %xmm2,%xmm10,%xmm10
  16647f:	c5 79 db db          	vpand  %xmm3,%xmm0,%xmm11
  166483:	c4 42 79 34 db       	vpmovzxwq %xmm11,%xmm11
  166488:	c5 29 75 e4          	vpcmpeqw %xmm4,%xmm10,%xmm12
  16648c:	c4 42 79 24 ec       	vpmovsxwq %xmm12,%xmm13
  166491:	c5 29 fd f6          	vpaddw %xmm6,%xmm10,%xmm14
  166495:	c4 63 09 4c e7 c0    	vpblendvb %xmm12,%xmm7,%xmm14,%xmm12
  16649b:	c5 21 eb f5          	vpor   %xmm5,%xmm11,%xmm14
  16649f:	c4 43 09 4b db d0    	vblendvpd %xmm13,%xmm11,%xmm14,%xmm11
  1664a5:	c5 d9 65 c0          	vpcmpgtw %xmm0,%xmm4,%xmm0
  1664a9:	c4 e2 79 24 c0       	vpmovsxwq %xmm0,%xmm0
  1664ae:	c5 21 57 d8          	vxorpd %xmm0,%xmm11,%xmm11
  1664b2:	c5 a1 fb c0          	vpsubq %xmm0,%xmm11,%xmm0
  1664b6:	c5 29 75 d2          	vpcmpeqw %xmm2,%xmm10,%xmm10
  1664ba:	c4 42 79 24 d2       	vpmovsxwq %xmm10,%xmm10
  1664bf:	31 c0                	xor    %eax,%eax
  1664c1:	c4 42 79 0f d2       	vtestpd %xmm10,%xmm10
  1664c6:	0f 95 c0             	setne  %al
  1664c9:	c4 42 79 34 d4       	vpmovzxwq %xmm12,%xmm10
  1664ce:	c4 c2 f9 47 c2       	vpsllvq %xmm10,%xmm0,%xmm0
  1664d3:	c4 c3 f9 16 c0 01    	vpextrq $0x1,%xmm0,%r8
  1664d9:	09 c7                	or     %eax,%edi
  1664db:	c4 e1 f9 7e c2       	vmovq  %xmm0,%rdx
  1664e0:	c4 c1 39 6a c1       	vpunpckhdq %xmm9,%xmm8,%xmm0
  1664e5:	c4 41 39 62 c1       	vpunpckldq %xmm9,%xmm8,%xmm8
  1664ea:	c5 b9 fe c0          	vpaddd %xmm0,%xmm8,%xmm0
  1664ee:	c4 e2 79 25 c0       	vpmovsxdq %xmm0,%xmm0
  1664f3:	48 8b 44 24 20       	mov    0x20(%rsp),%rax
  1664f8:	c4 22 79 59 04 c8    	vpbroadcastq (%rax,%r9,8),%xmm8
  1664fe:	c4 c1 31 73 d0 20    	vpsrlq $0x20,%xmm8,%xmm9
  166504:	c5 31 f4 c8          	vpmuludq %xmm0,%xmm9,%xmm9
  166508:	c5 a9 73 d0 20       	vpsrlq $0x20,%xmm0,%xmm10
  16650d:	c4 41 39 f4 d2       	vpmuludq %xmm10,%xmm8,%xmm10
  166512:	c4 41 29 d4 c9       	vpaddq %xmm9,%xmm10,%xmm9
  166517:	c4 c1 31 73 f1 20    	vpsllq $0x20,%xmm9,%xmm9
  16651d:	c5 b9 f4 c0          	vpmuludq %xmm0,%xmm8,%xmm0
  166521:	c5 b1 d4 c0          	vpaddq %xmm0,%xmm9,%xmm0
  166525:	c4 e3 f9 16 c6 01    	vpextrq $0x1,%xmm0,%rsi
  16652b:	c4 e1 f9 7e c0       	vmovq  %xmm0,%rax
  166530:	48 f7 ea             	imul   %rdx
  166533:	49 89 d7             	mov    %rdx,%r15
  166536:	49 89 c5             	mov    %rax,%r13
  166539:	48 89 f0             	mov    %rsi,%rax
  16653c:	49 f7 e8             	imul   %r8
  16653f:	49 01 c6             	add    %rax,%r14
  166542:	49 11 d2             	adc    %rdx,%r10
  166545:	4c 01 ed             	add    %r13,%rbp
  166548:	4d 11 fc             	adc    %r15,%r12
  16654b:	49 ff c1             	inc    %r9
  16654e:	49 83 c3 20          	add    $0x20,%r11
  166552:	4c 89 5c 24 10       	mov    %r11,0x10(%rsp)
  166557:	48 83 c3 22          	add    $0x22,%rbx
  16655b:	4c 39 4c 24 08       	cmp    %r9,0x8(%rsp)
  166560:	0f 85 9a fe ff ff    	jne    166400 <apeiron::engine::chart::x86::q8_0_rows2_avx2+0x560>
  166566:	66 85 ff             	test   %di,%di
  166569:	0f 84 83 06 00 00    	je     166bf2 <apeiron::engine::chart::x86::q8_0_rows2_avx2+0xd52>
  16656f:	31 c0                	xor    %eax,%eax
  166571:	e9 10 07 00 00       	jmp    166c86 <apeiron::engine::chart::x86::q8_0_rows2_avx2+0xde6>
  166576:	49 89 f7             	mov    %rsi,%r15
  166579:	ff 15 d1 2b 0d 00    	call   *0xd2bd1(%rip)        # 239150 <_DYNAMIC+0x630>
  16657f:	4c 89 fe             	mov    %r15,%rsi
  166582:	48 0f ba e0 28       	bt     $0x28,%rax
  166587:	0f 83 7a f9 ff ff    	jae    165f07 <apeiron::engine::chart::x86::q8_0_rows2_avx2+0x67>
  16658d:	c6 03 01             	movb   $0x1,(%rbx)
  166590:	48 8b 4c 24 08       	mov    0x8(%rsp),%rcx
  166595:	48 89 c8             	mov    %rcx,%rax
  166598:	48 d1 e8             	shr    $1,%rax
  16659b:	45 31 d2             	xor    %r10d,%r10d
  16659e:	48 83 e8 01          	sub    $0x1,%rax
  1665a2:	49 0f 42 c2          	cmovb  %r10,%rax
  1665a6:	ba 7f 00 00 00       	mov    $0x7f,%edx
  1665ab:	48 0f bd d0          	bsr    %rax,%rdx
  1665af:	83 f2 c0             	xor    $0xffffffc0,%edx
  1665b2:	83 c2 41             	add    $0x41,%edx
  1665b5:	b8 20 00 00 00       	mov    $0x20,%eax
  1665ba:	29 d0                	sub    %edx,%eax
  1665bc:	41 0f 42 c2          	cmovb  %r10d,%eax
  1665c0:	c5 f9 ef c0          	vpxor  %xmm0,%xmm0,%xmm0
  1665c4:	c5 fe 7f 44 24 50    	vmovdqu %ymm0,0x50(%rsp)
  1665ca:	48 85 c9             	test   %rcx,%rcx
  1665cd:	0f 84 92 00 00 00    	je     166665 <apeiron::engine::chart::x86::q8_0_rows2_avx2+0x7c5>
  1665d3:	31 d2                	xor    %edx,%edx
  1665d5:	49 89 f1             	mov    %rsi,%r9
  1665d8:	48 8b 4c 24 20       	mov    0x20(%rsp),%rcx
  1665dd:	eb 13                	jmp    1665f2 <apeiron::engine::chart::x86::q8_0_rows2_avx2+0x752>
  1665df:	90                   	nop
  1665e0:	48 ff c2             	inc    %rdx
  1665e3:	49 83 c1 22          	add    $0x22,%r9
  1665e7:	48 39 54 24 08       	cmp    %rdx,0x8(%rsp)
  1665ec:	0f 84 68 02 00 00    	je     16685a <apeiron::engine::chart::x86::q8_0_rows2_avx2+0x9ba>
  1665f2:	4c 8b 04 d1          	mov    (%rcx,%rdx,8),%r8
  1665f6:	4d 85 c0             	test   %r8,%r8
  1665f9:	7e e5                	jle    1665e0 <apeiron::engine::chart::x86::q8_0_rows2_avx2+0x740>
  1665fb:	49 8d 78 ff          	lea    -0x1(%r8),%rdi
  1665ff:	4c 21 c7             	and    %r8,%rdi
  166602:	75 dc                	jne    1665e0 <apeiron::engine::chart::x86::q8_0_rows2_avx2+0x740>
  166604:	41 0f b7 11          	movzwl (%r9),%edx
  166608:	c1 ea 0a             	shr    $0xa,%edx
  16660b:	83 e2 1f             	and    $0x1f,%edx
  16660e:	b9 08 00 00 00       	mov    $0x8,%ecx
  166613:	66 83 fa 1f          	cmp    $0x1f,%dx
  166617:	74 2e                	je     166647 <apeiron::engine::chart::x86::q8_0_rows2_avx2+0x7a7>
  166619:	0f b7 ca             	movzwl %dx,%ecx
  16661c:	83 c1 07             	add    $0x7,%ecx
  16661f:	66 85 d2             	test   %dx,%dx
  166622:	ba 08 00 00 00       	mov    $0x8,%edx
  166627:	0f 45 d1             	cmovne %ecx,%edx
  16662a:	f3 49 0f bc c8       	tzcnt  %r8,%rcx
  16662f:	01 d1                	add    %edx,%ecx
  166631:	89 c7                	mov    %eax,%edi
  166633:	ba ab aa aa aa       	mov    $0xaaaaaaab,%edx
  166638:	48 0f af d7          	imul   %rdi,%rdx
  16663c:	48 c1 ea 21          	shr    $0x21,%rdx
  166640:	31 ff                	xor    %edi,%edi
  166642:	29 d1                	sub    %edx,%ecx
  166644:	0f 42 cf             	cmovb  %edi,%ecx
  166647:	48 83 7c 24 08 01    	cmpq   $0x1,0x8(%rsp)
  16664d:	0f 85 18 02 00 00    	jne    16686b <apeiron::engine::chart::x86::q8_0_rows2_avx2+0x9cb>
  166653:	45 31 c9             	xor    %r9d,%r9d
  166656:	31 ff                	xor    %edi,%edi
  166658:	31 c0                	xor    %eax,%eax
  16665a:	45 31 e4             	xor    %r12d,%r12d
  16665d:	45 31 f6             	xor    %r14d,%r14d
  166660:	45 31 d2             	xor    %r10d,%r10d
  166663:	eb 12                	jmp    166677 <apeiron::engine::chart::x86::q8_0_rows2_avx2+0x7d7>
  166665:	b9 08 00 00 00       	mov    $0x8,%ecx
  16666a:	45 31 c9             	xor    %r9d,%r9d
  16666d:	31 ff                	xor    %edi,%edi
  16666f:	31 c0                	xor    %eax,%eax
  166671:	45 31 e4             	xor    %r12d,%r12d
  166674:	45 31 f6             	xor    %r14d,%r14d
  166677:	45 31 ed             	xor    %r13d,%r13d
  16667a:	31 ed                	xor    %ebp,%ebp
  16667c:	45 31 ff             	xor    %r15d,%r15d
  16667f:	4c 3b 4c 24 08       	cmp    0x8(%rsp),%r9
  166684:	0f 83 5c 05 00 00    	jae    166be6 <apeiron::engine::chart::x86::q8_0_rows2_avx2+0xd46>
  16668a:	48 89 4c 24 28       	mov    %rcx,0x28(%rsp)
  16668f:	4c 89 c8             	mov    %r9,%rax
  166692:	48 c1 e0 05          	shl    $0x5,%rax
  166696:	48 01 44 24 10       	add    %rax,0x10(%rsp)
  16669b:	4a 8d 04 48          	lea    (%rax,%r9,2),%rax
  16669f:	48 8b 4c 24 40       	mov    0x40(%rsp),%rcx
  1666a4:	48 01 c1             	add    %rax,%rcx
  1666a7:	48 83 c1 02          	add    $0x2,%rcx
  1666ab:	c5 f9 6f 0d 3d f4 eb 	vmovdqa -0x140bc3(%rip),%xmm1        # 25af0 <GCC_except_table0+0x1404>
  1666b2:	ff 
  1666b3:	c5 f9 6f 15 b5 e9 eb 	vmovdqa -0x14164b(%rip),%xmm2        # 25070 <GCC_except_table0+0x984>
  1666ba:	ff 
  1666bb:	c5 e1 ef db          	vpxor  %xmm3,%xmm3,%xmm3
  1666bf:	c5 f9 6f 25 39 ef eb 	vmovdqa -0x1410c7(%rip),%xmm4        # 25600 <GCC_except_table0+0xf14>
  1666c6:	ff 
  1666c7:	c5 f9 6f 2d e1 ea eb 	vmovdqa -0x14151f(%rip),%xmm5        # 251b0 <GCC_except_table0+0xac4>
  1666ce:	ff 
  1666cf:	c5 f9 6f 35 39 ef eb 	vmovdqa -0x1410c7(%rip),%xmm6        # 25610 <GCC_except_table0+0xf24>
  1666d6:	ff 
  1666d7:	66 0f 1f 84 00 00 00 	nopw   0x0(%rax,%rax,1)
  1666de:	00 00 
  1666e0:	4c 8b 44 24 10       	mov    0x10(%rsp),%r8
  1666e5:	c4 c1 7e 6f 00       	vmovdqu (%r8),%ymm0
  1666ea:	c5 fe 6f 39          	vmovdqu (%rcx),%ymm7
  1666ee:	48 8b 44 24 38       	mov    0x38(%rsp),%rax
  1666f3:	c5 7e 6f 04 01       	vmovdqu (%rcx,%rax,1),%ymm8
  1666f8:	c4 62 7d 1c cf       	vpabsb %ymm7,%ymm9
  1666fd:	c4 e2 7d 08 ff       	vpsignb %ymm7,%ymm0,%ymm7
  166702:	c4 41 29 ef d2       	vpxor  %xmm10,%xmm10,%xmm10
  166707:	c4 62 35 50 d7       	{vex} vpdpbusd %ymm7,%ymm9,%ymm10
  16670c:	c4 63 7d 39 d7 01    	vextracti128 $0x1,%ymm10,%xmm7
  166712:	c5 a9 fe ff          	vpaddd %xmm7,%xmm10,%xmm7
  166716:	c5 79 70 cf b1       	vpshufd $0xb1,%xmm7,%xmm9
  16671b:	c5 b1 fe ff          	vpaddd %xmm7,%xmm9,%xmm7
  16671f:	c4 42 7d 1c c8       	vpabsb %ymm8,%ymm9
  166724:	c4 c2 7d 08 c0       	vpsignb %ymm8,%ymm0,%ymm0
  166729:	c4 41 39 ef c0       	vpxor  %xmm8,%xmm8,%xmm8
  16672e:	c4 62 35 50 c0       	{vex} vpdpbusd %ymm0,%ymm9,%ymm8
  166733:	c4 63 7d 39 c0 01    	vextracti128 $0x1,%ymm8,%xmm0
  166739:	c5 b9 fe c0          	vpaddd %xmm0,%xmm8,%xmm0
  16673d:	c5 79 70 c0 b1       	vpshufd $0xb1,%xmm0,%xmm8
  166742:	c5 39 fe c0          	vpaddd %xmm0,%xmm8,%xmm8
  166746:	0f b7 44 01 fe       	movzwl -0x2(%rcx,%rax,1),%eax
  16674b:	c5 f9 6e c0          	vmovd  %eax,%xmm0
  16674f:	c5 f9 c4 41 fe 01    	vpinsrw $0x1,-0x2(%rcx),%xmm0,%xmm0
  166755:	c5 b1 71 d0 0a       	vpsrlw $0xa,%xmm0,%xmm9
  16675a:	c5 31 db c9          	vpand  %xmm1,%xmm9,%xmm9
  16675e:	c5 79 db d2          	vpand  %xmm2,%xmm0,%xmm10
  166762:	c4 42 79 34 d2       	vpmovzxwq %xmm10,%xmm10
  166767:	c5 31 75 db          	vpcmpeqw %xmm3,%xmm9,%xmm11
  16676b:	c4 42 79 24 e3       	vpmovsxwq %xmm11,%xmm12
  166770:	c5 31 fd ed          	vpaddw %xmm5,%xmm9,%xmm13
  166774:	c4 63 11 4c de b0    	vpblendvb %xmm11,%xmm6,%xmm13,%xmm11
  16677a:	c5 29 eb ec          	vpor   %xmm4,%xmm10,%xmm13
  16677e:	c4 43 11 4b d2 c0    	vblendvpd %xmm12,%xmm10,%xmm13,%xmm10
  166784:	c5 e1 65 c0          	vpcmpgtw %xmm0,%xmm3,%xmm0
  166788:	c4 e2 79 24 c0       	vpmovsxwq %xmm0,%xmm0
  16678d:	c5 29 57 d0          	vxorpd %xmm0,%xmm10,%xmm10
  166791:	c5 a9 fb c0          	vpsubq %xmm0,%xmm10,%xmm0
  166795:	c5 31 75 c9          	vpcmpeqw %xmm1,%xmm9,%xmm9
  166799:	c4 42 79 24 c9       	vpmovsxwq %xmm9,%xmm9
  16679e:	31 c0                	xor    %eax,%eax
  1667a0:	c4 42 79 0f c9       	vtestpd %xmm9,%xmm9
  1667a5:	0f 95 c0             	setne  %al
  1667a8:	c4 42 79 34 cb       	vpmovzxwq %xmm11,%xmm9
  1667ad:	c4 c2 f9 47 c1       	vpsllvq %xmm9,%xmm0,%xmm0
  1667b2:	c4 e3 f9 16 c3 01    	vpextrq $0x1,%xmm0,%rbx
  1667b8:	09 c7                	or     %eax,%edi
  1667ba:	c4 e1 f9 7e c2       	vmovq  %xmm0,%rdx
  1667bf:	c5 b9 6a c7          	vpunpckhdq %xmm7,%xmm8,%xmm0
  1667c3:	c5 b9 62 ff          	vpunpckldq %xmm7,%xmm8,%xmm7
  1667c7:	c5 f9 fe c7          	vpaddd %xmm7,%xmm0,%xmm0
  1667cb:	c4 e2 79 25 c0       	vpmovsxdq %xmm0,%xmm0
  1667d0:	48 8b 44 24 20       	mov    0x20(%rsp),%rax
  1667d5:	c4 a2 79 59 3c c8    	vpbroadcastq (%rax,%r9,8),%xmm7
  1667db:	c5 b9 73 d7 20       	vpsrlq $0x20,%xmm7,%xmm8
  1667e0:	c5 39 f4 c0          	vpmuludq %xmm0,%xmm8,%xmm8
  1667e4:	c5 b1 73 d0 20       	vpsrlq $0x20,%xmm0,%xmm9
  1667e9:	c5 31 f4 cf          	vpmuludq %xmm7,%xmm9,%xmm9
  1667ed:	c4 41 31 d4 c0       	vpaddq %xmm8,%xmm9,%xmm8
  1667f2:	c4 c1 39 73 f0 20    	vpsllq $0x20,%xmm8,%xmm8
  1667f8:	c5 c1 f4 c0          	vpmuludq %xmm0,%xmm7,%xmm0
  1667fc:	c5 b9 d4 c0          	vpaddq %xmm0,%xmm8,%xmm0
  166800:	c4 e3 f9 16 c6 01    	vpextrq $0x1,%xmm0,%rsi
  166806:	c4 e1 f9 7e c0       	vmovq  %xmm0,%rax
  16680b:	48 f7 ea             	imul   %rdx
  16680e:	49 89 d3             	mov    %rdx,%r11
  166811:	49 89 c6             	mov    %rax,%r14
  166814:	48 89 f0             	mov    %rsi,%rax
  166817:	48 f7 eb             	imul   %rbx
  16681a:	48 01 c5             	add    %rax,%rbp
  16681d:	49 11 d7             	adc    %rdx,%r15
  166820:	4d 01 f5             	add    %r14,%r13
  166823:	4d 11 da             	adc    %r11,%r10
  166826:	49 ff c1             	inc    %r9
  166829:	49 83 c0 20          	add    $0x20,%r8
  16682d:	4c 89 44 24 10       	mov    %r8,0x10(%rsp)
  166832:	48 83 c1 22          	add    $0x22,%rcx
  166836:	4c 39 4c 24 08       	cmp    %r9,0x8(%rsp)
  16683b:	0f 85 9f fe ff ff    	jne    1666e0 <apeiron::engine::chart::x86::q8_0_rows2_avx2+0x840>
  166841:	4d 89 fc             	mov    %r15,%r12
  166844:	4d 89 ee             	mov    %r13,%r14
  166847:	48 8b 4c 24 28       	mov    0x28(%rsp),%rcx
  16684c:	66 85 ff             	test   %di,%di
  16684f:	0f 85 1a fd ff ff    	jne    16656f <apeiron::engine::chart::x86::q8_0_rows2_avx2+0x6cf>
  166855:	e9 98 03 00 00       	jmp    166bf2 <apeiron::engine::chart::x86::q8_0_rows2_avx2+0xd52>
  16685a:	b9 08 00 00 00       	mov    $0x8,%ecx
  16685f:	48 83 7c 24 08 01    	cmpq   $0x1,0x8(%rsp)
  166865:	0f 84 e8 fd ff ff    	je     166653 <apeiron::engine::chart::x86::q8_0_rows2_avx2+0x7b3>
  16686b:	48 89 4c 24 28       	mov    %rcx,0x28(%rsp)
  166870:	c5 f9 6e c1          	vmovd  %ecx,%xmm0
  166874:	c4 e2 79 58 c0       	vpbroadcastd %xmm0,%xmm0
  166879:	c5 f9 7f 84 24 80 00 	vmovdqa %xmm0,0x80(%rsp)
  166880:	00 00 
  166882:	c5 f9 6e c0          	vmovd  %eax,%xmm0
  166886:	c4 e2 79 58 c0       	vpbroadcastd %xmm0,%xmm0
  16688b:	c5 f9 7f 44 24 70    	vmovdqa %xmm0,0x70(%rsp)
  166891:	48 8b 44 24 10       	mov    0x10(%rsp),%rax
  166896:	48 8d 58 20          	lea    0x20(%rax),%rbx
  16689a:	4c 8d 4e 24          	lea    0x24(%rsi),%r9
  16689e:	41 b8 02 00 00 00    	mov    $0x2,%r8d
  1668a4:	31 ff                	xor    %edi,%edi
  1668a6:	c5 f9 6f 1d 02 ea eb 	vmovdqa -0x1415fe(%rip),%xmm3        # 252b0 <GCC_except_table0+0xbc4>
  1668ad:	ff 
  1668ae:	c5 d9 ef e4          	vpxor  %xmm4,%xmm4,%xmm4
  1668b2:	c5 f9 6f 2d 46 eb eb 	vmovdqa -0x1414ba(%rip),%xmm5        # 25400 <GCC_except_table0+0xd14>
  1668b9:	ff 
  1668ba:	c5 f9 6f 35 9e f2 eb 	vmovdqa -0x140d62(%rip),%xmm6        # 25b60 <GCC_except_table0+0x1474>
  1668c1:	ff 
  1668c2:	c5 f9 6f 3d 16 e7 eb 	vmovdqa -0x1418ea(%rip),%xmm7        # 24fe0 <GCC_except_table0+0x8f4>
  1668c9:	ff 
  1668ca:	c5 79 6f 05 1e ef eb 	vmovdqa -0x1410e2(%rip),%xmm8        # 257f0 <GCC_except_table0+0x1104>
  1668d1:	ff 
  1668d2:	c4 41 31 76 c9       	vpcmpeqd %xmm9,%xmm9,%xmm9
  1668d7:	c5 79 6f 15 e1 e6 eb 	vmovdqa -0x14191f(%rip),%xmm10        # 24fc0 <GCC_except_table0+0x8d4>
  1668de:	ff 
  1668df:	c5 79 6f 1d 89 e9 eb 	vmovdqa -0x141677(%rip),%xmm11        # 25270 <GCC_except_table0+0xb84>
  1668e6:	ff 
  1668e7:	c5 f9 ef c0          	vpxor  %xmm0,%xmm0,%xmm0
  1668eb:	c5 fe 7f 44 24 50    	vmovdqu %ymm0,0x50(%rsp)
  1668f1:	45 31 ed             	xor    %r13d,%r13d
  1668f4:	45 31 d2             	xor    %r10d,%r10d
  1668f7:	31 ed                	xor    %ebp,%ebp
  1668f9:	45 31 ff             	xor    %r15d,%r15d
  1668fc:	e9 01 01 00 00       	jmp    166a02 <apeiron::engine::chart::x86::q8_0_rows2_avx2+0xb62>
  166901:	66 66 66 66 66 66 2e 	data16 data16 data16 data16 data16 cs nopw 0x0(%rax,%rax,1)
  166908:	0f 1f 84 00 00 00 00 
  16690f:	00 
  166910:	c4 63 79 16 64 24 1c 	vpextrd $0x1,%xmm12,0x1c(%rsp)
  166917:	01 
  166918:	c4 63 79 16 e6 02    	vpextrd $0x2,%xmm12,%esi
  16691e:	c5 79 7e e0          	vmovd  %xmm12,%eax
  166922:	c4 63 79 16 64 24 18 	vpextrd $0x3,%xmm12,0x18(%rsp)
  166929:	03 
  16692a:	c4 c1 7b 70 c6 e2    	vpshuflw $0xe2,%xmm14,%xmm0
  166930:	c4 e2 79 24 c0       	vpmovsxwq %xmm0,%xmm0
  166935:	c4 c1 7b 70 cd e2    	vpshuflw $0xe2,%xmm13,%xmm1
  16693b:	c4 e2 79 34 c9       	vpmovzxwq %xmm1,%xmm1
  166940:	c4 e2 f9 47 c1       	vpsllvq %xmm1,%xmm0,%xmm0
  166945:	c4 c1 7b 70 ce e7    	vpshuflw $0xe7,%xmm14,%xmm1
  16694b:	c4 e2 79 24 c9       	vpmovsxwq %xmm1,%xmm1
  166950:	c4 c1 7b 70 d5 e7    	vpshuflw $0xe7,%xmm13,%xmm2
  166956:	c4 e2 79 34 d2       	vpmovzxwq %xmm2,%xmm2
  16695b:	44 88 74 24 30       	mov    %r14b,0x30(%rsp)
  166960:	c4 c1 f9 7e c6       	vmovq  %xmm0,%r14
  166965:	c4 c3 f9 16 c3 01    	vpextrq $0x1,%xmm0,%r11
  16696b:	48 98                	cltq
  16696d:	48 63 f6             	movslq %esi,%rsi
  166970:	48 0f af c2          	imul   %rdx,%rax
  166974:	48 0f af f2          	imul   %rdx,%rsi
  166978:	49 f7 eb             	imul   %r11
  16697b:	49 89 d3             	mov    %rdx,%r11
  16697e:	49 89 c4             	mov    %rax,%r12
  166981:	48 89 f0             	mov    %rsi,%rax
  166984:	49 f7 ee             	imul   %r14
  166987:	49 89 d6             	mov    %rdx,%r14
  16698a:	48 89 c6             	mov    %rax,%rsi
  16698d:	4c 01 ee             	add    %r13,%rsi
  166990:	4d 11 d6             	adc    %r10,%r14
  166993:	c4 e2 f1 47 c2       	vpsllvq %xmm2,%xmm1,%xmm0
  166998:	49 01 ec             	add    %rbp,%r12
  16699b:	4d 11 fb             	adc    %r15,%r11
  16699e:	c4 e3 f9 16 c5 01    	vpextrq $0x1,%xmm0,%rbp
  1669a4:	c4 e1 f9 7e c2       	vmovq  %xmm0,%rdx
  1669a9:	4c 63 7c 24 1c       	movslq 0x1c(%rsp),%r15
  1669ae:	48 63 44 24 18       	movslq 0x18(%rsp),%rax
  1669b3:	4c 0f af f9          	imul   %rcx,%r15
  1669b7:	48 0f af c1          	imul   %rcx,%rax
  1669bb:	48 f7 ea             	imul   %rdx
  1669be:	49 89 c5             	mov    %rax,%r13
  1669c1:	49 89 d2             	mov    %rdx,%r10
  1669c4:	4c 89 f8             	mov    %r15,%rax
  1669c7:	48 f7 ed             	imul   %rbp
  1669ca:	48 89 c5             	mov    %rax,%rbp
  1669cd:	4c 01 e5             	add    %r12,%rbp
  1669d0:	49 89 d7             	mov    %rdx,%r15
  1669d3:	4d 11 df             	adc    %r11,%r15
  1669d6:	45 31 db             	xor    %r11d,%r11d
  1669d9:	49 01 f5             	add    %rsi,%r13
  1669dc:	4d 11 f2             	adc    %r14,%r10
  1669df:	44 0f b6 74 24 30    	movzbl 0x30(%rsp),%r14d
  1669e5:	45 88 f3             	mov    %r14b,%r11b
  1669e8:	44 09 df             	or     %r11d,%edi
  1669eb:	49 83 c0 02          	add    $0x2,%r8
  1669ef:	48 83 c3 40          	add    $0x40,%rbx
  1669f3:	49 83 c1 44          	add    $0x44,%r9
  1669f7:	4c 3b 44 24 08       	cmp    0x8(%rsp),%r8
  1669fc:	0f 87 bc 01 00 00    	ja     166bbe <apeiron::engine::chart::x86::q8_0_rows2_avx2+0xd1e>
  166a02:	c5 fe 6f 43 e0       	vmovdqu -0x20(%rbx),%ymm0
  166a07:	c5 7e 6f 23          	vmovdqu (%rbx),%ymm12
  166a0b:	c4 41 7e 6f 69 de    	vmovdqu -0x22(%r9),%ymm13
  166a11:	c4 41 7e 6f 31       	vmovdqu (%r9),%ymm14
  166a16:	48 8b 4c 24 38       	mov    0x38(%rsp),%rcx
  166a1b:	c4 41 7e 6f 7c 09 de 	vmovdqu -0x22(%r9,%rcx,1),%ymm15
  166a22:	c4 c2 7d 1c cd       	vpabsb %ymm13,%ymm1
  166a27:	c4 42 7d 08 ed       	vpsignb %ymm13,%ymm0,%ymm13
  166a2c:	c5 e8 57 d2          	vxorps %xmm2,%xmm2,%xmm2
  166a30:	c4 c2 75 50 d5       	{vex} vpdpbusd %ymm13,%ymm1,%ymm2
  166a35:	c4 c2 7d 1c ce       	vpabsb %ymm14,%ymm1
  166a3a:	c4 42 1d 08 ee       	vpsignb %ymm14,%ymm12,%ymm13
  166a3f:	c4 41 09 ef f6       	vpxor  %xmm14,%xmm14,%xmm14
  166a44:	c4 42 75 50 f5       	{vex} vpdpbusd %ymm13,%ymm1,%ymm14
  166a49:	c4 c2 6d 02 ce       	vphaddd %ymm14,%ymm2,%ymm1
  166a4e:	c4 c1 7e 6f 14 09    	vmovdqu (%r9,%rcx,1),%ymm2
  166a54:	c4 42 7d 1c ef       	vpabsb %ymm15,%ymm13
  166a59:	c4 c2 7d 08 c7       	vpsignb %ymm15,%ymm0,%ymm0
  166a5e:	c4 41 09 ef f6       	vpxor  %xmm14,%xmm14,%xmm14
  166a63:	c4 62 15 50 f0       	{vex} vpdpbusd %ymm0,%ymm13,%ymm14
  166a68:	c4 e2 7d 1c c2       	vpabsb %ymm2,%ymm0
  166a6d:	c4 e2 1d 08 d2       	vpsignb %ymm2,%ymm12,%ymm2
  166a72:	c4 41 19 ef e4       	vpxor  %xmm12,%xmm12,%xmm12
  166a77:	c4 62 7d 50 e2       	{vex} vpdpbusd %ymm2,%ymm0,%ymm12
  166a7c:	c4 c2 0d 02 c4       	vphaddd %ymm12,%ymm14,%ymm0
  166a81:	c4 e2 75 02 c0       	vphaddd %ymm0,%ymm1,%ymm0
  166a86:	c4 e3 7d 39 c1 01    	vextracti128 $0x1,%ymm0,%xmm1
  166a8c:	c5 71 fe e0          	vpaddd %xmm0,%xmm1,%xmm12
  166a90:	41 0f b7 41 dc       	movzwl -0x24(%r9),%eax
  166a95:	c5 f9 6e c0          	vmovd  %eax,%xmm0
  166a99:	c4 c1 79 c4 41 fe 01 	vpinsrw $0x1,-0x2(%r9),%xmm0,%xmm0
  166aa0:	c4 c1 79 c4 44 09 dc 	vpinsrw $0x2,-0x24(%r9,%rcx,1),%xmm0,%xmm0
  166aa7:	02 
  166aa8:	c4 c1 79 c4 44 09 fe 	vpinsrw $0x3,-0x2(%r9,%rcx,1),%xmm0,%xmm0
  166aaf:	03 
  166ab0:	c5 f1 71 d0 0a       	vpsrlw $0xa,%xmm0,%xmm1
  166ab5:	c5 f1 db cb          	vpand  %xmm3,%xmm1,%xmm1
  166ab9:	c5 f1 75 d4          	vpcmpeqw %xmm4,%xmm1,%xmm2
  166abd:	c5 71 fd ed          	vpaddw %xmm5,%xmm1,%xmm13
  166ac1:	c4 63 11 4c ee 20    	vpblendvb %xmm2,%xmm6,%xmm13,%xmm13
  166ac7:	c5 79 db f7          	vpand  %xmm7,%xmm0,%xmm14
  166acb:	c4 41 09 eb f8       	vpor   %xmm8,%xmm14,%xmm15
  166ad0:	c5 d9 65 c0          	vpcmpgtw %xmm0,%xmm4,%xmm0
  166ad4:	c4 c3 01 4c d6 20    	vpblendvb %xmm2,%xmm14,%xmm15,%xmm2
  166ada:	c5 59 f9 f2          	vpsubw %xmm2,%xmm4,%xmm14
  166ade:	c4 43 69 4c f6 00    	vpblendvb %xmm0,%xmm14,%xmm2,%xmm14
  166ae4:	c5 f1 75 c3          	vpcmpeqw %xmm3,%xmm1,%xmm0
  166ae8:	c4 e2 79 23 c0       	vpmovsxwd %xmm0,%xmm0
  166aed:	45 31 db             	xor    %r11d,%r11d
  166af0:	c4 e2 79 0e c0       	vtestps %xmm0,%xmm0
  166af5:	41 0f 95 c6          	setne  %r14b
  166af9:	48 8b 44 24 20       	mov    0x20(%rsp),%rax
  166afe:	c4 a1 7a 6f 44 c0 f0 	vmovdqu -0x10(%rax,%r8,8),%xmm0
  166b05:	4a 8b 54 c0 f0       	mov    -0x10(%rax,%r8,8),%rdx
  166b0a:	c4 e3 f9 16 c1 01    	vpextrq $0x1,%xmm0,%rcx
  166b10:	48 85 d2             	test   %rdx,%rdx
  166b13:	0f 8e f7 fd ff ff    	jle    166910 <apeiron::engine::chart::x86::q8_0_rows2_avx2+0xa70>
  166b19:	48 85 c9             	test   %rcx,%rcx
  166b1c:	0f 9f c0             	setg   %al
  166b1f:	c5 31 d4 f8          	vpaddq %xmm0,%xmm9,%xmm15
  166b23:	c5 81 db c8          	vpand  %xmm0,%xmm15,%xmm1
  166b27:	c4 e2 71 29 cc       	vpcmpeqq %xmm4,%xmm1,%xmm1
  166b2c:	c5 f9 50 f1          	vmovmskpd %xmm1,%esi
  166b30:	40 20 f0             	and    %sil,%al
  166b33:	40 d0 ee             	shr    $1,%sil
  166b36:	40 84 f0             	test   %sil,%al
  166b39:	0f 84 d1 fd ff ff    	je     166910 <apeiron::engine::chart::x86::q8_0_rows2_avx2+0xa70>
  166b3f:	c4 c2 79 33 cd       	vpmovzxwd %xmm13,%xmm1
  166b44:	c5 f1 fa 8c 24 80 00 	vpsubd 0x80(%rsp),%xmm1,%xmm1
  166b4b:	00 00 
  166b4d:	c4 c1 79 df c7       	vpandn %xmm15,%xmm0,%xmm0
  166b52:	c5 a9 db d0          	vpand  %xmm0,%xmm10,%xmm2
  166b56:	c4 e2 21 00 d2       	vpshufb %xmm2,%xmm11,%xmm2
  166b5b:	c5 f9 71 d0 04       	vpsrlw $0x4,%xmm0,%xmm0
  166b60:	c5 a9 db c0          	vpand  %xmm0,%xmm10,%xmm0
  166b64:	c4 e2 21 00 c0       	vpshufb %xmm0,%xmm11,%xmm0
  166b69:	c5 f9 fc c2          	vpaddb %xmm2,%xmm0,%xmm0
  166b6d:	c5 f9 f6 c4          	vpsadbw %xmm4,%xmm0,%xmm0
  166b71:	c4 e2 79 2b c0       	vpackusdw %xmm0,%xmm0,%xmm0
  166b76:	c5 f1 fe c0          	vpaddd %xmm0,%xmm1,%xmm0
  166b7a:	c4 e2 79 3b 4c 24 70 	vpminud 0x70(%rsp),%xmm0,%xmm1
  166b81:	c5 f9 ef c9          	vpxor  %xmm1,%xmm0,%xmm1
  166b85:	c4 e2 79 17 c9       	vptest %xmm1,%xmm1
  166b8a:	0f 85 80 fd ff ff    	jne    166910 <apeiron::engine::chart::x86::q8_0_rows2_avx2+0xa70>
  166b90:	c4 c2 7d 35 cc       	vpmovzxdq %xmm12,%ymm1
  166b95:	c4 c2 7d 24 d6       	vpmovsxwq %xmm14,%ymm2
  166b9a:	c4 e2 75 28 ca       	vpmuldq %ymm2,%ymm1,%ymm1
  166b9f:	c4 e2 7d 35 c0       	vpmovzxdq %xmm0,%ymm0
  166ba4:	c4 e2 f5 47 c0       	vpsllvq %ymm0,%ymm1,%ymm0
  166ba9:	c5 fe 6f 4c 24 50    	vmovdqu 0x50(%rsp),%ymm1
  166baf:	c5 fd d4 c9          	vpaddq %ymm1,%ymm0,%ymm1
  166bb3:	c5 fe 7f 4c 24 50    	vmovdqu %ymm1,0x50(%rsp)
  166bb9:	e9 27 fe ff ff       	jmp    1669e5 <apeiron::engine::chart::x86::q8_0_rows2_avx2+0xb45>
  166bbe:	49 b9 fe ff ff ff ff 	movabs $0x7fffffffffffffe,%r9
  166bc5:	ff ff 07 
  166bc8:	4c 23 4c 24 08       	and    0x8(%rsp),%r9
  166bcd:	48 89 e8             	mov    %rbp,%rax
  166bd0:	4d 89 fc             	mov    %r15,%r12
  166bd3:	4d 89 ee             	mov    %r13,%r14
  166bd6:	48 8b 4c 24 28       	mov    0x28(%rsp),%rcx
  166bdb:	4c 3b 4c 24 08       	cmp    0x8(%rsp),%r9
  166be0:	0f 82 a4 fa ff ff    	jb     16668a <apeiron::engine::chart::x86::q8_0_rows2_avx2+0x7ea>
  166be6:	48 89 c5             	mov    %rax,%rbp
  166be9:	66 85 ff             	test   %di,%di
  166bec:	0f 85 7d f9 ff ff    	jne    16656f <apeiron::engine::chart::x86::q8_0_rows2_avx2+0x6cf>
  166bf2:	c5 fe 6f 4c 24 50    	vmovdqu 0x50(%rsp),%ymm1
  166bf8:	c4 e3 f9 16 c8 01    	vpextrq $0x1,%xmm1,%rax
  166bfe:	48 89 c3             	mov    %rax,%rbx
  166c01:	48 c1 fb 3f          	sar    $0x3f,%rbx
  166c05:	c4 e3 7d 39 c8 01    	vextracti128 $0x1,%ymm1,%xmm0
  166c0b:	c4 e1 f9 7e c2       	vmovq  %xmm0,%rdx
  166c10:	49 89 d0             	mov    %rdx,%r8
  166c13:	49 c1 f8 3f          	sar    $0x3f,%r8
  166c17:	c4 c1 f9 7e c9       	vmovq  %xmm1,%r9
  166c1c:	4c 89 ce             	mov    %r9,%rsi
  166c1f:	48 c1 fe 3f          	sar    $0x3f,%rsi
  166c23:	c4 c3 f9 16 c3 01    	vpextrq $0x1,%xmm0,%r11
  166c29:	4c 89 df             	mov    %r11,%rdi
  166c2c:	48 c1 ff 3f          	sar    $0x3f,%rdi
  166c30:	4c 01 da             	add    %r11,%rdx
  166c33:	4c 11 c7             	adc    %r8,%rdi
  166c36:	4c 01 c8             	add    %r9,%rax
  166c39:	48 11 de             	adc    %rbx,%rsi
  166c3c:	48 0f a5 c6          	shld   %cl,%rax,%rsi
  166c40:	48 0f a5 d7          	shld   %cl,%rdx,%rdi
  166c44:	48 d3 e0             	shl    %cl,%rax
  166c47:	48 d3 e2             	shl    %cl,%rdx
  166c4a:	45 31 c0             	xor    %r8d,%r8d
  166c4d:	f6 c1 40             	test   $0x40,%cl
  166c50:	48 0f 45 fa          	cmovne %rdx,%rdi
  166c54:	48 0f 45 f0          	cmovne %rax,%rsi
  166c58:	49 0f 45 d0          	cmovne %r8,%rdx
  166c5c:	49 0f 45 c0          	cmovne %r8,%rax
  166c60:	48 01 e8             	add    %rbp,%rax
  166c63:	4c 11 e6             	adc    %r12,%rsi
  166c66:	4c 01 f2             	add    %r14,%rdx
  166c69:	4c 11 d7             	adc    %r10,%rdi
  166c6c:	48 8b 4c 24 48       	mov    0x48(%rsp),%rcx
  166c71:	48 89 51 20          	mov    %rdx,0x20(%rcx)
  166c75:	48 89 41 10          	mov    %rax,0x10(%rcx)
  166c79:	48 89 79 28          	mov    %rdi,0x28(%rcx)
  166c7d:	48 89 71 18          	mov    %rsi,0x18(%rcx)
  166c81:	b8 01 00 00 00       	mov    $0x1,%eax
  166c86:	48 8b 4c 24 48       	mov    0x48(%rsp),%rcx
  166c8b:	48 89 01             	mov    %rax,(%rcx)
  166c8e:	48 c7 41 08 00 00 00 	movq   $0x0,0x8(%rcx)
  166c95:	00 
  166c96:	48 81 c4 98 00 00 00 	add    $0x98,%rsp
  166c9d:	5b                   	pop    %rbx
  166c9e:	41 5c                	pop    %r12
  166ca0:	41 5d                	pop    %r13
  166ca2:	41 5e                	pop    %r14
  166ca4:	41 5f                	pop    %r15
  166ca6:	5d                   	pop    %rbp
  166ca7:	c5 f8 77             	vzeroupper
  166caa:	c3                   	ret
  166cab:	cc                   	int3
  166cac:	cc                   	int3
  166cad:	cc                   	int3
  166cae:	cc                   	int3
  166caf:	cc                   	int3

