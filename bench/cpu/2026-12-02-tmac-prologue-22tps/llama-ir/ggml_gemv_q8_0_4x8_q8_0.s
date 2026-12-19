
/home/ubuntu/llama-src/build/bin/libggml-cpu.so:     file format elf64-x86-64


Disassembly of section .init:

Disassembly of section .plt:

Disassembly of section .plt.got:

Disassembly of section .plt.sec:

Disassembly of section .text:

000000000002c820 <ggml_gemv_q8_0_4x8_q8_0>:
   2c820:	f3 0f 1e fa          	endbr64
   2c824:	41 57                	push   %r15
   2c826:	41 56                	push   %r14
   2c828:	41 55                	push   %r13
   2c82a:	89 f8                	mov    %edi,%eax
   2c82c:	41 54                	push   %r12
   2c82e:	55                   	push   %rbp
   2c82f:	53                   	push   %rbx
   2c830:	83 c7 1f             	add    $0x1f,%edi
   2c833:	8b 54 24 38          	mov    0x38(%rsp),%edx
   2c837:	85 c0                	test   %eax,%eax
   2c839:	4d 89 c4             	mov    %r8,%r12
   2c83c:	0f 49 f8             	cmovns %eax,%edi
   2c83f:	c1 ff 05             	sar    $0x5,%edi
   2c842:	44 8d 42 03          	lea    0x3(%rdx),%r8d
   2c846:	85 d2                	test   %edx,%edx
   2c848:	44 0f 49 c2          	cmovns %edx,%r8d
   2c84c:	41 c1 f8 02          	sar    $0x2,%r8d
   2c850:	83 fa 03             	cmp    $0x3,%edx
   2c853:	0f 8e d5 02 00 00    	jle    2cb2e <ggml_gemv_q8_0_4x8_q8_0+0x30e>
   2c859:	48 63 d7             	movslq %edi,%rdx
   2c85c:	4c 8d 89 88 00 00 00 	lea    0x88(%rcx),%r9
   2c863:	45 31 d2             	xor    %r10d,%r10d
   2c866:	4c 89 e3             	mov    %r12,%rbx
   2c869:	48 69 ea 88 00 00 00 	imul   $0x88,%rdx,%rbp
   2c870:	45 89 c5             	mov    %r8d,%r13d
   2c873:	41 89 c4             	mov    %eax,%r12d
   2c876:	4d 89 c8             	mov    %r9,%r8
   2c879:	48 89 f0             	mov    %rsi,%rax
   2c87c:	45 89 d1             	mov    %r10d,%r9d
   2c87f:	49 89 da             	mov    %rbx,%r10
   2c882:	41 83 fc 1f          	cmp    $0x1f,%r12d
   2c886:	0f 8e ad 02 00 00    	jle    2cb39 <ggml_gemv_q8_0_4x8_q8_0+0x319>
   2c88c:	49 8d 72 02          	lea    0x2(%r10),%rsi
   2c890:	31 c9                	xor    %ecx,%ecx
   2c892:	4d 89 c7             	mov    %r8,%r15
   2c895:	c5 e8 57 d2          	vxorps %xmm2,%xmm2,%xmm2
   2c899:	48 89 f3             	mov    %rsi,%rbx
   2c89c:	44 89 4c 24 cc       	mov    %r9d,-0x34(%rsp)
   2c8a1:	89 ce                	mov    %ecx,%esi
   2c8a3:	48 89 44 24 d0       	mov    %rax,-0x30(%rsp)
   2c8a8:	4c 89 44 24 d8       	mov    %r8,-0x28(%rsp)
   2c8ad:	48 89 6c 24 e0       	mov    %rbp,-0x20(%rsp)
   2c8b2:	44 89 64 24 f0       	mov    %r12d,-0x10(%rsp)
   2c8b7:	48 89 d9             	mov    %rbx,%rcx
   2c8ba:	4c 89 54 24 e8       	mov    %r10,-0x18(%rsp)
   2c8bf:	89 7c 24 c8          	mov    %edi,-0x38(%rsp)
   2c8c3:	44 89 6c 24 f4       	mov    %r13d,-0xc(%rsp)
   2c8c8:	89 74 24 bc          	mov    %esi,-0x44(%rsp)
   2c8cc:	48 89 4c 24 c0       	mov    %rcx,-0x40(%rsp)
   2c8d1:	48 8b 1d f0 35 0d 00 	mov    0xd35f0(%rip),%rbx        # ffec8 <ggml_table_f32_f16@@Base-0x1798>
   2c8d8:	0f b7 41 fe          	movzwl -0x2(%rcx),%eax
   2c8dc:	41 0f b7 97 78 ff ff 	movzwl -0x88(%r15),%edx
   2c8e3:	ff 
   2c8e4:	45 0f b7 87 7c ff ff 	movzwl -0x84(%r15),%r8d
   2c8eb:	ff 
   2c8ec:	41 0f b7 bf 7e ff ff 	movzwl -0x82(%r15),%edi
   2c8f3:	ff 
   2c8f4:	c4 e2 79 18 24 83    	vbroadcastss (%rbx,%rax,4),%xmm4
   2c8fa:	41 0f b7 87 7a ff ff 	movzwl -0x86(%r15),%eax
   2c901:	ff 
   2c902:	c5 fa 10 1c 93       	vmovss (%rbx,%rdx,4),%xmm3
   2c907:	c4 a1 7a 10 04 83    	vmovss (%rbx,%r8,4),%xmm0
   2c90d:	48 89 ca             	mov    %rcx,%rdx
   2c910:	c4 e3 79 21 04 bb 10 	vinsertps $0x10,(%rbx,%rdi,4),%xmm0,%xmm0
   2c917:	c4 e3 61 21 1c 83 10 	vinsertps $0x10,(%rbx,%rax,4),%xmm3,%xmm3
   2c91e:	49 8d 47 80          	lea    -0x80(%r15),%rax
   2c922:	c5 e0 16 d8          	vmovlhps %xmm0,%xmm3,%xmm3
   2c926:	44 0f be 02          	movsbl (%rdx),%r8d
   2c92a:	44 0f be 72 01       	movsbl 0x1(%rdx),%r14d
   2c92f:	0f be 08             	movsbl (%rax),%ecx
   2c932:	0f be 70 01          	movsbl 0x1(%rax),%esi
   2c936:	44 0f be 6a 02       	movsbl 0x2(%rdx),%r13d
   2c93b:	44 0f be 62 03       	movsbl 0x3(%rdx),%r12d
   2c940:	0f be 6a 04          	movsbl 0x4(%rdx),%ebp
   2c944:	0f be 5a 05          	movsbl 0x5(%rdx),%ebx
   2c948:	44 0f be 5a 06       	movsbl 0x6(%rdx),%r11d
   2c94d:	0f be 78 06          	movsbl 0x6(%rax),%edi
   2c951:	41 0f af c8          	imul   %r8d,%ecx
   2c955:	44 0f be 48 10       	movsbl 0x10(%rax),%r9d
   2c95a:	44 0f be 52 07       	movsbl 0x7(%rdx),%r10d
   2c95f:	41 0f af f6          	imul   %r14d,%esi
   2c963:	41 0f af fb          	imul   %r11d,%edi
   2c967:	01 f1                	add    %esi,%ecx
   2c969:	0f be 70 02          	movsbl 0x2(%rax),%esi
   2c96d:	45 0f af c8          	imul   %r8d,%r9d
   2c971:	41 0f af f5          	imul   %r13d,%esi
   2c975:	01 ce                	add    %ecx,%esi
   2c977:	0f be 48 03          	movsbl 0x3(%rax),%ecx
   2c97b:	41 0f af cc          	imul   %r12d,%ecx
   2c97f:	01 f1                	add    %esi,%ecx
   2c981:	0f be 70 04          	movsbl 0x4(%rax),%esi
   2c985:	0f af f5             	imul   %ebp,%esi
   2c988:	01 ce                	add    %ecx,%esi
   2c98a:	0f be 48 05          	movsbl 0x5(%rax),%ecx
   2c98e:	0f af cb             	imul   %ebx,%ecx
   2c991:	01 f1                	add    %esi,%ecx
   2c993:	0f be 70 09          	movsbl 0x9(%rax),%esi
   2c997:	01 cf                	add    %ecx,%edi
   2c999:	0f be 48 08          	movsbl 0x8(%rax),%ecx
   2c99d:	41 0f af f6          	imul   %r14d,%esi
   2c9a1:	41 0f af c8          	imul   %r8d,%ecx
   2c9a5:	01 f1                	add    %esi,%ecx
   2c9a7:	0f be 70 0a          	movsbl 0xa(%rax),%esi
   2c9ab:	41 0f af f5          	imul   %r13d,%esi
   2c9af:	01 ce                	add    %ecx,%esi
   2c9b1:	0f be 48 0b          	movsbl 0xb(%rax),%ecx
   2c9b5:	41 0f af cc          	imul   %r12d,%ecx
   2c9b9:	01 f1                	add    %esi,%ecx
   2c9bb:	0f be 70 0c          	movsbl 0xc(%rax),%esi
   2c9bf:	0f af f5             	imul   %ebp,%esi
   2c9c2:	01 ce                	add    %ecx,%esi
   2c9c4:	0f be 48 0d          	movsbl 0xd(%rax),%ecx
   2c9c8:	0f af cb             	imul   %ebx,%ecx
   2c9cb:	01 f1                	add    %esi,%ecx
   2c9cd:	0f be 70 0e          	movsbl 0xe(%rax),%esi
   2c9d1:	41 0f af f3          	imul   %r11d,%esi
   2c9d5:	01 ce                	add    %ecx,%esi
   2c9d7:	0f be 48 11          	movsbl 0x11(%rax),%ecx
   2c9db:	41 0f af ce          	imul   %r14d,%ecx
   2c9df:	41 01 c9             	add    %ecx,%r9d
   2c9e2:	0f be 48 12          	movsbl 0x12(%rax),%ecx
   2c9e6:	41 0f af cd          	imul   %r13d,%ecx
   2c9ea:	44 01 c9             	add    %r9d,%ecx
   2c9ed:	44 0f be 48 13       	movsbl 0x13(%rax),%r9d
   2c9f2:	45 0f af cc          	imul   %r12d,%r9d
   2c9f6:	41 01 c9             	add    %ecx,%r9d
   2c9f9:	0f be 48 14          	movsbl 0x14(%rax),%ecx
   2c9fd:	48 83 c0 20          	add    $0x20,%rax
   2ca01:	48 83 c2 08          	add    $0x8,%rdx
   2ca05:	0f af cd             	imul   %ebp,%ecx
   2ca08:	44 01 c9             	add    %r9d,%ecx
   2ca0b:	44 0f be 48 f5       	movsbl -0xb(%rax),%r9d
   2ca10:	44 0f af cb          	imul   %ebx,%r9d
   2ca14:	41 01 c9             	add    %ecx,%r9d
   2ca17:	0f be 48 f6          	movsbl -0xa(%rax),%ecx
   2ca1b:	41 0f af cb          	imul   %r11d,%ecx
   2ca1f:	44 01 c9             	add    %r9d,%ecx
   2ca22:	44 0f be 48 f8       	movsbl -0x8(%rax),%r9d
   2ca27:	45 0f af c8          	imul   %r8d,%r9d
   2ca2b:	44 0f be 40 f9       	movsbl -0x7(%rax),%r8d
   2ca30:	45 0f af c6          	imul   %r14d,%r8d
   2ca34:	45 01 c8             	add    %r9d,%r8d
   2ca37:	44 0f be 48 fa       	movsbl -0x6(%rax),%r9d
   2ca3c:	45 0f af cd          	imul   %r13d,%r9d
   2ca40:	45 01 c1             	add    %r8d,%r9d
   2ca43:	44 0f be 40 fb       	movsbl -0x5(%rax),%r8d
   2ca48:	45 0f af c4          	imul   %r12d,%r8d
   2ca4c:	45 01 c8             	add    %r9d,%r8d
   2ca4f:	44 0f be 48 fc       	movsbl -0x4(%rax),%r9d
   2ca54:	44 0f af cd          	imul   %ebp,%r9d
   2ca58:	45 01 c1             	add    %r8d,%r9d
   2ca5b:	44 0f be 40 fd       	movsbl -0x3(%rax),%r8d
   2ca60:	44 0f af c3          	imul   %ebx,%r8d
   2ca64:	45 01 c8             	add    %r9d,%r8d
   2ca67:	44 0f be 48 fe       	movsbl -0x2(%rax),%r9d
   2ca6c:	45 0f af cb          	imul   %r11d,%r9d
   2ca70:	45 01 c1             	add    %r8d,%r9d
   2ca73:	44 0f be 40 e7       	movsbl -0x19(%rax),%r8d
   2ca78:	45 0f af c2          	imul   %r10d,%r8d
   2ca7c:	41 8d 1c 38          	lea    (%r8,%rdi,1),%ebx
   2ca80:	0f be 78 ef          	movsbl -0x11(%rax),%edi
   2ca84:	c5 f9 6e c3          	vmovd  %ebx,%xmm0
   2ca88:	41 0f af fa          	imul   %r10d,%edi
   2ca8c:	01 f7                	add    %esi,%edi
   2ca8e:	0f be 70 f7          	movsbl -0x9(%rax),%esi
   2ca92:	c4 e3 79 22 c7 01    	vpinsrd $0x1,%edi,%xmm0,%xmm0
   2ca98:	41 0f af f2          	imul   %r10d,%esi
   2ca9c:	01 ce                	add    %ecx,%esi
   2ca9e:	0f be 48 ff          	movsbl -0x1(%rax),%ecx
   2caa2:	c5 f9 6e ee          	vmovd  %esi,%xmm5
   2caa6:	41 0f af ca          	imul   %r10d,%ecx
   2caaa:	44 01 c9             	add    %r9d,%ecx
   2caad:	c4 e3 51 22 c9 01    	vpinsrd $0x1,%ecx,%xmm5,%xmm1
   2cab3:	c5 f9 6c c1          	vpunpcklqdq %xmm1,%xmm0,%xmm0
   2cab7:	c5 f8 5b c0          	vcvtdq2ps %xmm0,%xmm0
   2cabb:	c5 f8 59 c3          	vmulps %xmm3,%xmm0,%xmm0
   2cabf:	c5 f8 59 c4          	vmulps %xmm4,%xmm0,%xmm0
   2cac3:	c5 e8 58 d0          	vaddps %xmm0,%xmm2,%xmm2
   2cac7:	4c 39 f8             	cmp    %r15,%rax
   2caca:	0f 85 56 fe ff ff    	jne    2c926 <ggml_gemv_q8_0_4x8_q8_0+0x106>
   2cad0:	8b 74 24 bc          	mov    -0x44(%rsp),%esi
   2cad4:	48 8b 4c 24 c0       	mov    -0x40(%rsp),%rcx
   2cad9:	49 81 c7 88 00 00 00 	add    $0x88,%r15
   2cae0:	ff c6                	inc    %esi
   2cae2:	48 83 c1 22          	add    $0x22,%rcx
   2cae6:	39 74 24 c8          	cmp    %esi,-0x38(%rsp)
   2caea:	0f 8f d8 fd ff ff    	jg     2c8c8 <ggml_gemv_q8_0_4x8_q8_0+0xa8>
   2caf0:	44 8b 4c 24 cc       	mov    -0x34(%rsp),%r9d
   2caf5:	48 8b 44 24 d0       	mov    -0x30(%rsp),%rax
   2cafa:	4c 8b 44 24 d8       	mov    -0x28(%rsp),%r8
   2caff:	48 8b 6c 24 e0       	mov    -0x20(%rsp),%rbp
   2cb04:	44 8b 64 24 f0       	mov    -0x10(%rsp),%r12d
   2cb09:	4c 8b 54 24 e8       	mov    -0x18(%rsp),%r10
   2cb0e:	8b 7c 24 c8          	mov    -0x38(%rsp),%edi
   2cb12:	44 8b 6c 24 f4       	mov    -0xc(%rsp),%r13d
   2cb17:	41 ff c1             	inc    %r9d
   2cb1a:	c5 f8 11 10          	vmovups %xmm2,(%rax)
   2cb1e:	49 01 e8             	add    %rbp,%r8
   2cb21:	48 83 c0 10          	add    $0x10,%rax
   2cb25:	45 39 e9             	cmp    %r13d,%r9d
   2cb28:	0f 8c 54 fd ff ff    	jl     2c882 <ggml_gemv_q8_0_4x8_q8_0+0x62>
   2cb2e:	5b                   	pop    %rbx
   2cb2f:	5d                   	pop    %rbp
   2cb30:	41 5c                	pop    %r12
   2cb32:	41 5d                	pop    %r13
   2cb34:	41 5e                	pop    %r14
   2cb36:	41 5f                	pop    %r15
   2cb38:	c3                   	ret
   2cb39:	c5 e8 57 d2          	vxorps %xmm2,%xmm2,%xmm2
   2cb3d:	eb d8                	jmp    2cb17 <ggml_gemv_q8_0_4x8_q8_0+0x2f7>

Disassembly of section .fini:
