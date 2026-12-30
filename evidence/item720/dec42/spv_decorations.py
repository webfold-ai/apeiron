#!/usr/bin/env python3
"""item 720 (the Decoration-42 round): the SPIR-V read of the attention module — every OpDecorate
and OpMemberDecorate listed by number and name, the counts of Decoration 42 (NoContraction) and 18
(Invariant), and the head's module compared word for word with the control's (Decoration 18): the
differing words, each with the instruction it belongs to. No external disassembler: the module is
walked as words (the header's five, then `word count << 16 | opcode`). The decoration numbers are
the SPIR-V 1.3 specification's (3.32.6 Decorations), the ones the Kb builder emits under its
`DEC_*` constants. Usage: spv_decorations.py <head.spv> <control.spv>"""
import hashlib
import struct
import sys

NAMES = {1: "SpecId", 2: "Block", 3: "BufferBlock", 4: "RowMajor", 5: "ColMajor", 6: "ArrayStride",
         7: "MatrixStride", 8: "GLSLShared", 9: "GLSLPacked", 10: "CPacked", 11: "BuiltIn",
         13: "NoPerspective", 14: "Flat", 16: "Centroid", 17: "Sample", 18: "Invariant",
         19: "Restrict", 20: "Aliased", 21: "NonWritable", 22: "NonReadable", 23: "Uniform",
         30: "Location", 31: "Component", 32: "Index", 33: "Binding", 34: "DescriptorSet",
         35: "Offset", 42: "NoContraction", 43: "Patch", 44: "FPRoundingMode", 45: "FPFastMathMode"}
OP_DECORATE, OP_MEMBER_DECORATE = 71, 72


def words(path):
    b = open(path, "rb").read()
    assert len(b) % 4 == 0
    return list(struct.unpack("<%dI" % (len(b) // 4), b)), hashlib.sha256(b).hexdigest()


def read(ws, label):
    assert ws[0] == 0x07230203, "not a SPIR-V module"
    print(f"{label}: {len(ws)} words, version word {ws[1]:#06x} (SPIR-V 1.{ws[1] >> 16}), "
          f"generator {ws[2]:#x}, id bound {ws[3]}")
    i, decs = 5, []
    while i < len(ws):
        wc, op = ws[i] >> 16, ws[i] & 0xFFFF
        assert wc >= 1, f"zero word count at {i}"
        if op == OP_DECORATE:          # target, decoration, literals
            decs.append((i, str(ws[i + 1]), ws[i + 2], ws[i + 3:i + wc]))
        elif op == OP_MEMBER_DECORATE:  # struct, member, decoration, literals
            decs.append((i, f"{ws[i + 1]}.member{ws[i + 2]}", ws[i + 3], ws[i + 4:i + wc]))
        i += wc
    assert i == len(ws), "instruction stream misaligned"
    for at, target, d, lits in decs:
        kind = "OpMemberDecorate" if ".member" in target else "OpDecorate"
        print(f"  [{at:>6}] {kind:<16} %{target:<10} {d:>2} {NAMES.get(d, '?'):<14} "
              f"{' '.join(str(x) for x in lits)}")
    n42 = sum(1 for _, _, d, _ in decs if d == 42)
    n18 = sum(1 for _, _, d, _ in decs if d == 18)
    print(f"  Decoration 42 NoContraction: {n42}; Decoration 18 Invariant: {n18}; "
          f"OpDecorate + OpMemberDecorate: {len(decs)}")
    return n42, n18


a, sha_a = words(sys.argv[1])
b, sha_b = words(sys.argv[2])
print(f"the head's module (Decoration 42): {sys.argv[1]} sha256 {sha_a}")
n42a, n18a = read(a, "head")
print(f"the control's module (Decoration 18): {sys.argv[2]} sha256 {sha_b}")
n42b, n18b = read(b, "control")
assert len(a) == len(b), "the two modules differ in length"
diff = [i for i in range(len(a)) if a[i] != b[i]]
print(f"word for word: {len(diff)} of {len(a)} words differ")
# the instruction each differing word belongs to
i, owner = 5, {}
while i < len(a):
    wc = a[i] >> 16
    for j in range(i, i + wc):
        owner[j] = (i, a[i] & 0xFFFF, j - i)
    i += wc
for d in diff:
    at, op, k = owner[d]
    print(f"  [{d:>6}] control {b[d]:>3} -> head {a[d]:>3}: word {k} of the instruction at [{at}] "
          f"(opcode {op} {'OpDecorate' if op == OP_DECORATE else '?'})")
ok = all(owner[d][1] == OP_DECORATE and owner[d][2] == 2 and b[d] == 18 and a[d] == 42 for d in diff)
print("every differing word is the decoration operand of an OpDecorate, 18 -> 42: "
      + ("yes" if ok else "NO"))
# ATTN_SITES: the attention kernel's own decorated float results (the score dot's f64 product and
# sum, the scale product, the exp input's f64 difference, the z sum's add, the f32 output's
# product and sum) - the words the builder's decoration dial writes. EXP_SITES: the pinned exp's
# 22 decorated operations (12 products, 8 sums, 2 differences), written by `no_contract` with the
# constant 42 whatever the dial is. So the 42 module carries 29 and the 18 module 22 of 42 and 7
# of 18: the relative truth, the exp's sites unchanged.
ATTN_SITES, EXP_SITES = 7, 22
assert ok and len(diff) == ATTN_SITES
assert (n42a, n18a) == (ATTN_SITES + EXP_SITES, 0), (n42a, n18a)
assert (n42b, n18b) == (EXP_SITES, ATTN_SITES), (n42b, n18b)
print(f"VERDICT: the head's module carries NoContraction as Decoration 42 on {n42a} results "
      f"({ATTN_SITES} of the attention kernel, {EXP_SITES} of the pinned exp) and Invariant (18) "
      f"on none; the control's carries 18 on the attention kernel's {n18b} and 42 on the pinned "
      f"exp's {n42b}; no other word differs")
