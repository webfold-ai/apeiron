// item 719 (+ item 724): the llama.cpp-side oracle for the IQ as-stored carriers.
//
// Scores llama.cpp's OWN dequantize_row_iq2_xxs / iq2_xs / iq2_s / iq1_s / iq3_xxs / iq3_s /
// iq1_m (dlopen'd from the
// libggml-base.so built at af6528e6df5d798f7f1363ec1141699be0f638e2) over every block of one ggml
// type in a GGUF file, and prints the order-independent aggregates the Rust tests pin
// (`format::quant::tests::iq2_xxs_real_blocks_agree_with_llama_cpp` and siblings):
//
//   blocks, nan count, max |w|, Σ bits, ⊕ bits, Σ bits·0x9E3779B97F4A7C15   (wrapping u64 over the
//   f32 bit patterns)
//
// so the two implementations compare EXACTLY across compilers and machines (the Rust tests
// `format::quant::tests::iq2_iq1_blocks_agree_with_llama_cpp` and
// `iq3_iq1m_blocks_agree_with_llama_cpp`). The file is mmap'd and
// the tensors are read at their directory offsets; nothing is copied. The GGUF directory is parsed
// here (v3 only, little-endian), far enough to reach the tensor table.
//
//   item719-llama-oracle <libggml-base.so> <file.gguf> <type-id> [--stream] [--only <name>]
//
// With `--stream`, the input is a raw concatenation of blocks of that type instead of a GGUF (the
// synthetic exhaustive fixture), and every block is scored. With `--only <name>` (a GGUF input),
// only the tensors whose directory name is exactly <name> are scored, so one tensor's aggregates
// can be pinned against this oracle (item 745: the dense chain's embedding / LM head). Without
// it every tensor of the type is scored, exactly as before.
//
// Provenance: the library is the box's own build of the pinned commit; `git -C ~/llama.cpp log -1`
// is read by the caller and recorded beside the output.
#define _GNU_SOURCE
#include <dlfcn.h>
#include <fcntl.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>

static uint64_t rd64(const unsigned char *p) { uint64_t v; memcpy(&v, p, 8); return v; }
static uint32_t rd32(const unsigned char *p) { uint32_t v; memcpy(&v, p, 4); return v; }
typedef void (*dequant_fn)(const void *, float *, int64_t);

static const struct { uint32_t id; const char *name; const char *sym; int qk; int bb; } TYPES[] = {
    // item 726 / item 728: block_q5_K at af6528e (ggml-common.h) = f16 d, f16 dmin, scales[12], qh[32], qs[128] = 176 B
    {13, "Q5_K", "dequantize_row_q5_K", 256, 176},
    {16, "IQ2_XXS", "dequantize_row_iq2_xxs", 256, 66},
    {17, "IQ2_XS", "dequantize_row_iq2_xs", 256, 74},
    {22, "IQ2_S", "dequantize_row_iq2_s", 256, 82},
    {19, "IQ1_S", "dequantize_row_iq1_s", 256, 50},
    // item 724: ggml.h at af6528e — IQ3_XXS 18, IQ3_S 21, IQ1_M 29 (24..28 are I8..F64);
    // block bytes from ggml-common.h: 2 + 96, 2 + 64 + 8 + 32 + 4, 32 + 16 + 8
    {18, "IQ3_XXS", "dequantize_row_iq3_xxs", 256, 98},
    {21, "IQ3_S", "dequantize_row_iq3_s", 256, 110},
    {29, "IQ1_M", "dequantize_row_iq1_m", 256, 56},
    {20, "IQ4_NL", "dequantize_row_iq4_nl", 32, 18},
    {23, "IQ4_XS", "dequantize_row_iq4_xs", 256, 136},
    // item 727: the as-stored Q8_0 carrier's oracle (the f16 scale times the 32 int8 codes)
    {8, "Q8_0", "dequantize_row_q8_0", 32, 34},
};

int main(int argc, char **argv) {
    if (argc < 4) { fprintf(stderr, "usage: %s <libggml-base.so> <file> <type-id> [--stream] [--only <name>]\n", argv[0]); return 2; }
    int stream = 0;
    const char *only = NULL;
    for (int i = 4; i < argc; i++) {
        if (strcmp(argv[i], "--stream") == 0) stream = 1;
        else if (strcmp(argv[i], "--only") == 0 && i + 1 < argc) only = argv[++i];
        else { fprintf(stderr, "bad argument %s\n", argv[i]); return 2; }
    }
    if (only && stream) { fprintf(stderr, "--only reads a GGUF directory; it cannot combine with --stream\n"); return 2; }
    uint32_t want = (uint32_t)strtoul(argv[3], NULL, 10);
    const char *sym = NULL; int qk = 0, bb = 0;
    for (size_t i = 0; i < sizeof(TYPES) / sizeof(TYPES[0]); i++)
        if (TYPES[i].id == want) { sym = TYPES[i].sym; qk = TYPES[i].qk; bb = TYPES[i].bb; }
    if (!sym) { fprintf(stderr, "type %u not in the oracle's table\n", want); return 2; }

    void *lib = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
    if (!lib) { fprintf(stderr, "dlopen %s: %s\n", argv[1], dlerror()); return 2; }
    dequant_fn deq = (dequant_fn)dlsym(lib, sym);
    if (!deq) { fprintf(stderr, "dlsym %s: %s\n", sym, dlerror()); return 2; }

    int fd = open(argv[2], O_RDONLY);
    if (fd < 0) { perror("open"); return 2; }
    struct stat st; fstat(fd, &st);
    size_t len = (size_t)st.st_size;
    unsigned char *base = mmap(NULL, len, PROT_READ, MAP_PRIVATE, fd, 0);
    if (base == MAP_FAILED) { perror("mmap"); return 2; }

    uint64_t sum = 0, xors = 0, mix = 0, blocks = 0, nan = 0, tensors = 0, elems = 0;
    float maxabs = 0.0f;
    float *y = malloc(sizeof(float) * (size_t)qk);

    if (stream) {
        if (len % (size_t)bb) { fprintf(stderr, "stream of %zu bytes is not whole %d-byte blocks\n", len, bb); return 2; }
        blocks = len / (size_t)bb;
        for (uint64_t b = 0; b < blocks; b++) {
            deq(base + b * (size_t)bb, y, qk);
            for (int i = 0; i < qk; i++) {
                uint64_t bits; memcpy(&bits, &y[i], 4); bits &= 0xffffffffull;
                sum += bits; xors ^= bits; mix += bits * 0x9E3779B97F4A7C15ull;
                if (isnan(y[i])) nan++;
                float a = fabsf(y[i]); if (a > maxabs) maxabs = a;
            }
        }
        elems = blocks * (uint64_t)qk;
    } else {
        if (len < 12 || memcmp(base, "GGUF", 4)) { fprintf(stderr, "not a GGUF\n"); return 2; }
        uint32_t ver = rd32(base + 4);
        if (ver != 3 && ver != 2) { fprintf(stderr, "GGUF v%u not supported\n", ver); return 2; }
        size_t o = 8; // magic (4) + version (4)
        // GGUF v3 header: magic, version, tensor_count (u64), metadata_kv_count (u64), in that order.
        uint64_t nt = rd64(base + o); o += 8;
        uint64_t nkv = rd64(base + o); o += 8;
        if (ver == 2) { fprintf(stderr, "GGUF v2 directory parsing not wired\n"); return 2; }
        // metadata: string key, u32 type, value
        for (uint64_t i = 0; i < nkv; i++) {
            uint64_t kl = rd64(base + o); o += 8 + kl;
            uint32_t t = rd32(base + o); o += 4;
            static const size_t SZ[13] = {1,1,2,2,4,4,4,1,0,0,8,8,8};
            if (t <= 7) o += SZ[t];
            else if (t == 8) o += 8 + rd64(base + o);
            else if (t == 9) { uint32_t et = rd32(base + o); o += 4; uint64_t n = rd64(base + o); o += 8;
                for (uint64_t j = 0; j < n; j++) {
                    if (et == 8) o += 8 + rd64(base + o); else if (et <= 7) o += SZ[et]; else if (et >= 10 && et <= 12) o += 8; else { fprintf(stderr, "bad array elem type %u\n", et); return 2; }
                } }
            else if (t == 10 || t == 11 || t == 12) o += 8;
            else { fprintf(stderr, "bad kv type %u\n", t); return 2; }
        }
        // tensor infos: name, u32 n_dims, u64 dims[n], u32 type, u64 offset. The data start is
        // known only after the LAST info, so the table is read twice: once to collect, once (after
        // the padding) to score.
        const uint64_t align = 32; // the file's general.alignment (its directory says 32)
        typedef struct { uint32_t ty; uint64_t nel; uint64_t off; const char *name; uint64_t nlen; } tinfo;
        tinfo *infos = calloc((size_t)nt + 1, sizeof(tinfo));
        for (uint64_t i = 0; i < nt; i++) {
            uint64_t nl = rd64(base + o); const char *nm = (const char *)(base + o + 8); o += 8 + nl;
            uint32_t nd = rd32(base + o); o += 4;
            uint64_t nel = 1; for (uint32_t d = 0; d < nd; d++) { nel *= rd64(base + o); o += 8; }
            uint32_t ty = rd32(base + o); o += 4;
            uint64_t off = rd64(base + o); o += 8;
            infos[i].ty = ty; infos[i].nel = nel; infos[i].off = off;
            infos[i].name = nm; infos[i].nlen = nl;
        }
        size_t pad = ((size_t)align - o % (size_t)align) % (size_t)align;
        size_t data_start = o + pad;
        for (uint64_t i = 0; i < nt; i++) {
            uint32_t ty = infos[i].ty; uint64_t nel = infos[i].nel, off = infos[i].off;
            if (only && (strlen(only) != infos[i].nlen || memcmp(infos[i].name, only, infos[i].nlen))) continue;
            if (ty == want) {
                uint64_t nb = nel / (uint64_t)qk;
                if (nb * (uint64_t)qk != nel) { fprintf(stderr, "tensor %llu not whole blocks\n", (unsigned long long)i); return 2; }
                const unsigned char *p = base + data_start + off;
                for (uint64_t b = 0; b < nb; b++) {
                    deq(p + b * (size_t)bb, y, qk);
                    for (int k = 0; k < qk; k++) {
                        uint64_t bits; memcpy(&bits, &y[k], 4); bits &= 0xffffffffull;
                        sum += bits; xors ^= bits; mix += bits * 0x9E3779B97F4A7C15ull;
                        if (isnan(y[k])) nan++;
                        float a = fabsf(y[k]); if (a > maxabs) maxabs = a;
                    }
                }
                blocks += nb; tensors++; elems += nel;
            }
        }
        free(infos);
    }
    printf("type %u %s tensors %llu blocks %llu elems %llu nan %llu maxabs %.9g sum 0x%016llx xor 0x%016llx mix 0x%016llx\n",
           want, sym, (unsigned long long)tensors, (unsigned long long)blocks, (unsigned long long)elems,
           (unsigned long long)nan, (double)maxabs,
           (unsigned long long)sum, (unsigned long long)xors, (unsigned long long)mix);
    if (only) printf("filter: only tensor %s\n", only);
    return 0;
}
