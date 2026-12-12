/* Differential gate. Scalar reference is this file plus src/scalar/kernels.c,
 * both built with -fno-tree-vectorize -ffp-contract=off.
 *
 * Exit gate: every backend matches the scalar reference on exactly
 * representable f32 inputs for every n in 0..4096, NaN in any tail lane
 * propagates, and int8 dot at n = 1e6 matches the int64 scalar (low 32 bits)
 * with no signed overflow.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <math.h>
#include "vek.h"

#if defined(__x86_64__) || defined(_M_X64)
#  if defined(_MSC_VER)
#    include <intrin.h>
#  else
#    include <cpuid.h>
#  endif
#endif

static int checks;
static int failures;

static void fail(const char *msg)
{
    if (failures < 24)
        fprintf(stderr, "FAIL %s\n", msg);
    failures++;
}

static void fail_f(const char *what, const char *backend, size_t n, float got, float exp)
{
    if (failures < 24)
        fprintf(stderr, "FAIL %s/%s n=%zu got=%a exp=%a\n", what, backend, n, got, exp);
    failures++;
}

static float ref_dot(const float *a, const float *b, size_t n)
{
    float s = 0.0f;
    for (size_t i = 0; i < n; i++)
        s += a[i] * b[i];
    return s;
}

static float ref_l2(const float *a, const float *b, size_t n)
{
    float s = 0.0f;
    for (size_t i = 0; i < n; i++) {
        float d = a[i] - b[i];
        s += d * d;
    }
    return s;
}

typedef float (*f32_fn)(const float *, const float *, size_t);
typedef int32_t (*i8_fn)(const int8_t *, const int8_t *, size_t);
typedef float (*cos_u8_fn)(const uint8_t *, const uint8_t *, size_t);
typedef float (*cos_i8_fn)(const int8_t *, const int8_t *, size_t);
typedef int32_t (*b1_fn)(const uint64_t *, const uint64_t *, size_t);

static void fill_exact(float *a, float *b, size_t n)
{
    for (size_t i = 0; i < n; i++) {
        a[i] = (float)((int)(i % 7) - 3);
        b[i] = (float)((int)(i % 5) - 2);
    }
}

static void sweep_f32(const char *backend, f32_fn dot, f32_fn l2, f32_fn cos,
                      const float *a, const float *b)
{
    for (size_t n = 0; n <= 4096; n++) {
        float gd = dot(a, b, n);
        float ed = vek_dot_f32_scalar(a, b, n);
        float rd = ref_dot(a, b, n);
        checks += 3;
        if (gd != ed || ed != rd)
            fail_f("dot", backend, n, gd, ed);
        float gl = l2(a, b, n);
        float el = vek_l2sq_f32_scalar(a, b, n);
        float rl = ref_l2(a, b, n);
        if (gl != el || el != rl)
            fail_f("l2", backend, n, gl, el);
        float gc = cos(a, b, n);
        float ec = vek_cosine_f32_scalar(a, b, n);
        if (n == 0) {
            if (gc != 0.0f || ec != 0.0f)
                fail_f("cos0", backend, n, gc, ec);
        } else if (!(isnan(gc) && isnan(ec))) {
            float tol = 1e-5f * fmaxf(1.0f, fmaxf(fabsf(gc), fabsf(ec)));
            if (fabsf(gc - ec) > tol)
                fail_f("cos", backend, n, gc, ec);
        }
    }
}

static void sweep_nan(const char *backend, f32_fn dot, f32_fn l2, f32_fn cos)
{
    static const size_t lens[] = {
        1, 2, 16, 17, 20, 30, 31, 32, 33, 47, 63, 64, 65, 80,
        96, 100, 127, 128, 192, 224, 500, 768, 1000, 1024, 4096
    };
    float a[4096], b[4096];
    for (int i = 0; i < 4096; i++) {
        a[i] = 1.0f;
        b[i] = 1.0f;
    }
    for (size_t li = 0; li < sizeof lens / sizeof lens[0]; li++) {
        size_t n = lens[li];
        size_t pos[3];
        int np = 0;
        pos[np++] = 0;
        if (n > 1)
            pos[np++] = n - 1;
        if (n > 20)
            pos[np++] = 20; /* audit: NaN at index 20, n = 30, must not come back finite */
        for (int p = 0; p < np; p++) {
            a[pos[p]] = NAN;
            checks += 3;
            if (!isnan(dot(a, b, n)))
                fail_f("nan-dot", backend, n, 0, NAN);
            if (!isnan(l2(a, b, n)))
                fail_f("nan-l2", backend, n, 0, NAN);
            if (!isnan(cos(a, b, n)))
                fail_f("nan-cos", backend, n, 0, NAN);
            a[pos[p]] = INFINITY;
            b[pos[p]] = 1.0f;
            checks++;
            if (!isinf(dot(a, b, n)))
                fail_f("inf-dot", backend, n, dot(a, b, n), INFINITY);
            a[pos[p]] = 1.0f;
            b[pos[p]] = 1.0f;
        }
    }
}

#if defined(__x86_64__) || defined(_M_X64)
static void cpuidex(int leaf, int sub, int out[4])
{
#  if defined(_MSC_VER)
    __cpuidex(out, leaf, sub);
#  else
    unsigned a, b, c, d;
    __cpuid_count((unsigned)leaf, (unsigned)sub, a, b, c, d);
    out[0] = (int)a;
    out[1] = (int)b;
    out[2] = (int)c;
    out[3] = (int)d;
#  endif
}

static unsigned long long xcr0(void)
{
#  if defined(_MSC_VER)
    return _xgetbv(0);
#  else
    unsigned eax, edx;
    __asm__ volatile("xgetbv" : "=a"(eax), "=d"(edx) : "c"(0));
    return ((unsigned long long)edx << 32) | eax;
#  endif
}

static int cpu_avx2(void)
{
    int info[4];
    cpuidex(0, 0, info);
    if (info[0] < 7)
        return 0;
    cpuidex(1, 0, info);
    int osxsave = (info[2] & (1 << 27)) != 0;
    int fma = (info[2] & (1 << 12)) != 0;
    cpuidex(7, 0, info);
    int avx2 = (info[1] & (1 << 5)) != 0;
    if (!osxsave || !fma || !avx2)
        return 0;
    return (xcr0() & 0x6) == 0x6;
}

/* 0 none, 1 f32 only, 2 f32+VNNI+VPOPCNTDQ */
static int cpu_avx512(void)
{
    int info[4];
    cpuidex(0, 0, info);
    if (info[0] < 7)
        return 0;
    cpuidex(1, 0, info);
    if ((info[2] & (1 << 27)) == 0)
        return 0;
    cpuidex(7, 0, info);
    int f = (info[1] & (1 << 16)) != 0;
    int vnni = (info[2] & (1 << 11)) != 0;
    int vpop = (info[2] & (1 << 14)) != 0;
    if (!f || (xcr0() & 0xe6) != 0xe6)
        return 0;
    return (vnni && vpop) ? 2 : 1;
}

extern float vek_dot_f32_sse2(const float *, const float *, size_t);
extern float vek_l2sq_f32_sse2(const float *, const float *, size_t);
extern float vek_cosine_f32_sse2(const float *, const float *, size_t);
extern int32_t vek_dot_i8_sse2(const int8_t *, const int8_t *, size_t);
extern int32_t vek_l2sq_i8_sse2(const int8_t *, const int8_t *, size_t);
extern float vek_cosine_u8_sse2(const uint8_t *, const uint8_t *, size_t);
extern float vek_cosine_i8_sse2(const int8_t *, const int8_t *, size_t);
extern int32_t vek_dot_b1_sse2(const uint64_t *, const uint64_t *, size_t);
extern int32_t vek_hamming_b1_sse2(const uint64_t *, const uint64_t *, size_t);

extern float vek_dot_f32_avx2(const float *, const float *, size_t);
extern float vek_l2sq_f32_avx2(const float *, const float *, size_t);
extern float vek_cosine_f32_avx2(const float *, const float *, size_t);
extern int32_t vek_dot_i8_avx2(const int8_t *, const int8_t *, size_t);
extern int32_t vek_l2sq_i8_avx2(const int8_t *, const int8_t *, size_t);
extern float vek_cosine_u8_avx2(const uint8_t *, const uint8_t *, size_t);
extern float vek_cosine_i8_avx2(const int8_t *, const int8_t *, size_t);

#  ifdef VEK_HAVE_AVX512
extern float vek_dot_f32_avx512(const float *, const float *, size_t);
extern float vek_l2sq_f32_avx512(const float *, const float *, size_t);
extern float vek_cosine_f32_avx512(const float *, const float *, size_t);
extern int32_t vek_dot_i8_avx512(const int8_t *, const int8_t *, size_t);
extern int32_t vek_l2sq_i8_avx512(const int8_t *, const int8_t *, size_t);
extern float vek_cosine_u8_avx512(const uint8_t *, const uint8_t *, size_t);
extern float vek_cosine_i8_avx512(const int8_t *, const int8_t *, size_t);
extern int32_t vek_dot_b1_avx512(const uint64_t *, const uint64_t *, size_t);
extern int32_t vek_hamming_b1_avx512(const uint64_t *, const uint64_t *, size_t);
#  endif
#endif

#if defined(__aarch64__) || defined(_M_ARM64)
extern float vek_dot_f32_neon(const float *, const float *, size_t);
extern float vek_l2sq_f32_neon(const float *, const float *, size_t);
extern float vek_cosine_f32_neon(const float *, const float *, size_t);
extern int32_t vek_dot_i8_neon(const int8_t *, const int8_t *, size_t);
extern int32_t vek_l2sq_i8_neon(const int8_t *, const int8_t *, size_t);
extern float vek_cosine_u8_neon(const uint8_t *, const uint8_t *, size_t);
extern float vek_cosine_i8_neon(const int8_t *, const int8_t *, size_t);
extern int32_t vek_dot_b1_neon(const uint64_t *, const uint64_t *, size_t);
extern int32_t vek_hamming_b1_neon(const uint64_t *, const uint64_t *, size_t);
#endif

static void sweep_i8(const char *backend, i8_fn dot, i8_fn l2)
{
    int8_t a[512], b[512];
    for (int i = 0; i < 512; i++) {
        a[i] = (int8_t)((i % 11) - 5);
        b[i] = (int8_t)((i % 13) - 6);
    }
    /* +1 so the pointer is not 16-byte aligned */
    for (size_t n = 0; n <= 510; n++) {
        checks += 2;
        if (dot(a + 1, b + 1, n) != vek_dot_i8_scalar(a + 1, b + 1, n))
            fail("i8 dot");
        if (l2(a + 1, b + 1, n) != vek_l2sq_i8_scalar(a + 1, b + 1, n))
            fail("i8 l2");
    }
    (void)backend;
}

static void million_i8(const char *backend, i8_fn dot, i8_fn l2)
{
    const size_t n = 1000000;
    int8_t *a = (int8_t *)malloc(n);
    int8_t *b = (int8_t *)malloc(n);
    if (!a || !b) {
        fail("oom");
        free(a);
        free(b);
        return;
    }
    memset(a, 127, n);
    memset(b, 127, n);
    checks++;
    if (dot(a, b, n) != vek_dot_i8_scalar(a, b, n))
        fail("i8 dot 1M +127");
    memset(a, -128, n);
    memset(b, 127, n);
    checks++;
    if (dot(a, b, n) != vek_dot_i8_scalar(a, b, n))
        fail("i8 dot 1M -128/127");
    checks++;
    if (l2(a, b, n) != vek_l2sq_i8_scalar(a, b, n))
        fail("i8 l2 1M");
    free(a);
    free(b);
    (void)backend;
}

static void sweep_b1(const char *backend, b1_fn dot, b1_fn ham)
{
    uint64_t a[16], b[16];
    for (int i = 0; i < 16; i++) {
        a[i] = 0x0123456789abcdefULL ^ (uint64_t)i * 0x9e3779b97f4a7c15ULL;
        b[i] = ~a[i] ^ 0x0f0f0f0f0f0f0f0fULL;
    }
    for (size_t n = 0; n <= 1024; n++) {
        checks += 2;
        if (dot(a, b, n) != vek_dot_b1_scalar(a, b, n))
            fail("b1 dot");
        if (ham(a, b, n) != vek_hamming_b1_scalar(a, b, n))
            fail("b1 ham");
    }
    (void)backend;
}

#if defined(__FLT16_MAX__)
#  if defined(__GNUC__)
#    pragma GCC diagnostic push
#    pragma GCC diagnostic ignored "-Wpedantic"
#  endif
static uint16_t f16_hw_bits(float f)
{
    _Float16 hw = (_Float16)f;
    uint16_t bits;
    memcpy(&bits, &hw, 2);
    return bits;
}
#  if defined(__GNUC__)
#    pragma GCC diagnostic pop
#  endif
#endif

static uint32_t bits_of(float f)
{
    uint32_t u;
    memcpy(&u, &f, 4);
    return u;
}

static float float_of(uint32_t u)
{
    float f;
    memcpy(&f, &u, 4);
    return f;
}

static void test_half(void)
{
    float ninf, pinf, qnan, two15, two24, one;
    ninf = float_of(0xff800000u);
    pinf = float_of(0x7f800000u);
    qnan = float_of(0x7fc00000u);
    two15 = float_of(0x38000000u); /* 2^-15 */
    two24 = float_of(0x33800000u); /* 2^-24 */
    one = 1.0f;
    checks += 8;
    if (vek_f16_from_float(qnan) != 0x7e00)
        fail("f16 qnan");
    if (vek_f16_from_float(pinf) != 0x7c00)
        fail("f16 +inf");
    if (vek_f16_from_float(ninf) != 0xfc00)
        fail("f16 -inf");
    if (vek_f16_from_float(two15) != 0x0200)
        fail("f16 2^-15");
    if (vek_f16_from_float(two24) != 0x0001)
        fail("f16 2^-24");
    if (vek_f16_from_float(0.0f) != 0)
        fail("f16 +0");
    if (vek_f16_from_float(-0.0f) != 0x8000)
        fail("f16 -0");
    if (vek_f16_from_float(one) != 0x3c00)
        fail("f16 1");

    /* 1 + 2^-8 is a bf16 tie (kept LSB even → stay). 1 + 2^-8 + 2^-9 rounds up. */
    float tie = float_of(0x3f808000u);
    float up = float_of(0x3f80c000u);
    checks += 4;
    if (vek_bf16_from_float(1.0f) != 0x3f80)
        fail("bf16 1");
    if (vek_bf16_from_float(tie) != 0x3f80)
        fail("bf16 tie");
    if (vek_bf16_from_float(up) != 0x3f81)
        fail("bf16 rne");
    if (!isnan(vek_bf16_to_float(vek_bf16_from_float(qnan))))
        fail("bf16 nan");

    for (uint32_t h = 0; h < 65536u; h++) {
        /* Finite values and inf round-trip. A signaling NaN quiets, which
         * is what F16C does on the way back from f32. */
        vek_f16 back = vek_f16_from_float(vek_f16_to_float((vek_f16)h));
        vek_f16 expect = (vek_f16)h;
        if ((h & 0x7c00u) == 0x7c00u && (h & 0x03ffu) != 0)
            expect = (vek_f16)(h | 0x0200u);
        checks++;
        if (back != expect) {
            if (failures < 8)
                fprintf(stderr, "FAIL f16 roundtrip %04x -> %04x (exp %04x)\n",
                        h, back, expect);
            failures++;
            break;
        }
    }
    for (uint32_t h = 0; h < 65536u; h++) {
        vek_bf16 back = vek_bf16_from_float(vek_bf16_to_float((vek_bf16)h));
        checks++;
        if (back != (vek_bf16)h) {
            if (failures < 8)
                fprintf(stderr, "FAIL bf16 roundtrip %04x -> %04x\n", h, back);
            failures++;
            break;
        }
    }

#if defined(__FLT16_MAX__)
    {
        int mism = 0;
        for (uint32_t sign = 0; sign < 2 && mism < 8; sign++) {
            for (uint32_t exp = 0; exp < 256 && mism < 8; exp++) {
                for (uint32_t top = 0; top < 1024; top++) {
                    static const uint32_t lows[] = {
                        0, 1u, 0x0fffu, 0x1000u, 0x1001u, 0x1fffu
                    };
                    for (int li = 0; li < 6; li++) {
                        uint32_t mant = (top << 13) | lows[li];
                        uint32_t u = (sign << 31) | (exp << 23) | mant;
                        float f = float_of(u);
                        uint16_t hwbits = f16_hw_bits(f);
                        uint16_t sw = vek_f16_from_float(f);
                        checks++;
                        if (sw != hwbits) {
                            if (mism < 8)
                                fprintf(stderr,
                                        "FAIL f16 vs _Float16 f32=%08x sw=%04x hw=%04x\n",
                                        u, sw, hwbits);
                            mism++;
                            failures++;
                        }
                    }
                }
            }
        }
    }
    for (uint32_t h = 0; h < 65536u; h++) {
        float f = vek_f16_to_float((vek_f16)h);
        uint16_t hwbits = f16_hw_bits(f);
        uint16_t sw = vek_f16_from_float(f);
        checks++;
        if (hwbits != sw) {
            if (failures < 32)
                fprintf(stderr, "FAIL f16 to_float vs _Float16 %04x sw=%04x hw=%04x\n",
                        h, sw, hwbits);
            failures++;
            if (failures > 40)
                break;
        }
    }
#else
    fprintf(stderr, "note: no _Float16; f16 grid checked by round-trip only\n");
#endif
    (void)bits_of;
}

/* Wide quantized cosine: old AVX-512 u8 kept dot/norm in i32 lanes (262144×128
 * self: true sum 2^32; lane / reduce wrap). Reported old vek_cosine_u8_avx512 ≈ -0.5;
 * fixed backends must match vek_cosine_*_scalar at 1.0f. */
static void check_cos_u8_self(const char *backend, cos_u8_fn fn, const uint8_t *v,
                              size_t n)
{
    float got = fn(v, v, n);
    float exp = vek_cosine_u8_scalar(v, v, n);
    checks++;
    if (got != exp)
        fail_f("cos-u8-wide", backend, n, got, exp);
}

static void check_cos_i8_self(const char *backend, cos_i8_fn fn, const int8_t *v,
                              size_t n)
{
    float got = fn(v, v, n);
    float exp = vek_cosine_i8_scalar(v, v, n);
    checks++;
    if (got != exp)
        fail_f("cos-i8-wide", backend, n, got, exp);
}

static void test_regress_wide_quantized_cosine(void)
{
    const size_t n = 262144;
    uint8_t *u = (uint8_t *)malloc(n);
    int8_t *i127 = (int8_t *)malloc(n);
    int8_t *i100 = (int8_t *)malloc(n);
    if (!u || !i127 || !i100) {
        fail("oom cos-wide");
        free(u);
        free(i127);
        free(i100);
        return;
    }
    memset(u, 128, n);
    memset(i127, 127, n);
    memset(i100, 100, n);

    check_cos_u8_self("scalar", vek_cosine_u8_scalar, u, n);
    check_cos_i8_self("scalar", vek_cosine_i8_scalar, i127, n);
    check_cos_i8_self("scalar-100", vek_cosine_i8_scalar, i100, n);
    check_cos_u8_self("dispatch", vek_cosine_u8, u, n);
    check_cos_i8_self("dispatch", vek_cosine_i8, i127, n);
    check_cos_i8_self("dispatch-100", vek_cosine_i8, i100, n);

#if defined(__x86_64__) || defined(_M_X64)
    check_cos_u8_self("sse2", vek_cosine_u8_sse2, u, n);
    check_cos_i8_self("sse2", vek_cosine_i8_sse2, i127, n);
    if (cpu_avx2()) {
        check_cos_u8_self("avx2", vek_cosine_u8_avx2, u, n);
        check_cos_i8_self("avx2", vek_cosine_i8_avx2, i127, n);
    }
#  ifdef VEK_HAVE_AVX512
    if (cpu_avx512() >= 1) {
        check_cos_u8_self("avx512", vek_cosine_u8_avx512, u, n);
        check_cos_i8_self("avx512", vek_cosine_i8_avx512, i127, n);
    }
#  endif
#endif
#if defined(__aarch64__) || defined(_M_ARM64)
    check_cos_u8_self("neon", vek_cosine_u8_neon, u, n);
    check_cos_i8_self("neon", vek_cosine_i8_neon, i127, n);
#endif

    free(u);
    free(i127);
    free(i100);
}

/* Finite products overflow to +Inf; later finite terms must yield NaN (scalar
 * Neumaier), not a finite residual from blocked SIMD summation. */
static void test_regress_neumaier_overflow_nan(const char *backend, f32_fn dot)
{
    float a[] = {0x1.5p+127f, 0x1.5p+127f, -0x1.5p+127f};
    float b[] = {0x1.5p+127f, 0x1.5p+127f, 0x1.5p+127f};
    const size_t n = 3;
    float got = dot(a, b, n);
    float exp = vek_dot_f32_scalar(a, b, n);
    checks++;
    if (!(isnan(got) && isnan(exp)) && got != exp)
        fail_f("neumaier-inf-nan-dot", backend, n, got, exp);
}

static void limits(void)
{
    checks += 3;
    if (2147483647 / 16129 != 133144)
        fail("int8 dot limit");
    if (2147483647 / 65025 != 33025)
        fail("int8 l2 limit");
    if (4294967295u / 65025u != 66051u)
        fail("uint8 limit");
}

int main(void)
{
    float *block = (float *)malloc((4100 * 2) * sizeof(float));
    if (!block) {
        fprintf(stderr, "oom\n");
        return 1;
    }
    float *a = block + 1; /* not 16/32/64-byte aligned */
    float *b = block + 4100 + 1;
    fill_exact(a, b, 4096);

    sweep_f32("scalar", vek_dot_f32_scalar, vek_l2sq_f32_scalar, vek_cosine_f32_scalar, a, b);
    sweep_nan("scalar", vek_dot_f32_scalar, vek_l2sq_f32_scalar, vek_cosine_f32_scalar);
    sweep_f32("dispatch", vek_dot_f32, vek_l2sq_f32, vek_cosine_f32, a, b);
    sweep_nan("dispatch", vek_dot_f32, vek_l2sq_f32, vek_cosine_f32);
    sweep_i8("dispatch", vek_dot_i8, vek_l2sq_i8);
    million_i8("dispatch", vek_dot_i8, vek_l2sq_i8);
    sweep_b1("dispatch", vek_dot_b1, vek_hamming_b1);

#if defined(__x86_64__) || defined(_M_X64)
    sweep_f32("sse2", vek_dot_f32_sse2, vek_l2sq_f32_sse2, vek_cosine_f32_sse2, a, b);
    sweep_nan("sse2", vek_dot_f32_sse2, vek_l2sq_f32_sse2, vek_cosine_f32_sse2);
    sweep_i8("sse2", vek_dot_i8_sse2, vek_l2sq_i8_sse2);
    million_i8("sse2", vek_dot_i8_sse2, vek_l2sq_i8_sse2);
    sweep_b1("sse2", vek_dot_b1_sse2, vek_hamming_b1_sse2);
    if (cpu_avx2()) {
        sweep_f32("avx2", vek_dot_f32_avx2, vek_l2sq_f32_avx2, vek_cosine_f32_avx2, a, b);
        sweep_nan("avx2", vek_dot_f32_avx2, vek_l2sq_f32_avx2, vek_cosine_f32_avx2);
        sweep_i8("avx2", vek_dot_i8_avx2, vek_l2sq_i8_avx2);
        million_i8("avx2", vek_dot_i8_avx2, vek_l2sq_i8_avx2);
    }
#  ifdef VEK_HAVE_AVX512
    {
        int avx = cpu_avx512();
        if (avx >= 1) {
            sweep_f32("avx512", vek_dot_f32_avx512, vek_l2sq_f32_avx512,
                      vek_cosine_f32_avx512, a, b);
            sweep_nan("avx512", vek_dot_f32_avx512, vek_l2sq_f32_avx512,
                      vek_cosine_f32_avx512);
        }
        if (avx == 2) {
            sweep_i8("avx512", vek_dot_i8_avx512, vek_l2sq_i8_avx512);
            million_i8("avx512", vek_dot_i8_avx512, vek_l2sq_i8_avx512);
            sweep_b1("avx512", vek_dot_b1_avx512, vek_hamming_b1_avx512);
        }
    }
#  endif
#endif

#if defined(__aarch64__) || defined(_M_ARM64)
    sweep_f32("neon", vek_dot_f32_neon, vek_l2sq_f32_neon, vek_cosine_f32_neon, a, b);
    sweep_nan("neon", vek_dot_f32_neon, vek_l2sq_f32_neon, vek_cosine_f32_neon);
    sweep_i8("neon", vek_dot_i8_neon, vek_l2sq_i8_neon);
    million_i8("neon", vek_dot_i8_neon, vek_l2sq_i8_neon);
    sweep_b1("neon", vek_dot_b1_neon, vek_hamming_b1_neon);
#endif

    test_regress_wide_quantized_cosine();
    test_regress_neumaier_overflow_nan("scalar", vek_dot_f32_scalar);
    test_regress_neumaier_overflow_nan("dispatch", vek_dot_f32);
#if defined(__x86_64__) || defined(_M_X64)
    test_regress_neumaier_overflow_nan("sse2", vek_dot_f32_sse2);
    if (cpu_avx2())
        test_regress_neumaier_overflow_nan("avx2", vek_dot_f32_avx2);
#  ifdef VEK_HAVE_AVX512
    if (cpu_avx512() >= 1)
        test_regress_neumaier_overflow_nan("avx512", vek_dot_f32_avx512);
#  endif
#endif
#if defined(__aarch64__) || defined(_M_ARM64)
    test_regress_neumaier_overflow_nan("neon", vek_dot_f32_neon);
#endif

    test_half();
    limits();
    free(block);

    if (failures) {
        fprintf(stderr, "test_diff: %d checks, %d failures\n", checks, failures);
        return 1;
    }
    printf("test_diff: %d checks, 0 failures\n", checks);
    return 0;
}
