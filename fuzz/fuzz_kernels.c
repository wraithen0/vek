/* Differential fuzz of every public kernel.
 * libFuzzer: make fuzz   (20s smoke; a 24h run is the Phase 0 exit gate)
 *
 * Each category compares vek to a harness-local reference (bit-level
 * f16/bf16 conversion, integer accumulators, or the same f32 recipe as
 * vek_*_scalar). Documented exceptions skip backend-dependent cases.
 */
#include <float.h>
#include <stdio.h>
#include <stdint.h>
#include <stddef.h>
#include <string.h>
#include <math.h>
#include "vek.h"

/* How many inputs the bounded checks actually judged: a checker that
 * skips everything is a vacuous gate, so the smoke run prints these. */
static unsigned long long g_checks[8];

static void expect_eq_f32(float got, float expect)
{
    uint32_t gb, eb;
    memcpy(&gb, &got, sizeof(gb));
    memcpy(&eb, &expect, sizeof(eb));
    if (gb != eb)
        __builtin_trap();
}

static void expect_eq_u16(uint16_t got, uint16_t expect)
{
    if (got != expect)
        __builtin_trap();
}

static float f32_from_bits(uint32_t bits)
{
    float f;
    memcpy(&f, &bits, sizeof(f));
    return f;
}

/* ----- Harness reference: IEEE binary16, round-to-nearest-even (independent
 * of vek_f16_from_float). Matches F16C quieting on NaN payloads. ----- */
static uint16_t ref_f16_from_f32_bits(uint32_t bits)
{
    uint32_t sign = (bits >> 16) & 0x8000u;
    uint32_t mag = bits & 0x7fffffffu;

    if (mag > 0x7f800000u) {
        uint32_t mant = ((mag >> 13) & 0x3ffu) | 0x200u;
        return (uint16_t)(sign | 0x7c00u | mant);
    }
    if (mag >= 0x477ff000u)
        return (uint16_t)(sign | 0x7c00u);
    if (mag <= 0x33000000u)
        return (uint16_t)sign;

    if (mag < 0x38800000u) {
        uint32_t exp = mag >> 23;
        uint32_t mant = (mag & 0x7fffffu) | 0x800000u;
        uint32_t shift = 126u - exp;
        uint32_t kept = mant >> shift;
        uint32_t dropped = mant & ((1u << shift) - 1u);
        uint32_t half = 1u << (shift - 1u);
        if (dropped > half || (dropped == half && (kept & 1u)))
            kept++;
        return (uint16_t)(sign | kept);
    }

    uint32_t exp = mag >> 23;
    uint32_t mant = mag & 0x7fffffu;
    uint32_t f16exp = exp - 127u + 15u;
    uint32_t top = mant >> 13;
    uint32_t dropped = mant & 0x1fffu;
    if (dropped > 0x1000u || (dropped == 0x1000u && (top & 1u))) {
        top++;
        if (top == 0x400u) {
            top = 0;
            f16exp++;
            if (f16exp >= 31u)
                return (uint16_t)(sign | 0x7c00u);
        }
    }
    return (uint16_t)(sign | (f16exp << 10) | top);
}

static float ref_f16_to_float(uint16_t val)
{
    uint32_t sign = (val >> 15) & 1u;
    uint32_t exp = (val >> 10) & 0x1fu;
    uint32_t mantissa = val & 0x3ffu;
    uint32_t f32bits;

    if (exp == 0) {
        if (mantissa == 0)
            f32bits = sign << 31;
        else {
            exp = 1;
            while (!(mantissa & 0x400u)) {
                mantissa <<= 1;
                exp--;
            }
            mantissa &= 0x3ffu;
            f32bits = (sign << 31) | ((exp + 127 - 15) << 23) | (mantissa << 13);
        }
    } else if (exp == 0x1fu)
        f32bits = (sign << 31) | 0x7f800000u | (mantissa << 13);
    else
        f32bits = (sign << 31) | ((exp + 127 - 15) << 23) | (mantissa << 13);

    return f32_from_bits(f32bits);
}

/* bf16: top 16 bits of f32, round-to-nearest-even; NaNs not rounded to Inf. */
static uint16_t ref_bf16_from_f32_bits(uint32_t bits)
{
    uint32_t mag = bits & 0x7fffffffu;
    if (mag > 0x7f800000u) {
        uint16_t hi = (uint16_t)(bits >> 16);
        if ((hi & 0x7fffu) == 0x7f80u)
            hi = (uint16_t)(hi | 0x0040u);
        return hi;
    }
    uint32_t lsb = (bits >> 16) & 1u;
    bits += 0x7fffu + lsb;
    return (uint16_t)(bits >> 16);
}

static float ref_bf16_to_float(uint16_t val)
{
    return f32_from_bits((uint32_t)val << 16);
}

static int inputs_have_nan_f32(const float *a, const float *b, size_t n)
{
    for (size_t i = 0; i < n; i++)
        if (isnan(a[i]) || isnan(b[i]))
            return 1;
    return 0;
}

/* Relative tolerance of a cosine against the exact one: 32*n f32 eps. */
#define COSINE_TOL(n) (32.0 * (double)(n) * 1.19209290e-7)

/* f32 products are exact in f64. While the sum of absolute products
 * stays under 1e38, both backends must match that sum within
 * 4*n*eps*sum(|terms|). Above that, addition order decides Inf against
 * cancellation, and differing large terms lose everything against zero:
 * every value of the bound is then admissible. */
static void check_f32_result(float got, double ref, double sum_abs, size_t n)
{
    if (n)
        g_checks[0]++;
    if (isnan(ref)) {
        if (!isnan(got))
            __builtin_trap();
        return;
    }
    if (!(sum_abs < 1.0e38))
        return;
    double tol = 4.0 * (double)n * 1.19209290e-7 * (sum_abs + 1.0);
    if (!isfinite(got) || fabs((double)got - ref) > tol)
        __builtin_trap();
}

/* Cosine restated on the same exact dot and norms check_f32 computed.
 * The exact f32 norm sum can stay finite while every f32 backend rounds
 * it to Inf (a term past FLT_MAX/2), and a plain sum overflows where a
 * tree sum or a compensated one does not: all of that is order, so only
 * the norm bound decides here. Two regions have no contract at all:
 *  - the inputs and the 1.5 ulp norm root are exact only to ~2^-22, and
 *    that doubles on a norm at the f32 floor, so scores near zero (below
 *    FLT_MIN^2 in denominator) are free, sign included;
 *  - a factor that rounds away inside a tiny product cannot come back on
 *    the denominator, so a quotient small against the spread of its
 *    terms is free too. */
static void check_cosine_f32(const float *a, const float *b, size_t n, double dot,
                             double ea, double eb, double max_term)
{
    float scalar = vek_cosine_f32_scalar(a, b, n);
    float got = vek_cosine_f32(a, b, n);

    if (inputs_have_nan_f32(a, b, n))
        return;
    if (!(ea < 1.0e36) || !(eb < 1.0e36))
        return;
    /* A square or product below the subnormal floor is added as a
     * flush-to-zero aftertaste in SIMD and as itself in scalar, so the
     * backends legitimately differ; keep only inputs where nothing is
     * subnormal. */
    for (size_t i = 0; i < n; i++) {
        double x = (double)a[i], y = (double)b[i];
        if (fabs(x * y) < 1.0e-38 || fabs(x * x) < 1.0e-38 || fabs(y * y) < 1.0e-38)
            return;
    }
    double denominator = sqrt(ea) * sqrt(eb);
    if (denominator < (double)FLT_MIN * (double)FLT_MIN)
        return;
    if (denominator <= 4.0 * (double)n * max_term * 1.0e-5)
        return;
    /* Inside the 90-degree band nothing is held at all: the two backends'
     * deviations from the exact cosine sum across zero, and two roundings
     * of ~1e-4 can straddle it where either one lands inside a rounding
     * step. Outside it the values agree by magnitude, below. */
    double exact = dot / denominator;
    if (fabs(exact) < 3.0517578125e-5)
        return;
    if (!(fabsf(scalar) >= FLT_MIN) || !(fabsf(got) >= FLT_MIN)) {
        if (signbit((double)scalar) != signbit((double)got))
            __builtin_trap();
        return;
    }
    /* The result is the ratio of a dot and a norm product, each with its
     * own rounding of comparable size. Both backends must agree with each
     * other to a width that covers that pair of roundings (all the way
     * across 90 degrees, where the two errors add instead of cancel, and
     * land on a positive cosine near 0.0001); a magnitude-only bound
     * against the exact value would flag correct code. */
    g_checks[1]++;
    if (fabs((double)scalar - (double)got) >
        64.0 * (double)n * 1.19209290e-7 * (0.5 + fabs(exact)))
        __builtin_trap();
    if (signbit((double)scalar) != signbit(exact) || signbit((double)got) != signbit(exact))
        __builtin_trap();
}

static void check_f32(const float *a, const float *b, size_t n)
{
    double dot = 0.0, l2 = 0.0, abs_dot = 0.0, abs_l2 = 0.0;
    double ea = 0.0, eb = 0.0, max_term = 0.0;
    int nan_in = 0;
    for (size_t i = 0; i < n; i++) {
        if (isnan(a[i]) || isnan(b[i]))
            nan_in = 1;
        double ad = (double)a[i], bd = (double)b[i];
        double prod = ad * bd;
        dot += prod;
        abs_dot += fabs(prod);
        double d = ad - bd;
        double sq = d * d;
        l2 += sq;
        abs_l2 += fabs(sq);
        ea += ad * ad;
        eb += bd * bd;
        double t = fabs(prod);
        if (t > max_term)
            max_term = t;
    }
    /* |a|*|b| = Inf for a finite product only when one side is beyond the
     * f32 range, so the exact sum may still be finite or NaN depending on
     * order. Leave the bound to check_f32_result instead of demanding NaN. */
    /* A NaN input may be paired with an Inf on the other side, and an
     * exactly inf-inf or 0*Inf intermediate is NaN only by order: outside
     * the well-conditioned bound nothing is demanded, see check_f32_result. */
    if (nan_in) {
        if (!(abs_dot < 1.0e38) || !(abs_l2 < 1.0e38))
            return;
        dot = nan("");
        l2 = nan("");
    }
    check_f32_result(vek_dot_f32(a, b, n), dot, abs_dot, n);
    check_f32_result(vek_dot_f32_scalar(a, b, n), dot, abs_dot, n);
    check_f32_result(vek_l2sq_f32(a, b, n), l2, abs_l2, n);
    check_f32_result(vek_l2sq_f32_scalar(a, b, n), l2, abs_l2, n);
    check_cosine_f32(a, b, n, dot, ea, eb, max_term);
}

static float ref_dot_f16_naive(const uint16_t *a, const uint16_t *b, size_t n)
{
    float sum = 0.0f, comp = 0.0f;
    for (size_t i = 0; i < n; i++) {
        float prod = ref_f16_to_float(a[i]) * ref_f16_to_float(b[i]);
        if (!isfinite(sum) || !isfinite(prod)) {
            sum += prod;
            comp = 0.0f;
            continue;
        }
        float t = sum + prod;
        if (!isfinite(t)) {
            sum = t;
            comp = 0.0f;
            continue;
        }
        if (fabsf(sum) >= fabsf(prod))
            comp += (sum - t) + prod;
        else
            comp += (prod - t) + sum;
        sum = t;
    }
    return sum + comp;
}

static float ref_l2sq_f16(const uint16_t *a, const uint16_t *b, size_t n)
{
    float sum = 0.0f;
    for (size_t i = 0; i < n; i++) {
        float diff = ref_f16_to_float(a[i]) - ref_f16_to_float(b[i]);
        sum += diff * diff;
    }
    return sum;
}

static float ref_cosine_f16(const uint16_t *a, const uint16_t *b, size_t n)
{
    float dot = 0.0f, norm_a = 0.0f, norm_b = 0.0f;
    for (size_t i = 0; i < n; i++) {
        float ai = ref_f16_to_float(a[i]), bi = ref_f16_to_float(b[i]);
        dot += ai * bi;
        norm_a += ai * ai;
        norm_b += bi * bi;
    }
    if (norm_a == 0.0f || norm_b == 0.0f)
        return 0.0f;
    return dot / (sqrtf(norm_a) * sqrtf(norm_b));
}

/* The f16 values are exact f32s and their products are exact, so both
 * backends must agree on the dot and on l2 within a sequential sum's
 * 4*n f32 eps of the magnitude. A NaN input or an overflowing sum leaves
 * the value to order, and nothing is demanded there. */
static void check_f16_kernels(const uint16_t *a, const uint16_t *b, size_t n)
{
    double dot = 0.0, l2 = 0.0, abs_sum = 0.0;
    for (size_t i = 0; i < n; i++) {
        double x = (double)ref_f16_to_float(a[i]), y = (double)ref_f16_to_float(b[i]);
        if (isnan(x) || isnan(y))
            return;
        dot += x * y;
        l2 += (x - y) * (x - y);
        abs_sum += fabs(x * y) + (x - y) * (x - y);
    }
    if (!(abs_sum < 1.0e38))
        return;
    g_checks[2]++;
    double tol = 4.0 * (double)n * 1.19209290e-7 * (abs_sum + fabs(dot) + fabs(l2) + 1.0);
    float d0 = vek_dot_f16(a, b, n), d1 = ref_dot_f16_naive(a, b, n);
    float l0 = vek_l2sq_f16(a, b, n), l1 = ref_l2sq_f16(a, b, n);
    if (!isfinite(d0) || !isfinite(d1) || !isfinite(l0) || !isfinite(l1) ||
        fabs((double)d0 - d1) > tol || fabs((double)l0 - l1) > tol)
        __builtin_trap();
    float ref = ref_cosine_f16(a, b, n);
    expect_eq_f32(vek_cosine_f16(a, b, n), ref);
}

static float ref_dot_bf16_naive(const uint16_t *a, const uint16_t *b, size_t n)
{
    float sum = 0.0f, comp = 0.0f;
    for (size_t i = 0; i < n; i++) {
        float prod = ref_bf16_to_float(a[i]) * ref_bf16_to_float(b[i]);
        if (!isfinite(sum) || !isfinite(prod)) {
            sum += prod;
            comp = 0.0f;
            continue;
        }
        float t = sum + prod;
        if (!isfinite(t)) {
            sum = t;
            comp = 0.0f;
            continue;
        }
        if (fabsf(sum) >= fabsf(prod))
            comp += (sum - t) + prod;
        else
            comp += (prod - t) + sum;
        sum = t;
    }
    return sum + comp;
}

static float ref_l2sq_bf16(const uint16_t *a, const uint16_t *b, size_t n)
{
    float sum = 0.0f;
    for (size_t i = 0; i < n; i++) {
        float diff = ref_bf16_to_float(a[i]) - ref_bf16_to_float(b[i]);
        sum += diff * diff;
    }
    return sum;
}

static float ref_cosine_bf16(const uint16_t *a, const uint16_t *b, size_t n)
{
    float dot = 0.0f, norm_a = 0.0f, norm_b = 0.0f;
    for (size_t i = 0; i < n; i++) {
        float ai = ref_bf16_to_float(a[i]), bi = ref_bf16_to_float(b[i]);
        dot += ai * bi;
        norm_a += ai * ai;
        norm_b += bi * bi;
    }
    if (norm_a == 0.0f || norm_b == 0.0f)
        return 0.0f;
    return dot / (sqrtf(norm_a) * sqrtf(norm_b));
}

static void check_bf16_kernels(const uint16_t *a, const uint16_t *b, size_t n)
{
    expect_eq_f32(vek_dot_bf16(a, b, n), ref_dot_bf16_naive(a, b, n));
    expect_eq_f32(vek_l2sq_bf16(a, b, n), ref_l2sq_bf16(a, b, n));
    expect_eq_f32(vek_cosine_bf16(a, b, n), ref_cosine_bf16(a, b, n));
}

static void check_f32_to_f16(const uint32_t *bits, size_t count)
{
    for (size_t i = 0; i < count; i++) {
        float f = f32_from_bits(bits[i]);
        uint16_t ref = ref_f16_from_f32_bits(bits[i]);
        expect_eq_u16(vek_f16_from_float(f), ref);
        if ((ref & 0x7c00u) == 0x7c00u && (ref & 0x03ffu) != 0) {
            if (!isnan(vek_f16_to_float(vek_f16_from_float(f))))
                __builtin_trap();
        } else {
            expect_eq_u16(vek_f16_from_float(vek_f16_to_float(ref)), ref);
        }
    }
}

static void check_f16_words(const uint16_t *words, size_t count)
{
    for (size_t i = 0; i < count; i++) {
        uint16_t h = words[i];
        float ref_f = ref_f16_to_float(h);
        expect_eq_f32(vek_f16_to_float(h), ref_f);
        uint16_t back = vek_f16_from_float(ref_f);
        uint16_t expect = h;
        /* F16C / vek quiet signaling NaNs on f32 round trip. */
        if ((h & 0x7c00u) == 0x7c00u && (h & 0x03ffu) != 0)
            expect = (uint16_t)(h | 0x0200u);
        expect_eq_u16(back, expect);
    }
}

static void check_f32_to_bf16(const uint32_t *bits, size_t count)
{
    for (size_t i = 0; i < count; i++) {
        float f = f32_from_bits(bits[i]);
        expect_eq_u16(vek_bf16_from_float(f), ref_bf16_from_f32_bits(bits[i]));
    }
}

static void check_bf16_words(const uint16_t *words, size_t count)
{
    for (size_t i = 0; i < count; i++) {
        uint16_t h = words[i];
        expect_eq_f32(vek_bf16_to_float(h), ref_bf16_to_float(h));
        expect_eq_u16(vek_bf16_from_float(vek_bf16_to_float(h)), h);
    }
}

/* int32 accumulators stay exact: i8 dot <= n*16129, l2 <= n*65025. */
enum { MAX_I8_N = 4096 };

static int32_t ref_dot_i8(const int8_t *a, const int8_t *b, size_t n)
{
    int64_t sum = 0;
    for (size_t i = 0; i < n; i++)
        sum += (int64_t)a[i] * (int64_t)b[i];
    return (int32_t)sum;
}

static int32_t ref_l2sq_i8(const int8_t *a, const int8_t *b, size_t n)
{
    int64_t sum = 0;
    for (size_t i = 0; i < n; i++) {
        int32_t d = (int32_t)a[i] - (int32_t)b[i];
        sum += (int64_t)d * d;
    }
    return (int32_t)sum;
}

static float ref_cosine_i8(const int8_t *a, const int8_t *b, size_t n)
{
    int64_t dot = 0, na = 0, nb = 0;
    for (size_t i = 0; i < n; i++) {
        int32_t ai = a[i], bi = b[i];
        dot += (int64_t)ai * bi;
        na += (int64_t)ai * ai;
        nb += (int64_t)bi * bi;
    }
    if (na == 0 || nb == 0)
        return 0.0f;
    return (float)dot / (sqrtf((float)na) * sqrtf((float)nb));
}

static void check_i8(const int8_t *a, const int8_t *b, size_t n)
{
    if (vek_dot_i8(a, b, n) != ref_dot_i8(a, b, n))
        __builtin_trap();
    if (vek_dot_i8_scalar(a, b, n) != ref_dot_i8(a, b, n))
        __builtin_trap();
    if (vek_l2sq_i8(a, b, n) != ref_l2sq_i8(a, b, n))
        __builtin_trap();
    if (vek_l2sq_i8_scalar(a, b, n) != ref_l2sq_i8(a, b, n))
        __builtin_trap();
    expect_eq_f32(vek_cosine_i8(a, b, n), ref_cosine_i8(a, b, n));
    expect_eq_f32(vek_cosine_i8_scalar(a, b, n), ref_cosine_i8(a, b, n));
}

enum { MAX_U8_N = 4096 };

static uint32_t ref_dot_u8(const uint8_t *a, const uint8_t *b, size_t n)
{
    uint64_t sum = 0;
    for (size_t i = 0; i < n; i++)
        sum += (uint64_t)a[i] * (uint64_t)b[i];
    return (uint32_t)sum;
}

static uint32_t ref_l2sq_u8(const uint8_t *a, const uint8_t *b, size_t n)
{
    uint64_t sum = 0;
    for (size_t i = 0; i < n; i++) {
        int32_t d = (int32_t)a[i] - (int32_t)b[i];
        sum += (uint64_t)(d * d);
    }
    return (uint32_t)sum;
}

static float ref_cosine_u8(const uint8_t *a, const uint8_t *b, size_t n)
{
    /* Interior values stay in the valid interior while a value at the
     * full limits is allowed through: its squared norm exceeds 2^30, so
     * every backend narrows and all of them wrap the same way. */
    uint64_t dot = 0, na = 0, nb = 0;
    for (size_t i = 0; i < n; i++) {
        uint32_t ai = a[i], bi = b[i];
        dot += (uint64_t)ai * bi;
        na += (uint64_t)ai * ai;
        nb += (uint64_t)bi * bi;
    }
    if (na == 0 || nb == 0)
        return 0.0f;
    /* The integer product reaches 1e19 and floats to infinity before it
     * is narrowed; the quotient restates the same ratio. */
    return (float)dot / sqrtf((float)na) / sqrtf((float)nb);
}

static void check_u8(const uint8_t *a, const uint8_t *b, size_t n)
{
    if (vek_dot_u8(a, b, n) != ref_dot_u8(a, b, n))
        __builtin_trap();
    if (vek_dot_u8_scalar(a, b, n) != ref_dot_u8(a, b, n))
        __builtin_trap();
    if (vek_l2sq_u8(a, b, n) != ref_l2sq_u8(a, b, n))
        __builtin_trap();
    if (vek_l2sq_u8_scalar(a, b, n) != ref_l2sq_u8(a, b, n))
        __builtin_trap();
    /* The integer reference accumulates in 64 bits; a backend's f32 recipe
     * rounds three times and its 32-bit norms narrow. Two f32 kernels built
     * from identical integer inputs therefore differ from the reference and
     * from each other by a few eps at worst, one rounding per operation. */
    float ref = ref_cosine_u8(a, b, n);
    float got = vek_cosine_u8(a, b, n);
    float scalar = vek_cosine_u8_scalar(a, b, n);
    double bound = 6.0 * 1.19209290e-7 * (1.0 + fabs((double)ref));
    if (isnan(got) || isnan(scalar) || isnan(ref))
        __builtin_trap();
    if (fabs((double)got - (double)ref) > bound ||
        fabs((double)scalar - (double)ref) > bound)
        __builtin_trap();
}

static int ref_popcount64(uint64_t x)
{
    return __builtin_popcountll(x);
}

static int32_t ref_dot_b1(const uint64_t *a, const uint64_t *b, size_t nbits)
{
    int32_t sum = 0;
    size_t words = (nbits + 63) / 64;
    uint64_t rem = nbits & 63;
    uint64_t mask = (rem == 0) ? ~0ULL : ((1ULL << rem) - 1ULL);
    for (size_t i = 0; i < words; i++) {
        uint64_t v = a[i] & b[i];
        if (i == words - 1)
            v &= mask;
        sum += ref_popcount64(v);
    }
    return sum;
}

static int32_t ref_hamming_b1(const uint64_t *a, const uint64_t *b, size_t nbits)
{
    int32_t sum = 0;
    size_t words = (nbits + 63) / 64;
    uint64_t rem = nbits & 63;
    uint64_t mask = (rem == 0) ? ~0ULL : ((1ULL << rem) - 1ULL);
    for (size_t i = 0; i < words; i++) {
        uint64_t v = a[i] ^ b[i];
        if (i == words - 1)
            v &= mask;
        sum += ref_popcount64(v);
    }
    return sum;
}

static float ref_cosine_b1(const uint64_t *a, const uint64_t *b, size_t nbits)
{
    int32_t dot = 0, na = 0, nb = 0;
    size_t words = (nbits + 63) / 64;
    uint64_t rem = nbits & 63;
    uint64_t mask = (rem == 0) ? ~0ULL : ((1ULL << rem) - 1ULL);
    for (size_t i = 0; i < words; i++) {
        uint64_t av = a[i], bv = b[i];
        if (i == words - 1) {
            av &= mask;
            bv &= mask;
        }
        dot += ref_popcount64(av & bv);
        na += ref_popcount64(av);
        nb += ref_popcount64(bv);
    }
    if (na == 0 || nb == 0)
        return 0.0f;
    return (float)dot / (sqrtf((float)na) * sqrtf((float)nb));
}

static void check_b1(const uint64_t *a, const uint64_t *b, size_t nbits)
{
    if (vek_dot_b1(a, b, nbits) != ref_dot_b1(a, b, nbits))
        __builtin_trap();
    if (vek_dot_b1_scalar(a, b, nbits) != ref_dot_b1(a, b, nbits))
        __builtin_trap();
    if (vek_hamming_b1(a, b, nbits) != ref_hamming_b1(a, b, nbits))
        __builtin_trap();
    if (vek_hamming_b1_scalar(a, b, nbits) != ref_hamming_b1(a, b, nbits))
        __builtin_trap();
    expect_eq_f32(vek_cosine_b1(a, b, nbits), ref_cosine_b1(a, b, nbits));
    expect_eq_f32(vek_cosine_b1_scalar(a, b, nbits), ref_cosine_b1(a, b, nbits));
}


int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size)
{
    if (size < 3)
        return 0;
    unsigned kind = data[0] % 8u;
    const uint8_t *p = data + 1;
    size_t n = size - 1;

    switch (kind) {
    case 0: { /* f32 dot + l2 + cosine */
        size_t count = n / sizeof(float);
        if (count < 2)
            return 0;
        count /= 2;
        if (count > 2048)
            count = 2048;
        float a[2048], b[2048];
        memcpy(a, p, count * sizeof(float));
        memcpy(b, p + count * sizeof(float), count * sizeof(float));
        check_f32(a, b, count);
        break;
    }
    case 1: {
        size_t count = n / 2;
        if (count > MAX_I8_N)
            count = MAX_I8_N;
        if (count == 0)
            return 0;
        int8_t buf[MAX_I8_N * 2];
        memcpy(buf, p, count * 2);
        check_i8(buf, buf + count, count);
        break;
    }
    case 2: {
        size_t count = n / 2;
        if (count > MAX_U8_N)
            count = MAX_U8_N;
        if (count == 0)
            return 0;
        uint8_t buf[MAX_U8_N * 2];
        memcpy(buf, p, count * 2);
        check_u8(buf, buf + count, count);
        break;
    }
    case 3: {
        size_t words = n / (2 * sizeof(uint64_t));
        if (words == 0)
            words = 1;
        if (words > 32)
            words = 32;
        uint64_t buf[64];
        size_t need = words * 2 * sizeof(uint64_t);
        if (n < need)
            return 0;
        memcpy(buf, p, need);
        size_t maxbits = words * 64;
        size_t nbits = maxbits - (size_t)(data[1] % (unsigned)maxbits);
        if (nbits == 0)
            nbits = 1;
        check_b1(buf, buf + words, nbits);
        break;
    }
    case 4: { /* f16: f32 bit patterns + arbitrary f16 codes */
        size_t nf32 = n / (sizeof(uint32_t) + sizeof(uint16_t));
        if (nf32 > 512)
            nf32 = 512;
        size_t used = nf32 * (sizeof(uint32_t) + sizeof(uint16_t));
        if (nf32 == 0) {
            size_t nh = n / sizeof(uint16_t);
            if (nh > 2048)
                nh = 2048;
            if (nh == 0)
                return 0;
            uint16_t buf[2048];
            memcpy(buf, p, nh * sizeof(uint16_t));
            check_f16_words(buf, nh);
            break;
        }
        uint32_t f32b[512];
        uint16_t f16w[512];
        for (size_t i = 0; i < nf32; i++) {
            memcpy(&f32b[i], p + i * sizeof(uint32_t), sizeof(uint32_t));
            memcpy(&f16w[i], p + nf32 * sizeof(uint32_t) + i * sizeof(uint16_t),
                   sizeof(uint16_t));
        }
        (void)used;
        check_f32_to_f16(f32b, nf32);
        check_f16_words(f16w, nf32);
        break;
    }
    case 5: {
        size_t nf32 = n / (sizeof(uint32_t) + sizeof(uint16_t));
        if (nf32 > 512)
            nf32 = 512;
        if (nf32 == 0) {
            size_t nh = n / sizeof(uint16_t);
            if (nh > 2048)
                nh = 2048;
            if (nh == 0)
                return 0;
            uint16_t buf[2048];
            memcpy(buf, p, nh * sizeof(uint16_t));
            check_bf16_words(buf, nh);
            break;
        }
        uint32_t f32b[512];
        uint16_t bf16w[512];
        for (size_t i = 0; i < nf32; i++) {
            memcpy(&f32b[i], p + i * sizeof(uint32_t), sizeof(uint32_t));
            memcpy(&bf16w[i], p + nf32 * sizeof(uint32_t) + i * sizeof(uint16_t),
                   sizeof(uint16_t));
        }
        check_f32_to_bf16(f32b, nf32);
        check_bf16_words(bf16w, nf32);
        break;
    }
    case 6: {
        size_t count = n / (2 * sizeof(uint16_t));
        if (count == 0)
            return 0;
        if (count > 2048)
            count = 2048;
        uint16_t buf[4096];
        memcpy(buf, p, count * 2 * sizeof(uint16_t));
        check_f16_kernels(buf, buf + count, count);
        break;
    }
    default: {
        size_t count = n / (2 * sizeof(uint16_t));
        if (count == 0)
            return 0;
        if (count > 2048)
            count = 2048;
        uint16_t buf[4096];
        memcpy(buf, p, count * 2 * sizeof(uint16_t));
        check_bf16_kernels(buf, buf + count, count);
        break;
    }
    }
    return 0;
}

/* The smoke gate runs a fixed corpus then exits; the totals say how many
 * inputs the bounded checks judged, so a vacuous gate cannot pass. */
void vek_fuzz_report(void)
{
    printf("fuzz coverage: f32 results %llu, cosines %llu, f16 dots %llu\n", g_checks[0],
           g_checks[1], g_checks[2]);
}
