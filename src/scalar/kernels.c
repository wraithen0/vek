/**
 * vek - Scalar reference implementations
 * Portable C11 reference implementations for correctness testing
 */

#include <stddef.h>
#include <math.h>
#include <string.h>
#include "vek.h"
#include "../internal.h"

/* ===== f16/bf16 Conversion Helpers ===== */

/* f16: IEEE-754 binary16, round-to-nearest-even.
 * A NaN stays a NaN (payload kept in the top 10 mantissa bits; a payload
 * that would truncate to zero is forced quiet so it cannot become Inf).
 * Every finite f16 value is an exact f32, so vek_f16_to_float is exact
 * and from_float(to_float(h)) == h for all 65536 codes. */
vek_f16 vek_f16_from_float(float val)
{
    uint32_t bits;
    memcpy(&bits, &val, sizeof(bits));
    uint32_t sign = (bits >> 16) & 0x8000u;
    uint32_t mag = bits & 0x7fffffffu;

    if (mag > 0x7f800000u) {
        /* F16C quiets: the top mantissa bit is set, and a payload that
         * shifts away entirely becomes the canonical quiet NaN. */
        uint32_t mant = ((mag >> 13) & 0x3ffu) | 0x200u;
        return (vek_f16)(sign | 0x7c00u | mant);
    }
    /* 65520 is the tie above max finite f16 (65504). That mantissa LSB is
     * odd, so the tie and everything above it rounds to Inf. */
    if (mag >= 0x477ff000u)
        return (vek_f16)(sign | 0x7c00u);
    /* 2^-25 is the tie between 0 and the smallest subnormal; ties go to even 0. */
    if (mag <= 0x33000000u)
        return (vek_f16)sign;

    if (mag < 0x38800000u) {
        uint32_t exp = mag >> 23;
        uint32_t mant = (mag & 0x7fffffu) | 0x800000u;
        uint32_t shift = 126u - exp;
        uint32_t kept = mant >> shift;
        uint32_t dropped = mant & ((1u << shift) - 1u);
        uint32_t half = 1u << (shift - 1u);
        if (dropped > half || (dropped == half && (kept & 1u)))
            kept++;
        return (vek_f16)(sign | kept);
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
                return (vek_f16)(sign | 0x7c00u);
        }
    }
    return (vek_f16)(sign | (f16exp << 10) | top);
}

float vek_f16_to_float(vek_f16 val)
{
    uint32_t sign = (val >> 15) & 1;
    uint32_t exp = (val >> 10) & 0x1F;
    uint32_t mantissa = val & 0x3FF;
    uint32_t f32bits;

    if (exp == 0) {
        if (mantissa == 0) {
            f32bits = sign << 31;  /* zero */
        } else {
            /* Subnormal */
            exp = 1;
            while (!(mantissa & 0x400)) {
                mantissa <<= 1;
                exp--;
            }
            mantissa &= 0x3FF;
            f32bits = (sign << 31) | ((exp + 127 - 15) << 23) | (mantissa << 13);
        }
    } else if (exp == 0x1F) {
        f32bits = (sign << 31) | 0x7F800000 | (mantissa << 13);  /* INF/NaN */
    } else {
        f32bits = (sign << 31) | ((exp + 127 - 15) << 23) | (mantissa << 13);
    }

    float result;
    memcpy(&result, &f32bits, sizeof(result));
    return result;
}

/* bf16: top 16 bits of f32, round-to-nearest-even.
 * NaNs are not rounded (a low-bit payload must not become Inf). */
vek_bf16 vek_bf16_from_float(float val)
{
    uint32_t bits;
    memcpy(&bits, &val, sizeof(bits));
    uint32_t mag = bits & 0x7fffffffu;
    if (mag > 0x7f800000u) {
        uint16_t hi = (uint16_t)(bits >> 16);
        if ((hi & 0x7fffu) == 0x7f80u)
            hi = (uint16_t)(hi | 0x0040u);
        return hi;
    }
    uint32_t lsb = (bits >> 16) & 1u;
    bits += 0x7fffu + lsb;
    return (vek_bf16)(bits >> 16);
}

float vek_bf16_to_float(vek_bf16 val)
{
    uint32_t f32bits = (uint32_t)val << 16;
    float result;
    memcpy(&result, &f32bits, sizeof(result));
    return result;
}

/* Scalar dot product: sum(a[i] * b[i]) with Neumaier compensated summation.
 * Falls back to naive summation for INF/NaN inputs to preserve IEEE 754 semantics. */
float vek_dot_f32_scalar(const float *a, const float *b, size_t n)
{
    float sum = 0.0f;
    float comp = 0.0f;
    for (size_t i = 0; i < n; i++)
        vek_neumaier_addf(&sum, &comp, a[i] * b[i]);
    return vek_neumaier_finish(sum, comp);
}

/* Scalar squared L2 distance: sum((a[i] - b[i])^2) */
float vek_l2sq_f32_scalar(const float *a, const float *b, size_t n)
{
    float sum = 0.0f;
    for (size_t i = 0; i < n; i++) {
        float diff = a[i] - b[i];
        sum += diff * diff;
    }
    return sum;
}

/* Scalar cosine similarity: (a·b) / (||a|| * ||b||) */
float vek_cosine_f32_scalar(const float *a, const float *b, size_t n)
{
    float dot = 0.0f;
    float norm_a = 0.0f;
    float norm_b = 0.0f;

    for (size_t i = 0; i < n; i++) {
        float ai = a[i];
        float bi = b[i];
        dot += ai * bi;
        norm_a += ai * ai;
        norm_b += bi * bi;
    }

    float norm_a_sqrt = sqrtf(norm_a);
    float norm_b_sqrt = sqrtf(norm_b);

    if (norm_a_sqrt == 0.0f || norm_b_sqrt == 0.0f) {
        return 0.0f;
    }

    return dot / (norm_a_sqrt * norm_b_sqrt);
}

/* ===== Quantized int8/uint8 scalar reference ===== */

int32_t vek_dot_i8_scalar(const int8_t *a, const int8_t *b, size_t n)
{
    int64_t sum = 0;
    for (size_t i = 0; i < n; i++) {
        sum += (int64_t)a[i] * (int64_t)b[i];
    }
    return (int32_t)sum;
}

uint32_t vek_dot_u8_scalar(const uint8_t *a, const uint8_t *b, size_t n)
{
    uint64_t sum = 0;
    for (size_t i = 0; i < n; i++) {
        sum += (uint64_t)a[i] * (uint64_t)b[i];
    }
    return (uint32_t)sum;
}

int32_t vek_l2sq_i8_scalar(const int8_t *a, const int8_t *b, size_t n)
{
    int64_t sum = 0;
    for (size_t i = 0; i < n; i++) {
        int32_t diff = (int32_t)a[i] - (int32_t)b[i];
        sum += (int64_t)(diff * diff);
    }
    return (int32_t)sum;
}

uint32_t vek_l2sq_u8_scalar(const uint8_t *a, const uint8_t *b, size_t n)
{
    uint64_t sum = 0;
    for (size_t i = 0; i < n; i++) {
        int32_t diff = (int32_t)a[i] - (int32_t)b[i];
        sum += (uint64_t)(diff * diff);
    }
    return (uint32_t)sum;
}

float vek_cosine_i8_scalar(const int8_t *a, const int8_t *b, size_t n)
{
    int64_t dot = 0;
    int64_t norm_a = 0;
    int64_t norm_b = 0;

    for (size_t i = 0; i < n; i++) {
        int32_t ai = a[i];
        int32_t bi = b[i];
        dot += (int64_t)ai * bi;
        norm_a += (int64_t)ai * ai;
        norm_b += (int64_t)bi * bi;
    }

    return vek_cosine_from_i64(dot, norm_a, norm_b);
}

float vek_cosine_u8_scalar(const uint8_t *a, const uint8_t *b, size_t n)
{
    uint64_t dot = 0;
    uint64_t norm_a = 0;
    uint64_t norm_b = 0;

    for (size_t i = 0; i < n; i++) {
        uint32_t ai = a[i];
        uint32_t bi = b[i];
        dot += (uint64_t)ai * bi;
        norm_a += (uint64_t)ai * ai;
        norm_b += (uint64_t)bi * bi;
    }

    return vek_cosine_from_u64(dot, norm_a, norm_b);
}

/* Binary (1-bit) scalar reference */
int32_t vek_dot_b1_scalar(const uint64_t *a, const uint64_t *b, size_t n)
{
    int32_t sum = 0;
    size_t words = (n + 63) / 64;
    uint64_t rem = n & 63;
    uint64_t mask = (rem == 0) ? ~0ULL : ((1ULL << rem) - 1ULL);
    for (size_t i = 0; i < words; i++) {
        uint64_t and_bits = a[i] & b[i];
        if (i == words - 1) and_bits &= mask; /* ignore padding bits past n */
        sum += vek_popcount64(and_bits);
    }
    return sum;
}

int32_t vek_hamming_b1_scalar(const uint64_t *a, const uint64_t *b, size_t n)
{
    int32_t sum = 0;
    size_t words = (n + 63) / 64;
    uint64_t rem = n & 63;
    uint64_t mask = (rem == 0) ? ~0ULL : ((1ULL << rem) - 1ULL);
    for (size_t i = 0; i < words; i++) {
        uint64_t xor_bits = a[i] ^ b[i];
        if (i == words - 1) xor_bits &= mask; /* ignore padding bits past n */
        sum += vek_popcount64(xor_bits);
    }
    return sum;
}

float vek_cosine_b1_scalar(const uint64_t *a, const uint64_t *b, size_t n)
{
    int32_t dot = 0;
    int32_t norm_a = 0;
    int32_t norm_b = 0;
    size_t words = (n + 63) / 64;
    uint64_t rem = n & 63;
    uint64_t mask = (rem == 0) ? ~0ULL : ((1ULL << rem) - 1ULL);
    for (size_t i = 0; i < words; i++) {
        uint64_t av = a[i], bv = b[i];
        if (i == words - 1) { av &= mask; bv &= mask; } /* ignore padding bits past n */
        uint64_t and_bits = av & bv;
        dot += vek_popcount64(and_bits);
        norm_a += vek_popcount64(av);
        norm_b += vek_popcount64(bv);
    }
    if (norm_a == 0 || norm_b == 0) return 0.0f;
    return (float)dot / (sqrtf((float)norm_a) * sqrtf((float)norm_b));
}

/* ===== f16 Scalar Kernels (convert to f32, then use f32 kernels) ===== */

float vek_dot_f16_scalar(const vek_f16 *a, const vek_f16 *b, size_t n)
{
    float sum = 0.0f;
    float comp = 0.0f;
    for (size_t i = 0; i < n; i++) {
        float prod = vek_f16_to_float(a[i]) * vek_f16_to_float(b[i]);
        if (!isfinite(sum) || !isfinite(prod)) {
            sum += prod;
            comp = 0.0f;
            continue;
        }
        float t = sum + prod;
        /* t can overflow while both inputs are finite. Keeping the old
         * compensation turns inf + (-inf) into NaN. */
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

float vek_l2sq_f16_scalar(const vek_f16 *a, const vek_f16 *b, size_t n)
{
    float sum = 0.0f;
    for (size_t i = 0; i < n; i++) {
        float diff = vek_f16_to_float(a[i]) - vek_f16_to_float(b[i]);
        sum += diff * diff;
    }
    return sum;
}

float vek_cosine_f16_scalar(const vek_f16 *a, const vek_f16 *b, size_t n)
{
    float dot = 0.0f, norm_a = 0.0f, norm_b = 0.0f;
    for (size_t i = 0; i < n; i++) {
        float ai = vek_f16_to_float(a[i]);
        float bi = vek_f16_to_float(b[i]);
        dot += ai * bi;
        norm_a += ai * ai;
        norm_b += bi * bi;
    }
    if (norm_a == 0.0f || norm_b == 0.0f) return 0.0f;
    return dot / (sqrtf(norm_a) * sqrtf(norm_b));
}

/* ===== bf16 Scalar Kernels (convert to f32, then use f32 kernels) ===== */

float vek_dot_bf16_scalar(const vek_bf16 *a, const vek_bf16 *b, size_t n)
{
    float sum = 0.0f;
    float comp = 0.0f;
    for (size_t i = 0; i < n; i++) {
        float prod = vek_bf16_to_float(a[i]) * vek_bf16_to_float(b[i]);
        if (!isfinite(sum) || !isfinite(prod)) {
            sum += prod;
            comp = 0.0f;
            continue;
        }
        float t = sum + prod;
        /* t can overflow while both inputs are finite. Keeping the old
         * compensation turns inf + (-inf) into NaN. */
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

float vek_l2sq_bf16_scalar(const vek_bf16 *a, const vek_bf16 *b, size_t n)
{
    float sum = 0.0f;
    for (size_t i = 0; i < n; i++) {
        float diff = vek_bf16_to_float(a[i]) - vek_bf16_to_float(b[i]);
        sum += diff * diff;
    }
    return sum;
}

float vek_cosine_bf16_scalar(const vek_bf16 *a, const vek_bf16 *b, size_t n)
{
    float dot = 0.0f, norm_a = 0.0f, norm_b = 0.0f;
    for (size_t i = 0; i < n; i++) {
        float ai = vek_bf16_to_float(a[i]);
        float bi = vek_bf16_to_float(b[i]);
        dot += ai * bi;
        norm_a += ai * ai;
        norm_b += bi * bi;
    }
    if (norm_a == 0.0f || norm_b == 0.0f) return 0.0f;
    return dot / (sqrtf(norm_a) * sqrtf(norm_b));
}
