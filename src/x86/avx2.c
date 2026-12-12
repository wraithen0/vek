/**
 * vek - AVX2 intrinsics implementation for x86_64
 * AVX2 (256-bit) vectorized kernels for f32 dot, L2, cosine
 */

#include <immintrin.h>
#include <stddef.h>
#include <stdalign.h>
#include <math.h>
#include "vek.h"
#include "../internal.h"

static int64_t vek_hsum_epi32_x128(__m128i v)
{
    alignas(16) int32_t lanes[4];
    _mm_storeu_si128((__m128i *)lanes, v);
    return (int64_t)lanes[0] + lanes[1] + lanes[2] + lanes[3];
}

static uint64_t vek_hsum_epu32_x128(__m128i v)
{
    alignas(16) uint32_t lanes[4];
    _mm_storeu_si128((__m128i *)lanes, v);
    return (uint64_t)lanes[0] + lanes[1] + lanes[2] + lanes[3];
}

static int64_t vek_hsum_epi32_x256(__m256i v)
{
    __m128i lo = _mm256_castsi256_si128(v);
    __m128i hi = _mm256_extracti128_si256(v, 1);
    return vek_hsum_epi32_x128(_mm_add_epi32(lo, hi));
}

static uint64_t vek_hsum_epu32_x256(__m256i v)
{
    __m128i lo = _mm256_castsi256_si128(v);
    __m128i hi = _mm256_extracti128_si256(v, 1);
    return vek_hsum_epu32_x128(_mm_add_epi32(lo, hi));
}

static void vek_neumaier_add8f(float *sum, float *comp, __m256 p)
{
    alignas(32) float lanes[8];
    _mm256_storeu_ps(lanes, p);
    for (int k = 0; k < 8; k++)
        vek_neumaier_addf(sum, comp, lanes[k]);
}

/* AVX2 dot product: sum(a[i] * b[i])
 * 4 accumulators + 4x unroll, processes 32 floats per iteration */
float vek_dot_f32_avx2(const float *a, const float *b, size_t n)
{
    const size_t simd_width = 8;
    const size_t unroll = 4;
    const size_t block = simd_width * unroll;
    size_t i = 0;
    float sum = 0.0f;
    float comp = 0.0f;

    for (; i + block <= n; i += block) {
        vek_neumaier_add8f(&sum, &comp, _mm256_mul_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i)));
        vek_neumaier_add8f(&sum, &comp, _mm256_mul_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8)));
        vek_neumaier_add8f(&sum, &comp, _mm256_mul_ps(_mm256_loadu_ps(a + i + 16), _mm256_loadu_ps(b + i + 16)));
        vek_neumaier_add8f(&sum, &comp, _mm256_mul_ps(_mm256_loadu_ps(a + i + 24), _mm256_loadu_ps(b + i + 24)));
    }

    for (; i + simd_width <= n; i += simd_width)
        vek_neumaier_add8f(&sum, &comp, _mm256_mul_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i)));

    for (; i < n; i++)
        vek_neumaier_addf(&sum, &comp, a[i] * b[i]);

    return vek_neumaier_finish(sum, comp);
}

/* AVX2 squared L2 distance: sum((a[i] - b[i])^2) */
float vek_l2sq_f32_avx2(const float *a, const float *b, size_t n)
{
    const size_t simd_width = 8;
    const size_t unroll = 4;
    const size_t block = simd_width * unroll;
    size_t i = 0;

    __m256 sum0 = _mm256_setzero_ps();
    __m256 sum1 = _mm256_setzero_ps();
    __m256 sum2 = _mm256_setzero_ps();
    __m256 sum3 = _mm256_setzero_ps();

    for (; i + block <= n; i += block) {
        _mm_prefetch((const char*)(a + i + 32), _MM_HINT_T0);
        _mm_prefetch((const char*)(b + i + 32), _MM_HINT_T0);
        __m256 d0 = _mm256_sub_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i));
        __m256 d1 = _mm256_sub_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8));
        __m256 d2 = _mm256_sub_ps(_mm256_loadu_ps(a + i + 16), _mm256_loadu_ps(b + i + 16));
        __m256 d3 = _mm256_sub_ps(_mm256_loadu_ps(a + i + 24), _mm256_loadu_ps(b + i + 24));
        sum0 = _mm256_fmadd_ps(d0, d0, sum0);
        sum1 = _mm256_fmadd_ps(d1, d1, sum1);
        sum2 = _mm256_fmadd_ps(d2, d2, sum2);
        sum3 = _mm256_fmadd_ps(d3, d3, sum3);
    }

    sum0 = _mm256_add_ps(sum0, sum1);
    sum2 = _mm256_add_ps(sum2, sum3);
    sum0 = _mm256_add_ps(sum0, sum2);
    __m128 hi = _mm256_extractf128_ps(sum0, 1);
    __m128 lo = _mm256_castps256_ps128(sum0);
    __m128 sum = _mm_add_ps(hi, lo);
    sum = _mm_hadd_ps(sum, sum);
    sum = _mm_hadd_ps(sum, sum);
    float sum_scalar = _mm_cvtss_f32(sum);

    for (; i < n; i++) {
        float diff = a[i] - b[i];
        sum_scalar += diff * diff;
    }

    return sum_scalar;
}

float vek_cosine_f32_avx2(const float *a, const float *b, size_t n)
{
    const size_t simd_width = 8;
    const size_t unroll = 4;
    const size_t block = simd_width * unroll;
    size_t i = 0;

    __m256 dot0 = _mm256_setzero_ps(), dot1 = _mm256_setzero_ps();
    __m256 dot2 = _mm256_setzero_ps(), dot3 = _mm256_setzero_ps();
    __m256 na0 = _mm256_setzero_ps(), na1 = _mm256_setzero_ps();
    __m256 na2 = _mm256_setzero_ps(), na3 = _mm256_setzero_ps();
    __m256 nb0 = _mm256_setzero_ps(), nb1 = _mm256_setzero_ps();
    __m256 nb2 = _mm256_setzero_ps(), nb3 = _mm256_setzero_ps();

    for (; i + block <= n; i += block) {
        _mm_prefetch((const char*)(a + i + 32), _MM_HINT_T0);
        _mm_prefetch((const char*)(b + i + 32), _MM_HINT_T0);
        __m256 a0 = _mm256_loadu_ps(a + i);
        __m256 b0 = _mm256_loadu_ps(b + i);
        __m256 a1 = _mm256_loadu_ps(a + i + 8);
        __m256 b1 = _mm256_loadu_ps(b + i + 8);
        __m256 a2 = _mm256_loadu_ps(a + i + 16);
        __m256 b2 = _mm256_loadu_ps(b + i + 16);
        __m256 a3 = _mm256_loadu_ps(a + i + 24);
        __m256 b3 = _mm256_loadu_ps(b + i + 24);
        dot0 = _mm256_fmadd_ps(a0, b0, dot0);
        dot1 = _mm256_fmadd_ps(a1, b1, dot1);
        dot2 = _mm256_fmadd_ps(a2, b2, dot2);
        dot3 = _mm256_fmadd_ps(a3, b3, dot3);
        na0 = _mm256_fmadd_ps(a0, a0, na0);
        na1 = _mm256_fmadd_ps(a1, a1, na1);
        na2 = _mm256_fmadd_ps(a2, a2, na2);
        na3 = _mm256_fmadd_ps(a3, a3, na3);
        nb0 = _mm256_fmadd_ps(b0, b0, nb0);
        nb1 = _mm256_fmadd_ps(b1, b1, nb1);
        nb2 = _mm256_fmadd_ps(b2, b2, nb2);
        nb3 = _mm256_fmadd_ps(b3, b3, nb3);
    }

    dot0 = _mm256_add_ps(_mm256_add_ps(dot0, dot1), _mm256_add_ps(dot2, dot3));
    na0 = _mm256_add_ps(_mm256_add_ps(na0, na1), _mm256_add_ps(na2, na3));
    nb0 = _mm256_add_ps(_mm256_add_ps(nb0, nb1), _mm256_add_ps(nb2, nb3));

    /* Horizontal reduce */
    __m128 hi, lo, s;
    hi = _mm256_extractf128_ps(dot0, 1); lo = _mm256_castps256_ps128(dot0);
    s = _mm_add_ps(hi, lo); s = _mm_hadd_ps(s, s); s = _mm_hadd_ps(s, s);
    float dot_scalar = _mm_cvtss_f32(s);
    hi = _mm256_extractf128_ps(na0, 1); lo = _mm256_castps256_ps128(na0);
    s = _mm_add_ps(hi, lo); s = _mm_hadd_ps(s, s); s = _mm_hadd_ps(s, s);
    float norm_a_scalar = _mm_cvtss_f32(s);
    hi = _mm256_extractf128_ps(nb0, 1); lo = _mm256_castps256_ps128(nb0);
    s = _mm_add_ps(hi, lo); s = _mm_hadd_ps(s, s); s = _mm_hadd_ps(s, s);
    float norm_b_scalar = _mm_cvtss_f32(s);

    for (; i < n; i++) {
        float ai = a[i], bi = b[i];
        dot_scalar += ai * bi;
        norm_a_scalar += ai * ai;
        norm_b_scalar += bi * bi;
    }

    float denom = sqrtf(norm_a_scalar) * sqrtf(norm_b_scalar);
    /* A zero vector on either side is cosine 0, as scalar/SSE2/NEON define
     * it; testing the product of norms would return NaN when the other
     * side has zero from underflow or overflow reaches the product. */
    if (norm_a_scalar == 0.0f || norm_b_scalar == 0.0f)
        return 0.0f;
    return dot_scalar / denom;
}

/* ===== Quantized int8/uint8 variants (AVX2) ===== */

/* AVX2 int8 dot product: sign-extend int8→int16, multiply int16×int16→int32, sum */
int32_t vek_dot_i8_avx2(const int8_t *a, const int8_t *b, size_t n)
{
    const size_t simd_width = 32; /* 256-bit = 32 int8 */
    size_t i = 0;
    int64_t sum64 = 0;
    size_t since_flush = 0;
    __m256i sum_vec = _mm256_setzero_si256();

    for (; i + simd_width <= n; i += simd_width) {
        __m256i a_vec = _mm256_loadu_si256((const __m256i*)(a + i));
        __m256i b_vec = _mm256_loadu_si256((const __m256i*)(b + i));

        /* Sign-extend int8 to int16 (lower 128 bits) */
        __m128i a_lo128 = _mm256_castsi256_si128(a_vec);
        __m128i a_hi128 = _mm256_extracti128_si256(a_vec, 1);
        __m256i a_lo = _mm256_cvtepi8_epi16(a_lo128);
        __m256i a_hi = _mm256_cvtepi8_epi16(a_hi128);

        __m128i b_lo128 = _mm256_castsi256_si128(b_vec);
        __m128i b_hi128 = _mm256_extracti128_si256(b_vec, 1);
        __m256i b_lo = _mm256_cvtepi8_epi16(b_lo128);
        __m256i b_hi = _mm256_cvtepi8_epi16(b_hi128);

        /* Multiply int16 × int16 → int32, accumulate */
        __m256i sum_lo = _mm256_madd_epi16(a_lo, b_lo);
        __m256i sum_hi = _mm256_madd_epi16(a_hi, b_hi);
        sum_vec = _mm256_add_epi32(sum_vec, sum_lo);
        sum_vec = _mm256_add_epi32(sum_vec, sum_hi);
        since_flush += simd_width;
        if (since_flush >= VEK_I32_VEC_FLUSH) {
            sum64 += vek_hsum_epi32_x256(sum_vec);
            sum_vec = _mm256_setzero_si256();
            since_flush = 0;
        }
    }

    sum64 += vek_hsum_epi32_x256(sum_vec);

    for (; i < n; i++)
        sum64 += (int64_t)a[i] * (int64_t)b[i];

    return vek_narrow_i64(sum64);
}

/* AVX2 uint8 dot product: zero-extend uint8→uint16, multiply uint16×uint16→uint32, sum */
uint32_t vek_dot_u8_avx2(const uint8_t *a, const uint8_t *b, size_t n)
{
    const size_t simd_width = 32;
    size_t i = 0;
    uint64_t sum64 = 0;
    size_t since_flush = 0;
    __m256i sum_vec = _mm256_setzero_si256();

    for (; i + simd_width <= n; i += simd_width) {
        __m256i a_vec = _mm256_loadu_si256((const __m256i*)(a + i));
        __m256i b_vec = _mm256_loadu_si256((const __m256i*)(b + i));

        /* Zero-extend uint8 to uint16 (lower 128 bits) */
        __m128i a_lo128 = _mm256_castsi256_si128(a_vec);
        __m128i a_hi128 = _mm256_extracti128_si256(a_vec, 1);
        __m256i a_lo = _mm256_cvtepu8_epi16(a_lo128);
        __m256i a_hi = _mm256_cvtepu8_epi16(a_hi128);

        __m128i b_lo128 = _mm256_castsi256_si128(b_vec);
        __m128i b_hi128 = _mm256_extracti128_si256(b_vec, 1);
        __m256i b_lo = _mm256_cvtepu8_epi16(b_lo128);
        __m256i b_hi = _mm256_cvtepu8_epi16(b_hi128);

        /* Multiply uint16 × uint16 → uint32, accumulate */
        __m256i sum_lo = _mm256_madd_epi16(a_lo, b_lo);
        __m256i sum_hi = _mm256_madd_epi16(a_hi, b_hi);
        sum_vec = _mm256_add_epi32(sum_vec, sum_lo);
        sum_vec = _mm256_add_epi32(sum_vec, sum_hi);
        since_flush += simd_width;
        if (since_flush >= VEK_I32_VEC_FLUSH) {
            sum64 += vek_hsum_epu32_x256(sum_vec);
            sum_vec = _mm256_setzero_si256();
            since_flush = 0;
        }
    }

    sum64 += vek_hsum_epu32_x256(sum_vec);

    for (; i < n; i++)
        sum64 += (uint64_t)a[i] * (uint64_t)b[i];

    return vek_narrow_u64(sum64);
}

/* AVX2 int8 squared L2 distance */
int32_t vek_l2sq_i8_avx2(const int8_t *a, const int8_t *b, size_t n)
{
    const size_t simd_width = 32;
    size_t i = 0;
    int64_t sum64 = 0;
    size_t since_flush = 0;
    __m256i sum_vec = _mm256_setzero_si256();

    for (; i + simd_width <= n; i += simd_width) {
        __m256i a_vec = _mm256_loadu_si256((const __m256i*)(a + i));
        __m256i b_vec = _mm256_loadu_si256((const __m256i*)(b + i));

        /* Convert to 16-bit for subtraction */
        __m256i a_lo = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(a_vec));
        __m256i a_hi = _mm256_cvtepi8_epi16(_mm256_extracti128_si256(a_vec, 1));
        __m256i b_lo = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(b_vec));
        __m256i b_hi = _mm256_cvtepi8_epi16(_mm256_extracti128_si256(b_vec, 1));

        __m256i diff_lo = _mm256_sub_epi16(a_lo, b_lo);
        __m256i diff_hi = _mm256_sub_epi16(a_hi, b_hi);

        __m256i sq_lo = _mm256_madd_epi16(diff_lo, diff_lo);
        __m256i sq_hi = _mm256_madd_epi16(diff_hi, diff_hi);

        sum_vec = _mm256_add_epi32(sum_vec, sq_lo);
        sum_vec = _mm256_add_epi32(sum_vec, sq_hi);
        since_flush += simd_width;
        if (since_flush >= VEK_I32_VEC_FLUSH) {
            sum64 += vek_hsum_epi32_x256(sum_vec);
            sum_vec = _mm256_setzero_si256();
            since_flush = 0;
        }
    }

    sum64 += vek_hsum_epi32_x256(sum_vec);

    for (; i < n; i++) {
        int32_t diff = (int32_t)a[i] - (int32_t)b[i];
        sum64 += (int64_t)(diff * diff);
    }

    return vek_narrow_i64(sum64);
}

/* AVX2 uint8 squared L2 distance */
uint32_t vek_l2sq_u8_avx2(const uint8_t *a, const uint8_t *b, size_t n)
{
    const size_t simd_width = 32;
    size_t i = 0;
    uint64_t sum64 = 0;
    size_t since_flush = 0;
    __m256i sum_vec = _mm256_setzero_si256();

    for (; i + simd_width <= n; i += simd_width) {
        __m256i a_vec = _mm256_loadu_si256((const __m256i*)(a + i));
        __m256i b_vec = _mm256_loadu_si256((const __m256i*)(b + i));

        __m256i a_lo = _mm256_cvtepu8_epi16(_mm256_castsi256_si128(a_vec));
        __m256i a_hi = _mm256_cvtepu8_epi16(_mm256_extracti128_si256(a_vec, 1));
        __m256i b_lo = _mm256_cvtepu8_epi16(_mm256_castsi256_si128(b_vec));
        __m256i b_hi = _mm256_cvtepu8_epi16(_mm256_extracti128_si256(b_vec, 1));

        __m256i diff_lo = _mm256_sub_epi16(a_lo, b_lo);
        __m256i diff_hi = _mm256_sub_epi16(a_hi, b_hi);

        __m256i sq_lo = _mm256_madd_epi16(diff_lo, diff_lo);
        __m256i sq_hi = _mm256_madd_epi16(diff_hi, diff_hi);

        sum_vec = _mm256_add_epi32(sum_vec, sq_lo);
        sum_vec = _mm256_add_epi32(sum_vec, sq_hi);
        since_flush += simd_width;
        if (since_flush >= VEK_I32_VEC_FLUSH) {
            sum64 += vek_hsum_epu32_x256(sum_vec);
            sum_vec = _mm256_setzero_si256();
            since_flush = 0;
        }
    }

    sum64 += vek_hsum_epu32_x256(sum_vec);

    for (; i < n; i++) {
        int32_t diff = (int32_t)a[i] - (int32_t)b[i];
        sum64 += (uint64_t)(diff * diff);
    }

    return vek_narrow_u64(sum64);
}

/* AVX2 int8 cosine similarity */
float vek_cosine_i8_avx2(const int8_t *a, const int8_t *b, size_t n)
{
    const size_t simd_width = 32;
    size_t i = 0;
    int64_t dot64 = 0;
    int64_t norm_a64 = 0;
    int64_t norm_b64 = 0;
    size_t since_flush = 0;

    __m256i dot_vec = _mm256_setzero_si256();
    __m256i norm_a_vec = _mm256_setzero_si256();
    __m256i norm_b_vec = _mm256_setzero_si256();

    for (; i + simd_width <= n; i += simd_width) {
        __m256i a_vec = _mm256_loadu_si256((const __m256i*)(a + i));
        __m256i b_vec = _mm256_loadu_si256((const __m256i*)(b + i));

        /* dot product: sign-extend int8→int16, madd_epi16 multiply+pairwise-add */
        __m128i a_lo128 = _mm256_castsi256_si128(a_vec);
        __m128i a_hi128 = _mm256_extracti128_si256(a_vec, 1);
        __m256i a_lo = _mm256_cvtepi8_epi16(a_lo128);
        __m256i a_hi = _mm256_cvtepi8_epi16(a_hi128);

        __m128i b_lo128 = _mm256_castsi256_si128(b_vec);
        __m128i b_hi128 = _mm256_extracti128_si256(b_vec, 1);
        __m256i b_lo = _mm256_cvtepi8_epi16(b_lo128);
        __m256i b_hi = _mm256_cvtepi8_epi16(b_hi128);

        __m256i dot_lo = _mm256_madd_epi16(a_lo, b_lo);
        __m256i dot_hi = _mm256_madd_epi16(a_hi, b_hi);
        dot_vec = _mm256_add_epi32(dot_vec, dot_lo);
        dot_vec = _mm256_add_epi32(dot_vec, dot_hi);

        /* norm a — reuse sign-extended a_lo, a_hi from dot product */
        __m256i sq_a_lo = _mm256_madd_epi16(a_lo, a_lo);
        __m256i sq_a_hi = _mm256_madd_epi16(a_hi, a_hi);
        norm_a_vec = _mm256_add_epi32(norm_a_vec, sq_a_lo);
        norm_a_vec = _mm256_add_epi32(norm_a_vec, sq_a_hi);

        /* norm b — reuse sign-extended b_lo, b_hi from dot product */
        __m256i sq_b_lo = _mm256_madd_epi16(b_lo, b_lo);
        __m256i sq_b_hi = _mm256_madd_epi16(b_hi, b_hi);
        norm_b_vec = _mm256_add_epi32(norm_b_vec, sq_b_lo);
        norm_b_vec = _mm256_add_epi32(norm_b_vec, sq_b_hi);
        since_flush += simd_width;
        if (since_flush >= VEK_I32_VEC_FLUSH) {
            dot64 += vek_hsum_epi32_x256(dot_vec);
            norm_a64 += vek_hsum_epi32_x256(norm_a_vec);
            norm_b64 += vek_hsum_epi32_x256(norm_b_vec);
            dot_vec = norm_a_vec = norm_b_vec = _mm256_setzero_si256();
            since_flush = 0;
        }
    }

    dot64 += vek_hsum_epi32_x256(dot_vec);
    norm_a64 += vek_hsum_epi32_x256(norm_a_vec);
    norm_b64 += vek_hsum_epi32_x256(norm_b_vec);

    for (; i < n; i++) {
        int32_t ai = a[i];
        int32_t bi = b[i];
        dot64 += (int64_t)ai * bi;
        norm_a64 += (int64_t)ai * ai;
        norm_b64 += (int64_t)bi * bi;
    }

    return vek_cosine_from_i64(dot64, norm_a64, norm_b64);
}

/* AVX2 uint8 cosine similarity */
float vek_cosine_u8_avx2(const uint8_t *a, const uint8_t *b, size_t n)
{
    const size_t simd_width = 32;
    size_t i = 0;
    uint64_t dot64 = 0;
    uint64_t norm_a64 = 0;
    uint64_t norm_b64 = 0;
    size_t since_flush = 0;

    __m256i dot_vec = _mm256_setzero_si256();
    __m256i norm_a_vec = _mm256_setzero_si256();
    __m256i norm_b_vec = _mm256_setzero_si256();

    for (; i + simd_width <= n; i += simd_width) {
        __m256i a_vec = _mm256_loadu_si256((const __m256i*)(a + i));
        __m256i b_vec = _mm256_loadu_si256((const __m256i*)(b + i));

        /* dot product - use cvtepu8_epi16 then madd_epi16 on u16 data */
        __m128i a_lo128 = _mm256_castsi256_si128(a_vec);
        __m128i a_hi128 = _mm256_extracti128_si256(a_vec, 1);
        __m256i a_lo = _mm256_cvtepu8_epi16(a_lo128);
        __m256i a_hi = _mm256_cvtepu8_epi16(a_hi128);

        __m128i b_lo128 = _mm256_castsi256_si128(b_vec);
        __m128i b_hi128 = _mm256_extracti128_si256(b_vec, 1);
        __m256i b_lo = _mm256_cvtepu8_epi16(b_lo128);
        __m256i b_hi = _mm256_cvtepu8_epi16(b_hi128);

        __m256i dot_lo = _mm256_madd_epi16(a_lo, b_lo);
        __m256i dot_hi = _mm256_madd_epi16(a_hi, b_hi);
        dot_vec = _mm256_add_epi32(dot_vec, dot_lo);
        dot_vec = _mm256_add_epi32(dot_vec, dot_hi);

        /* norm a */
        __m256i sq_a_lo = _mm256_madd_epi16(a_lo, a_lo);
        __m256i sq_a_hi = _mm256_madd_epi16(a_hi, a_hi);
        norm_a_vec = _mm256_add_epi32(norm_a_vec, sq_a_lo);
        norm_a_vec = _mm256_add_epi32(norm_a_vec, sq_a_hi);

        /* norm b */
        __m256i sq_b_lo = _mm256_madd_epi16(b_lo, b_lo);
        __m256i sq_b_hi = _mm256_madd_epi16(b_hi, b_hi);
        norm_b_vec = _mm256_add_epi32(norm_b_vec, sq_b_lo);
        norm_b_vec = _mm256_add_epi32(norm_b_vec, sq_b_hi);
        since_flush += simd_width;
        if (since_flush >= VEK_I32_VEC_FLUSH) {
            dot64 += vek_hsum_epu32_x256(dot_vec);
            norm_a64 += vek_hsum_epu32_x256(norm_a_vec);
            norm_b64 += vek_hsum_epu32_x256(norm_b_vec);
            dot_vec = norm_a_vec = norm_b_vec = _mm256_setzero_si256();
            since_flush = 0;
        }
    }

    dot64 += vek_hsum_epu32_x256(dot_vec);
    norm_a64 += vek_hsum_epu32_x256(norm_a_vec);
    norm_b64 += vek_hsum_epu32_x256(norm_b_vec);

    for (; i < n; i++) {
        uint32_t ai = a[i];
        uint32_t bi = b[i];
        dot64 += (uint64_t)ai * bi;
        norm_a64 += (uint64_t)ai * ai;
        norm_b64 += (uint64_t)bi * bi;
    }

    return vek_cosine_from_u64(dot64, norm_a64, norm_b64);
}
/* ===== Binary (1-bit) variants - fall back to scalar for AVX2 ===== */
/* AVX2 lacks 64-bit popcnt; use scalar fallback */

int32_t vek_dot_b1_avx2(const uint64_t *a, const uint64_t *b, size_t n)
{
    return vek_dot_b1_scalar(a, b, n);
}

int32_t vek_hamming_b1_avx2(const uint64_t *a, const uint64_t *b, size_t n)
{
    return vek_hamming_b1_scalar(a, b, n);
}

float vek_cosine_b1_avx2(const uint64_t *a, const uint64_t *b, size_t n)
{
    return vek_cosine_b1_scalar(a, b, n);
}
