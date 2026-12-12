/**  
 * vek - AVX-512 intrinsics implementation for x86_64
 * AVX-512F (512-bit) vectorized kernels for f32 dot, L2, cosine
 *
 * Note: Requires AVX-512F. Falls back to AVX2 if not available at runtime.
 */

#include <immintrin.h>
#include <stdalign.h>
#include <stddef.h>
#include <stdint.h>
#include <math.h>
#include "vek.h"
#include "../internal.h"

/* Sum int32 lanes in int64. _mm512_reduce_add_epi32 is a signed C
 * reduction and UBSan flags it once the lanes no longer fit in int32. */
static int64_t vek_hsum_epi32(__m512i v)
{
    alignas(64) int32_t lanes[16];
    _mm512_storeu_si512(lanes, v);
    int64_t s = 0;
    for (int k = 0; k < 16; k++)
        s += (int64_t)lanes[k];
    return s;
}

static uint64_t vek_hsum_epu32_x512(__m512i v)
{
    alignas(64) uint32_t lanes[16];
    _mm512_storeu_si512(lanes, v);
    uint64_t s = 0;
    for (int k = 0; k < 16; k++)
        s += (uint64_t)lanes[k];
    return s;
}

static void vek_neumaier_add16f(float *sum, float *comp, __m512 p)
{
    alignas(64) float lanes[16];
    _mm512_storeu_ps(lanes, p);
    for (int k = 0; k < 16; k++)
        vek_neumaier_addf(sum, comp, lanes[k]);
}

/* AVX-512 dot product: sum(a[i] * b[i])
 * 4 accumulators + 4x unroll to hide FMA latency (5 cycles, 2 units/cycle)
 * Processes 64 floats (256 bytes) per iteration */
float vek_dot_f32_avx512(const float *a, const float *b, size_t n)
{
    const size_t simd_width = 16;
    const size_t unroll = 4;
    const size_t block = simd_width * unroll; /* 64 floats */
    size_t i = 0;
    float sum = 0.0f;
    float comp = 0.0f;

    for (; i + block <= n; i += block) {
        vek_neumaier_add16f(&sum, &comp, _mm512_mul_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i)));
        vek_neumaier_add16f(&sum, &comp, _mm512_mul_ps(_mm512_loadu_ps(a + i + 16), _mm512_loadu_ps(b + i + 16)));
        vek_neumaier_add16f(&sum, &comp, _mm512_mul_ps(_mm512_loadu_ps(a + i + 32), _mm512_loadu_ps(b + i + 32)));
        vek_neumaier_add16f(&sum, &comp, _mm512_mul_ps(_mm512_loadu_ps(a + i + 48), _mm512_loadu_ps(b + i + 48)));
    }

    for (; i + simd_width <= n; i += simd_width)
        vek_neumaier_add16f(&sum, &comp, _mm512_mul_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i)));

    if (i < n) {
        __mmask16 mask = (__mmask16)((1u << (unsigned)(n - i)) - 1u);
        __m512 a_vec = _mm512_maskz_loadu_ps(mask, a + i);
        __m512 b_vec = _mm512_maskz_loadu_ps(mask, b + i);
        vek_neumaier_add16f(&sum, &comp, _mm512_mul_ps(a_vec, b_vec));
    }

    return vek_neumaier_finish(sum, comp);
}

/* AVX-512 squared L2 distance: sum((a[i] - b[i])^2) */
float vek_l2sq_f32_avx512(const float *a, const float *b, size_t n)
{
    const size_t simd_width = 16;
    const size_t unroll = 4;
    const size_t block = simd_width * unroll;
    size_t i = 0;

    __m512 sum0 = _mm512_setzero_ps();
    __m512 sum1 = _mm512_setzero_ps();
    __m512 sum2 = _mm512_setzero_ps();
    __m512 sum3 = _mm512_setzero_ps();

    for (; i + block <= n; i += block) {
        _mm_prefetch((const char*)(a + i + 64), _MM_HINT_T0);
        _mm_prefetch((const char*)(b + i + 64), _MM_HINT_T0);
        __m512 d0 = _mm512_sub_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i));
        __m512 d1 = _mm512_sub_ps(_mm512_loadu_ps(a + i + 16), _mm512_loadu_ps(b + i + 16));
        __m512 d2 = _mm512_sub_ps(_mm512_loadu_ps(a + i + 32), _mm512_loadu_ps(b + i + 32));
        __m512 d3 = _mm512_sub_ps(_mm512_loadu_ps(a + i + 48), _mm512_loadu_ps(b + i + 48));
        sum0 = _mm512_fmadd_ps(d0, d0, sum0);
        sum1 = _mm512_fmadd_ps(d1, d1, sum1);
        sum2 = _mm512_fmadd_ps(d2, d2, sum2);
        sum3 = _mm512_fmadd_ps(d3, d3, sum3);
    }

    for (; i + simd_width <= n; i += simd_width) {
        __m512 d0 = _mm512_sub_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i));
        sum0 = _mm512_fmadd_ps(d0, d0, sum0);
    }

    sum0 = _mm512_add_ps(sum0, sum1);
    sum2 = _mm512_add_ps(sum2, sum3);
    sum0 = _mm512_add_ps(sum0, sum2);
    float sum_scalar = _mm512_reduce_add_ps(sum0);

    if (i < n) {
        __mmask16 mask = (__mmask16)((1u << (unsigned)(n - i)) - 1u);
        __m512 a_vec = _mm512_maskz_loadu_ps(mask, a + i);
        __m512 b_vec = _mm512_maskz_loadu_ps(mask, b + i);
        __m512 diff = _mm512_sub_ps(a_vec, b_vec);
        sum_scalar += _mm512_reduce_add_ps(_mm512_mul_ps(diff, diff));
    }

    return sum_scalar;
}

/* AVX-512 cosine similarity: (a·b) / (||a|| * ||b||) */
float vek_cosine_f32_avx512(const float *a, const float *b, size_t n)
{
    const size_t simd_width = 16;
    const size_t unroll = 4;
    const size_t block = simd_width * unroll;
    size_t i = 0;

    __m512 dot0 = _mm512_setzero_ps(), dot1 = _mm512_setzero_ps();
    __m512 dot2 = _mm512_setzero_ps(), dot3 = _mm512_setzero_ps();
    __m512 na0 = _mm512_setzero_ps(), na1 = _mm512_setzero_ps();
    __m512 na2 = _mm512_setzero_ps(), na3 = _mm512_setzero_ps();
    __m512 nb0 = _mm512_setzero_ps(), nb1 = _mm512_setzero_ps();
    __m512 nb2 = _mm512_setzero_ps(), nb3 = _mm512_setzero_ps();

    for (; i + block <= n; i += block) {
        _mm_prefetch((const char*)(a + i + 64), _MM_HINT_T0);
        _mm_prefetch((const char*)(b + i + 64), _MM_HINT_T0);
        __m512 a0 = _mm512_loadu_ps(a + i);
        __m512 b0 = _mm512_loadu_ps(b + i);
        __m512 a1 = _mm512_loadu_ps(a + i + 16);
        __m512 b1 = _mm512_loadu_ps(b + i + 16);
        __m512 a2 = _mm512_loadu_ps(a + i + 32);
        __m512 b2 = _mm512_loadu_ps(b + i + 32);
        __m512 a3 = _mm512_loadu_ps(a + i + 48);
        __m512 b3 = _mm512_loadu_ps(b + i + 48);
        dot0 = _mm512_fmadd_ps(a0, b0, dot0);
        dot1 = _mm512_fmadd_ps(a1, b1, dot1);
        dot2 = _mm512_fmadd_ps(a2, b2, dot2);
        dot3 = _mm512_fmadd_ps(a3, b3, dot3);
        na0 = _mm512_fmadd_ps(a0, a0, na0);
        na1 = _mm512_fmadd_ps(a1, a1, na1);
        na2 = _mm512_fmadd_ps(a2, a2, na2);
        na3 = _mm512_fmadd_ps(a3, a3, na3);
        nb0 = _mm512_fmadd_ps(b0, b0, nb0);
        nb1 = _mm512_fmadd_ps(b1, b1, nb1);
        nb2 = _mm512_fmadd_ps(b2, b2, nb2);
        nb3 = _mm512_fmadd_ps(b3, b3, nb3);
    }

    for (; i + simd_width <= n; i += simd_width) {
        __m512 av = _mm512_loadu_ps(a + i);
        __m512 bv = _mm512_loadu_ps(b + i);
        dot0 = _mm512_fmadd_ps(av, bv, dot0);
        na0 = _mm512_fmadd_ps(av, av, na0);
        nb0 = _mm512_fmadd_ps(bv, bv, nb0);
    }

    dot0 = _mm512_add_ps(_mm512_add_ps(dot0, dot1), _mm512_add_ps(dot2, dot3));
    na0 = _mm512_add_ps(_mm512_add_ps(na0, na1), _mm512_add_ps(na2, na3));
    nb0 = _mm512_add_ps(_mm512_add_ps(nb0, nb1), _mm512_add_ps(nb2, nb3));
    float dot_scalar = _mm512_reduce_add_ps(dot0);
    float norm_a_scalar = _mm512_reduce_add_ps(na0);
    float norm_b_scalar = _mm512_reduce_add_ps(nb0);

    if (i < n) {
        __mmask16 mask = (__mmask16)((1u << (unsigned)(n - i)) - 1u);
        __m512 av = _mm512_maskz_loadu_ps(mask, a + i);
        __m512 bv = _mm512_maskz_loadu_ps(mask, b + i);
        dot_scalar += _mm512_reduce_add_ps(_mm512_mul_ps(av, bv));
        norm_a_scalar += _mm512_reduce_add_ps(_mm512_mul_ps(av, av));
        norm_b_scalar += _mm512_reduce_add_ps(_mm512_mul_ps(bv, bv));
    }

    /* Same contract as scalar/SSE2/NEON/AVX2: either zero norm means 0,
     * tested on the norms, not on their product. */
    if (norm_a_scalar == 0.0f || norm_b_scalar == 0.0f)
        return 0.0f;
    return dot_scalar / (sqrtf(norm_a_scalar) * sqrtf(norm_b_scalar));
}

/* ===== Quantized int8/uint8 variants (AVX-512 with VNNI) ===== */

/* AVX-512 VNNI int8 dot product using _mm512_dpbusd_epi32 with bias correction */
/* VNNI: _mm512_dpbusd_epi32(dst, a_u8, b_s8) where a is unsigned, b is signed */
/* For int8: dot = sum(a[i]*b[i]) = sum((a[i]+128)*b[i]) - 128*sum(b[i]) */
int32_t vek_dot_i8_avx512(const int8_t *a, const int8_t *b, size_t n)
{
    const size_t simd_width = 64; /* 512-bit = 64 int8 */
    size_t i = 0;
    int64_t sum = 0;
    int64_t b_sum = 0;
    size_t since_flush = 0;
    __m512i sum_vec = _mm512_setzero_si512();
    __m512i b_sum_vec = _mm512_setzero_si512();

    for (; i + simd_width <= n; i += simd_width) {
        __m512i a_vec = _mm512_loadu_si512((const __m512i*)(a + i));
        __m512i b_vec = _mm512_loadu_si512((const __m512i*)(b + i));

        /* Bias a by +128 to convert to unsigned range for VNNI.
         * Use 0x80 byte pattern to avoid signed char overflow (128 -> -128). */
        __m512i a_biased = _mm512_add_epi8(a_vec, _mm512_set1_epi8(-128));
        sum_vec = _mm512_dpbusd_epi32(sum_vec, a_biased, b_vec);

        /* Accumulate sum(b) for correction term - use 128-bit extracts */
        __m128i b_lo128 = _mm512_castsi512_si128(b_vec);
        __m128i b_hi128 = _mm512_extracti32x4_epi32(b_vec, 1);
        __m128i b_lo2_128 = _mm512_extracti32x4_epi32(b_vec, 2);
        __m128i b_hi2_128 = _mm512_extracti32x4_epi32(b_vec, 3);

        __m512i b_lo = _mm512_cvtepi8_epi32(b_lo128);
        __m512i b_hi = _mm512_cvtepi8_epi32(b_hi128);
        __m512i b_lo2 = _mm512_cvtepi8_epi32(b_lo2_128);
        __m512i b_hi2 = _mm512_cvtepi8_epi32(b_hi2_128);

        b_sum_vec = _mm512_add_epi32(b_sum_vec, b_lo);
        b_sum_vec = _mm512_add_epi32(b_sum_vec, b_hi);
        b_sum_vec = _mm512_add_epi32(b_sum_vec, b_lo2);
        b_sum_vec = _mm512_add_epi32(b_sum_vec, b_hi2);
        since_flush += simd_width;
        if (since_flush >= VEK_I32_VEC_FLUSH) {
            sum += vek_hsum_epi32(sum_vec);
            b_sum += vek_hsum_epi32(b_sum_vec);
            sum_vec = b_sum_vec = _mm512_setzero_si512();
            since_flush = 0;
        }
    }

    sum += vek_hsum_epi32(sum_vec);
    sum -= 128LL * (b_sum + vek_hsum_epi32(b_sum_vec));

    for (; i < n; i++)
        sum += (int64_t)a[i] * (int64_t)b[i];

    return vek_narrow_i64(sum);
}

/* AVX-512 uint8 dot product using mullo_epi32 on widened data */
uint32_t vek_dot_u8_avx512(const uint8_t *a, const uint8_t *b, size_t n)
{
    const size_t simd_width = 64;
    size_t i = 0;
    uint64_t sum64 = 0;
    size_t since_flush = 0;
    __m512i sum_vec = _mm512_setzero_si512();

    for (; i + simd_width <= n; i += simd_width) {
        __m512i a_vec = _mm512_loadu_si512((const __m512i*)(a + i));
        __m512i b_vec = _mm512_loadu_si512((const __m512i*)(b + i));

        __m128i a_lo128 = _mm512_castsi512_si128(a_vec);
        __m128i a_hi128 = _mm512_extracti32x4_epi32(a_vec, 1);
        __m128i a_lo2_128 = _mm512_extracti32x4_epi32(a_vec, 2);
        __m128i a_hi2_128 = _mm512_extracti32x4_epi32(a_vec, 3);

        __m128i b_lo128 = _mm512_castsi512_si128(b_vec);
        __m128i b_hi128 = _mm512_extracti32x4_epi32(b_vec, 1);
        __m128i b_lo2_128 = _mm512_extracti32x4_epi32(b_vec, 2);
        __m128i b_hi2_128 = _mm512_extracti32x4_epi32(b_vec, 3);

        __m256i a_lo256 = _mm256_cvtepu8_epi16(a_lo128);
        __m256i a_hi256 = _mm256_cvtepu8_epi16(a_hi128);
        __m256i a_lo2_256 = _mm256_cvtepu8_epi16(a_lo2_128);
        __m256i a_hi2_256 = _mm256_cvtepu8_epi16(a_hi2_128);

        __m256i b_lo256 = _mm256_cvtepu8_epi16(b_lo128);
        __m256i b_hi256 = _mm256_cvtepu8_epi16(b_hi128);
        __m256i b_lo2_256 = _mm256_cvtepu8_epi16(b_lo2_128);
        __m256i b_hi2_256 = _mm256_cvtepu8_epi16(b_hi2_128);

        __m512i a_lo = _mm512_cvtepu16_epi32(a_lo256);
        __m512i a_hi = _mm512_cvtepu16_epi32(a_hi256);
        __m512i a_lo2 = _mm512_cvtepu16_epi32(a_lo2_256);
        __m512i a_hi2 = _mm512_cvtepu16_epi32(a_hi2_256);

        __m512i b_lo = _mm512_cvtepu16_epi32(b_lo256);
        __m512i b_hi = _mm512_cvtepu16_epi32(b_hi256);
        __m512i b_lo2 = _mm512_cvtepu16_epi32(b_lo2_256);
        __m512i b_hi2 = _mm512_cvtepu16_epi32(b_hi2_256);

        sum_vec = _mm512_add_epi32(sum_vec, _mm512_mullo_epi32(a_lo, b_lo));
        sum_vec = _mm512_add_epi32(sum_vec, _mm512_mullo_epi32(a_hi, b_hi));
        sum_vec = _mm512_add_epi32(sum_vec, _mm512_mullo_epi32(a_lo2, b_lo2));
        sum_vec = _mm512_add_epi32(sum_vec, _mm512_mullo_epi32(a_hi2, b_hi2));
        since_flush += simd_width;
        if (since_flush >= VEK_I32_VEC_FLUSH) {
            sum64 += vek_hsum_epu32_x512(sum_vec);
            sum_vec = _mm512_setzero_si512();
            since_flush = 0;
        }
    }

    sum64 += vek_hsum_epu32_x512(sum_vec);

    for (; i < n; i++)
        sum64 += (uint64_t)a[i] * (uint64_t)b[i];

    return vek_narrow_u64(sum64);
}

/* AVX-512 int8 squared L2 distance */
int32_t vek_l2sq_i8_avx512(const int8_t *a, const int8_t *b, size_t n)
{
    const size_t simd_width = 64;
    size_t i = 0;
    int64_t sum = 0;
    size_t since_flush = 0;
    __m512i sum_vec = _mm512_setzero_si512();

    for (; i + simd_width <= n; i += simd_width) {
        __m512i a_vec = _mm512_loadu_si512((const __m512i*)(a + i));
        __m512i b_vec = _mm512_loadu_si512((const __m512i*)(b + i));

        /* Convert to 16-bit for subtraction - use 128-bit extracts */
        __m128i a_lo128 = _mm512_castsi512_si128(a_vec);
        __m128i a_hi128 = _mm512_extracti32x4_epi32(a_vec, 1);
        __m128i a_lo2_128 = _mm512_extracti32x4_epi32(a_vec, 2);
        __m128i a_hi2_128 = _mm512_extracti32x4_epi32(a_vec, 3);

        __m128i b_lo128 = _mm512_castsi512_si128(b_vec);
        __m128i b_hi128 = _mm512_extracti32x4_epi32(b_vec, 1);
        __m128i b_lo2_128 = _mm512_extracti32x4_epi32(b_vec, 2);
        __m128i b_hi2_128 = _mm512_extracti32x4_epi32(b_vec, 3);

        __m256i a_lo256 = _mm256_cvtepi8_epi16(a_lo128);
        __m256i a_hi256 = _mm256_cvtepi8_epi16(a_hi128);
        __m256i a_lo2_256 = _mm256_cvtepi8_epi16(a_lo2_128);
        __m256i a_hi2_256 = _mm256_cvtepi8_epi16(a_hi2_128);

        __m256i b_lo256 = _mm256_cvtepi8_epi16(b_lo128);
        __m256i b_hi256 = _mm256_cvtepi8_epi16(b_hi128);
        __m256i b_lo2_256 = _mm256_cvtepi8_epi16(b_lo2_128);
        __m256i b_hi2_256 = _mm256_cvtepi8_epi16(b_hi2_128);

        __m512i a_lo = _mm512_cvtepi16_epi32(a_lo256);
        __m512i a_hi = _mm512_cvtepi16_epi32(a_hi256);
        __m512i a_lo2 = _mm512_cvtepi16_epi32(a_lo2_256);
        __m512i a_hi2 = _mm512_cvtepi16_epi32(a_hi2_256);

        __m512i b_lo = _mm512_cvtepi16_epi32(b_lo256);
        __m512i b_hi = _mm512_cvtepi16_epi32(b_hi256);
        __m512i b_lo2 = _mm512_cvtepi16_epi32(b_lo2_256);
        __m512i b_hi2 = _mm512_cvtepi16_epi32(b_hi2_256);

        __m512i diff_lo = _mm512_sub_epi32(a_lo, b_lo);
        __m512i diff_hi = _mm512_sub_epi32(a_hi, b_hi);
        __m512i diff_lo2 = _mm512_sub_epi32(a_lo2, b_lo2);
        __m512i diff_hi2 = _mm512_sub_epi32(a_hi2, b_hi2);

        /* Square using mullo + add (no madd_epi32 instruction) */
        __m512i sq_lo = _mm512_mullo_epi32(diff_lo, diff_lo);
        __m512i sq_hi = _mm512_mullo_epi32(diff_hi, diff_hi);
        __m512i sq_lo2 = _mm512_mullo_epi32(diff_lo2, diff_lo2);
        __m512i sq_hi2 = _mm512_mullo_epi32(diff_hi2, diff_hi2);

        sum_vec = _mm512_add_epi32(sum_vec, sq_lo);
        sum_vec = _mm512_add_epi32(sum_vec, sq_hi);
        sum_vec = _mm512_add_epi32(sum_vec, sq_lo2);
        sum_vec = _mm512_add_epi32(sum_vec, sq_hi2);
        since_flush += simd_width;
        if (since_flush >= VEK_I32_VEC_FLUSH) {
            sum += vek_hsum_epi32(sum_vec);
            sum_vec = _mm512_setzero_si512();
            since_flush = 0;
        }
    }

    sum += vek_hsum_epi32(sum_vec);

    for (; i < n; i++) {
        int64_t diff = (int64_t)a[i] - (int64_t)b[i];
        sum += diff * diff;
    }

    return vek_narrow_i64(sum);
}

/* AVX-512 uint8 squared L2 distance */
uint32_t vek_l2sq_u8_avx512(const uint8_t *a, const uint8_t *b, size_t n)
{
    const size_t simd_width = 64;
    size_t i = 0;
    uint64_t sum64 = 0;
    size_t since_flush = 0;
    __m512i sum_vec = _mm512_setzero_si512();

    for (; i + simd_width <= n; i += simd_width) {
        __m512i a_vec = _mm512_loadu_si512((const __m512i*)(a + i));
        __m512i b_vec = _mm512_loadu_si512((const __m512i*)(b + i));

        __m128i a_lo128 = _mm512_castsi512_si128(a_vec);
        __m128i a_hi128 = _mm512_extracti32x4_epi32(a_vec, 1);
        __m128i a_lo2_128 = _mm512_extracti32x4_epi32(a_vec, 2);
        __m128i a_hi2_128 = _mm512_extracti32x4_epi32(a_vec, 3);

        __m128i b_lo128 = _mm512_castsi512_si128(b_vec);
        __m128i b_hi128 = _mm512_extracti32x4_epi32(b_vec, 1);
        __m128i b_lo2_128 = _mm512_extracti32x4_epi32(b_vec, 2);
        __m128i b_hi2_128 = _mm512_extracti32x4_epi32(b_vec, 3);

        __m256i a_lo256 = _mm256_cvtepu8_epi16(a_lo128);
        __m256i a_hi256 = _mm256_cvtepu8_epi16(a_hi128);
        __m256i a_lo2_256 = _mm256_cvtepu8_epi16(a_lo2_128);
        __m256i a_hi2_256 = _mm256_cvtepu8_epi16(a_hi2_128);

        __m256i b_lo256 = _mm256_cvtepu8_epi16(b_lo128);
        __m256i b_hi256 = _mm256_cvtepu8_epi16(b_hi128);
        __m256i b_lo2_256 = _mm256_cvtepu8_epi16(b_lo2_128);
        __m256i b_hi2_256 = _mm256_cvtepu8_epi16(b_hi2_128);

        __m512i a_lo = _mm512_cvtepu16_epi32(a_lo256);
        __m512i a_hi = _mm512_cvtepu16_epi32(a_hi256);
        __m512i a_lo2 = _mm512_cvtepu16_epi32(a_lo2_256);
        __m512i a_hi2 = _mm512_cvtepu16_epi32(a_hi2_256);

        __m512i b_lo = _mm512_cvtepu16_epi32(b_lo256);
        __m512i b_hi = _mm512_cvtepu16_epi32(b_hi256);
        __m512i b_lo2 = _mm512_cvtepu16_epi32(b_lo2_256);
        __m512i b_hi2 = _mm512_cvtepu16_epi32(b_hi2_256);

        __m512i diff_lo = _mm512_sub_epi32(a_lo, b_lo);
        __m512i diff_hi = _mm512_sub_epi32(a_hi, b_hi);
        __m512i diff_lo2 = _mm512_sub_epi32(a_lo2, b_lo2);
        __m512i diff_hi2 = _mm512_sub_epi32(a_hi2, b_hi2);

        /* Square using mullo + add (no madd_epi32 instruction) */
        __m512i sq_lo = _mm512_mullo_epi32(diff_lo, diff_lo);
        __m512i sq_hi = _mm512_mullo_epi32(diff_hi, diff_hi);
        __m512i sq_lo2 = _mm512_mullo_epi32(diff_lo2, diff_lo2);
        __m512i sq_hi2 = _mm512_mullo_epi32(diff_hi2, diff_hi2);

        sum_vec = _mm512_add_epi32(sum_vec, sq_lo);
        sum_vec = _mm512_add_epi32(sum_vec, sq_hi);
        sum_vec = _mm512_add_epi32(sum_vec, sq_lo2);
        sum_vec = _mm512_add_epi32(sum_vec, sq_hi2);
        since_flush += simd_width;
        if (since_flush >= VEK_I32_VEC_FLUSH) {
            sum64 += vek_hsum_epu32_x512(sum_vec);
            sum_vec = _mm512_setzero_si512();
            since_flush = 0;
        }
    }

    sum64 += vek_hsum_epu32_x512(sum_vec);

    for (; i < n; i++) {
        int32_t diff = (int32_t)a[i] - (int32_t)b[i];
        sum64 += (uint64_t)(diff * diff);
    }

    return vek_narrow_u64(sum64);
}

/* AVX-512 VNNI int8 cosine similarity */
float vek_cosine_i8_avx512(const int8_t *a, const int8_t *b, size_t n)
{
    const size_t simd_width = 64;
    size_t i = 0;
    int64_t dot_scalar = 0;
    int64_t norm_a_scalar = 0;
    int64_t norm_b_scalar = 0;
    int64_t b_sum_scalar = 0;
    size_t since_flush = 0;

    __m512i dot_vec = _mm512_setzero_si512();
    __m512i norm_a_vec = _mm512_setzero_si512();
    __m512i norm_b_vec = _mm512_setzero_si512();
    __m512i b_sum_vec = _mm512_setzero_si512();

    for (; i + simd_width <= n; i += simd_width) {
        __m512i a_vec = _mm512_loadu_si512((const __m512i*)(a + i));
        __m512i b_vec = _mm512_loadu_si512((const __m512i*)(b + i));

        /* dot product using VNNI with bias correction */
        __m512i a_biased = _mm512_add_epi8(a_vec, _mm512_set1_epi8(-128));
        dot_vec = _mm512_dpbusd_epi32(dot_vec, a_biased, b_vec);

        /* Accumulate sum(b) for dot correction - use 128-bit extracts */
        __m128i b_lo128 = _mm512_castsi512_si128(b_vec);
        __m128i b_hi128 = _mm512_extracti32x4_epi32(b_vec, 1);
        __m128i b_lo2_128 = _mm512_extracti32x4_epi32(b_vec, 2);
        __m128i b_hi2_128 = _mm512_extracti32x4_epi32(b_vec, 3);

        __m512i b_lo = _mm512_cvtepi8_epi32(b_lo128);
        __m512i b_hi = _mm512_cvtepi8_epi32(b_hi128);
        __m512i b_lo2 = _mm512_cvtepi8_epi32(b_lo2_128);
        __m512i b_hi2 = _mm512_cvtepi8_epi32(b_hi2_128);

        b_sum_vec = _mm512_add_epi32(b_sum_vec, b_lo);
        b_sum_vec = _mm512_add_epi32(b_sum_vec, b_hi);
        b_sum_vec = _mm512_add_epi32(b_sum_vec, b_lo2);
        b_sum_vec = _mm512_add_epi32(b_sum_vec, b_hi2);

        /* norm a - convert to 16-bit, square with madd */
        __m128i a_lo128 = _mm512_castsi512_si128(a_vec);
        __m128i a_hi128 = _mm512_extracti32x4_epi32(a_vec, 1);
        __m128i a_lo2_128 = _mm512_extracti32x4_epi32(a_vec, 2);
        __m128i a_hi2_128 = _mm512_extracti32x4_epi32(a_vec, 3);

        __m256i a_lo256 = _mm256_cvtepi8_epi16(a_lo128);
        __m256i a_hi256 = _mm256_cvtepi8_epi16(a_hi128);
        __m256i a_lo2_256 = _mm256_cvtepi8_epi16(a_lo2_128);
        __m256i a_hi2_256 = _mm256_cvtepi8_epi16(a_hi2_128);

        __m512i a_lo16 = _mm512_cvtepi16_epi32(a_lo256);
        __m512i a_hi16 = _mm512_cvtepi16_epi32(a_hi256);
        __m512i a_lo16_2 = _mm512_cvtepi16_epi32(a_lo2_256);
        __m512i a_hi16_2 = _mm512_cvtepi16_epi32(a_hi2_256);

        __m512i sq_a_lo = _mm512_mullo_epi32(a_lo16, a_lo16);
        __m512i sq_a_hi = _mm512_mullo_epi32(a_hi16, a_hi16);
        __m512i sq_a_lo2 = _mm512_mullo_epi32(a_lo16_2, a_lo16_2);
        __m512i sq_a_hi2 = _mm512_mullo_epi32(a_hi16_2, a_hi16_2);
        norm_a_vec = _mm512_add_epi32(norm_a_vec, sq_a_lo);
        norm_a_vec = _mm512_add_epi32(norm_a_vec, sq_a_hi);
        norm_a_vec = _mm512_add_epi32(norm_a_vec, sq_a_lo2);
        norm_a_vec = _mm512_add_epi32(norm_a_vec, sq_a_hi2);

        /* norm b */
        __m256i b_lo256 = _mm256_cvtepi8_epi16(b_lo128);
        __m256i b_hi256 = _mm256_cvtepi8_epi16(b_hi128);
        __m256i b_lo2_256 = _mm256_cvtepi8_epi16(b_lo2_128);
        __m256i b_hi2_256 = _mm256_cvtepi8_epi16(b_hi2_128);

        __m512i b_lo16 = _mm512_cvtepi16_epi32(b_lo256);
        __m512i b_hi16 = _mm512_cvtepi16_epi32(b_hi256);
        __m512i b_lo16_2 = _mm512_cvtepi16_epi32(b_lo2_256);
        __m512i b_hi16_2 = _mm512_cvtepi16_epi32(b_hi2_256);

        __m512i sq_b_lo = _mm512_mullo_epi32(b_lo16, b_lo16);
        __m512i sq_b_hi = _mm512_mullo_epi32(b_hi16, b_hi16);
        __m512i sq_b_lo2 = _mm512_mullo_epi32(b_lo16_2, b_lo16_2);
        __m512i sq_b_hi2 = _mm512_mullo_epi32(b_hi16_2, b_hi16_2);
        norm_b_vec = _mm512_add_epi32(norm_b_vec, sq_b_lo);
        norm_b_vec = _mm512_add_epi32(norm_b_vec, sq_b_hi);
        norm_b_vec = _mm512_add_epi32(norm_b_vec, sq_b_lo2);
        norm_b_vec = _mm512_add_epi32(norm_b_vec, sq_b_hi2);
        since_flush += simd_width;
        if (since_flush >= VEK_I32_VEC_FLUSH) {
            dot_scalar += vek_hsum_epi32(dot_vec);
            b_sum_scalar += vek_hsum_epi32(b_sum_vec);
            norm_a_scalar += vek_hsum_epi32(norm_a_vec);
            norm_b_scalar += vek_hsum_epi32(norm_b_vec);
            dot_vec = norm_a_vec = norm_b_vec = b_sum_vec = _mm512_setzero_si512();
            since_flush = 0;
        }
    }

    dot_scalar += vek_hsum_epi32(dot_vec);
    dot_scalar -= 128LL * (b_sum_scalar + vek_hsum_epi32(b_sum_vec));
    norm_a_scalar += vek_hsum_epi32(norm_a_vec);
    norm_b_scalar += vek_hsum_epi32(norm_b_vec);

    for (; i < n; i++) {
        int64_t ai = a[i];
        int64_t bi = b[i];
        dot_scalar += ai * bi;
        norm_a_scalar += ai * ai;
        norm_b_scalar += bi * bi;
    }

    return vek_cosine_from_i64(dot_scalar, norm_a_scalar, norm_b_scalar);
}

/* AVX-512 VNNI uint8 cosine similarity */
float vek_cosine_u8_avx512(const uint8_t *a, const uint8_t *b, size_t n)
{
    const size_t simd_width = 64;
    size_t i = 0;
    uint64_t dot_scalar = 0;
    uint64_t norm_a_scalar = 0;
    uint64_t norm_b_scalar = 0;
    size_t since_flush = 0;

    __m512i dot_vec = _mm512_setzero_si512();
    __m512i norm_a_vec = _mm512_setzero_si512();
    __m512i norm_b_vec = _mm512_setzero_si512();

    for (; i + simd_width <= n; i += simd_width) {
        __m512i a_vec = _mm512_loadu_si512((const __m512i*)(a + i));
        __m512i b_vec = _mm512_loadu_si512((const __m512i*)(b + i));

        /* dot product using widen-then-multiply */
        __m128i a_lo128 = _mm512_castsi512_si128(a_vec);
        __m128i a_hi128 = _mm512_extracti32x4_epi32(a_vec, 1);
        __m128i a_lo2_128 = _mm512_extracti32x4_epi32(a_vec, 2);
        __m128i a_hi2_128 = _mm512_extracti32x4_epi32(a_vec, 3);

        __m128i b_lo128 = _mm512_castsi512_si128(b_vec);
        __m128i b_hi128 = _mm512_extracti32x4_epi32(b_vec, 1);
        __m128i b_lo2_128 = _mm512_extracti32x4_epi32(b_vec, 2);
        __m128i b_hi2_128 = _mm512_extracti32x4_epi32(b_vec, 3);

        __m256i a_lo256 = _mm256_cvtepu8_epi16(a_lo128);
        __m256i a_hi256 = _mm256_cvtepu8_epi16(a_hi128);
        __m256i a_lo2_256 = _mm256_cvtepu8_epi16(a_lo2_128);
        __m256i a_hi2_256 = _mm256_cvtepu8_epi16(a_hi2_128);

        __m256i b_lo256 = _mm256_cvtepu8_epi16(b_lo128);
        __m256i b_hi256 = _mm256_cvtepu8_epi16(b_hi128);
        __m256i b_lo2_256 = _mm256_cvtepu8_epi16(b_lo2_128);
        __m256i b_hi2_256 = _mm256_cvtepu8_epi16(b_hi2_128);

        __m512i a_lo = _mm512_cvtepu16_epi32(a_lo256);
        __m512i a_hi = _mm512_cvtepu16_epi32(a_hi256);
        __m512i a_lo2 = _mm512_cvtepu16_epi32(a_lo2_256);
        __m512i a_hi2 = _mm512_cvtepu16_epi32(a_hi2_256);

        __m512i b_lo = _mm512_cvtepu16_epi32(b_lo256);
        __m512i b_hi = _mm512_cvtepu16_epi32(b_hi256);
        __m512i b_lo2 = _mm512_cvtepu16_epi32(b_lo2_256);
        __m512i b_hi2 = _mm512_cvtepu16_epi32(b_hi2_256);

        __m512i dot_lo = _mm512_mullo_epi32(a_lo, b_lo);
        __m512i dot_hi = _mm512_mullo_epi32(a_hi, b_hi);
        __m512i dot_lo2 = _mm512_mullo_epi32(a_lo2, b_lo2);
        __m512i dot_hi2 = _mm512_mullo_epi32(a_hi2, b_hi2);
        dot_vec = _mm512_add_epi32(dot_vec, dot_lo);
        dot_vec = _mm512_add_epi32(dot_vec, dot_hi);
        dot_vec = _mm512_add_epi32(dot_vec, dot_lo2);
        dot_vec = _mm512_add_epi32(dot_vec, dot_hi2);

        /* norm a */
        __m512i sq_a_lo = _mm512_mullo_epi32(a_lo, a_lo);
        __m512i sq_a_hi = _mm512_mullo_epi32(a_hi, a_hi);
        __m512i sq_a_lo2 = _mm512_mullo_epi32(a_lo2, a_lo2);
        __m512i sq_a_hi2 = _mm512_mullo_epi32(a_hi2, a_hi2);
        norm_a_vec = _mm512_add_epi32(norm_a_vec, sq_a_lo);
        norm_a_vec = _mm512_add_epi32(norm_a_vec, sq_a_hi);
        norm_a_vec = _mm512_add_epi32(norm_a_vec, sq_a_lo2);
        norm_a_vec = _mm512_add_epi32(norm_a_vec, sq_a_hi2);

        /* norm b */
        __m512i sq_b_lo = _mm512_mullo_epi32(b_lo, b_lo);
        __m512i sq_b_hi = _mm512_mullo_epi32(b_hi, b_hi);
        __m512i sq_b_lo2 = _mm512_mullo_epi32(b_lo2, b_lo2);
        __m512i sq_b_hi2 = _mm512_mullo_epi32(b_hi2, b_hi2);
        norm_b_vec = _mm512_add_epi32(norm_b_vec, sq_b_lo);
        norm_b_vec = _mm512_add_epi32(norm_b_vec, sq_b_hi);
        norm_b_vec = _mm512_add_epi32(norm_b_vec, sq_b_lo2);
        norm_b_vec = _mm512_add_epi32(norm_b_vec, sq_b_hi2);
        since_flush += simd_width;
        if (since_flush >= VEK_I32_VEC_FLUSH) {
            dot_scalar += vek_hsum_epu32_x512(dot_vec);
            norm_a_scalar += vek_hsum_epu32_x512(norm_a_vec);
            norm_b_scalar += vek_hsum_epu32_x512(norm_b_vec);
            dot_vec = norm_a_vec = norm_b_vec = _mm512_setzero_si512();
            since_flush = 0;
        }
    }

    dot_scalar += vek_hsum_epu32_x512(dot_vec);
    norm_a_scalar += vek_hsum_epu32_x512(norm_a_vec);
    norm_b_scalar += vek_hsum_epu32_x512(norm_b_vec);

    for (; i < n; i++) {
        uint32_t ai = a[i];
        uint32_t bi = b[i];
        dot_scalar += (uint64_t)ai * bi;
        norm_a_scalar += (uint64_t)ai * ai;
        norm_b_scalar += (uint64_t)bi * bi;
    }

    return vek_cosine_from_u64(dot_scalar, norm_a_scalar, norm_b_scalar);
}

/* ===== Binary (1-bit) variants (AVX-512) ===== */

int32_t vek_dot_b1_avx512(const uint64_t *a, const uint64_t *b, size_t n)
{
    const size_t simd_width = 8; /* 512-bit = 8 x 64-bit words */
    size_t words = (n + 63) / 64;
    size_t i = 0;

    __m512i sum_vec = _mm512_setzero_epi32();

    /* SIMD over complete 8-word blocks. If the final word has padding
     * (n not a multiple of 64), leave it for the scalar tail to mask. */
    uint64_t rem = n & 63;
    size_t simd_words = (rem != 0) ? ((words - 1) / simd_width) * simd_width
                                    : (words / simd_width) * simd_width;
    for (; i + simd_width <= simd_words; i += simd_width) {
        __m512i a_vec = _mm512_loadu_si512((const __m512i*)(a + i));
        __m512i b_vec = _mm512_loadu_si512((const __m512i*)(b + i));

        /* AND = a & b, then popcnt */
        __m512i and_vec = _mm512_and_epi64(a_vec, b_vec);
        __m512i popcnt = _mm512_popcnt_epi64(and_vec);

        /* Horizontal sum across 8 lanes of 64-bit popcnts */
        __m256i popcnt_lo = _mm512_castsi512_si256(popcnt);
        __m256i popcnt_hi = _mm512_extracti64x4_epi64(popcnt, 1);
        __m256i popcnt_sum = _mm256_add_epi64(popcnt_lo, popcnt_hi);
        sum_vec = _mm512_add_epi32(sum_vec, _mm512_zextsi128_si512(_mm256_cvtepi64_epi32(popcnt_sum)));
    }

    int32_t sum_scalar = _mm512_reduce_add_epi32(sum_vec);

    /* Scalar tail: words [i, words). Mask padding bits in the final word. */
    uint64_t mask = (rem == 0) ? ~0ULL : ((1ULL << rem) - 1ULL);
    for (; i < words; i++) {
        uint64_t and_bits = a[i] & b[i];
        if (i == words - 1) and_bits &= mask; /* ignore padding bits past n */
        sum_scalar += vek_popcount64(and_bits);
    }

    return sum_scalar;
}

int32_t vek_hamming_b1_avx512(const uint64_t *a, const uint64_t *b, size_t n)
{
    const size_t simd_width = 8;
    size_t words = (n + 63) / 64;
    size_t i = 0;

    __m512i sum_vec = _mm512_setzero_epi32();

    /* SIMD over complete 8-word blocks only; final partial block handled by
     * the scalar tail below (which masks padding bits past n). */
    uint64_t rem = n & 63;
    size_t simd_words = (rem != 0) ? ((words - 1) / simd_width) * simd_width
                                    : (words / simd_width) * simd_width;
    for (; i + simd_width <= simd_words; i += simd_width) {
        __m512i a_vec = _mm512_loadu_si512((const __m512i*)(a + i));
        __m512i b_vec = _mm512_loadu_si512((const __m512i*)(b + i));

        /* XOR + popcnt */
        __m512i xor_vec = _mm512_xor_epi64(a_vec, b_vec);
        __m512i popcnt = _mm512_popcnt_epi64(xor_vec);

        /* Horizontal sum across 8 lanes of 64-bit popcnts */
        __m256i popcnt_lo = _mm512_castsi512_si256(popcnt);
        __m256i popcnt_hi = _mm512_extracti64x4_epi64(popcnt, 1);
        __m256i popcnt_sum = _mm256_add_epi64(popcnt_lo, popcnt_hi);
        sum_vec = _mm512_add_epi32(sum_vec, _mm512_zextsi128_si512(_mm256_cvtepi64_epi32(popcnt_sum)));
    }

    int32_t sum_scalar = _mm512_reduce_add_epi32(sum_vec);

    /* Scalar tail: words [i, words). Mask padding bits in the final word. */
    uint64_t mask = (rem == 0) ? ~0ULL : ((1ULL << rem) - 1ULL);
    for (; i < words; i++) {
        uint64_t xor_bits = a[i] ^ b[i];
        if (i == words - 1) xor_bits &= mask; /* ignore padding bits past n */
        sum_scalar += vek_popcount64(xor_bits);
    }

    return sum_scalar;
}

float vek_cosine_b1_avx512(const uint64_t *a, const uint64_t *b, size_t n)
{
    const size_t simd_width = 8;
    size_t words = (n + 63) / 64;
    size_t i = 0;

    __m512i dot_vec = _mm512_setzero_epi32();
    __m512i norm_a_vec = _mm512_setzero_epi32();
    __m512i norm_b_vec = _mm512_setzero_epi32();

    /* SIMD over complete 8-word blocks. If the final word has padding
     * (n not a multiple of 64), leave it for the scalar tail to mask. */
    uint64_t rem = n & 63;
    size_t simd_words = (rem != 0) ? ((words - 1) / simd_width) * simd_width
                                    : (words / simd_width) * simd_width;
    for (; i + simd_width <= simd_words; i += simd_width) {
        __m512i a_vec = _mm512_loadu_si512((const __m512i*)(a + i));
        __m512i b_vec = _mm512_loadu_si512((const __m512i*)(b + i));

        /* dot product via AND + popcnt */
        __m512i and_vec = _mm512_and_epi64(a_vec, b_vec);
        __m512i popcnt = _mm512_popcnt_epi64(and_vec);
        __m256i popcnt_lo = _mm512_castsi512_si256(popcnt);
        __m256i popcnt_hi = _mm512_extracti64x4_epi64(popcnt, 1);
        __m256i popcnt_sum = _mm256_add_epi64(popcnt_lo, popcnt_hi);
        dot_vec = _mm512_add_epi32(dot_vec, _mm512_zextsi128_si512(_mm256_cvtepi64_epi32(popcnt_sum)));

        /* norm a */
        __m512i pop_a = _mm512_popcnt_epi64(a_vec);
        __m256i pop_a_lo = _mm512_castsi512_si256(pop_a);
        __m256i pop_a_hi = _mm512_extracti64x4_epi64(pop_a, 1);
        __m256i pop_a_sum = _mm256_add_epi64(pop_a_lo, pop_a_hi);
        norm_a_vec = _mm512_add_epi32(norm_a_vec, _mm512_zextsi128_si512(_mm256_cvtepi64_epi32(pop_a_sum)));

        /* norm b */
        __m512i pop_b = _mm512_popcnt_epi64(b_vec);
        __m256i pop_b_lo = _mm512_castsi512_si256(pop_b);
        __m256i pop_b_hi = _mm512_extracti64x4_epi64(pop_b, 1);
        __m256i pop_b_sum = _mm256_add_epi64(pop_b_lo, pop_b_hi);
        norm_b_vec = _mm512_add_epi32(norm_b_vec, _mm512_zextsi128_si512(_mm256_cvtepi64_epi32(pop_b_sum)));
    }

    int32_t dot_scalar = _mm512_reduce_add_epi32(dot_vec);
    int32_t norm_a_scalar = _mm512_reduce_add_epi32(norm_a_vec);
    int32_t norm_b_scalar = _mm512_reduce_add_epi32(norm_b_vec);

    /* Scalar tail: words [i, words). Mask padding bits in the final word. */
    uint64_t mask = (rem == 0) ? ~0ULL : ((1ULL << rem) - 1ULL);
    for (; i < words; i++) {
        uint64_t av = a[i], bv = b[i];
        if (i == words - 1) { av &= mask; bv &= mask; }
        dot_scalar += vek_popcount64(av & bv);
        norm_a_scalar += vek_popcount64(av);
        norm_b_scalar += vek_popcount64(bv);
    }

    if (norm_a_scalar == 0 || norm_b_scalar == 0) return 0.0f;
    return (float)dot_scalar / (sqrtf((float)norm_a_scalar) * sqrtf((float)norm_b_scalar));
}
