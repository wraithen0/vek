/**
 * vek - Internal portable helpers
 * Not part of the public API.
 */

#ifndef VEK_INTERNAL_H
#define VEK_INTERNAL_H

#include <stdint.h>
#include <math.h>

/* MSVC has no stdalign.h. Param naming avoids the MSVC keyword spellings (C11's
 * alignas maps onto __declspec(align)). */
#if defined(_MSC_VER) && !defined(alignas)
#  define alignas(alignment) __declspec(align(alignment))
#endif

static inline int vek_popcount64(uint64_t x)
{
#if defined(__GNUC__) || defined(__clang__)
    return __builtin_popcountll(x);
#elif defined(_MSC_VER)
    return (int)__popcnt64(x);
#else
    x = x - ((x >> 1) & 0x5555555555555555ULL);
    x = (x & 0x3333333333333333ULL) + ((x >> 2) & 0x3333333333333333ULL);
    x = (x + (x >> 4)) & 0x0F0F0F0F0F0F0F0FULL;
    return (int)((x * 0x0101010101010101ULL) >> 56);
#endif
}

/* Flush i32 SIMD lane accumulators before any lane can wrap (worst term
 * 65025 for uint8 squares; 8192 elements / 16 lanes keeps lanes under 2^31). */
#define VEK_I32_VEC_FLUSH 8192u

static inline int32_t vek_narrow_i64(int64_t s)
{
    return (int32_t)(uint32_t)(uint64_t)s;
}

static inline uint32_t vek_narrow_u64(uint64_t s)
{
    return (uint32_t)s;
}

static inline float vek_cosine_from_i64(int64_t dot, int64_t norm_a, int64_t norm_b)
{
    if (norm_a == 0 || norm_b == 0)
        return 0.0f;
    return (float)dot / (sqrtf((float)norm_a) * sqrtf((float)norm_b));
}

static inline float vek_cosine_from_u64(uint64_t dot, uint64_t norm_a, uint64_t norm_b)
{
    if (norm_a == 0 || norm_b == 0)
        return 0.0f;
    return (float)dot / (sqrtf((float)norm_a) * sqrtf((float)norm_b));
}

static inline void vek_neumaier_addf(float *sum, float *comp, float prod)
{
    if (!isfinite(*sum) || !isfinite(prod)) {
        *sum += prod;
        *comp = 0.0f;
        return;
    }
    float t = *sum + prod;
    if (!isfinite(t)) {
        *sum = t;
        *comp = 0.0f;
        return;
    }
    if (fabsf(*sum) >= fabsf(prod))
        *comp += (*sum - t) + prod;
    else
        *comp += (prod - t) + *sum;
    *sum = t;
}

static inline float vek_neumaier_finish(float sum, float comp)
{
    return sum + comp;
}

#endif /* VEK_INTERNAL_H */