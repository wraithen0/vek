/**
 * @file vek.h
 * @brief Vector Engine Kernels — zero-dependency SIMD vector similarity library.
 *
 * vek provides high-performance dot product, L2 distance, and cosine similarity
 * for f32, int8, uint8, and 1-bit (binary) vectors. Features runtime CPU
 * dispatch to select the optimal backend (scalar, SSE2, AVX2, AVX-512, NEON)
 * at first call.
 *
 * @section quick_start Quick Start
 *
 * @code
 * #include "vek.h"
 *
 * int main() {
 *     float a[] = {1.0f, 2.0f, 3.0f, 4.0f};
 *     float b[] = {0.5f, 1.5f, 2.5f, 3.5f};
 *     size_t n = 4;
 *
 *     vek_init();  // Optional — auto-called on first use (thread-safe)
 *
 *     float dot = vek_dot_f32(a, b, n);      // 25.0
 *     float l2  = vek_l2sq_f32(a, b, n);     // 1.0
 *     float cos = vek_cosine_f32(a, b, n);   // ≈ 0.996
 *
 *     printf("Backend: %s\\n", vek_backend_name());
 *     return 0;
 * }
 * @endcode
 *
 * @section backends Supported Backends
 *
 * | Architecture | Baseline | SIMD |
 * |---|---|---|
 * | x86_64 | SSE2 (always) | AVX2 (FMA), AVX-512F + VNNI + VPOPCNTDQ |
 * | ARM64 | scalar | NEON |
 *
 * @section threads Thread Safety
 *
 * vek uses `pthread_once` for lazy initialization. All functions are safe to
 * call from any thread without explicit @c vek_init(). The dispatch table is
 * read-only after initialization.
 *
 * @section overflow Overflow Limits
 *
 * Worst-case term, then the largest n whose mathematical sum still fits
 * in the 32-bit return (embedding dims 128–4096 never get there):
 *
 * | Kernel | Worst-case term | Exact while n ≤ |
 * |--------|-----------------|-----------------|
 * | int8 dot | 127·127 = 16129 | 133144. −128·−128 = 16384 holds to 131071 |
 * | uint8 dot | 255·255 = 65025 | 66051 |
 * | int8 l2sq | (127−(−128))² = 65025 | 33025 |
 * | uint8 l2sq | 255² = 65025 | 66051 |
 *
 * Sums are accumulated in int64 and narrowed to the 32-bit return.
 * Past these lengths the value is the low 32 bits (defined wrap).
 * The AVX-512 VNNI bias 128·Σb is an int64 multiply.
 *
 * f32 dot and squared L2, finite inputs: every backend matches the
 * scalar reference bit-for-bit when every product and every partial
 * sum is an exact f32 (the Phase 0 sweep: n = 0..4096, integer values
 * in [-8, 8]). A NaN in any lane, including an AVX-512 tail lane,
 * produces a NaN. The scalar dot uses Neumaier compensation; SIMD
 * backends are blocked FMAs and can differ from it on ill-conditioned
 * sums. Absolute error of a blocked sum against a sequential sum is
 * at most 4·n·ε·Σ|aᵢbᵢ| for finite inputs that do not overflow.
 *
 * @section license License
 *
 * Dual-licensed under MIT OR Apache-2.0.
 */

#ifndef VEK_H
#define VEK_H

#include <stddef.h>
#include <stdint.h>

#define VEK_VERSION_MAJOR 1
#define VEK_VERSION_MINOR 2
#define VEK_VERSION_PATCH 0
#define VEK_VERSION_HEX \
    ((VEK_VERSION_MAJOR << 16) | (VEK_VERSION_MINOR << 8) | VEK_VERSION_PATCH)
#define VEK_VERSION_STRING "1.2.0"

#if defined(_WIN32) && defined(VEK_DLL)
#  if defined(VEK_BUILDING)
#    define VEK_API __declspec(dllexport)
#  else
#    define VEK_API __declspec(dllimport)
#  endif
#elif defined(VEK_BUILDING) && (defined(__GNUC__) || defined(__clang__))
#  define VEK_API __attribute__((visibility("default")))
#else
#  define VEK_API
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* ======================================================================== */
/* Type Definitions                                                          */
/* ======================================================================== */

/**
 * @brief IEEE 754 half-precision float (16-bit storage).
 *
 * 5 exponent bits, 10 mantissa bits. Range: ±65504.
 * Use vek_f16_from_float() / vek_f16_to_float() for conversion.
 */
typedef uint16_t vek_f16;

/**
 * @brief Brain Float16 (bfloat16, 16-bit storage).
 *
 * 8 exponent bits, 7 mantissa bits. Same range as f32.
 * Use vek_bf16_from_float() / vek_bf16_to_float() for conversion.
 */
typedef uint16_t vek_bf16;

/* ======================================================================== */
/* Initialization and Backend Info                                           */
/* ======================================================================== */

/**
 * @brief Initialize the library and detect CPU features.
 *
 * Optional — called automatically on first API call. Thread-safe via
 * `pthread_once`. Subsequent calls are no-ops.
 *
 * @return 0 on success, non-zero on error.
 *
 * @note Safe to call from multiple threads concurrently.
 * @note After this call, @c vek_backend_name() returns the optimal backend.
 */
VEK_API int vek_init(void);

/**
 * @brief Get the name of the active SIMD backend.
 *
 * Returns one of: `"scalar"`, `"sse2"`, `"avx2"`, `"avx512"`, `"neon"`.
 * The backend is selected once at first API call based on CPU features.
 *
 * @return Pointer to a static string. Do not free.
 *
 * @code
 * printf("Using: %s\\n", vek_backend_name());  // e.g. "avx512"
 * @endcode
 */
VEK_API const char* vek_backend_name(void);

/* ======================================================================== */
/* f32 Operations                                                           */
/* ======================================================================== */

/**
 * @name f32 Vector Operations
 * @{
 */

/**
 * @brief Dot product of two f32 vectors.
 *
 * Computes: \f$\sum_{i=0}^{n-1} a[i] \cdot b[i]\f$
 *
 * @param[in] a First input vector. Must have at least @p n elements.
 * @param[in] b Second input vector. Must have at least @p n elements.
 * @param[in] n Number of elements. Must be > 0.
 *
 * @return The dot product as a single-precision float.
 *
 * @pre @p a and @p b must be valid, non-null pointers.
 * @pre @p n must be greater than 0.
 * @post No memory is allocated. Result is computed on the stack.
 *
 * @performance O(n) with SIMD vectorization. On AVX-512, processes 16 floats
 * per iteration with 4 accumulators for instruction-level parallelism.
 *
 * @code
 * float a[] = {1.0f, 2.0f, 3.0f};
 * float b[] = {4.0f, 5.0f, 6.0f};
 * float result = vek_dot_f32(a, b, 3);  // 32.0
 * @endcode
 */
VEK_API float vek_dot_f32(const float *a, const float *b, size_t n);

/**
 * @brief Squared L2 (Euclidean) distance between two f32 vectors.
 *
 * Computes: \f$\sum_{i=0}^{n-1} (a[i] - b[i])^2\f$
 *
 * This is faster than L2 distance because it avoids the square root.
 * For ranking/sorting, squared L2 preserves order.
 *
 * @param[in] a First input vector. Must have at least @p n elements.
 * @param[in] b Second input vector. Must have at least @p n elements.
 * @param[in] n Number of elements. Must be > 0.
 *
 * @return The squared L2 distance as a single-precision float.
 *
 * @pre @p a and @p b must be valid, non-null pointers.
 * @pre @p n must be greater than 0.
 *
 * @performance O(n) with SIMD vectorization.
 *
 * @code
 * float a[] = {0.0f, 0.0f};
 * float b[] = {3.0f, 4.0f};
 * float dist = vek_l2sq_f32(a, b, 2);  // 25.0
 * float l2 = sqrtf(dist);              // 5.0
 * @endcode
 */
VEK_API float vek_l2sq_f32(const float *a, const float *b, size_t n);

/**
 * @brief Cosine similarity between two f32 vectors.
 *
 * Computes: \f$\frac{a \cdot b}{\|a\| \cdot \|b\|}\f$
 *
 * Returns a value in [-1.0, 1.0] where:
 * - 1.0 means identical direction
 * - 0.0 means orthogonal
 * - -1.0 means opposite direction
 *
 * @param[in] a First input vector. Must have at least @p n elements.
 * @param[in] b Second input vector. Must have at least @p n elements.
 * @param[in] n Number of elements. Must be > 0.
 *
 * @return Cosine similarity as a single-precision float in [-1.0, 1.0].
 *
 * @pre @p a and @p b must be valid, non-null pointers.
 * @pre @p n must be greater than 0.
 * @pre Neither vector should be zero-length (would cause division by zero).
 *
 * @performance O(n) with SIMD vectorization. Computes dot product, L2 norms,
 * then divides.
 *
 * @code
 * float a[] = {1.0f, 0.0f};
 * float b[] = {0.0f, 1.0f};
 * float cos = vek_cosine_f32(a, b, 2);  // 0.0 (orthogonal)
 * @endcode
 */
VEK_API float vek_cosine_f32(const float *a, const float *b, size_t n);

/** @} */ /* end of f32 group */

/* ======================================================================== */
/* f16 (IEEE 754 Half-Precision) Operations                                 */
/* ======================================================================== */

/**
 * @name f16 Vector Operations
 * @{
 *
 * Half-precision (16-bit) float operations. Inputs are stored as vek_f16 (uint16_t),
 * converted to f32 internally for computation. Results are returned as f32.
 */

/**
 * @brief Dot product of two f16 vectors.
 * @param[in] a First input vector (f16 values).
 * @param[in] b Second input vector (f16 values).
 * @param[in] n Number of elements.
 * @return The dot product as f32.
 */
VEK_API float vek_dot_f16(const vek_f16 *a, const vek_f16 *b, size_t n);

/**
 * @brief Squared L2 distance between two f16 vectors.
 * @param[in] a First input vector (f16 values).
 * @param[in] b Second input vector (f16 values).
 * @param[in] n Number of elements.
 * @return The squared L2 distance as f32.
 */
VEK_API float vek_l2sq_f16(const vek_f16 *a, const vek_f16 *b, size_t n);

/**
 * @brief Cosine similarity between two f16 vectors.
 * @param[in] a First input vector (f16 values).
 * @param[in] b Second input vector (f16 values).
 * @param[in] n Number of elements.
 * @return Cosine similarity as f32 in [-1.0, 1.0].
 */
VEK_API float vek_cosine_f16(const vek_f16 *a, const vek_f16 *b, size_t n);

/** @} */ /* end of f16 group */

/* ======================================================================== */
/* bf16 (Brain Float16) Operations                                           */
/* ======================================================================== */

/**
 * @name bf16 Vector Operations
 * @{
 *
 * BFloat16 (16-bit) operations. Inputs are stored as vek_bf16 (uint16_t),
 * converted to f32 internally for computation. Results are returned as f32.
 */

/**
 * @brief Dot product of two bf16 vectors.
 * @param[in] a First input vector (bf16 values).
 * @param[in] b Second input vector (bf16 values).
 * @param[in] n Number of elements.
 * @return The dot product as f32.
 */
VEK_API float vek_dot_bf16(const vek_bf16 *a, const vek_bf16 *b, size_t n);

/**
 * @brief Squared L2 distance between two bf16 vectors.
 * @param[in] a First input vector (bf16 values).
 * @param[in] b Second input vector (bf16 values).
 * @param[in] n Number of elements.
 * @return The squared L2 distance as f32.
 */
VEK_API float vek_l2sq_bf16(const vek_bf16 *a, const vek_bf16 *b, size_t n);

/**
 * @brief Cosine similarity between two bf16 vectors.
 * @param[in] a First input vector (bf16 values).
 * @param[in] b Second input vector (bf16 values).
 * @param[in] n Number of elements.
 * @return Cosine similarity as f32 in [-1.0, 1.0].
 */
VEK_API float vek_cosine_bf16(const vek_bf16 *a, const vek_bf16 *b, size_t n);

/** @} */ /* end of bf16 group */

/* ======================================================================== */
/* f16/bf16 Conversion Helpers                                               */
/* ======================================================================== */

/**
 * @brief Convert f32 to f16 (IEEE 754 half-precision).
 * @param val Input f32 value.
 * @return f16 representation (uint16_t).
 */
VEK_API vek_f16 vek_f16_from_float(float val);

/**
 * @brief Convert f16 to f32.
 * @param val Input f16 value.
 * @return f32 representation.
 */
VEK_API float vek_f16_to_float(vek_f16 val);

/**
 * @brief Convert f32 to bf16 (Brain Float16).
 * @param val Input f32 value.
 * @return bf16 representation (uint16_t).
 */
VEK_API vek_bf16 vek_bf16_from_float(float val);

/**
 * @brief Convert bf16 to f32.
 * @param val Input bf16 value.
 * @return f32 representation.
 */
VEK_API float vek_bf16_to_float(vek_bf16 val);

/* ======================================================================== */
/* Quantized int8/uint8 Operations                                          */
/* ======================================================================== */

/**
 * @name Quantized Integer Vector Operations
 * @{
 */

/**
 * @brief Dot product of two int8 vectors.
 *
 * Computes: \f$\sum_{i=0}^{n-1} a[i] \cdot b[i]\f$
 *
 * Accumulator is int32. For max-magnitude inputs (all 127 or all -128),
 * overflow occurs at ~133K elements. Typical embedding dimensions (128–4096)
 * never approach this limit.
 *
 * @param[in] a First input vector (int8). Must have at least @p n elements.
 * @param[in] b Second input vector (int8). Must have at least @p n elements.
 * @param[in] n Number of elements. Must be > 0.
 *
 * @return The dot product as int32.
 *
 * @warning For n > 133K with max-magnitude inputs, overflow may occur.
 *
 * @code
 * int8_t a[] = {1, 2, 3};
 * int8_t b[] = {4, 5, 6};
 * int32_t result = vek_dot_i8(a, b, 3);  // 32
 * @endcode
 */
VEK_API int32_t vek_dot_i8(const int8_t *a, const int8_t *b, size_t n);

/**
 * @brief Dot product of two uint8 vectors.
 *
 * Computes: \f$\sum_{i=0}^{n-1} a[i] \cdot b[i]\f$
 *
 * Accumulator is uint32. For max-magnitude inputs (all 255), overflow
 * occurs at ~66K elements.
 *
 * @param[in] a First input vector (uint8). Must have at least @p n elements.
 * @param[in] b Second input vector (uint8). Must have at least @p n elements.
 * @param[in] n Number of elements. Must be > 0.
 *
 * @return The dot product as uint32.
 *
 * @warning For n > 66K with all-255 inputs, overflow may occur.
 */
VEK_API uint32_t vek_dot_u8(const uint8_t *a, const uint8_t *b, size_t n);

/**
 * @brief Squared L2 distance between two int8 vectors.
 *
 * Computes: \f$\sum_{i=0}^{n-1} (a[i] - b[i])^2\f$
 *
 * The int32 result matches the mathematical sum for n up to 33025
 * worst-case terms (127 against -128). Past that it is the low 32 bits.
 *
 * @param[in] a First input vector (int8). Must have at least @p n elements.
 * @param[in] b Second input vector (int8). Must have at least @p n elements.
 * @param[in] n Number of elements. Must be > 0.
 *
 * @return The squared L2 distance as int32.
 */
VEK_API int32_t vek_l2sq_i8(const int8_t *a, const int8_t *b, size_t n);

/**
 * @brief Squared L2 distance between two uint8 vectors.
 *
 * Computes: \f$\sum_{i=0}^{n-1} (a[i] - b[i])^2\f$
 *
 * The uint32 result matches the mathematical sum for n up to 66051
 * worst-case terms (255 against 0). Past that it is the low 32 bits.
 *
 * @param[in] a First input vector (uint8). Must have at least @p n elements.
 * @param[in] b Second input vector (uint8). Must have at least @p n elements.
 * @param[in] n Number of elements. Must be > 0.
 *
 * @return The squared L2 distance as uint32.
 */
VEK_API uint32_t vek_l2sq_u8(const uint8_t *a, const uint8_t *b, size_t n);

/**
 * @brief Cosine similarity between two int8 vectors.
 *
 * Computes: \f$\frac{a \cdot b}{\|a\| \cdot \|b\|}\f$
 *
 * Returns a value in [-1.0, 1.0]. Overflow in the dot accumulator affects
 * the result above ~133K elements with max-magnitude inputs.
 *
 * @param[in] a First input vector (int8). Must have at least @p n elements.
 * @param[in] b Second input vector (int8). Must have at least @p n elements.
 * @param[in] n Number of elements. Must be > 0.
 *
 * @return Cosine similarity as float in [-1.0, 1.0].
 */
VEK_API float vek_cosine_i8(const int8_t *a, const int8_t *b, size_t n);

/**
 * @brief Cosine similarity between two uint8 vectors.
 *
 * Computes: \f$\frac{a \cdot b}{\|a\| \cdot \|b\|}\f$
 *
 * Returns a value in [0.0, 1.0] (unsigned inputs). Cosine is correct for
 * uint8 at any n — no overflow in the cosine formula itself.
 *
 * @param[in] a First input vector (uint8). Must have at least @p n elements.
 * @param[in] b Second input vector (uint8). Must have at least @p n elements.
 * @param[in] n Number of elements. Must be > 0.
 *
 * @return Cosine similarity as float in [0.0, 1.0].
 */
VEK_API float vek_cosine_u8(const uint8_t *a, const uint8_t *b, size_t n);

/** @} */ /* end of quantized group */

/* ======================================================================== */
/* Binary (1-bit) Operations                                                */
/* ======================================================================== */

/**
 * @name Binary (1-bit) Vector Operations
 * @{
 *
 * Binary vectors are stored as arrays of @c uint64_t words. Each bit
 * represents a binary feature. The @p n parameter is the number of
 * **bits** (not words).
 *
 * Internally, this is converted to words via @c (n + 63) / 64.
 * Bits beyond @c n in the final word are ignored (masked to zero).
 */

/**
 * @brief Binary dot product (popcount of AND).
 *
 * Computes: \f$\text{popcount}(a \mathbin{\&} b)\f$
 *
 * Equivalent to counting the number of co-occurring set bits.
 *
 * @param[in] a First binary vector (array of uint64_t words).
 * @param[in] b Second binary vector (array of uint64_t words).
 * @param[in] n Number of bits. Must be > 0.
 *
 * @return Number of set bits where both vectors have 1.
 *
 * @performance Uses AVX-512 VPOPCNTDQ when available, otherwise scalar
 * popcount fallback.
 *
 * @code
 * uint64_t a[] = {0xFF};  // 8 bits set
 * uint64_t b[] = {0x0F};  // 4 bits set
 * int32_t dot = vek_dot_b1(a, b, 8);  // 4
 * @endcode
 */
VEK_API int32_t vek_dot_b1(const uint64_t *a, const uint64_t *b, size_t n);

/**
 * @brief Hamming distance between two binary vectors.
 *
 * Computes: \f$\text{popcat}(a \oplus b)\f$
 *
 * Counts the number of positions where the two vectors differ.
 *
 * @param[in] a First binary vector (array of uint64_t words).
 * @param[in] b Second binary vector (array of uint64_t words).
 * @param[in] n Number of bits. Must be > 0.
 *
 * @return Number of differing bit positions.
 */
VEK_API int32_t vek_hamming_b1(const uint64_t *a, const uint64_t *b, size_t n);

/**
 * @brief Cosine similarity for binary vectors.
 *
 * Computes: \f$\frac{\text{popcount}(a \& b)}{\sqrt{\text{popcount}(a) \cdot \text{popcount}(b)}}\f$
 *
 * Returns a value in [0.0, 1.0]. Returns 0.0 if either vector is all-zeros.
 *
 * @param[in] a First binary vector (array of uint64_t words).
 * @param[in] b Second binary vector (array of uint64_t words).
 * @param[in] n Number of bits. Must be > 0.
 *
 * @return Cosine similarity as float in [0.0, 1.0].
 *
 * @code
 * uint64_t a[] = {0xFF};  // 8 bits set
 * uint64_t b[] = {0xFF};  // 8 bits set
 * float cos = vek_cosine_b1(a, b, 8);  // 1.0
 * @endcode
 */
VEK_API float vek_cosine_b1(const uint64_t *a, const uint64_t *b, size_t n);

/** @} */ /* end of binary group */

/* ======================================================================== */
/* Scalar Reference Implementations (for testing)                            */
/* ======================================================================== */

/**
 * @name Scalar Reference Implementations
 * @{
 *
 * These are pure-C reference implementations. They are always compiled
 * and serve as the correctness baseline. They are slower than SIMD backends
 * and should not be used in production.
 */

VEK_API float vek_dot_f32_scalar(const float *a, const float *b, size_t n);
VEK_API float vek_l2sq_f32_scalar(const float *a, const float *b, size_t n);
VEK_API float vek_cosine_f32_scalar(const float *a, const float *b, size_t n);

VEK_API int32_t vek_dot_i8_scalar(const int8_t *a, const int8_t *b, size_t n);
VEK_API uint32_t vek_dot_u8_scalar(const uint8_t *a, const uint8_t *b, size_t n);
VEK_API int32_t vek_l2sq_i8_scalar(const int8_t *a, const int8_t *b, size_t n);
VEK_API uint32_t vek_l2sq_u8_scalar(const uint8_t *a, const uint8_t *b, size_t n);
VEK_API float vek_cosine_i8_scalar(const int8_t *a, const int8_t *b, size_t n);
VEK_API float vek_cosine_u8_scalar(const uint8_t *a, const uint8_t *b, size_t n);

VEK_API int32_t vek_dot_b1_scalar(const uint64_t *a, const uint64_t *b, size_t n);
VEK_API int32_t vek_hamming_b1_scalar(const uint64_t *a, const uint64_t *b, size_t n);
VEK_API float vek_cosine_b1_scalar(const uint64_t *a, const uint64_t *b, size_t n);

/** @} */ /* end of scalar group */

#ifdef __cplusplus
}
#endif

#endif /* VEK_H */
