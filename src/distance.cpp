// TODO
// CHECK COSINE ON LINUX

#ifdef _WINDOWS
#include <immintrin.h>
#include <smmintrin.h>
#include <tmmintrin.h>
#include <intrin.h>
#else
#include <immintrin.h>
#endif

#include "simd_utils.h"
#include <cosine_similarity.h>
#include <iostream>

#include "abstract_data_store.h"
#include "distance.h"
#include "l2_search_bounds.h"
#include "utils.h"
#include "logger.h"
#include "ann_exception.h"

namespace diskann
{

namespace
{
// Release builds use fast-math, so inspect the exponent before using a value in a bound.
bool finite_float(float value)
{
    uint32_t bits;
    std::memcpy(&bits, &value, sizeof(bits));
    return (bits & 0x7f800000U) != 0x7f800000U;
}

int l2_code(float value, float center, double step, int limit)
{
    const double scaled = (static_cast<double>(value) - center) / step;
    return static_cast<int>(std::floor(std::clamp(scaled, -limit - 1.0, static_cast<double>(limit)) + 0.5));
}

#if defined(__AVX2__) || defined(USE_AVX2)
int l2_code_dot(const uint8_t *query, const int8_t *base, size_t stride)
{
    const __m256i ones = _mm256_set1_epi16(1);
    __m256i sum = _mm256_setzero_si256();
    for (size_t d = 0; d < stride; d += 32)
    {
        const auto q = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(query + d));
        const auto b = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(base + d));
        // The query is in [0, 127], so two unsigned-by-signed products fit in int16_t.
        sum = _mm256_add_epi32(sum, _mm256_madd_epi16(_mm256_maddubs_epi16(q, b), ones));
    }
    const __m128i halves = _mm_add_epi32(_mm256_castsi256_si128(sum), _mm256_extracti128_si256(sum, 1));
    const __m128i pairs = _mm_hadd_epi32(halves, halves);
    return _mm_cvtsi128_si32(_mm_hadd_epi32(pairs, pairs));
}
#endif

#if defined(__GNUC__) && (defined(__i386__) || defined(__x86_64__))
__attribute__((target("avx512f,avx512vnni")))
int l2_code_dot_vnni(const uint8_t *query, const int8_t *base, size_t stride)
{
    __m512i sum0 = _mm512_setzero_si512();
    __m512i sum1 = _mm512_setzero_si512();
    __m512i sum2 = _mm512_setzero_si512();
    __m512i sum3 = _mm512_setzero_si512();
    size_t d = 0;
    for (; d + 256 <= stride; d += 256)
    {
        sum0 = _mm512_dpbusd_epi32(sum0, _mm512_loadu_si512(query + d), _mm512_loadu_si512(base + d));
        sum1 = _mm512_dpbusd_epi32(sum1, _mm512_loadu_si512(query + d + 64), _mm512_loadu_si512(base + d + 64));
        sum2 = _mm512_dpbusd_epi32(sum2, _mm512_loadu_si512(query + d + 128), _mm512_loadu_si512(base + d + 128));
        sum3 = _mm512_dpbusd_epi32(sum3, _mm512_loadu_si512(query + d + 192), _mm512_loadu_si512(base + d + 192));
    }
    for (; d < stride; d += 64)
        sum0 = _mm512_dpbusd_epi32(sum0, _mm512_loadu_si512(query + d), _mm512_loadu_si512(base + d));
    return _mm512_reduce_add_epi32(_mm512_add_epi32(_mm512_add_epi32(sum0, sum1), _mm512_add_epi32(sum2, sum3)));
}
#endif
} // namespace

void L2SearchBounds::build(const AbstractDataStore<float> &store, size_t count, uint32_t threads)
{
    *this = L2SearchBounds{};
#if defined(__AVX2__) || defined(USE_AVX2)
    const size_t dim = store.get_dims();
    if (dim == 0 || dim > 8192 || count == 0 || count > std::numeric_limits<size_t>::max() / (dim + 63))
        return;

    const size_t samples = std::min<size_t>(count, 2048);
    std::vector<float> sample_vectors(samples * dim);
    std::vector<double> sums(dim), squares(dim);
    for (size_t i = 0; i < samples; ++i)
    {
        float *sample = sample_vectors.data() + i * dim;
        store.get_vector(static_cast<uint32_t>(i * count / samples), sample);
        for (size_t d = 0; d < dim; ++d)
        {
            if (!finite_float(sample[d]))
                sample[d] = 0.0f;
            const double v = sample[d];
            sums[d] += v;
            squares[d] += v * v;
        }
    }
    _center.resize(dim);
    double variance = 0;
    for (size_t d = 0; d < dim; ++d)
    {
        const double mean = sums[d] / samples;
        _center[d] = static_cast<float>(mean);
        variance += std::max(0.0, squares[d] / samples - mean * mean);
    }
    const double deviation = std::sqrt(variance / dim);
    // Balance clipping error against rounding error. A single scale keeps the
    // search kernel an integer dot product even when the data have heavy tails.
    for (size_t i = 0; i < samples; ++i)
        for (size_t d = 0; d < dim; ++d)
            sample_vectors[i * dim + d] = std::abs(sample_vectors[i * dim + d] - _center[d]);
    double best_error = std::numeric_limits<double>::max();
    for (double deviations : {3.5, 4.5, 5.5, 6.5, 8.0, 10.0, 13.0})
    {
        const double range = deviations * deviation;
        const double step = range / 127.0;
        double error = sample_vectors.size() * step * step / 12.0;
        for (float sample : sample_vectors)
        {
            const double excess = std::max(0.0, sample - range);
            error += excess * excess;
        }
        if (error < best_error)
        {
            best_error = error;
            _step = static_cast<float>(step);
        }
    }
    if (!finite_float(_step) || _step < 1e-18f || _step > 1e16f)
        return;

    _stride = (dim + 63) & ~size_t(63);
    _radius_margin = 1.0f + (dim + 32) * std::numeric_limits<float>::epsilon();
#if defined(__GNUC__) && (defined(__i386__) || defined(__x86_64__))
    _vnni = __builtin_cpu_supports("avx512vnni");
#endif
    _codes.resize(count * _stride);
    _rows.resize(count);
#pragma omp parallel num_threads(std::max(1U, threads))
    {
        std::vector<float> point(dim);
#pragma omp for schedule(static)
        for (int64_t i = 0; i < static_cast<int64_t>(count); ++i)
        {
            store.get_vector(static_cast<uint32_t>(i), point.data());
            auto *codes = _codes.data() + i * _stride;
            auto &row = _rows[i];
            double error = 0;
            for (size_t d = 0; d < dim; ++d)
            {
                if (!finite_float(point[d]))
                {
                    error = std::numeric_limits<double>::infinity();
                    break;
                }
                const int code = l2_code(point[d], _center[d], _step, 127);
                codes[d] = static_cast<int8_t>(code);
                row.adjusted_norm += code * (code + 256);
                const double residual = (static_cast<double>(point[d]) - _center[d]) - code * static_cast<double>(_step);
                error += residual * residual;
            }
            // Round the reconstruction error outwards, with headroom for the bound calculation.
            row.error = static_cast<float>(std::sqrt(error) / _step * 1.00001 + 1e-12);
        }
    }
#endif
}

bool L2SearchBounds::prepare(const float *vector, Query &query) const
{
    if (_stride == 0)
        return false;
    const int scale = _vnni ? 1 : 2;
    const int offset = 128 / scale;
    query.codes.resize(_stride, static_cast<uint8_t>(offset));
    std::fill(query.codes.begin() + _center.size(), query.codes.end(), static_cast<uint8_t>(offset));
    int squared_norm = 0;
    double error = 0;
    for (size_t d = 0; d < _center.size(); ++d)
    {
        const float value = vector[d];
        if (!finite_float(value))
            return false;
        const int code = l2_code(value, _center[d], static_cast<double>(_step) * scale, offset - 1);
        query.codes[d] = static_cast<uint8_t>(code + offset);
        squared_norm += code * code;
        const double residual = (static_cast<double>(value) - _center[d]) - code * scale * static_cast<double>(_step);
        error += residual * residual;
    }
    query.squared_norm = squared_norm * scale * scale;
    // With flush-to-zero, each FP32 accumulation can lose up to the smallest
    // normal float. Add that allowance in distance units before screening.
    const double underflow = std::sqrt(_center.size() * static_cast<double>(std::numeric_limits<float>::min()));
    query.error = static_cast<float>((std::sqrt(error) * 1.00001 + underflow) / _step + 1e-12);
    return finite_float(query.error);
}

void L2SearchBounds::remove_outside(const Query &query, float squared_radius, std::vector<uint32_t> &ids) const
{
#if defined(__AVX2__) || defined(USE_AVX2)
    if (!finite_float(squared_radius) || squared_radius < 0)
        return;

    // Triangle inequality: a code can be farther away than its original vector by at most
    // the sum of both reconstruction errors. Include headroom for float L2 and subnormals.
    const float radius = std::sqrt(squared_radius) * (_radius_margin / _step) + query.error;
    size_t kept = 0;
    for (size_t i = 0; i < ids.size(); ++i)
    {
        constexpr size_t lookahead = 6;
        if (i + lookahead < ids.size())
        {
            const auto next = ids[i + lookahead];
            _mm_prefetch(reinterpret_cast<const char *>(&_rows[next]), _MM_HINT_T0);
            const char *next_code = reinterpret_cast<const char *>(_codes.data() + next * _stride);
            for (size_t d = 0; d < _stride; d += 128)
                _mm_prefetch(next_code + d, _MM_HINT_T0);
        }
        const uint32_t id = ids[i];
        const auto &row = _rows[id];
        const auto *base = _codes.data() + id * _stride;
        const auto *codes = query.codes.data();
#if defined(__GNUC__) && (defined(__i386__) || defined(__x86_64__))
        const int twice_dot = _vnni ? 2 * l2_code_dot_vnni(codes, base, _stride)
                                    : 4 * l2_code_dot(codes, base, _stride);
#else
        const int twice_dot = 4 * l2_code_dot(codes, base, _stride);
#endif
        const int code_distance = query.squared_norm + row.adjusted_norm - twice_dot;
        const float code_radius = radius + row.error;
        ids[kept] = id;
        kept += code_distance <= code_radius * code_radius;
    }
    ids.resize(kept);
#endif
}

//
// Base Class Implementatons
//
template <typename T>
float Distance<T>::compare(const T *a, const T *b, const float normA, const float normB, uint32_t length) const
{
    throw std::logic_error("This function is not implemented.");
}

template <typename T> uint32_t Distance<T>::post_normalization_dimension(uint32_t orig_dimension) const
{
    return orig_dimension;
}

template <typename T> diskann::Metric Distance<T>::get_metric() const
{
    return _distance_metric;
}

template <typename T> bool Distance<T>::preprocessing_required() const
{
    return false;
}

template <typename T>
void Distance<T>::preprocess_base_points(T *original_data, const size_t orig_dim, const size_t num_points)
{
}

template <typename T> void Distance<T>::preprocess_query(const T *query_vec, const size_t query_dim, T *scratch_query)
{
    std::memcpy(scratch_query, query_vec, query_dim * sizeof(T));
}

template <typename T> size_t Distance<T>::get_required_alignment() const
{
    return _alignment_factor;
}

//
// Cosine distance functions.
//

float DistanceCosineInt8::compare(const int8_t *a, const int8_t *b, uint32_t length) const
{
#ifdef _WINDOWS
    return diskann::CosineSimilarity2<int8_t>(a, b, length);
#else
    int magA = 0, magB = 0, scalarProduct = 0;
    for (uint32_t i = 0; i < length; i++)
    {
        magA += ((int32_t)a[i]) * ((int32_t)a[i]);
        magB += ((int32_t)b[i]) * ((int32_t)b[i]);
        scalarProduct += ((int32_t)a[i]) * ((int32_t)b[i]);
    }
    // similarity == 1-cosine distance
    return 1.0f - (float)(scalarProduct / (sqrt(magA) * sqrt(magB)));
#endif
}

float DistanceCosineFloat::compare(const float *a, const float *b, uint32_t length) const
{
#ifdef _WINDOWS
    return diskann::CosineSimilarity2<float>(a, b, length);
#else
    float magA = 0, magB = 0, scalarProduct = 0;
    for (uint32_t i = 0; i < length; i++)
    {
        magA += (a[i]) * (a[i]);
        magB += (b[i]) * (b[i]);
        scalarProduct += (a[i]) * (b[i]);
    }
    // similarity == 1-cosine distance
    return 1.0f - (scalarProduct / (sqrt(magA) * sqrt(magB)));
#endif
}

float SlowDistanceCosineUInt8::compare(const uint8_t *a, const uint8_t *b, uint32_t length) const
{
    int magA = 0, magB = 0, scalarProduct = 0;
    for (uint32_t i = 0; i < length; i++)
    {
        magA += ((uint32_t)a[i]) * ((uint32_t)a[i]);
        magB += ((uint32_t)b[i]) * ((uint32_t)b[i]);
        scalarProduct += ((uint32_t)a[i]) * ((uint32_t)b[i]);
    }
    // similarity == 1-cosine distance
    return 1.0f - (float)(scalarProduct / (sqrt(magA) * sqrt(magB)));
}

//
// L2 distance functions.
//

float DistanceL2Int8::compare(const int8_t *a, const int8_t *b, uint32_t size) const
{
#ifdef _WINDOWS
#ifdef USE_AVX2
    __m256 r = _mm256_setzero_ps();
    char *pX = (char *)a, *pY = (char *)b;
    while (size >= 32)
    {
        __m256i r1 = _mm256_subs_epi8(_mm256_loadu_si256((__m256i *)pX), _mm256_loadu_si256((__m256i *)pY));
        r = _mm256_add_ps(r, _mm256_mul_epi8(r1, r1));
        pX += 32;
        pY += 32;
        size -= 32;
    }
    while (size > 0)
    {
        __m128i r2 = _mm_subs_epi8(_mm_loadu_si128((__m128i *)pX), _mm_loadu_si128((__m128i *)pY));
        r = _mm256_add_ps(r, _mm256_mul32_pi8(r2, r2));
        pX += 4;
        pY += 4;
        size -= 4;
    }
    r = _mm256_hadd_ps(_mm256_hadd_ps(r, r), r);
    return r.m256_f32[0] + r.m256_f32[4];
#else
    int32_t result = 0;
#pragma omp simd reduction(+ : result) aligned(a, b : 8)
    for (int32_t i = 0; i < (int32_t)size; i++)
    {
        result += ((int32_t)((int16_t)a[i] - (int16_t)b[i])) * ((int32_t)((int16_t)a[i] - (int16_t)b[i]));
    }
    return (float)result;
#endif
#else
    int32_t result = 0;
#pragma omp simd reduction(+ : result) aligned(a, b : 8)
    for (int32_t i = 0; i < (int32_t)size; i++)
    {
        result += ((int32_t)((int16_t)a[i] - (int16_t)b[i])) * ((int32_t)((int16_t)a[i] - (int16_t)b[i]));
    }
    return (float)result;
#endif
}

float DistanceL2UInt8::compare(const uint8_t *a, const uint8_t *b, uint32_t size) const
{
    uint32_t result = 0;
#ifndef _WINDOWS
#pragma omp simd reduction(+ : result) aligned(a, b : 8)
#endif
    for (int32_t i = 0; i < (int32_t)size; i++)
    {
        result += ((int32_t)((int16_t)a[i] - (int16_t)b[i])) * ((int32_t)((int16_t)a[i] - (int16_t)b[i]));
    }
    return (float)result;
}

#ifndef _WINDOWS
float DistanceL2Float::compare(const float *a, const float *b, uint32_t size) const
{
    a = (const float *)__builtin_assume_aligned(a, 32);
    b = (const float *)__builtin_assume_aligned(b, 32);
#else
float DistanceL2Float::compare(const float *a, const float *b, uint32_t size) const
{
#endif

    float result = 0;
#ifdef USE_AVX2
    // assume size is divisible by 8
    uint16_t niters = (uint16_t)(size / 8);
    __m256 sum = _mm256_setzero_ps();
    for (uint16_t j = 0; j < niters; j++)
    {
        // scope is a[8j:8j+7], b[8j:8j+7]
        // load a_vec
        if (j < (niters - 1))
        {
            _mm_prefetch((char *)(a + 8 * (j + 1)), _MM_HINT_T0);
            _mm_prefetch((char *)(b + 8 * (j + 1)), _MM_HINT_T0);
        }
        __m256 a_vec = _mm256_load_ps(a + 8 * j);
        // load b_vec
        __m256 b_vec = _mm256_load_ps(b + 8 * j);
        // a_vec - b_vec
        __m256 tmp_vec = _mm256_sub_ps(a_vec, b_vec);

        sum = _mm256_fmadd_ps(tmp_vec, tmp_vec, sum);
    }

    // horizontal add sum
    result = _mm256_reduce_add_ps(sum);
#else
#ifndef _WINDOWS
#pragma omp simd reduction(+ : result) aligned(a, b : 32)
#endif
    for (int32_t i = 0; i < (int32_t)size; i++)
    {
        result += (a[i] - b[i]) * (a[i] - b[i]);
    }
#endif
    return result;
}

template <typename T> float SlowDistanceL2<T>::compare(const T *a, const T *b, uint32_t length) const
{
    float result = 0.0f;
    for (uint32_t i = 0; i < length; i++)
    {
        result += ((float)(a[i] - b[i])) * (a[i] - b[i]);
    }
    return result;
}

#ifdef _WINDOWS
float AVXDistanceL2Int8::compare(const int8_t *a, const int8_t *b, uint32_t length) const
{
    __m128 r = _mm_setzero_ps();
    __m128i r1;
    while (length >= 16)
    {
        r1 = _mm_subs_epi8(_mm_load_si128((__m128i *)a), _mm_load_si128((__m128i *)b));
        r = _mm_add_ps(r, _mm_mul_epi8(r1));
        a += 16;
        b += 16;
        length -= 16;
    }
    r = _mm_hadd_ps(_mm_hadd_ps(r, r), r);
    float res = r.m128_f32[0];

    if (length >= 8)
    {
        __m128 r2 = _mm_setzero_ps();
        __m128i r3 = _mm_subs_epi8(_mm_load_si128((__m128i *)(a - 8)), _mm_load_si128((__m128i *)(b - 8)));
        r2 = _mm_add_ps(r2, _mm_mulhi_epi8(r3));
        a += 8;
        b += 8;
        length -= 8;
        r2 = _mm_hadd_ps(_mm_hadd_ps(r2, r2), r2);
        res += r2.m128_f32[0];
    }

    if (length >= 4)
    {
        __m128 r2 = _mm_setzero_ps();
        __m128i r3 = _mm_subs_epi8(_mm_load_si128((__m128i *)(a - 12)), _mm_load_si128((__m128i *)(b - 12)));
        r2 = _mm_add_ps(r2, _mm_mulhi_epi8_shift32(r3));
        res += r2.m128_f32[0] + r2.m128_f32[1];
    }

    return res;
}

float AVXDistanceL2Float::compare(const float *a, const float *b, uint32_t length) const
{
    __m128 diff, v1, v2;
    __m128 sum = _mm_set1_ps(0);

    while (length >= 4)
    {
        v1 = _mm_loadu_ps(a);
        a += 4;
        v2 = _mm_loadu_ps(b);
        b += 4;
        diff = _mm_sub_ps(v1, v2);
        sum = _mm_add_ps(sum, _mm_mul_ps(diff, diff));
        length -= 4;
    }

    return sum.m128_f32[0] + sum.m128_f32[1] + sum.m128_f32[2] + sum.m128_f32[3];
}
#else
float AVXDistanceL2Int8::compare(const int8_t *, const int8_t *, uint32_t) const
{
    return 0;
}
float AVXDistanceL2Float::compare(const float *, const float *, uint32_t) const
{
    return 0;
}
#endif

template <typename T> float DistanceInnerProduct<T>::inner_product(const T *a, const T *b, uint32_t size) const
{
    if (!std::is_floating_point<T>::value)
    {
        diskann::cerr << "ERROR: Inner Product only defined for float currently." << std::endl;
        throw diskann::ANNException("ERROR: Inner Product only defined for float currently.", -1, __FUNCSIG__, __FILE__,
                                    __LINE__);
    }

    float result = 0;

#ifdef __GNUC__
#ifdef USE_AVX2
#define AVX_DOT(addr1, addr2, dest, tmp1, tmp2)                                                                        \
    tmp1 = _mm256_loadu_ps(addr1);                                                                                     \
    tmp2 = _mm256_loadu_ps(addr2);                                                                                     \
    tmp1 = _mm256_mul_ps(tmp1, tmp2);                                                                                  \
    dest = _mm256_add_ps(dest, tmp1);

    __m256 sum;
    __m256 l0, l1;
    __m256 r0, r1;
    uint32_t D = (size + 7) & ~7U;
    uint32_t DR = D % 16;
    uint32_t DD = D - DR;
    const float *l = (float *)a;
    const float *r = (float *)b;
    const float *e_l = l + DD;
    const float *e_r = r + DD;
    float unpack[8] __attribute__((aligned(32))) = {0, 0, 0, 0, 0, 0, 0, 0};

    sum = _mm256_loadu_ps(unpack);
    if (DR)
    {
        AVX_DOT(e_l, e_r, sum, l0, r0);
    }

    for (uint32_t i = 0; i < DD; i += 16, l += 16, r += 16)
    {
        AVX_DOT(l, r, sum, l0, r0);
        AVX_DOT(l + 8, r + 8, sum, l1, r1);
    }
    _mm256_storeu_ps(unpack, sum);
    result = unpack[0] + unpack[1] + unpack[2] + unpack[3] + unpack[4] + unpack[5] + unpack[6] + unpack[7];

#else
#ifdef __SSE2__
#define SSE_DOT(addr1, addr2, dest, tmp1, tmp2)                                                                        \
    tmp1 = _mm128_loadu_ps(addr1);                                                                                     \
    tmp2 = _mm128_loadu_ps(addr2);                                                                                     \
    tmp1 = _mm128_mul_ps(tmp1, tmp2);                                                                                  \
    dest = _mm128_add_ps(dest, tmp1);
    __m128 sum;
    __m128 l0, l1, l2, l3;
    __m128 r0, r1, r2, r3;
    uint32_t D = (size + 3) & ~3U;
    uint32_t DR = D % 16;
    uint32_t DD = D - DR;
    const float *l = a;
    const float *r = b;
    const float *e_l = l + DD;
    const float *e_r = r + DD;
    float unpack[4] __attribute__((aligned(16))) = {0, 0, 0, 0};

    sum = _mm_load_ps(unpack);
    switch (DR)
    {
    case 12:
        SSE_DOT(e_l + 8, e_r + 8, sum, l2, r2);
    case 8:
        SSE_DOT(e_l + 4, e_r + 4, sum, l1, r1);
    case 4:
        SSE_DOT(e_l, e_r, sum, l0, r0);
    default:
        break;
    }
    for (uint32_t i = 0; i < DD; i += 16, l += 16, r += 16)
    {
        SSE_DOT(l, r, sum, l0, r0);
        SSE_DOT(l + 4, r + 4, sum, l1, r1);
        SSE_DOT(l + 8, r + 8, sum, l2, r2);
        SSE_DOT(l + 12, r + 12, sum, l3, r3);
    }
    _mm_storeu_ps(unpack, sum);
    result += unpack[0] + unpack[1] + unpack[2] + unpack[3];
#else

    float dot0, dot1, dot2, dot3;
    const float *last = a + size;
    const float *unroll_group = last - 3;

    /* Process 4 items with each loop for efficiency. */
    while (a < unroll_group)
    {
        dot0 = a[0] * b[0];
        dot1 = a[1] * b[1];
        dot2 = a[2] * b[2];
        dot3 = a[3] * b[3];
        result += dot0 + dot1 + dot2 + dot3;
        a += 4;
        b += 4;
    }
    /* Process last 0-3 pixels.  Not needed for standard vector lengths. */
    while (a < last)
    {
        result += *a++ * *b++;
    }
#endif
#endif
#endif
    return result;
}

template <typename T> float DistanceFastL2<T>::compare(const T *a, const T *b, float norm, uint32_t size) const
{
    float result = -2 * DistanceInnerProduct<T>::inner_product(a, b, size);
    result += norm;
    return result;
}

template <typename T> float DistanceFastL2<T>::norm(const T *a, uint32_t size) const
{
    if (!std::is_floating_point<T>::value)
    {
        diskann::cerr << "ERROR: FastL2 only defined for float currently." << std::endl;
        throw diskann::ANNException("ERROR: FastL2 only defined for float currently.", -1, __FUNCSIG__, __FILE__,
                                    __LINE__);
    }
    float result = 0;
#ifdef __GNUC__
#ifdef __AVX__
#define AVX_L2NORM(addr, dest, tmp)                                                                                    \
    tmp = _mm256_loadu_ps(addr);                                                                                       \
    tmp = _mm256_mul_ps(tmp, tmp);                                                                                     \
    dest = _mm256_add_ps(dest, tmp);

    __m256 sum;
    __m256 l0, l1;
    uint32_t D = (size + 7) & ~7U;
    uint32_t DR = D % 16;
    uint32_t DD = D - DR;
    const float *l = (float *)a;
    const float *e_l = l + DD;
    float unpack[8] __attribute__((aligned(32))) = {0, 0, 0, 0, 0, 0, 0, 0};

    sum = _mm256_loadu_ps(unpack);
    if (DR)
    {
        AVX_L2NORM(e_l, sum, l0);
    }
    for (uint32_t i = 0; i < DD; i += 16, l += 16)
    {
        AVX_L2NORM(l, sum, l0);
        AVX_L2NORM(l + 8, sum, l1);
    }
    _mm256_storeu_ps(unpack, sum);
    result = unpack[0] + unpack[1] + unpack[2] + unpack[3] + unpack[4] + unpack[5] + unpack[6] + unpack[7];
#else
#ifdef __SSE2__
#define SSE_L2NORM(addr, dest, tmp)                                                                                    \
    tmp = _mm128_loadu_ps(addr);                                                                                       \
    tmp = _mm128_mul_ps(tmp, tmp);                                                                                     \
    dest = _mm128_add_ps(dest, tmp);

    __m128 sum;
    __m128 l0, l1, l2, l3;
    uint32_t D = (size + 3) & ~3U;
    uint32_t DR = D % 16;
    uint32_t DD = D - DR;
    const float *l = a;
    const float *e_l = l + DD;
    float unpack[4] __attribute__((aligned(16))) = {0, 0, 0, 0};

    sum = _mm_load_ps(unpack);
    switch (DR)
    {
    case 12:
        SSE_L2NORM(e_l + 8, sum, l2);
    case 8:
        SSE_L2NORM(e_l + 4, sum, l1);
    case 4:
        SSE_L2NORM(e_l, sum, l0);
    default:
        break;
    }
    for (uint32_t i = 0; i < DD; i += 16, l += 16)
    {
        SSE_L2NORM(l, sum, l0);
        SSE_L2NORM(l + 4, sum, l1);
        SSE_L2NORM(l + 8, sum, l2);
        SSE_L2NORM(l + 12, sum, l3);
    }
    _mm_storeu_ps(unpack, sum);
    result += unpack[0] + unpack[1] + unpack[2] + unpack[3];
#else
    float dot0, dot1, dot2, dot3;
    const float *last = a + size;
    const float *unroll_group = last - 3;

    /* Process 4 items with each loop for efficiency. */
    while (a < unroll_group)
    {
        dot0 = a[0] * a[0];
        dot1 = a[1] * a[1];
        dot2 = a[2] * a[2];
        dot3 = a[3] * a[3];
        result += dot0 + dot1 + dot2 + dot3;
        a += 4;
    }
    /* Process last 0-3 pixels.  Not needed for standard vector lengths. */
    while (a < last)
    {
        result += (*a) * (*a);
        a++;
    }
#endif
#endif
#endif
    return result;
}

float AVXDistanceInnerProductFloat::compare(const float *a, const float *b, uint32_t size) const
{
    float result = 0.0f;
#define AVX_DOT(addr1, addr2, dest, tmp1, tmp2)                                                                        \
    tmp1 = _mm256_loadu_ps(addr1);                                                                                     \
    tmp2 = _mm256_loadu_ps(addr2);                                                                                     \
    tmp1 = _mm256_mul_ps(tmp1, tmp2);                                                                                  \
    dest = _mm256_add_ps(dest, tmp1);

    __m256 sum;
    __m256 l0, l1;
    __m256 r0, r1;
    uint32_t D = (size + 7) & ~7U;
    uint32_t DR = D % 16;
    uint32_t DD = D - DR;
    const float *l = (float *)a;
    const float *r = (float *)b;
    const float *e_l = l + DD;
    const float *e_r = r + DD;
#ifndef _WINDOWS
    float unpack[8] __attribute__((aligned(32))) = {0, 0, 0, 0, 0, 0, 0, 0};
#else
    __declspec(align(32)) float unpack[8] = {0, 0, 0, 0, 0, 0, 0, 0};
#endif

    sum = _mm256_loadu_ps(unpack);
    if (DR)
    {
        AVX_DOT(e_l, e_r, sum, l0, r0);
    }

    for (uint32_t i = 0; i < DD; i += 16, l += 16, r += 16)
    {
        AVX_DOT(l, r, sum, l0, r0);
        AVX_DOT(l + 8, r + 8, sum, l1, r1);
    }
    _mm256_storeu_ps(unpack, sum);
    result = unpack[0] + unpack[1] + unpack[2] + unpack[3] + unpack[4] + unpack[5] + unpack[6] + unpack[7];

    return -result;
}

uint32_t AVXNormalizedCosineDistanceFloat::post_normalization_dimension(uint32_t orig_dimension) const
{
    return orig_dimension;
}
bool AVXNormalizedCosineDistanceFloat::preprocessing_required() const
{
    return true;
}
void AVXNormalizedCosineDistanceFloat::preprocess_base_points(float *original_data, const size_t orig_dim,
                                                              const size_t num_points)
{
    for (uint32_t i = 0; i < num_points; i++)
    {
        normalize((float *)(original_data + i * orig_dim), orig_dim);
    }
}

void AVXNormalizedCosineDistanceFloat::preprocess_query(const float *query_vec, const size_t query_dim,
                                                        float *query_scratch)
{
    normalize_and_copy(query_vec, (uint32_t)query_dim, query_scratch);
}

void AVXNormalizedCosineDistanceFloat::normalize_and_copy(const float *query_vec, const uint32_t query_dim,
                                                          float *query_target) const
{
    float norm = get_norm(query_vec, query_dim);

    for (uint32_t i = 0; i < query_dim; i++)
    {
        query_target[i] = query_vec[i] / norm;
    }
}

// Get the right distance function for the given metric.
template <> diskann::Distance<float> *get_distance_function(diskann::Metric m)
{
    if (m == diskann::Metric::L2)
    {
        if (Avx2SupportedCPU)
        {
            diskann::cout << "L2: Using AVX2 distance computation DistanceL2Float" << std::endl;
            return new diskann::DistanceL2Float();
        }
        else if (AvxSupportedCPU)
        {
            diskann::cout << "L2: AVX2 not supported. Using AVX distance computation" << std::endl;
            return new diskann::AVXDistanceL2Float();
        }
        else
        {
            diskann::cout << "L2: Older CPU. Using slow distance computation" << std::endl;
            return new diskann::SlowDistanceL2<float>();
        }
    }
    else if (m == diskann::Metric::COSINE)
    {
        diskann::cout << "Cosine: Using either AVX or AVX2 implementation" << std::endl;
        return new diskann::DistanceCosineFloat();
    }
    else if (m == diskann::Metric::INNER_PRODUCT)
    {
        diskann::cout << "Inner product: Using AVX2 implementation "
                         "AVXDistanceInnerProductFloat"
                      << std::endl;
        return new diskann::AVXDistanceInnerProductFloat();
    }
    else if (m == diskann::Metric::FAST_L2)
    {
        diskann::cout << "Fast_L2: Using AVX2 implementation with norm "
                         "memoization DistanceFastL2<float>"
                      << std::endl;
        return new diskann::DistanceFastL2<float>();
    }
    else
    {
        std::stringstream stream;
        stream << "Only L2, cosine, and inner product supported for floating "
                  "point vectors as of now."
               << std::endl;
        diskann::cerr << stream.str() << std::endl;
        throw diskann::ANNException(stream.str(), -1, __FUNCSIG__, __FILE__, __LINE__);
    }
}

template <> diskann::Distance<int8_t> *get_distance_function(diskann::Metric m)
{
    if (m == diskann::Metric::L2)
    {
        if (Avx2SupportedCPU)
        {
            diskann::cout << "Using AVX2 distance computation DistanceL2Int8." << std::endl;
            return new diskann::DistanceL2Int8();
        }
        else if (AvxSupportedCPU)
        {
            diskann::cout << "AVX2 not supported. Using AVX distance computation" << std::endl;
            return new diskann::AVXDistanceL2Int8();
        }
        else
        {
            diskann::cout << "Older CPU. Using slow distance computation "
                             "SlowDistanceL2Int<int8_t>."
                          << std::endl;
            return new diskann::SlowDistanceL2<int8_t>();
        }
    }
    else if (m == diskann::Metric::COSINE)
    {
        diskann::cout << "Using either AVX or AVX2 for Cosine similarity "
                         "DistanceCosineInt8."
                      << std::endl;
        return new diskann::DistanceCosineInt8();
    }
    else
    {
        std::stringstream stream;
        stream << "Only L2 and cosine supported for signed byte vectors." << std::endl;
        diskann::cerr << stream.str() << std::endl;
        throw diskann::ANNException(stream.str(), -1, __FUNCSIG__, __FILE__, __LINE__);
    }
}

template <> diskann::Distance<uint8_t> *get_distance_function(diskann::Metric m)
{
    if (m == diskann::Metric::L2)
    {
#ifdef _WINDOWS
        diskann::cout << "WARNING: AVX/AVX2 distance function not defined for Uint8. "
                         "Using "
                         "slow version. "
                         "Contact gopalsr@microsoft.com if you need AVX/AVX2 support."
                      << std::endl;
#endif
        return new diskann::DistanceL2UInt8();
    }
    else if (m == diskann::Metric::COSINE)
    {
        diskann::cout << "AVX/AVX2 distance function not defined for Uint8. Using "
                         "slow version SlowDistanceCosineUint8() "
                         "Contact gopalsr@microsoft.com if you need AVX/AVX2 support."
                      << std::endl;
        return new diskann::SlowDistanceCosineUInt8();
    }
    else
    {
        std::stringstream stream;
        stream << "Only L2 and cosine supported for uint32_t byte vectors." << std::endl;
        diskann::cerr << stream.str() << std::endl;
        throw diskann::ANNException(stream.str(), -1, __FUNCSIG__, __FILE__, __LINE__);
    }
}

template DISKANN_DLLEXPORT class DistanceInnerProduct<float>;
template DISKANN_DLLEXPORT class DistanceInnerProduct<int8_t>;
template DISKANN_DLLEXPORT class DistanceInnerProduct<uint8_t>;

template DISKANN_DLLEXPORT class DistanceFastL2<float>;
template DISKANN_DLLEXPORT class DistanceFastL2<int8_t>;
template DISKANN_DLLEXPORT class DistanceFastL2<uint8_t>;

template DISKANN_DLLEXPORT class SlowDistanceL2<float>;
template DISKANN_DLLEXPORT class SlowDistanceL2<int8_t>;
template DISKANN_DLLEXPORT class SlowDistanceL2<uint8_t>;

template DISKANN_DLLEXPORT Distance<float> *get_distance_function(Metric m);
template DISKANN_DLLEXPORT Distance<int8_t> *get_distance_function(Metric m);
template DISKANN_DLLEXPORT Distance<uint8_t> *get_distance_function(Metric m);

} // namespace diskann
