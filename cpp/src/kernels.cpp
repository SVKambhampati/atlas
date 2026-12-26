// Distance kernels. The scalar loop is a strict left-to-right float reduction; without
// -ffast-math the compiler may not reassociate it, so it stays scalar (verified with
// -Rpass-missed=loop-vectorize, see docs/PROFILE.md). The SIMD kernels use 4 independent
// accumulators to hide FMA latency and handle any tail with a scalar loop.
#include <atomic>

#include "atlas/atlas.h"

#if defined(__ARM_NEON)
#include <arm_neon.h>
#elif defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#endif

namespace atlas {
namespace {
std::atomic<bool> g_simd{true};
}

float dot_scalar(const float* a, const float* b, size_t d) {
  float s = 0.f;
  for (size_t i = 0; i < d; ++i) s += a[i] * b[i];
  return s;
}

#if defined(__ARM_NEON)
static float dot_simd(const float* a, const float* b, size_t d) {
  float32x4_t s0 = vdupq_n_f32(0), s1 = s0, s2 = s0, s3 = s0;
  size_t i = 0;
  for (; i + 16 <= d; i += 16) {
    s0 = vfmaq_f32(s0, vld1q_f32(a + i), vld1q_f32(b + i));
    s1 = vfmaq_f32(s1, vld1q_f32(a + i + 4), vld1q_f32(b + i + 4));
    s2 = vfmaq_f32(s2, vld1q_f32(a + i + 8), vld1q_f32(b + i + 8));
    s3 = vfmaq_f32(s3, vld1q_f32(a + i + 12), vld1q_f32(b + i + 12));
  }
  for (; i + 4 <= d; i += 4) s0 = vfmaq_f32(s0, vld1q_f32(a + i), vld1q_f32(b + i));
  float s = vaddvq_f32(vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3)));
  for (; i < d; ++i) s += a[i] * b[i];
  return s;
}
// Same per-vector accumulation order as dot_simd (so results are bit-identical), but the four
// vectors' loads are interleaved: four independent miss streams instead of one.
static void dot4_simd(const float* q, const float* const v[4], size_t d, float out[4]) {
  float32x4_t s[4][4];
  for (auto& a : s) a[0] = a[1] = a[2] = a[3] = vdupq_n_f32(0);
  size_t i = 0;
  for (; i + 16 <= d; i += 16) {
    float32x4_t q0 = vld1q_f32(q + i), q1 = vld1q_f32(q + i + 4), q2 = vld1q_f32(q + i + 8), q3 = vld1q_f32(q + i + 12);
    for (int t = 0; t < 4; ++t) {
      s[t][0] = vfmaq_f32(s[t][0], q0, vld1q_f32(v[t] + i));
      s[t][1] = vfmaq_f32(s[t][1], q1, vld1q_f32(v[t] + i + 4));
      s[t][2] = vfmaq_f32(s[t][2], q2, vld1q_f32(v[t] + i + 8));
      s[t][3] = vfmaq_f32(s[t][3], q3, vld1q_f32(v[t] + i + 12));
    }
  }
  size_t i4 = i;
  for (int t = 0; t < 4; ++t) {
    size_t j = i4;
    for (; j + 4 <= d; j += 4) s[t][0] = vfmaq_f32(s[t][0], vld1q_f32(v[t] + j), vld1q_f32(q + j));
    float r = vaddvq_f32(vaddq_f32(vaddq_f32(s[t][0], s[t][1]), vaddq_f32(s[t][2], s[t][3])));
    for (; j < d; ++j) r += v[t][j] * q[j];
    out[t] = r;
  }
}
#define ATLAS_HAVE_DOT4 1
static constexpr const char* kBackend = "neon";
#elif defined(__AVX2__) && defined(__FMA__)
static float dot_simd(const float* a, const float* b, size_t d) {
  __m256 s0 = _mm256_setzero_ps(), s1 = s0, s2 = s0, s3 = s0;
  size_t i = 0;
  for (; i + 32 <= d; i += 32) {
    s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), s0);
    s1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8), s1);
    s2 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 16), _mm256_loadu_ps(b + i + 16), s2);
    s3 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 24), _mm256_loadu_ps(b + i + 24), s3);
  }
  for (; i + 8 <= d; i += 8) s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), s0);
  __m256 s = _mm256_add_ps(_mm256_add_ps(s0, s1), _mm256_add_ps(s2, s3));
  __m128 h = _mm_add_ps(_mm256_castps256_ps128(s), _mm256_extractf128_ps(s, 1));
  h = _mm_hadd_ps(h, h);
  h = _mm_hadd_ps(h, h);
  float r = _mm_cvtss_f32(h);
  for (; i < d; ++i) r += a[i] * b[i];
  return r;
}
static constexpr const char* kBackend = "avx2";
#else
static float dot_simd(const float* a, const float* b, size_t d) { return dot_scalar(a, b, d); }
static constexpr const char* kBackend = "scalar";
#endif

void dot4(const float* q, const float* const v[4], size_t d, float out[4]) {
#ifdef ATLAS_HAVE_DOT4
  if (g_simd.load(std::memory_order_relaxed)) return dot4_simd(q, v, d, out);
#endif
  for (int t = 0; t < 4; ++t) out[t] = dot(v[t], q, d);
}

float dot(const float* a, const float* b, size_t d) {
  return g_simd.load(std::memory_order_relaxed) ? dot_simd(a, b, d) : dot_scalar(a, b, d);
}

void set_simd_enabled(bool on) { g_simd.store(on); }
bool simd_enabled() { return g_simd.load(); }
const char* simd_backend() { return g_simd.load() ? kBackend : "scalar"; }

}  // namespace atlas
