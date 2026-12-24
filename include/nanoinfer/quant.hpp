// Weight quantisation formats and dot-product kernels.
//
// Every format is group-wise along the input dimension (a group never straddles rows):
//   F32  : reference
//   Q8   : symmetric int8, scale = absmax/127                               (cf. ggml Q8_0)
//   Q4   : symmetric int4 in [-8,7], scale = (signed absmax)/-8            (cf. ggml Q4_0)
//   Q4C  : as Q4 but the scale is chosen by a clipping search + least-squares refit
//   Q4A  : asymmetric int4 in [0,15] with per-group min and scale         (cf. ggml Q4_1)
// int4 values are packed per 32-block in 16 bytes: element j in the low nibble of byte j, element
// j+16 in the high nibble (the ggml layout, which unpacks with two SIMD ops).
//
// Two matmul paths:
//   A32 : dequantise a weight row to fp32, fp32 dot products (weight-only quantisation, "W4A16")
//   A8  : activations quantised per 32-block to int8, integer dot products (what ggml does for
//         Q4_0/Q8_0 matmuls, i.e. "W4A8"/"W8A8")
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
#include <immintrin.h>
#define NI_AVX2 1
#endif

namespace nanoinfer {

enum class QType { F32, Q8, Q4, Q4C, Q4A };

inline const char* qtype_name(QType t) {
  switch (t) {
    case QType::F32: return "f32";
    case QType::Q8: return "q8";
    case QType::Q4: return "q4";
    case QType::Q4C: return "q4c";
    default: return "q4a";
  }
}

inline QType parse_qtype(const std::string& s) {
  if (s == "f32") return QType::F32;
  if (s == "q8") return QType::Q8;
  if (s == "q4") return QType::Q4;
  if (s == "q4c") return QType::Q4C;
  if (s == "q4a") return QType::Q4A;
  throw std::invalid_argument("unknown qtype " + s);
}

inline bool is_q4(QType t) { return t == QType::Q4 || t == QType::Q4C || t == QType::Q4A; }

struct QTensor {
  QType type = QType::F32;
  int64_t rows = 0, cols = 0;
  int64_t group = 32;
  std::vector<float> f;       // F32
  std::vector<int8_t> q8;     // Q8: rows*cols
  std::vector<uint8_t> q4;    // Q4*: rows*cols/2
  std::vector<float> scale;   // rows * (cols/group)
  std::vector<float> minv;    // Q4A only

  int64_t groups_per_row() const { return cols / group; }
  /// Storage bits per weight, counting each scale/min as fp16 (as ggml stores them).
  double bits_per_weight() const {
    switch (type) {
      case QType::F32: return 16.0;  // the source checkpoint is fp16; F32 is only the compute format
      case QType::Q8: return 8.0 + 16.0 / static_cast<double>(group);
      case QType::Q4A: return 4.0 + 32.0 / static_cast<double>(group);
      default: return 4.0 + 16.0 / static_cast<double>(group);
    }
  }
  double storage_bytes() const { return bits_per_weight() * static_cast<double>(rows * cols) / 8.0; }
};

// ------------------------------------------------------------------------------------------ fp32
inline float dot_f32(const float* a, const float* b, int64_t n) {
  int64_t i = 0;
  float r = 0.f;
#ifdef NI_AVX2
  __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps(), s2 = _mm256_setzero_ps(), s3 = _mm256_setzero_ps();
  for (; i + 32 <= n; i += 32) {
    s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), s0);
    s1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8), s1);
    s2 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 16), _mm256_loadu_ps(b + i + 16), s2);
    s3 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 24), _mm256_loadu_ps(b + i + 24), s3);
  }
  for (; i + 8 <= n; i += 8) s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), s0);
  __m256 s = _mm256_add_ps(_mm256_add_ps(s0, s1), _mm256_add_ps(s2, s3));
  __m128 lo = _mm_add_ps(_mm256_castps256_ps128(s), _mm256_extractf128_ps(s, 1));
  lo = _mm_hadd_ps(lo, lo);
  lo = _mm_hadd_ps(lo, lo);
  r = _mm_cvtss_f32(lo);
#endif
  for (; i < n; ++i) r += a[i] * b[i];
  return r;
}

/// Register-blocked micro-kernel: out[r*4+t] = w_r . x_t for 2 weight rows and 4 activation rows.
/// 6 loads feed 8 FMAs (vs 2 loads per FMA for a plain dot), which is what makes prefill compute-bound.
inline void dot_2x4(const float* w0, const float* w1, const float* x0, const float* x1, const float* x2, const float* x3,
                    int64_t n, float* out) {
  int64_t i = 0;
  float r[8] = {0, 0, 0, 0, 0, 0, 0, 0};
#ifdef NI_AVX2
  __m256 a00 = _mm256_setzero_ps(), a01 = a00, a02 = a00, a03 = a00, a10 = a00, a11 = a00, a12 = a00, a13 = a00;
  for (; i + 8 <= n; i += 8) {
    __m256 u = _mm256_loadu_ps(w0 + i), v = _mm256_loadu_ps(w1 + i);
    __m256 b = _mm256_loadu_ps(x0 + i);
    a00 = _mm256_fmadd_ps(u, b, a00);
    a10 = _mm256_fmadd_ps(v, b, a10);
    b = _mm256_loadu_ps(x1 + i);
    a01 = _mm256_fmadd_ps(u, b, a01);
    a11 = _mm256_fmadd_ps(v, b, a11);
    b = _mm256_loadu_ps(x2 + i);
    a02 = _mm256_fmadd_ps(u, b, a02);
    a12 = _mm256_fmadd_ps(v, b, a12);
    b = _mm256_loadu_ps(x3 + i);
    a03 = _mm256_fmadd_ps(u, b, a03);
    a13 = _mm256_fmadd_ps(v, b, a13);
  }
  auto hs = [](__m256 s) {
    __m128 lo = _mm_add_ps(_mm256_castps256_ps128(s), _mm256_extractf128_ps(s, 1));
    lo = _mm_hadd_ps(lo, lo);
    lo = _mm_hadd_ps(lo, lo);
    return _mm_cvtss_f32(lo);
  };
  r[0] = hs(a00), r[1] = hs(a01), r[2] = hs(a02), r[3] = hs(a03);
  r[4] = hs(a10), r[5] = hs(a11), r[6] = hs(a12), r[7] = hs(a13);
#endif
  for (; i < n; ++i) {
    r[0] += w0[i] * x0[i], r[1] += w0[i] * x1[i], r[2] += w0[i] * x2[i], r[3] += w0[i] * x3[i];
    r[4] += w1[i] * x0[i], r[5] += w1[i] * x1[i], r[6] += w1[i] * x2[i], r[7] += w1[i] * x3[i];
  }
  for (int k = 0; k < 8; ++k) out[k] = r[k];
}

// ------------------------------------------------------------------------------- quantisation
inline void quantize_q4_group(const float* w, int64_t g, uint8_t* nib_vals, float& s, bool clip_search) {
  // nib_vals receives g unpacked values in [0,15] (q+8)
  float amax = 0.f, m = 0.f;
  for (int64_t i = 0; i < g; ++i)
    if (std::fabs(w[i]) > amax) {
      amax = std::fabs(w[i]);
      m = w[i];
    }
  if (amax == 0.f) {
    s = 0.f;
    std::fill(nib_vals, nib_vals + g, uint8_t{8});
    return;
  }
  auto quant_with = [&](float sc, uint8_t* out) {
    float inv = 1.f / sc, err = 0.f;
    for (int64_t i = 0; i < g; ++i) {
      int q = static_cast<int>(std::lround(w[i] * inv));
      q = std::clamp(q, -8, 7);
      out[i] = static_cast<uint8_t>(q + 8);
      float e = w[i] - sc * static_cast<float>(q);
      err += e * e;
    }
    return err;
  };
  s = m / -8.f;
  float best = quant_with(s, nib_vals);
  if (!clip_search) return;
  std::vector<uint8_t> tmp(static_cast<size_t>(g));
  for (int k = 1; k <= 12; ++k) {  // shrink the range (clip outliers), then refit the scale by least squares
    float sc = m / -8.f * (1.f - 0.03f * static_cast<float>(k));
    quant_with(sc, tmp.data());
    double num = 0, den = 0;
    for (int64_t i = 0; i < g; ++i) {
      double q = static_cast<double>(tmp[i]) - 8.0;
      num += w[i] * q;
      den += q * q;
    }
    if (den <= 0) continue;
    float ls = static_cast<float>(num / den);
    float err = 0.f;
    for (int64_t i = 0; i < g; ++i) {
      float e = w[i] - ls * (static_cast<float>(tmp[i]) - 8.f);
      err += e * e;
    }
    if (err < best) {
      best = err;
      s = ls;
      std::copy(tmp.begin(), tmp.end(), nib_vals);
    }
  }
}

inline void pack_q4(const uint8_t* vals, int64_t n, uint8_t* out) {
  for (int64_t b = 0; b < n / 32; ++b)
    for (int j = 0; j < 16; ++j)
      out[b * 16 + j] = static_cast<uint8_t>(vals[b * 32 + j] | (vals[b * 32 + j + 16] << 4));
}

inline QTensor quantize(const float* w, int64_t rows, int64_t cols, QType type, int64_t group) {
  QTensor t;
  t.type = type;
  t.rows = rows;
  t.cols = cols;
  t.group = group <= 0 ? cols : group;
  if (type == QType::F32) {
    t.f.assign(w, w + rows * cols);
    return t;
  }
  if (t.group % 32 != 0 || cols % t.group != 0)
    throw std::invalid_argument("group must be a multiple of 32 dividing cols (" + std::to_string(cols) + ")");
  const int64_t G = t.groups_per_row(), g = t.group;
  t.scale.resize(static_cast<size_t>(rows * G));
  if (type == QType::Q8) {
    t.q8.resize(static_cast<size_t>(rows * cols));
    for (int64_t r = 0; r < rows; ++r)
      for (int64_t k = 0; k < G; ++k) {
        const float* src = w + r * cols + k * g;
        float amax = 0.f;
        for (int64_t i = 0; i < g; ++i) amax = std::max(amax, std::fabs(src[i]));
        float s = amax / 127.f, inv = s > 0 ? 1.f / s : 0.f;
        t.scale[r * G + k] = s;
        for (int64_t i = 0; i < g; ++i) t.q8[r * cols + k * g + i] = static_cast<int8_t>(std::lround(src[i] * inv));
      }
    return t;
  }
  t.q4.resize(static_cast<size_t>(rows * cols / 2));
  if (type == QType::Q4A) t.minv.resize(t.scale.size());
  std::vector<uint8_t> vals(static_cast<size_t>(cols));
  for (int64_t r = 0; r < rows; ++r) {
    for (int64_t k = 0; k < G; ++k) {
      const float* src = w + r * cols + k * g;
      uint8_t* v = vals.data() + k * g;
      if (type == QType::Q4A) {
        float mn = *std::min_element(src, src + g), mx = *std::max_element(src, src + g);
        float s = (mx - mn) / 15.f, inv = s > 0 ? 1.f / s : 0.f;
        t.scale[r * G + k] = s;
        t.minv[r * G + k] = mn;
        for (int64_t i = 0; i < g; ++i)
          v[i] = static_cast<uint8_t>(std::clamp(static_cast<int>(std::lround((src[i] - mn) * inv)), 0, 15));
      } else {
        quantize_q4_group(src, g, v, t.scale[r * G + k], type == QType::Q4C);
      }
    }
    pack_q4(vals.data(), cols, t.q4.data() + r * cols / 2);
  }
  return t;
}

inline void dequant_row(const QTensor& t, int64_t r, float* out) {
  // One scale lookup per group (groups are whole 32-blocks), so the inner loops vectorise; this is
  // the hot path of weight-only decoding, where a dequantised row is used for a single token.
  const int64_t cols = t.cols, G = t.groups_per_row(), g = t.group;
  switch (t.type) {
    case QType::F32: std::memcpy(out, t.f.data() + r * cols, static_cast<size_t>(cols) * 4); return;
    case QType::Q8:
      for (int64_t k = 0; k < G; ++k) {
        const float s = t.scale[r * G + k];
        const int8_t* q = t.q8.data() + r * cols + k * g;
        float* o = out + k * g;
        for (int64_t i = 0; i < g; ++i) o[i] = s * static_cast<float>(q[i]);
      }
      return;
    default: {
      const uint8_t* p = t.q4.data() + r * cols / 2;
      const bool asym = t.type == QType::Q4A;
      for (int64_t b = 0; b < cols / 32; ++b) {
        const int64_t k = r * G + (b * 32) / g;
        const float s = t.scale[k], mn = asym ? t.minv[k] : 0.f;
        const int off = asym ? 0 : 8;
        const uint8_t* pb = p + b * 16;
        float* o = out + b * 32;
#ifdef NI_AVX2
        const __m128i bytes = _mm_loadu_si128(reinterpret_cast<const __m128i*>(pb));
        const __m128i m4 = _mm_set1_epi8(0x0F);
        const __m128i nib[2] = {_mm_and_si128(bytes, m4), _mm_and_si128(_mm_srli_epi16(bytes, 4), m4)};
        const __m256i voff = _mm256_set1_epi32(off);
        const __m256 vs = _mm256_set1_ps(s), vmn = _mm256_set1_ps(mn);
        for (int h = 0; h < 2; ++h)
          for (int q = 0; q < 2; ++q) {
            __m128i src = q ? _mm_srli_si128(nib[h], 8) : nib[h];
            __m256 f = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(src), voff));
            __m256 v = _mm256_mul_ps(vs, f);
            if (asym) v = _mm256_add_ps(vmn, v);
            _mm256_storeu_ps(o + h * 16 + q * 8, v);
          }
        continue;
#endif
        if (asym) {
          for (int j = 0; j < 16; ++j) {
            o[j] = mn + s * static_cast<float>(pb[j] & 15);
            o[j + 16] = mn + s * static_cast<float>(pb[j] >> 4);
          }
        } else {
          for (int j = 0; j < 16; ++j) {
            o[j] = s * static_cast<float>((pb[j] & 15) - off);
            o[j + 16] = s * static_cast<float>((pb[j] >> 4) - off);
          }
        }
      }
    }
  }
}

// ------------------------------------------------------------------------ activation int8 (A8)
/// Quantise n activations (n % 32 == 0) per 32-block: q, scale, and the exact block sum (for Q4A).
inline void quantize_act(const float* x, int64_t n, int8_t* q, float* s, float* sum) {
  for (int64_t b = 0; b < n / 32; ++b) {
    float amax = 0.f, acc = 0.f;
    for (int i = 0; i < 32; ++i) {
      amax = std::max(amax, std::fabs(x[b * 32 + i]));
      acc += x[b * 32 + i];
    }
    float sc = amax / 127.f, inv = sc > 0 ? 1.f / sc : 0.f;
    s[b] = sc;
    sum[b] = acc;
    for (int i = 0; i < 32; ++i) q[b * 32 + i] = static_cast<int8_t>(std::lround(x[b * 32 + i] * inv));
  }
}

#ifdef NI_AVX2
inline __m256i unpack_q4(const uint8_t* p) {  // 16 bytes -> 32 unsigned nibbles (low half first)
  __m128i b = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p));
  __m256i v = _mm256_set_m128i(_mm_srli_epi16(b, 4), b);
  return _mm256_and_si256(v, _mm256_set1_epi8(0x0F));
}
inline __m256 isum_u8s8(__m256i u, __m256i s) {  // sum(u*s) of 32 lanes as 8 float partial sums
  __m256i p = _mm256_maddubs_epi16(u, s);
  return _mm256_cvtepi32_ps(_mm256_madd_epi16(p, _mm256_set1_epi16(1)));
}
inline __m256 isum_s8s8(__m256i a, __m256i b) {
  return isum_u8s8(_mm256_sign_epi8(a, a), _mm256_sign_epi8(b, a));
}
inline float hsum8(__m256 v) {
  __m128 lo = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
  lo = _mm_hadd_ps(lo, lo);
  lo = _mm_hadd_ps(lo, lo);
  return _mm_cvtss_f32(lo);
}
#endif

/// Row r of quantised W (Q8/Q4/Q4C/Q4A) dotted with int8-quantised activations.
inline float dot_row_a8(const QTensor& t, int64_t r, const int8_t* xq, const float* xs, const float* xsum) {
  const int64_t cols = t.cols, G = t.groups_per_row(), g = t.group, nb = cols / 32;
  const float* ws = t.scale.data() + r * G;
#ifdef NI_AVX2
  __m256 acc = _mm256_setzero_ps();
  float extra = 0.f;
  for (int64_t b = 0; b < nb; ++b) {
    const int64_t k = (b * 32) / g;
    __m256i xv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq + b * 32));
    __m256 part;
    if (t.type == QType::Q8) {
      __m256i wv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(t.q8.data() + r * cols + b * 32));
      part = isum_s8s8(wv, xv);
    } else if (t.type == QType::Q4A) {
      part = isum_u8s8(unpack_q4(t.q4.data() + r * cols / 2 + b * 16), xv);
      extra += t.minv[r * G + k] * xsum[b];
    } else {
      __m256i wv = _mm256_sub_epi8(unpack_q4(t.q4.data() + r * cols / 2 + b * 16), _mm256_set1_epi8(8));
      part = isum_s8s8(wv, xv);
    }
    acc = _mm256_fmadd_ps(part, _mm256_set1_ps(ws[k] * xs[b]), acc);
  }
  return hsum8(acc) + extra;
#else
  float total = 0.f;
  for (int64_t b = 0; b < nb; ++b) {
    const int64_t k = (b * 32) / g;
    int32_t isum = 0;
    for (int i = 0; i < 32; ++i) {
      int w;
      if (t.type == QType::Q8) {
        w = t.q8[r * cols + b * 32 + i];
      } else {
        uint8_t byte = t.q4[r * cols / 2 + b * 16 + (i % 16)];
        w = i < 16 ? (byte & 15) : (byte >> 4);
        if (t.type != QType::Q4A) w -= 8;
      }
      isum += w * xq[b * 32 + i];
    }
    total += ws[k] * xs[b] * static_cast<float>(isum);
    if (t.type == QType::Q4A) total += t.minv[r * G + k] * xsum[b];
  }
  return total;
#endif
}

}  // namespace nanoinfer
