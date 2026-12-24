// Llama-architecture decoder (RMSNorm, RoPE, grouped-query attention, SwiGLU) on the CPU.
// Weights come from an F16/BF16/F32 GGUF and are re-quantised at load time according to a QuantPlan,
// so every precision variant starts from the same checkpoint.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "nanoinfer/gguf.hpp"
#include "nanoinfer/quant.hpp"
#include "nanoinfer/threadpool.hpp"

namespace nanoinfer {

struct Config {
  int dim = 0, n_layers = 0, n_heads = 0, n_kv_heads = 0, head_dim = 0, ffn = 0, vocab = 0, ctx = 0;
  float rope_base = 10000.f, eps = 1e-5f;
};

/// Tensor classes a plan can override individually.
inline const std::vector<std::string>& tensor_classes() {
  static const std::vector<std::string> c = {"embed", "attn_q", "attn_k", "attn_v", "attn_output", "ffn_gate", "ffn_up", "ffn_down"};
  return c;
}

struct QuantPlan {
  QType type = QType::F32;
  int64_t group = 32;                         // 0 = one group per row
  std::map<std::string, QType> overrides;     // class -> type
  bool act8 = false;                          // int8 activations for quantised matmuls
  bool kv8 = false;                           // int8 KV cache (per token and head)

  QType type_for(const std::string& cls) const {
    auto it = overrides.find(cls);
    return it == overrides.end() ? type : it->second;
  }

  /// "q4c:g32,embed=q8,attn_v=f32,a8,kv8"  (first field: default type and optional :gN or :row)
  static QuantPlan parse(const std::string& spec) {
    QuantPlan p;
    std::stringstream ss(spec);
    std::string item;
    bool first = true;
    while (std::getline(ss, item, ',')) {
      if (item.empty()) continue;
      if (first) {
        first = false;
        auto colon = item.find(':');
        p.type = parse_qtype(item.substr(0, colon));
        if (colon != std::string::npos) {
          std::string g = item.substr(colon + 1);
          p.group = g == "row" ? 0 : std::stoll(g.substr(1));
        }
        continue;
      }
      if (item == "a8") p.act8 = true;
      else if (item == "kv8") p.kv8 = true;
      else {
        auto eq = item.find('=');
        if (eq == std::string::npos) throw std::invalid_argument("bad plan item " + item);
        p.overrides[item.substr(0, eq)] = parse_qtype(item.substr(eq + 1));
      }
    }
    return p;
  }
};

class Model {
 public:
  Model(const GGUFFile& f, const QuantPlan& plan, int max_ctx = 0) : plan_(plan) {
    const std::string arch = f.get_str("general.architecture", "llama");
    if (arch != "llama") throw std::runtime_error("only llama-architecture GGUFs are supported, got " + arch);
    auto key = [&](const std::string& k) { return arch + "." + k; };
    cfg_.dim = static_cast<int>(f.get_int(key("embedding_length")));
    cfg_.n_layers = static_cast<int>(f.get_int(key("block_count")));
    cfg_.n_heads = static_cast<int>(f.get_int(key("attention.head_count")));
    cfg_.n_kv_heads = static_cast<int>(f.get_int(key("attention.head_count_kv"), cfg_.n_heads));
    cfg_.ffn = static_cast<int>(f.get_int(key("feed_forward_length")));
    cfg_.head_dim = cfg_.dim / cfg_.n_heads;
    cfg_.rope_base = static_cast<float>(f.get_float(key("rope.freq_base"), 10000.0));
    cfg_.eps = static_cast<float>(f.get_float(key("attention.layer_norm_rms_epsilon"), 1e-5));
    cfg_.ctx = max_ctx > 0 ? max_ctx : static_cast<int>(std::min<int64_t>(f.get_int(key("context_length"), 2048), 4096));
    const auto& emb = f.tensor("token_embd.weight");
    cfg_.vocab = static_cast<int>(emb.ne[1]);

    auto load = [&](const std::string& name, const std::string& cls) {
      const auto& t = f.tensor(name);
      auto w = f.load_f32(name);
      QType q = plan_.type_for(cls);
      int64_t cols = static_cast<int64_t>(t.ne[0]), rows = static_cast<int64_t>(t.numel() / t.ne[0]);
      int64_t g = plan_.group == 0 ? cols : plan_.group;
      if (cols % g != 0) g = cols;  // group does not divide this matrix: fall back to per-row
      return quantize(w.data(), rows, cols, q, g);
    };
    embed_ = load("token_embd.weight", "embed");
    if (f.has_tensor("output.weight")) {
      output_ = load("output.weight", "embed");
      tied_ = false;
    }
    out_norm_ = f.load_f32("output_norm.weight");
    layers_.resize(static_cast<size_t>(cfg_.n_layers));
    for (int l = 0; l < cfg_.n_layers; ++l) {
      std::string p = "blk." + std::to_string(l) + ".";
      Layer& L = layers_[static_cast<size_t>(l)];
      L.attn_norm = f.load_f32(p + "attn_norm.weight");
      L.ffn_norm = f.load_f32(p + "ffn_norm.weight");
      L.wq = load(p + "attn_q.weight", "attn_q");
      L.wk = load(p + "attn_k.weight", "attn_k");
      L.wv = load(p + "attn_v.weight", "attn_v");
      L.wo = load(p + "attn_output.weight", "attn_output");
      L.wg = load(p + "ffn_gate.weight", "ffn_gate");
      L.wu = load(p + "ffn_up.weight", "ffn_up");
      L.wd = load(p + "ffn_down.weight", "ffn_down");
    }
    const size_t kvd = static_cast<size_t>(cfg_.n_kv_heads * cfg_.head_dim);
    kcache_.assign(static_cast<size_t>(cfg_.n_layers) * cfg_.ctx * kvd, 0.f);
    vcache_.assign(kcache_.size(), 0.f);
    const int half = cfg_.head_dim / 2;
    rope_cos_.resize(static_cast<size_t>(cfg_.ctx) * half);
    rope_sin_.resize(rope_cos_.size());
    for (int p = 0; p < cfg_.ctx; ++p)
      for (int i = 0; i < half; ++i) {
        double freq = std::pow(static_cast<double>(cfg_.rope_base), -2.0 * i / cfg_.head_dim);
        rope_cos_[static_cast<size_t>(p) * half + i] = static_cast<float>(std::cos(p * freq));
        rope_sin_[static_cast<size_t>(p) * half + i] = static_cast<float>(std::sin(p * freq));
      }
  }

  const Config& config() const { return cfg_; }
  const QuantPlan& plan() const { return plan_; }
  int n_past() const { return n_past_; }
  void reset() { n_past_ = 0; }

  /// Storage size of all matmul weights (embedding included once when tied), in bytes.
  double weight_bytes() const {
    double b = embed_.storage_bytes() + (tied_ ? 0.0 : output_.storage_bytes());
    for (const auto& L : layers_)
      for (const QTensor* t : {&L.wq, &L.wk, &L.wv, &L.wo, &L.wg, &L.wu, &L.wd}) b += t->storage_bytes();
    return b;
  }
  double weight_params() const {
    double n = static_cast<double>(embed_.rows * embed_.cols) + (tied_ ? 0.0 : static_cast<double>(output_.rows * output_.cols));
    for (const auto& L : layers_)
      for (const QTensor* t : {&L.wq, &L.wk, &L.wv, &L.wo, &L.wg, &L.wu, &L.wd}) n += static_cast<double>(t->rows * t->cols);
    return n;
  }

  /// Process T tokens at positions n_past()..n_past()+T-1 and append them to the KV cache.
  /// If logits != nullptr, writes vocab-sized rows for tokens t >= logits_from.
  void forward(const int* tokens, int T, ThreadPool& pool, float* logits, int logits_from = 0) {
    if (n_past_ + T > cfg_.ctx) throw std::runtime_error("context overflow");
    const int D = cfg_.dim, H = cfg_.n_heads, KVH = cfg_.n_kv_heads, hd = cfg_.head_dim, F = cfg_.ffn;
    const int qd = H * hd, kvd = KVH * hd;
    x_.resize(static_cast<size_t>(T) * D);
    xn_.resize(x_.size());
    q_.resize(static_cast<size_t>(T) * qd);
    k_.resize(static_cast<size_t>(T) * kvd);
    v_.resize(k_.size());
    att_.resize(q_.size());
    g_.resize(static_cast<size_t>(T) * F);
    u_.resize(g_.size());
    tmp_.resize(x_.size());

    for (int t = 0; t < T; ++t) {
      if (tokens[t] < 0 || tokens[t] >= cfg_.vocab) throw std::out_of_range("token id");
      dequant_row(embed_, tokens[t], x_.data() + static_cast<size_t>(t) * D);
    }
    for (int l = 0; l < cfg_.n_layers; ++l) {
      Layer& L = layers_[static_cast<size_t>(l)];
      rmsnorm(x_.data(), L.attn_norm.data(), xn_.data(), T, D);
      matmul(L.wq, xn_.data(), T, q_.data(), pool);
      matmul(L.wk, xn_.data(), T, k_.data(), pool);
      matmul(L.wv, xn_.data(), T, v_.data(), pool);
      for (int t = 0; t < T; ++t) {
        const int pos = n_past_ + t;
        for (int h = 0; h < H; ++h) rope(q_.data() + static_cast<size_t>(t) * qd + h * hd, pos);
        for (int h = 0; h < KVH; ++h) rope(k_.data() + static_cast<size_t>(t) * kvd + h * hd, pos);
        float* kc = kcache_.data() + (static_cast<size_t>(l) * cfg_.ctx + pos) * kvd;
        float* vc = vcache_.data() + (static_cast<size_t>(l) * cfg_.ctx + pos) * kvd;
        std::copy_n(k_.data() + static_cast<size_t>(t) * kvd, kvd, kc);
        std::copy_n(v_.data() + static_cast<size_t>(t) * kvd, kvd, vc);
        if (plan_.kv8)
          for (int h = 0; h < KVH; ++h) {
            fake_quant8(kc + h * hd, hd);
            fake_quant8(vc + h * hd, hd);
          }
      }
      attention(l, T, pool);
      matmul(L.wo, att_.data(), T, tmp_.data(), pool);
      for (size_t i = 0; i < x_.size(); ++i) x_[i] += tmp_[i];

      rmsnorm(x_.data(), L.ffn_norm.data(), xn_.data(), T, D);
      matmul(L.wg, xn_.data(), T, g_.data(), pool);
      matmul(L.wu, xn_.data(), T, u_.data(), pool);
      for (size_t i = 0; i < g_.size(); ++i) {
        float a = g_[i];
        g_[i] = a / (1.f + std::exp(-a)) * u_[i];
      }
      matmul(L.wd, g_.data(), T, tmp_.data(), pool);
      for (size_t i = 0; i < x_.size(); ++i) x_[i] += tmp_[i];
    }
    n_past_ += T;
    if (!logits || logits_from >= T) return;
    const int n_out = T - logits_from;
    rmsnorm(x_.data() + static_cast<size_t>(logits_from) * D, out_norm_.data(), xn_.data(), n_out, D);
    matmul(tied_ ? embed_ : output_, xn_.data(), n_out, logits, pool);
  }

 private:
  struct Layer {
    std::vector<float> attn_norm, ffn_norm;
    QTensor wq, wk, wv, wo, wg, wu, wd;
  };

  void rmsnorm(const float* x, const float* w, float* y, int T, int D) const {
    for (int t = 0; t < T; ++t) {
      const float* xr = x + static_cast<size_t>(t) * D;
      float* yr = y + static_cast<size_t>(t) * D;
      double ss = 0;
      for (int i = 0; i < D; ++i) ss += static_cast<double>(xr[i]) * xr[i];
      float inv = static_cast<float>(1.0 / std::sqrt(ss / D + cfg_.eps));
      for (int i = 0; i < D; ++i) yr[i] = xr[i] * inv * w[i];
    }
  }

  /// RoPE on adjacent pairs: llama.cpp's converter permutes q/k rows so that HF's rotate_half pairs
  /// (i, i+hd/2) become (2i, 2i+1).
  void rope(float* v, int pos) const {
    const int half = cfg_.head_dim / 2;
    const float* c = rope_cos_.data() + static_cast<size_t>(pos) * half;
    const float* s = rope_sin_.data() + static_cast<size_t>(pos) * half;
    for (int i = 0; i < half; ++i) {
      float a = v[2 * i], b = v[2 * i + 1];
      v[2 * i] = a * c[i] - b * s[i];
      v[2 * i + 1] = a * s[i] + b * c[i];
    }
  }

  /// Symmetric per-vector int8 quantise-dequantise (numerically identical to storing int8 + scale).
  static void fake_quant8(float* v, int n) {
    float amax = 0.f;
    for (int i = 0; i < n; ++i) amax = std::max(amax, std::fabs(v[i]));
    if (amax == 0.f) return;
    float s = amax / 127.f;
    for (int i = 0; i < n; ++i) v[i] = s * static_cast<float>(std::lround(v[i] / s));
  }

  void attention(int l, int T, ThreadPool& pool) {
    const int H = cfg_.n_heads, KVH = cfg_.n_kv_heads, hd = cfg_.head_dim, qd = H * hd, kvd = KVH * hd;
    const int group = H / KVH;
    const float scale = 1.f / std::sqrt(static_cast<float>(hd));
    const float* kc = kcache_.data() + static_cast<size_t>(l) * cfg_.ctx * kvd;
    const float* vc = vcache_.data() + static_cast<size_t>(l) * cfg_.ctx * kvd;
    pool.parallel_for(static_cast<int64_t>(T) * H, [&](int64_t s, int64_t e) {
      thread_local std::vector<float> sc;
      for (int64_t i = s; i < e; ++i) {
        const int t = static_cast<int>(i / H), h = static_cast<int>(i % H), kh = h / group;
        const int n = n_past_ + t + 1;
        const float* q = q_.data() + static_cast<size_t>(t) * qd + h * hd;
        sc.resize(static_cast<size_t>(n));
        float mx = -1e30f;
        for (int j = 0; j < n; ++j) {
          sc[j] = dot_f32(q, kc + static_cast<size_t>(j) * kvd + kh * hd, hd) * scale;
          mx = std::max(mx, sc[j]);
        }
        float sum = 0.f;
        for (int j = 0; j < n; ++j) sum += (sc[j] = std::exp(sc[j] - mx));
        float* o = att_.data() + static_cast<size_t>(t) * qd + h * hd;
        std::fill(o, o + hd, 0.f);
        for (int j = 0; j < n; ++j) {
          const float p = sc[j] / sum;
          const float* vr = vc + static_cast<size_t>(j) * kvd + kh * hd;
          for (int d = 0; d < hd; ++d) o[d] += p * vr[d];
        }
      }
    }, 1);
  }

  /// Y[t, r] = W[r, :] . X[t, :]  for t < T, tiled over (row block, token block).
  void matmul(const QTensor& W, const float* X, int T, float* Y, ThreadPool& pool) {
    const int64_t rows = W.rows, cols = W.cols;
    const bool a8 = plan_.act8 && W.type != QType::F32;
    if (a8) {
      const int64_t nb = cols / 32;
      xq_.resize(static_cast<size_t>(T * cols));
      xs_.resize(static_cast<size_t>(T * nb));
      xsum_.resize(xs_.size());
      for (int t = 0; t < T; ++t)
        quantize_act(X + t * cols, cols, xq_.data() + t * cols, xs_.data() + t * nb, xsum_.data() + t * nb);
    }
    const int64_t RB = T <= 4 ? 4 : 16, TB = 64;
    const int64_t nrb = (rows + RB - 1) / RB, ntb = (T + TB - 1) / TB;
    pool.parallel_for(nrb * ntb, [&](int64_t s, int64_t e) {
      thread_local std::vector<float> buf;
      buf.resize(static_cast<size_t>(2 * cols));
      auto row_ptr = [&](int64_t r, float* dst) -> const float* {
        if (W.type == QType::F32) return W.f.data() + r * cols;
        dequant_row(W, r, dst);
        return dst;
      };
      for (int64_t idx = s; idx < e; ++idx) {
        const int64_t rb = idx / ntb, tb = idx % ntb;
        const int64_t r0 = rb * RB, r1 = std::min(rows, (rb + 1) * RB), t0 = tb * TB, t1 = std::min<int64_t>(T, (tb + 1) * TB);
        if (a8) {
          const int64_t nb = cols / 32;
          for (int64_t r = r0; r < r1; ++r)
            for (int64_t t = t0; t < t1; ++t)
              Y[t * rows + r] = dot_row_a8(W, r, xq_.data() + t * cols, xs_.data() + t * nb, xsum_.data() + t * nb);
          continue;
        }
        int64_t r = r0;
        for (; r + 2 <= r1; r += 2) {  // 2 rows x 4 tokens micro-kernel
          const float* w0 = row_ptr(r, buf.data());
          const float* w1 = row_ptr(r + 1, buf.data() + cols);
          int64_t t = t0;
          float o[8];
          for (; t + 4 <= t1; t += 4) {
            dot_2x4(w0, w1, X + t * cols, X + (t + 1) * cols, X + (t + 2) * cols, X + (t + 3) * cols, cols, o);
            for (int k = 0; k < 4; ++k) {
              Y[(t + k) * rows + r] = o[k];
              Y[(t + k) * rows + r + 1] = o[4 + k];
            }
          }
          for (; t < t1; ++t) {
            Y[t * rows + r] = dot_f32(w0, X + t * cols, cols);
            Y[t * rows + r + 1] = dot_f32(w1, X + t * cols, cols);
          }
        }
        for (; r < r1; ++r) {
          const float* w = row_ptr(r, buf.data());
          for (int64_t t = t0; t < t1; ++t) Y[t * rows + r] = dot_f32(w, X + t * cols, cols);
        }
      }
    }, 1);
  }

  QuantPlan plan_;
  Config cfg_;
  QTensor embed_, output_;
  bool tied_ = true;
  std::vector<float> out_norm_;
  std::vector<Layer> layers_;
  std::vector<float> kcache_, vcache_, rope_cos_, rope_sin_;
  std::vector<float> x_, xn_, q_, k_, v_, att_, g_, u_, tmp_;
  std::vector<int8_t> xq_;
  std::vector<float> xs_, xsum_;
  int n_past_ = 0;
};

}  // namespace nanoinfer
