// Unit tests (no framework). If NI_MODEL points at a GGUF, model-level integration checks run too.
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <numeric>
#include <random>
#include <string>
#include <vector>

#include "nanoinfer/model.hpp"
#include "nanoinfer/tokenizer.hpp"

using namespace nanoinfer;

static int g_fail = 0, g_pass = 0;
#define CHECK(c)                                                      \
  do {                                                                \
    if (!(c)) {                                                       \
      std::printf("  FAIL %s:%d: %s\n", __FILE__, __LINE__, #c);      \
      ++g_fail;                                                       \
      return;                                                         \
    }                                                                 \
  } while (0)

static std::vector<float> randn(size_t n, uint64_t seed, float outlier_frac = 0.f) {
  std::mt19937_64 g(seed);
  std::normal_distribution<float> nd;
  std::uniform_real_distribution<float> u;
  std::vector<float> v(n);
  for (auto& x : v) x = nd(g) * (u(g) < outlier_frac ? 8.f : 1.f);
  return v;
}

static void test_fp16() {
  CHECK(fp16_to_fp32(0x3C00) == 1.0f);
  CHECK(fp16_to_fp32(0xC000) == -2.0f);
  CHECK(fp16_to_fp32(0x0000) == 0.0f);
  CHECK(std::fabs(fp16_to_fp32(0x0001) - 5.960464477539063e-08f) < 1e-12f);  // smallest subnormal
  CHECK(fp16_to_fp32(0x7BFF) == 65504.0f);
  CHECK(bf16_to_fp32(0x3F80) == 1.0f);
  ++g_pass;
}

static double mse(const QTensor& q, const std::vector<float>& w) {
  std::vector<float> row(static_cast<size_t>(q.cols));
  double e = 0;
  for (int64_t r = 0; r < q.rows; ++r) {
    dequant_row(q, r, row.data());
    for (int64_t i = 0; i < q.cols; ++i) e += std::pow(row[static_cast<size_t>(i)] - w[static_cast<size_t>(r * q.cols + i)], 2);
  }
  return e / static_cast<double>(w.size());
}

static void test_quant_roundtrip_bounds() {
  const int64_t R = 8, C = 256;
  auto w = randn(R * C, 1, 0.01f);
  for (int64_t g : {32, 64, 256}) {
    auto q8 = quantize(w.data(), R, C, QType::Q8, g);
    std::vector<float> row(C);
    for (int64_t r = 0; r < R; ++r) {
      dequant_row(q8, r, row.data());
      for (int64_t i = 0; i < C; ++i) CHECK(std::fabs(row[i] - w[r * C + i]) <= 0.5001f * q8.scale[r * (C / g) + i / g]);
    }
    double e8 = mse(q8, w), e4 = mse(quantize(w.data(), R, C, QType::Q4, g), w);
    double e4c = mse(quantize(w.data(), R, C, QType::Q4C, g), w), e4a = mse(quantize(w.data(), R, C, QType::Q4A, g), w);
    std::printf("  g=%3lld mse q8 %.2e q4 %.2e q4c %.2e q4a %.2e\n", static_cast<long long>(g), e8, e4, e4c, e4a);
    CHECK(e8 < e4);
    CHECK(e4c <= e4 * 1.0000001);  // the clipping search starts from the absmax scale, so never worse
  }
  // smaller groups => lower error
  CHECK(mse(quantize(w.data(), R, C, QType::Q4, 32), w) < mse(quantize(w.data(), R, C, QType::Q4, 256), w));
  ++g_pass;
}

static void test_a8_kernel_matches_reference() {
  const int64_t R = 5, C = 192;
  auto w = randn(R * C, 2), x = randn(C, 3);
  std::vector<int8_t> xq(C);
  std::vector<float> xs(C / 32), xsum(C / 32), xhat(C), row(C);
  quantize_act(x.data(), C, xq.data(), xs.data(), xsum.data());
  for (int64_t i = 0; i < C; ++i) xhat[i] = xs[i / 32] * xq[i];
  for (QType t : {QType::Q8, QType::Q4, QType::Q4C, QType::Q4A})
    for (int64_t g : {32, 64, 192}) {
      auto q = quantize(w.data(), R, C, t, g);
      for (int64_t r = 0; r < R; ++r) {
        dequant_row(q, r, row.data());
        double ref = 0;
        if (t == QType::Q4A) {  // min * sum(x) uses the exact activation sum
          const int64_t G = C / g;
          for (int64_t i = 0; i < C; ++i) ref += (row[i] - q.minv[r * G + i / g]) * xhat[i] + q.minv[r * G + i / g] * x[i];
        } else {
          for (int64_t i = 0; i < C; ++i) ref += row[i] * xhat[i];
        }
        float got = dot_row_a8(q, r, xq.data(), xs.data(), xsum.data());
        CHECK(std::fabs(got - ref) < 1e-3 * (1 + std::fabs(ref)));
      }
    }
  ++g_pass;
}

static void test_plan_parse() {
  auto p = QuantPlan::parse("q4c:g64,embed=q8,attn_v=f32,a8,kv8");
  CHECK(p.type == QType::Q4C && p.group == 64 && p.act8 && p.kv8);
  CHECK(p.type_for("embed") == QType::Q8 && p.type_for("attn_v") == QType::F32 && p.type_for("ffn_up") == QType::Q4C);
  CHECK(QuantPlan::parse("q8:row").group == 0);
  CHECK(QuantPlan::parse("f32").type == QType::F32);
  ++g_pass;
}

static std::vector<std::string> split(const std::string& s) {
  std::vector<uint32_t> cps;
  std::vector<size_t> offs;
  utf8::decode(s, cps, offs);
  std::vector<std::pair<size_t, size_t>> w;
  gpt2_split(cps, 0, cps.size(), w);
  std::vector<std::string> out;
  for (auto [a, b] : w) out.push_back(s.substr(offs[a], offs[b] - offs[a]));
  return out;
}

static void test_gpt2_split() {
  CHECK((split("Hello world's end") == std::vector<std::string>{"Hello", " world", "'s", " end"}));
  CHECK((split("a  b") == std::vector<std::string>{"a", " ", " b"}));
  CHECK((split("x\n\ny") == std::vector<std::string>{"x", "\n", "\n", "y"}));
  CHECK((split("ok!!  ") == std::vector<std::string>{"ok", "!!", "  "}));
  CHECK((split("caf\xC3\xA9 \xCE\xB1\xCE\xB2") == std::vector<std::string>{"caf\xC3\xA9", " \xCE\xB1\xCE\xB2"}));
  CHECK((split("I'LL go") == std::vector<std::string>{"I", "'", "LL", " go"}));  // GPT-2 contractions are case-sensitive
  ++g_pass;
}

static void test_threadpool() {
  ThreadPool pool(4);
  for (int rep = 0; rep < 200; ++rep) {
    std::vector<int> v(1000, 0);
    pool.parallel_for(1000, [&](int64_t s, int64_t e) {
      for (int64_t i = s; i < e; ++i) v[static_cast<size_t>(i)] += 1;
    }, 7);
    CHECK(std::accumulate(v.begin(), v.end(), 0) == 1000);
  }
  ++g_pass;
}

static void test_model_integration(const char* path) {
  GGUFFile gg(path);
  Tokenizer tok(gg);
  for (std::string s : {"Hello world! The year 1999 was strange.", "  spaces\n\nand\ttabs", "caf\xC3\xA9 na\xC3\xAFve \xE2\x82\xAC" "5"}) {
    CHECK(tok.decode(tok.encode(s)) == s);
  }
  auto ids = tok.encode("The capital of France is Paris. The capital of Italy is");
  ThreadPool pool(4);
  Model m(gg, QuantPlan::parse("f32"), 256);
  const int V = m.config().vocab, T = static_cast<int>(ids.size());
  std::vector<float> batch(static_cast<size_t>(T) * V), inc(static_cast<size_t>(V));
  m.forward(ids.data(), T, pool, batch.data(), 0);
  m.reset();
  double maxdiff = 0;
  for (int t = 0; t < T; ++t) {  // incremental decoding through the KV cache must match the batch pass
    m.forward(&ids[static_cast<size_t>(t)], 1, pool, inc.data(), 0);
    for (int v = 0; v < V; ++v) maxdiff = std::max(maxdiff, static_cast<double>(std::fabs(inc[v] - batch[static_cast<size_t>(t) * V + v])));
  }
  std::printf("  batch vs incremental max |dlogit| = %.2e\n", maxdiff);
  CHECK(maxdiff < 1e-3);
  const float* last = batch.data() + static_cast<size_t>(T - 1) * V;
  int arg = static_cast<int>(std::max_element(last, last + V) - last);
  std::printf("  next token after prompt: '%s'\n", tok.decode({arg}).c_str());
  CHECK(tok.decode({arg}) == " Rome");
  ++g_pass;
}

int main() {
  std::vector<std::pair<const char*, std::function<void()>>> tests = {
      {"fp16", test_fp16},
      {"quant_roundtrip_bounds", test_quant_roundtrip_bounds},
      {"a8_kernel_matches_reference", test_a8_kernel_matches_reference},
      {"plan_parse", test_plan_parse},
      {"gpt2_split", test_gpt2_split},
      {"threadpool", test_threadpool},
  };
  if (const char* m = std::getenv("NI_MODEL")) tests.emplace_back("model_integration", [m] { test_model_integration(m); });
  for (auto& [name, fn] : tests) {
    std::printf("[ RUN  ] %s\n", name);
    int before = g_fail;
    fn();
    std::printf("[ %s ] %s\n", g_fail == before ? " OK " : "FAIL", name);
  }
  std::printf("%d passed, %d failed\n", g_pass, g_fail);
  return g_fail ? 1 : 0;
}
