// Perplexity (llama.cpp convention: non-overlapping chunks of --ctx tokens, score the second half of
// each chunk) and, with --ref, KL divergence / top-1 agreement against a reference plan evaluated on
// the same chunks in the same process.
//
//   ni_ppl --model m.gguf --text wiki.test.raw --plan q4:g32 --ref f32 --chunks 64 --out r.json
#include <chrono>
#include <cmath>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include "nanoinfer/model.hpp"
#include "nanoinfer/tokenizer.hpp"

using namespace nanoinfer;

static std::map<std::string, std::string> parse_args(int argc, char** argv) {
  std::map<std::string, std::string> kv;
  for (int i = 1; i + 1 < argc; i += 2) kv[std::string(argv[i]).substr(2)] = argv[i + 1];
  return kv;
}

static void log_softmax_row(const float* z, int n, std::vector<double>& out) {
  out.resize(static_cast<size_t>(n));
  double mx = -1e300;
  for (int i = 0; i < n; ++i) mx = std::max(mx, static_cast<double>(z[i]));
  double s = 0;
  for (int i = 0; i < n; ++i) s += std::exp(z[i] - mx);
  double lse = mx + std::log(s);
  for (int i = 0; i < n; ++i) out[static_cast<size_t>(i)] = z[i] - lse;
}

int main(int argc, char** argv) try {
  auto kv = parse_args(argc, argv);
  auto get = [&](const std::string& k, const std::string& d) { return kv.count(k) ? kv[k] : d; };
  const int ctx = std::stoi(get("ctx", "512")), threads = std::stoi(get("threads", "4"));
  const int max_chunks = std::stoi(get("chunks", "0"));
  const std::string plan_s = get("plan", "f32"), ref_s = get("ref", "");

  GGUFFile gg(get("model", ""));
  Tokenizer tok(gg);
  std::ifstream in(get("text", ""), std::ios::binary);
  if (!in) throw std::runtime_error("cannot open --text");
  std::stringstream ss;
  ss << in.rdbuf();
  auto t0 = std::chrono::steady_clock::now();
  std::vector<int> tokens = tok.encode(ss.str());
  double tok_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  const bool add_bos = gg.get_int("tokenizer.ggml.add_bos_token", 0) != 0;

  int n_chunks = static_cast<int>(tokens.size()) / ctx;
  if (max_chunks > 0) n_chunks = std::min(n_chunks, max_chunks);
  std::cerr << tokens.size() << " tokens (" << tok_s << " s), " << n_chunks << " chunks of " << ctx << "\n";

  ThreadPool pool(threads);
  Model model(gg, QuantPlan::parse(plan_s), ctx);
  std::unique_ptr<Model> ref;
  if (!ref_s.empty()) ref = std::make_unique<Model>(gg, QuantPlan::parse(ref_s), ctx);
  const int V = model.config().vocab, first = ctx / 2, n_out = ctx - first;
  std::vector<float> logits(static_cast<size_t>(n_out) * V), rlogits(ref ? logits.size() : 0);
  std::vector<double> lp, rlp;

  std::vector<double> chunk_nll, chunk_kl, chunk_top1;
  double nll_sum = 0, kl_sum = 0;
  long long scored = 0, agree = 0;
  t0 = std::chrono::steady_clock::now();
  for (int c = 0; c < n_chunks; ++c) {
    std::vector<int> chunk(tokens.begin() + static_cast<std::ptrdiff_t>(c) * ctx, tokens.begin() + static_cast<std::ptrdiff_t>(c + 1) * ctx);
    if (add_bos && tok.bos() >= 0) chunk[0] = tok.bos();
    model.reset();
    model.forward(chunk.data(), ctx, pool, logits.data(), first);
    if (ref) {
      ref->reset();
      ref->forward(chunk.data(), ctx, pool, rlogits.data(), first);
    }
    double cn = 0, ck = 0;
    long long ca = 0;
    for (int j = 0; j + 1 < n_out; ++j) {  // logits row j is position first+j, predicting token first+j+1
      log_softmax_row(logits.data() + static_cast<size_t>(j) * V, V, lp);
      const int target = chunk[static_cast<size_t>(first + j + 1)];
      cn += -lp[static_cast<size_t>(target)];
      if (ref) {
        log_softmax_row(rlogits.data() + static_cast<size_t>(j) * V, V, rlp);
        double kl = 0;
        int am = 0, rm = 0;
        for (int v = 0; v < V; ++v) {
          kl += std::exp(rlp[static_cast<size_t>(v)]) * (rlp[static_cast<size_t>(v)] - lp[static_cast<size_t>(v)]);
          if (lp[static_cast<size_t>(v)] > lp[static_cast<size_t>(am)]) am = v;
          if (rlp[static_cast<size_t>(v)] > rlp[static_cast<size_t>(rm)]) rm = v;
        }
        ck += kl;
        ca += am == rm;
      }
    }
    const int n = n_out - 1;
    chunk_nll.push_back(cn / n);
    nll_sum += cn;
    scored += n;
    if (ref) {
      chunk_kl.push_back(ck / n);
      chunk_top1.push_back(static_cast<double>(ca) / n);
      kl_sum += ck;
      agree += ca;
    }
    if ((c + 1) % 8 == 0 || c + 1 == n_chunks)
      std::cerr << "[" << c + 1 << "/" << n_chunks << "] ppl " << std::exp(nll_sum / static_cast<double>(scored)) << "\n";
  }
  double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

  auto arr = [](const std::vector<double>& v) {
    std::ostringstream o;
    o.precision(9);
    o << "[";
    for (size_t i = 0; i < v.size(); ++i) o << (i ? "," : "") << v[i];
    return o.str() + "]";
  };
  std::ostringstream js;
  js.precision(9);
  js << "{\"plan\":\"" << plan_s << "\",\"ref\":\"" << ref_s << "\",\"ctx\":" << ctx << ",\"chunks\":" << n_chunks
     << ",\"tokens_scored\":" << scored << ",\"ppl\":" << std::exp(nll_sum / static_cast<double>(scored))
     << ",\"bpw\":" << model.weight_bytes() * 8.0 / model.weight_params() << ",\"weight_mb\":" << model.weight_bytes() / 1e6
     << ",\"seconds\":" << secs << ",\"threads\":" << threads << ",\"chunk_nll\":" << arr(chunk_nll);
  if (ref)
    js << ",\"kl\":" << kl_sum / static_cast<double>(scored) << ",\"top1\":" << static_cast<double>(agree) / static_cast<double>(scored)
       << ",\"chunk_kl\":" << arr(chunk_kl) << ",\"chunk_top1\":" << arr(chunk_top1);
  js << "}";
  std::ofstream(get("out", "ppl.json"), std::ios::app) << js.str() << "\n";
  std::cout << plan_s << " ppl " << std::exp(nll_sum / static_cast<double>(scored));
  if (ref) std::cout << " kl " << kl_sum / static_cast<double>(scored) << " top1 " << static_cast<double>(agree) / static_cast<double>(scored);
  std::cout << " bpw " << model.weight_bytes() * 8.0 / model.weight_params() << " (" << secs << " s)\n";
  return 0;
} catch (const std::exception& e) {
  std::cerr << "error: " << e.what() << "\n";
  return 1;
}
