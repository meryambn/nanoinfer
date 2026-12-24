// Throughput in the style of llama-bench: prompt processing (pp, T tokens in one forward) and token
// generation (tg, one token per forward after a short prompt). Best of --reps. JSON line to --out.
#include <algorithm>
#include <chrono>
#include <fstream>
#include <iostream>
#include <map>
#include <random>
#include <string>
#include <vector>

#include "nanoinfer/model.hpp"

using namespace nanoinfer;
using Clock = std::chrono::steady_clock;

int main(int argc, char** argv) try {
  std::map<std::string, std::string> kv;
  for (int i = 1; i + 1 < argc; i += 2) kv[std::string(argv[i]).substr(2)] = argv[i + 1];
  auto get = [&](const std::string& k, const std::string& d) { return kv.count(k) ? kv[k] : d; };
  const int pp = std::stoi(get("pp", "512")), tg = std::stoi(get("tg", "128")), reps = std::stoi(get("reps", "3"));
  const int threads = std::stoi(get("threads", "4"));
  const std::string plan_s = get("plan", "f32");

  GGUFFile gg(get("model", ""));
  Model model(gg, QuantPlan::parse(plan_s), pp + tg + 8);
  ThreadPool pool(threads);
  const int V = model.config().vocab;
  std::mt19937 rng(1);
  std::vector<int> prompt(static_cast<size_t>(pp));
  for (auto& t : prompt) t = static_cast<int>(rng() % static_cast<unsigned>(V));
  std::vector<float> logits(static_cast<size_t>(V));

  model.reset();  // warm-up
  model.forward(prompt.data(), std::min(pp, 32), pool, logits.data(), std::min(pp, 32) - 1);

  double best_pp = 1e30, best_tg = 1e30;
  for (int r = 0; r < reps; ++r) {
    model.reset();
    auto t0 = Clock::now();
    model.forward(prompt.data(), pp, pool, logits.data(), pp - 1);
    best_pp = std::min(best_pp, std::chrono::duration<double>(Clock::now() - t0).count());

    model.reset();
    model.forward(prompt.data(), 16, pool, logits.data(), 15);
    int next = static_cast<int>(std::max_element(logits.begin(), logits.end()) - logits.begin());
    t0 = Clock::now();
    for (int i = 0; i < tg; ++i) {
      model.forward(&next, 1, pool, logits.data(), 0);
      next = static_cast<int>(std::max_element(logits.begin(), logits.end()) - logits.begin());
    }
    best_tg = std::min(best_tg, std::chrono::duration<double>(Clock::now() - t0).count());
  }
  const double pp_tps = pp / best_pp, tg_tps = tg / best_tg;
  std::ofstream(get("out", "bench.jsonl"), std::ios::app)
      << "{\"system\":\"nanoinfer\",\"plan\":\"" << plan_s << "\",\"threads\":" << threads << ",\"pp\":" << pp << ",\"tg\":" << tg
      << ",\"pp_tps\":" << pp_tps << ",\"tg_tps\":" << tg_tps << ",\"weight_mb\":" << model.weight_bytes() / 1e6
      << ",\"bpw\":" << model.weight_bytes() * 8.0 / model.weight_params() << "}\n";
  std::cout << plan_s << " t=" << threads << "  pp" << pp << " " << pp_tps << " tok/s   tg" << tg << " " << tg_tps << " tok/s\n";
  return 0;
} catch (const std::exception& e) {
  std::cerr << "error: " << e.what() << "\n";
  return 1;
}
