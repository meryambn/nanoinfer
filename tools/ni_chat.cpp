// Generate a reply with the ChatML template used by SmolLM2-Instruct.
//   ni_chat --model m.gguf --plan q4c:g32 --prompt "What is a vector database?" [--max 200 --temp 0]
#include <algorithm>
#include <cmath>
#include <iostream>
#include <map>
#include <random>
#include <string>
#include <vector>

#include "nanoinfer/model.hpp"
#include "nanoinfer/tokenizer.hpp"

using namespace nanoinfer;

int main(int argc, char** argv) try {
  std::map<std::string, std::string> kv;
  for (int i = 1; i + 1 < argc; i += 2) kv[std::string(argv[i]).substr(2)] = argv[i + 1];
  auto get = [&](const std::string& k, const std::string& d) { return kv.count(k) ? kv[k] : d; };
  const int max_new = std::stoi(get("max", "200")), threads = std::stoi(get("threads", "4"));
  const float temp = std::stof(get("temp", "0"));
  GGUFFile gg(get("model", ""));
  Tokenizer tok(gg);
  Model model(gg, QuantPlan::parse(get("plan", "f32")), 2048);
  ThreadPool pool(threads);
  const std::string sys = get("system", "You are a helpful AI assistant named SmolLM, trained by Hugging Face");
  std::string text = "<|im_start|>system\n" + sys + "<|im_end|>\n<|im_start|>user\n" + get("prompt", "Hello!") +
                     "<|im_end|>\n<|im_start|>assistant\n";
  std::vector<int> ids = tok.encode(text, true);
  const int stop = tok.id_of("<|im_end|>");
  const int V = model.config().vocab;
  std::vector<float> logits(static_cast<size_t>(V));
  model.forward(ids.data(), static_cast<int>(ids.size()), pool, logits.data(), static_cast<int>(ids.size()) - 1);
  std::mt19937 rng(std::stoul(get("seed", "0")));
  std::vector<int> out;
  for (int i = 0; i < max_new; ++i) {
    int next;
    if (temp <= 0) {
      next = static_cast<int>(std::max_element(logits.begin(), logits.end()) - logits.begin());
    } else {
      float mx = *std::max_element(logits.begin(), logits.end());
      std::vector<double> p(static_cast<size_t>(V));
      for (int v = 0; v < V; ++v) p[static_cast<size_t>(v)] = std::exp((logits[static_cast<size_t>(v)] - mx) / temp);
      next = std::discrete_distribution<int>(p.begin(), p.end())(rng);
    }
    if (next == stop || next == tok.eos()) break;
    out.push_back(next);
    std::cout << tok.decode({next}) << std::flush;
    model.forward(&next, 1, pool, logits.data(), 0);
  }
  std::cout << "\n";
  return 0;
} catch (const std::exception& e) {
  std::cerr << "error: " << e.what() << "\n";
  return 1;
}
