// Byte-level BPE tokenizer built from GGUF metadata (tokenizer.ggml.*), reproducing the Hugging Face
// pipeline used by SmolLM2/GPT-2 style vocabularies:
//   1. Digits pre-tokenizer (individual_digits): every numeric code point becomes its own piece;
//   2. GPT-2 regex  's|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+
//      implemented as a hand-written scanner over code points (no regex engine);
//   3. bytes -> printable code points (GPT-2 bytes_to_unicode), then rank-ordered BPE merges.
#pragma once

#include <algorithm>
#include <cstdint>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include "nanoinfer/gguf.hpp"
#include "nanoinfer/unicode_data.hpp"

namespace nanoinfer {

namespace utf8 {
inline std::string encode(uint32_t cp) {
  std::string s;
  if (cp < 0x80) {
    s += static_cast<char>(cp);
  } else if (cp < 0x800) {
    s += static_cast<char>(0xC0 | (cp >> 6));
    s += static_cast<char>(0x80 | (cp & 0x3F));
  } else if (cp < 0x10000) {
    s += static_cast<char>(0xE0 | (cp >> 12));
    s += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
    s += static_cast<char>(0x80 | (cp & 0x3F));
  } else {
    s += static_cast<char>(0xF0 | (cp >> 18));
    s += static_cast<char>(0x80 | ((cp >> 12) & 0x3F));
    s += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
    s += static_cast<char>(0x80 | (cp & 0x3F));
  }
  return s;
}

/// Decode to code points; invalid bytes become U+FFFD-like placeholders that keep their byte (offsets
/// tracked so pieces can be cut from the original bytes).
inline void decode(const std::string& s, std::vector<uint32_t>& cps, std::vector<size_t>& offs) {
  cps.clear();
  offs.clear();
  size_t i = 0;
  while (i < s.size()) {
    unsigned char c = static_cast<unsigned char>(s[i]);
    uint32_t cp;
    size_t len;
    if (c < 0x80) { cp = c; len = 1; }
    else if ((c >> 5) == 6 && i + 1 < s.size()) { cp = ((c & 0x1F) << 6) | (s[i + 1] & 0x3F); len = 2; }
    else if ((c >> 4) == 14 && i + 2 < s.size()) { cp = ((c & 0x0F) << 12) | ((s[i + 1] & 0x3F) << 6) | (s[i + 2] & 0x3F); len = 3; }
    else if ((c >> 3) == 30 && i + 3 < s.size()) {
      cp = ((c & 0x07) << 18) | ((s[i + 1] & 0x3F) << 12) | ((s[i + 2] & 0x3F) << 6) | (s[i + 3] & 0x3F);
      len = 4;
    } else { cp = 0xFFFD; len = 1; }
    cps.push_back(cp);
    offs.push_back(i);
    i += len;
  }
  offs.push_back(s.size());
}
}  // namespace utf8

template <size_t N>
inline bool in_ranges(uint32_t cp, const CodepointRange (&r)[N]) {
  size_t lo = 0, hi = N;
  while (lo < hi) {
    size_t mid = (lo + hi) / 2;
    if (cp < r[mid].lo) hi = mid;
    else if (cp > r[mid].hi) lo = mid + 1;
    else return true;
  }
  return false;
}
inline bool is_letter(uint32_t cp) { return cp < 0x80 ? ((cp | 32) >= 'a' && (cp | 32) <= 'z') : in_ranges(cp, kLetterRanges); }
inline bool is_number(uint32_t cp) { return cp < 0x80 ? (cp >= '0' && cp <= '9') : in_ranges(cp, kNumberRanges); }
inline bool is_space(uint32_t cp) {  // Unicode White_Space
  return (cp >= 0x09 && cp <= 0x0D) || cp == 0x20 || cp == 0x85 || cp == 0xA0 || cp == 0x1680 ||
         (cp >= 0x2000 && cp <= 0x200A) || cp == 0x2028 || cp == 0x2029 || cp == 0x202F || cp == 0x205F || cp == 0x3000;
}
inline bool is_other(uint32_t cp) { return !is_space(cp) && !is_letter(cp) && !is_number(cp); }

/// GPT-2 pre-tokenisation of one piece (code points [b, e)): returns split points as cp indices.
inline void gpt2_split(const std::vector<uint32_t>& cp, size_t b, size_t e, std::vector<std::pair<size_t, size_t>>& out) {
  size_t i = b;
  auto run = [&](size_t j, bool (*pred)(uint32_t)) {
    while (j < e && pred(cp[j])) ++j;
    return j;
  };
  while (i < e) {
    const uint32_t c = cp[i];
    if (c == '\'' && i + 1 < e) {
      const uint32_t c1 = cp[i + 1];
      if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') {
        out.emplace_back(i, i + 2);
        i += 2;
        continue;
      }
      if (i + 2 < e) {
        const uint32_t c2 = cp[i + 2];
        if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) {
          out.emplace_back(i, i + 3);
          i += 3;
          continue;
        }
      }
    }
    const bool sp = c == ' ' && i + 1 < e;
    for (auto pred : {is_letter, is_number, is_other}) {
      size_t j = (sp && pred(cp[i + 1])) ? i + 1 : i;
      if (pred(cp[j])) {
        size_t k = run(j, pred);
        out.emplace_back(i, k);
        i = k;
        goto next;
      }
    }
    {  // whitespace:  \s+(?!\S)  then  \s+
      size_t k = run(i, is_space);
      if (k < e && k - i > 1) k -= 1;  // leave the last space to prefix the next word
      out.emplace_back(i, k);
      i = k;
    }
  next:;
  }
}

class Tokenizer {
 public:
  explicit Tokenizer(const GGUFFile& f) {
    tokens_ = f.get_strs("tokenizer.ggml.tokens");
    for (size_t i = 0; i < tokens_.size(); ++i) tok2id_.emplace(tokens_[i], static_cast<int>(i));
    const auto& merges = f.get_strs("tokenizer.ggml.merges");
    for (size_t i = 0; i < merges.size(); ++i) rank_.emplace(merges[i], static_cast<int>(i));
    bos_ = static_cast<int>(f.get_int("tokenizer.ggml.bos_token_id", -1));
    eos_ = static_cast<int>(f.get_int("tokenizer.ggml.eos_token_id", -1));
    if (f.has("tokenizer.ggml.token_type")) {
      const auto& types = std::get<std::vector<int64_t>>(f.kv().at("tokenizer.ggml.token_type"));
      for (size_t i = 0; i < types.size(); ++i)
        if (types[i] == 3 || types[i] == 4) specials_.emplace_back(tokens_[i], static_cast<int>(i));
      std::sort(specials_.begin(), specials_.end(), [](auto& a, auto& b) { return a.first.size() > b.first.size(); });
    }
    // GPT-2 bytes_to_unicode
    std::vector<int> bs;
    for (int b = '!'; b <= '~'; ++b) bs.push_back(b);
    for (int b = 0xA1; b <= 0xAC; ++b) bs.push_back(b);
    for (int b = 0xAE; b <= 0xFF; ++b) bs.push_back(b);
    std::vector<int> cs = bs;
    int n = 0;
    for (int b = 0; b < 256; ++b)
      if (std::find(bs.begin(), bs.end(), b) == bs.end()) {
        bs.push_back(b);
        cs.push_back(256 + n++);
      }
    byte2u_.resize(256);
    for (size_t i = 0; i < bs.size(); ++i) {
      byte2u_[static_cast<size_t>(bs[i])] = utf8::encode(static_cast<uint32_t>(cs[i]));
      u2byte_[static_cast<uint32_t>(cs[i])] = static_cast<uint8_t>(bs[i]);
    }
  }

  int bos() const { return bos_; }
  int eos() const { return eos_; }
  int vocab_size() const { return static_cast<int>(tokens_.size()); }
  const std::string& piece(int id) const { return tokens_.at(static_cast<size_t>(id)); }
  int id_of(const std::string& piece) const {
    auto it = tok2id_.find(piece);
    return it == tok2id_.end() ? -1 : it->second;
  }

  /// Encode text. With parse_special, control tokens such as <|im_start|> are recognised verbatim.
  std::vector<int> encode(const std::string& text, bool parse_special = false) const {
    std::vector<int> out;
    if (!parse_special || specials_.empty()) {
      encode_plain(text, out);
      return out;
    }
    size_t i = 0, start = 0;
    while (i < text.size()) {
      bool matched = false;
      for (const auto& [s, id] : specials_)
        if (text.compare(i, s.size(), s) == 0) {
          encode_plain(text.substr(start, i - start), out);
          out.push_back(id);
          i += s.size();
          start = i;
          matched = true;
          break;
        }
      if (!matched) ++i;
    }
    encode_plain(text.substr(start), out);
    return out;
  }

  std::string decode(const std::vector<int>& ids) const {
    std::string out;
    std::vector<uint32_t> cps;
    std::vector<size_t> offs;
    for (int id : ids) {
      const std::string& p = piece(id);
      if (is_special(id)) {
        out += p;
        continue;
      }
      utf8::decode(p, cps, offs);
      for (uint32_t c : cps) {
        auto it = u2byte_.find(c);
        if (it != u2byte_.end()) out += static_cast<char>(it->second);
      }
    }
    return out;
  }

 private:
  bool is_special(int id) const {
    for (const auto& s : specials_)
      if (s.second == id) return true;
    return false;
  }

  void encode_plain(const std::string& text, std::vector<int>& out) const {
    if (text.empty()) return;
    std::vector<uint32_t> cps;
    std::vector<size_t> offs;
    utf8::decode(text, cps, offs);
    std::vector<std::pair<size_t, size_t>> words;
    size_t b = 0;
    for (size_t i = 0; i <= cps.size(); ++i) {  // Digits(individual_digits): every numeric char isolated
      if (i == cps.size() || is_number(cps[i])) {  // Rust char::is_numeric = categories Nd/Nl/No (so "½" too)
        if (i > b) gpt2_split(cps, b, i, words);
        if (i < cps.size()) words.emplace_back(i, i + 1);
        b = i + 1;
      }
    }
    for (const auto& [s, e] : words) bpe(text.substr(offs[s], offs[e] - offs[s]), out);
  }

  void bpe(const std::string& word, std::vector<int>& out) const {
    {
      std::lock_guard<std::mutex> g(cache_mutex_);
      auto it = cache_.find(word);
      if (it != cache_.end()) {
        out.insert(out.end(), it->second.begin(), it->second.end());
        return;
      }
    }
    std::vector<std::string> sym;
    for (unsigned char c : word) sym.push_back(byte2u_[c]);
    while (sym.size() > 1) {
      int best = std::numeric_limits<int>::max();
      size_t at = 0;
      for (size_t i = 0; i + 1 < sym.size(); ++i) {
        auto it = rank_.find(sym[i] + " " + sym[i + 1]);
        if (it != rank_.end() && it->second < best) {
          best = it->second;
          at = i;
        }
      }
      if (best == std::numeric_limits<int>::max()) break;
      sym[at] += sym[at + 1];
      sym.erase(sym.begin() + static_cast<std::ptrdiff_t>(at) + 1);
    }
    std::vector<int> ids;
    for (const auto& s : sym) {
      int id = id_of(s);
      if (id < 0) throw std::runtime_error("BPE produced a symbol missing from the vocabulary");
      ids.push_back(id);
    }
    out.insert(out.end(), ids.begin(), ids.end());
    std::lock_guard<std::mutex> g(cache_mutex_);
    cache_.emplace(word, std::move(ids));
  }

  std::vector<std::string> tokens_;
  std::unordered_map<std::string, int> tok2id_, rank_;
  std::vector<std::pair<std::string, int>> specials_;
  std::vector<std::string> byte2u_;
  std::unordered_map<uint32_t, uint8_t> u2byte_;
  int bos_ = -1, eos_ = -1;
  mutable std::unordered_map<std::string, std::vector<int>> cache_;
  mutable std::mutex cache_mutex_;
};

}  // namespace nanoinfer
