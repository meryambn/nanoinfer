// Minimal GGUF (v2/v3) reader: metadata key/values and F32/F16/BF16 tensors.
// Spec: https://github.com/ggml-org/ggml/blob/master/docs/gguf.md
#pragma once

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <stdexcept>
#include <string>
#include <variant>
#include <vector>

namespace nanoinfer {

inline float fp16_to_fp32(uint16_t h) {
  uint32_t sign = (h & 0x8000u) << 16, exp = (h >> 10) & 0x1Fu, mant = h & 0x3FFu, bits;
  if (exp == 0) {
    if (mant == 0) {
      bits = sign;
    } else {  // subnormal: renormalise
      exp = 127 - 15 + 1;
      while (!(mant & 0x400u)) {
        mant <<= 1;
        --exp;
      }
      bits = sign | (exp << 23) | ((mant & 0x3FFu) << 13);
    }
  } else if (exp == 31) {
    bits = sign | 0x7F800000u | (mant << 13);
  } else {
    bits = sign | ((exp + 127 - 15) << 23) | (mant << 13);
  }
  float f;
  std::memcpy(&f, &bits, 4);
  return f;
}

inline float bf16_to_fp32(uint16_t h) {
  uint32_t bits = static_cast<uint32_t>(h) << 16;
  float f;
  std::memcpy(&f, &bits, 4);
  return f;
}

struct GGUFTensorInfo {
  std::string name;
  std::vector<uint64_t> ne;  // ne[0] is the contiguous (fastest) dimension
  uint32_t type = 0;         // ggml type id: 0 F32, 1 F16, 30 BF16
  uint64_t offset = 0;
  uint64_t numel() const {
    uint64_t n = 1;
    for (auto x : ne) n *= x;
    return n;
  }
};

using GGUFValue = std::variant<int64_t, double, bool, std::string, std::vector<int64_t>, std::vector<double>,
                               std::vector<std::string>>;

class GGUFFile {
 public:
  explicit GGUFFile(const std::string& path) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) throw std::runtime_error("cannot open " + path);
    std::fseek(f, 0, SEEK_END);
    long long size = ftell64(f);
    std::fseek(f, 0, SEEK_SET);
    buf_.resize(static_cast<size_t>(size));
    if (std::fread(buf_.data(), 1, buf_.size(), f) != buf_.size()) throw std::runtime_error("short read " + path);
    std::fclose(f);
    parse();
  }

  const std::map<std::string, GGUFValue>& kv() const { return kv_; }
  const std::map<std::string, GGUFTensorInfo>& tensors() const { return tensors_; }
  bool has(const std::string& k) const { return kv_.count(k) > 0; }

  int64_t get_int(const std::string& k) const {
    const auto& v = at(k);
    if (auto p = std::get_if<int64_t>(&v)) return *p;
    if (auto p = std::get_if<bool>(&v)) return *p;
    throw std::runtime_error("not an integer: " + k);
  }
  int64_t get_int(const std::string& k, int64_t def) const { return has(k) ? get_int(k) : def; }
  double get_float(const std::string& k) const {
    const auto& v = at(k);
    if (auto p = std::get_if<double>(&v)) return *p;
    if (auto p = std::get_if<int64_t>(&v)) return static_cast<double>(*p);
    throw std::runtime_error("not a float: " + k);
  }
  double get_float(const std::string& k, double def) const { return has(k) ? get_float(k) : def; }
  std::string get_str(const std::string& k, const std::string& def = "") const {
    if (!has(k)) return def;
    return std::get<std::string>(at(k));
  }
  const std::vector<std::string>& get_strs(const std::string& k) const { return std::get<std::vector<std::string>>(at(k)); }

  bool has_tensor(const std::string& name) const { return tensors_.count(name) > 0; }
  const GGUFTensorInfo& tensor(const std::string& name) const {
    auto it = tensors_.find(name);
    if (it == tensors_.end()) throw std::runtime_error("missing tensor " + name);
    return it->second;
  }

  /// Tensor converted to float32 (row-major with ne[0] contiguous).
  std::vector<float> load_f32(const std::string& name) const {
    const auto& t = tensor(name);
    const uint8_t* p = buf_.data() + data_start_ + t.offset;
    std::vector<float> out(t.numel());
    switch (t.type) {
      case 0: std::memcpy(out.data(), p, out.size() * 4); break;
      case 1:
        for (size_t i = 0; i < out.size(); ++i) {
          uint16_t h;
          std::memcpy(&h, p + 2 * i, 2);
          out[i] = fp16_to_fp32(h);
        }
        break;
      case 30:
        for (size_t i = 0; i < out.size(); ++i) {
          uint16_t h;
          std::memcpy(&h, p + 2 * i, 2);
          out[i] = bf16_to_fp32(h);
        }
        break;
      default: throw std::runtime_error("unsupported ggml type " + std::to_string(t.type) + " for " + name + " (use an F16/BF16/F32 GGUF)");
    }
    return out;
  }

 private:
  static long long ftell64(FILE* f) {
#if defined(_WIN32)
    return _ftelli64(f);
#else
    return ftello(f);
#endif
  }

  const GGUFValue& at(const std::string& k) const {
    auto it = kv_.find(k);
    if (it == kv_.end()) throw std::runtime_error("missing metadata " + k);
    return it->second;
  }

  template <class T>
  T rd() {
    if (pos_ + sizeof(T) > buf_.size()) throw std::runtime_error("truncated GGUF");
    T v;
    std::memcpy(&v, buf_.data() + pos_, sizeof(T));
    pos_ += sizeof(T);
    return v;
  }
  std::string rd_str() {
    uint64_t n = rd<uint64_t>();
    if (pos_ + n > buf_.size()) throw std::runtime_error("truncated GGUF string");
    std::string s(reinterpret_cast<const char*>(buf_.data() + pos_), n);
    pos_ += n;
    return s;
  }
  int64_t rd_int(uint32_t type) {
    switch (type) {
      case 0: return rd<uint8_t>();
      case 1: return rd<int8_t>();
      case 2: return rd<uint16_t>();
      case 3: return rd<int16_t>();
      case 4: return rd<uint32_t>();
      case 5: return rd<int32_t>();
      case 7: return rd<uint8_t>();
      case 10: return static_cast<int64_t>(rd<uint64_t>());
      case 11: return rd<int64_t>();
      default: throw std::runtime_error("not an int type");
    }
  }
  GGUFValue rd_value(uint32_t type) {
    switch (type) {
      case 6: return static_cast<double>(rd<float>());
      case 12: return rd<double>();
      case 7: return rd<uint8_t>() != 0;
      case 8: return rd_str();
      case 9: {
        uint32_t et = rd<uint32_t>();
        uint64_t n = rd<uint64_t>();
        if (et == 8) {
          std::vector<std::string> v(n);
          for (auto& s : v) s = rd_str();
          return v;
        }
        if (et == 6 || et == 12) {
          std::vector<double> v(n);
          for (auto& x : v) x = et == 6 ? rd<float>() : rd<double>();
          return v;
        }
        std::vector<int64_t> v(n);
        for (auto& x : v) x = rd_int(et);
        return v;
      }
      default: return rd_int(type);
    }
  }

  void parse() {
    if (rd<uint32_t>() != 0x46554747u) throw std::runtime_error("not a GGUF file");
    uint32_t version = rd<uint32_t>();
    if (version < 2) throw std::runtime_error("GGUF v1 not supported");
    uint64_t n_tensors = rd<uint64_t>(), n_kv = rd<uint64_t>();
    for (uint64_t i = 0; i < n_kv; ++i) {
      std::string k = rd_str();
      kv_[k] = rd_value(rd<uint32_t>());
    }
    for (uint64_t i = 0; i < n_tensors; ++i) {
      GGUFTensorInfo t;
      t.name = rd_str();
      uint32_t nd = rd<uint32_t>();
      t.ne.resize(nd);
      for (auto& x : t.ne) x = rd<uint64_t>();
      t.type = rd<uint32_t>();
      t.offset = rd<uint64_t>();
      tensors_[t.name] = t;
    }
    uint64_t align = static_cast<uint64_t>(get_int("general.alignment", 32));
    data_start_ = (pos_ + align - 1) / align * align;
  }

  std::vector<uint8_t> buf_;
  size_t pos_ = 0;
  uint64_t data_start_ = 0;
  std::map<std::string, GGUFValue> kv_;
  std::map<std::string, GGUFTensorInfo> tensors_;
};

}  // namespace nanoinfer
