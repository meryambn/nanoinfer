// Print token ids of a text file, one per line (used to validate the tokenizer against Hugging Face).
#include <fstream>
#include <iostream>
#include <sstream>

#include "nanoinfer/tokenizer.hpp"

int main(int argc, char** argv) try {
  if (argc < 3) {
    std::cerr << "usage: ni_tokenize model.gguf text.txt\n";
    return 2;
  }
  nanoinfer::GGUFFile gg(argv[1]);
  nanoinfer::Tokenizer tok(gg);
  std::ifstream in(argv[2], std::ios::binary);
  std::stringstream ss;
  ss << in.rdbuf();
  for (int id : tok.encode(ss.str())) std::cout << id << "\n";
  return 0;
} catch (const std::exception& e) {
  std::cerr << "error: " << e.what() << "\n";
  return 1;
}
