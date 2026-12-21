// Reads NUL-separated strings from argv[2], prints one line of token ids per string.
#include "../src/gguf.hpp"
#include "../src/tokenizer.hpp"
#include <cstdio>
#include <fstream>
#include <sstream>
int main(int argc, char **argv) {
  q4e::GgufModel model(argv[1]);
  q4e::Tokenizer tok(model);
  std::ifstream in(argv[2], std::ios::binary);
  std::stringstream ss; ss << in.rdbuf();
  std::string all = ss.str(), cur;
  for (size_t i = 0; i <= all.size(); ++i) {
    if (i == all.size() || all[i] == '\0') {
      if (!cur.empty() || i < all.size()) {
        auto ids = tok.encode(cur);
        for (size_t k = 0; k < ids.size(); ++k) std::printf(k ? " %u" : "%u", ids[k]);
        std::printf("\n");
      }
      cur.clear();
    } else cur += all[i];
  }
}
