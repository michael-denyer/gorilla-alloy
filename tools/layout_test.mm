// Runs the start-up checks on two shader libraries: this build's, which each check must accept, and
// one built for macOS 26.0, whose tensor layout must make each check report all of its kernels.
#include "../src/layout_check.hpp"

#include <cstdio>
#include <stdexcept>
#include <string>

using namespace q4e;

namespace {

struct Check {
  const char *name;
  void (*run)(Gpu &);
  int kernels;
};

// What the check says about a library; empty if it accepts it.
std::string complaint(const Check &check, Gpu &gpu) {
  try {
    check.run(gpu);
    return "";
  } catch (const std::runtime_error &e) {
    return e.what();
  }
}

int kernelsNamed(const std::string &complaint) {
  int n = 0;
  for (size_t at = 0; (at = complaint.find(" is off by up to ", at)) != std::string::npos; ++at) ++n;
  return n;
}

} // namespace

int main(int argc, char **argv) {
  if (argc != 3) {
    std::fprintf(stderr, "usage: layout_test METALLIB MACOS26_METALLIB\n");
    return 2;
  }
  try {
    Gpu good(argv[1]), bad(argv[2]);
    int failed = 0;
    for (const Check &check : {Check{"decoding", checkDecodeKernels, 4}, Check{"draft", checkDraftKernels, 4},
                               Check{"prompt", checkPrefillKernels, 3}}) {
      const std::string own = complaint(check, good), other = complaint(check, bad);
      const bool ok = own.empty() && kernelsNamed(other) == check.kernels;
      failed += !ok;
      std::printf("%-8s this build: %s; macOS 26.0: %d of %d kernels reported  %s\n", check.name,
                  own.empty() ? "accepted" : own.c_str(), kernelsNamed(other), check.kernels, ok ? "PASS" : "FAIL");
      if (!ok) std::printf("%s\n", other.c_str());
    }
    return failed ? 1 : 0;
  } catch (const std::exception &e) {
    std::fprintf(stderr, "layout_test: %s\n", e.what());
    return 1;
  }
}
