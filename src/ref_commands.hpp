#pragma once

#include "verify_tree.hpp"

#include <string>

namespace q4e {

int refGreedy(const std::string &modelPath, const std::string &text, int count);
int refSpec(const std::string &modelPath, const std::string &draftPath, const std::string &text, int count);
int refTargetDump(const std::string &modelPath, const std::string &text, int count, const char *path);
int refTreeRoutes(const std::string &modelPath, const char *targetPath, const char *treesPath);
int refDraftDump(const std::string &modelPath, const std::string &draftPath, const char *targetPath, const char *path);
int refDraftEval(const std::string &modelPath, const std::string &draftPath, const std::string &text, int count);
int replay(const char *targetPath, const char *latticePath, const TreePolicy &policy);

} // namespace q4e
