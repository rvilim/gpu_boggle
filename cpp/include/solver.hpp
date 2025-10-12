#pragma once
#include "trie.hpp"
#include <cstdint>
#include <vector>

namespace boggle_cpu {

// boards must be length B*16 with entries in [0,25]
std::vector<int32_t> solveBoards(const FlatTrie& ft, const std::vector<int32_t>& boards);

} // namespace boggle_cpu
