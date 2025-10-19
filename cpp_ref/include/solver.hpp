#include "trie.hpp"
#include <cstdint>
#include <vector>

namespace boggle_cpu {
    // std::vector<int32_t> solveBoards(const FlatTrie& ft, const std::vector<int32_t>& boards, int32_t boardWidth, int32_t boardHeight);

    // Overload that accepts precomputed neighbours to exclude neighbour computation from timing
    std::vector<int32_t> solveBoards(
        const FlatTrie& ft,
        const std::vector<uint8_t>& boards,
        int32_t boardWidth,
        int32_t boardHeight,
        const std::vector<uint16_t>& neighbours,
        const std::vector<uint8_t>& neighbourDegrees);
} // namespace boggle_cpu


