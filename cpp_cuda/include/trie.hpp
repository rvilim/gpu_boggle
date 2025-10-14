#pragma once
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace boggle {

constexpr int kAlphabet = 26;

inline int letterId(char c) {
	char cl = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
	if (cl < 'a' || cl > 'z') return -1;
	return cl - 'a';
}

struct CpuNode {
	std::unordered_map<int, int> child; // letterId -> node index
	std::vector<int> terminalWordIds;
	bool isTerminal{false};
};

struct FlatTrie {
	// Size N = number of nodes
	std::vector<int32_t> alphaMask;     // [N]
	std::vector<int32_t> childBase;     // [N]
	std::vector<uint8_t> isTerminal;    // [N]
	std::vector<int32_t> childIds;      // [M]
	std::vector<int32_t> childIndex;    // [N*26] direct mapping per letter, -1 if none
	std::vector<int32_t> termOffset;    // [N], -1 if none
	std::vector<int32_t> termIds;       // [T]
	std::vector<int16_t> termCount;     // [N]
	std::vector<int32_t> termScoreSum;  // [N]
};

std::vector<CpuNode> buildCpuTrie(const std::vector<std::string>& words, bool storeWordIds = true);
FlatTrie flattenTrie(const std::vector<CpuNode>& nodes, const std::vector<std::string>& words);

// Build neighbor matrix for a boardSize x boardSize grid (8-connected), padded with -1 up to 8 neighbors per cell
std::vector<int32_t> computeNeighborMatrix(int boardSize);

// Boggle scoring
int scorePoints(int length);

} // namespace boggle
