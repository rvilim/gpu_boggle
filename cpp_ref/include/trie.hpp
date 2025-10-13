#pragma once
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace boggle_cpu {

const int nAlphabet = 26;

inline int letterId(char c) {
	return std::tolower(c) - 'a';
}

struct CpuNode {
	std::unordered_map<size_t, size_t> child; // letterId -> node index
	int termId{-1};
	bool isTerminal{false};
};

struct FlatTrie {
	// Size N = number of nodes
	std::vector<uint8_t> isTerminal;  // [N] 1 if terminal
	std::vector<int32_t> termScore;   // [N] precomputed score for terminal word
	std::vector<int32_t> childIndex;  // [N*26] direct mapping per letter, -1 if none
};

std::vector<CpuNode> buildCpuTrie(const std::vector<std::string>& words);
FlatTrie flattenTrie(const std::vector<CpuNode>& nodes, const std::vector<std::string>& words);
std::vector<int32_t> computeNeighbourMatrix(int32_t boardWidth, int32_t boardHeight);

}