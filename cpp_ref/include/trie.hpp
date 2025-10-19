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

struct FlatNode {
	uint8_t isTerminal{0};
	int32_t termScore{0};
	int32_t childIndex[nAlphabet]; // direct mapping per letter, -1 if none
};

struct FlatTrie {
	// Size N = number of nodes
	std::vector<FlatNode> nodes;  // Array-of-structs layout
};

std::vector<CpuNode> buildCpuTrie(const std::vector<std::string>& words);
FlatTrie flattenTrie(const std::vector<CpuNode>& nodes, const std::vector<std::string>& words);
std::pair<std::vector<uint16_t>, std::vector<uint8_t>> computeNeighbours(int32_t boardWidth, int32_t boardHeight);

}