#include "trie.hpp"

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <stdexcept>

namespace boggle {

int scorePoints(int length) {
	if (length < 3) return 0;
	if (length <= 4) return 1;
	if (length == 5) return 2;
	if (length == 6) return 3;
	if (length == 7) return 5;
	return 11;
}

std::vector<CpuNode> buildCpuTrie(const std::vector<std::string>& words, bool /*storeWordIds*/) {
	std::vector<CpuNode> nodes;
	nodes.emplace_back(); // root at 0
	for (size_t wid = 0; wid < words.size(); ++wid) {
		int u = 0;
		for (char ch : words[wid]) {
			int lid = letterId(ch);
			if (lid < 0) continue;
			auto it = nodes[u].child.find(lid);
			if (it == nodes[u].child.end()) {
				int v = static_cast<int>(nodes.size());
				nodes[u].child.emplace(lid, v);
				nodes.emplace_back();
				u = v;
			} else {
				u = it->second;
			}
		}
        nodes[u].isTerminal = true;
        nodes[u].termId = static_cast<int>(wid);
	}
	return nodes;
}

FlatTrie flattenTrie(const std::vector<CpuNode>& nodes, const std::vector<std::string>& words) {
	const int N = static_cast<int>(nodes.size());
	FlatTrie ft;
	ft.isTerminal.assign(N, 0);
	ft.termScore.assign(N, 0);
	ft.childIndex.assign(N * kAlphabet, -1);

	for (int u = 0; u < N; ++u) {
		ft.isTerminal[u] = nodes[u].isTerminal ? 1 : 0;
	}

	for (int u = 0; u < N; ++u) {
		for (const auto& kv : nodes[u].child) {
			int letter = kv.first;
			int v = kv.second;
			ft.childIndex[u * kAlphabet + letter] = v;
		}
	}

	// Precompute per-node terminal score
	std::vector<int> wordScores(words.size());
	for (size_t i = 0; i < words.size(); ++i) wordScores[i] = scorePoints(static_cast<int>(words[i].size()));
	for (int u = 0; u < N; ++u) {
		if (nodes[u].isTerminal && nodes[u].termId >= 0) {
			ft.termScore[u] = wordScores[static_cast<size_t>(nodes[u].termId)];
		}
	}
	return ft;
}

std::vector<int32_t> computeNeighborMatrix(int boardSize) {
	const int numCells = boardSize * boardSize;
	const int maxDeg = 8;
	std::vector<int32_t> neighbors(numCells * maxDeg, -1);
	for (int idx = 0; idx < numCells; ++idx) {
		int r = idx / boardSize;
		int c = idx % boardSize;
		int write = 0;
		for (int dr = -1; dr <= 1; ++dr) {
			for (int dc = -1; dc <= 1; ++dc) {
				if (dr == 0 && dc == 0) continue;
				int rr = r + dr, cc = c + dc;
				if (rr >= 0 && rr < boardSize && cc >= 0 && cc < boardSize) {
					neighbors[idx*maxDeg + write] = rr * boardSize + cc;
					++write;
				}
			}
		}
	}
	return neighbors;
}

} // namespace boggle
