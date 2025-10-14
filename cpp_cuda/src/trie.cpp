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

std::vector<CpuNode> buildCpuTrie(const std::vector<std::string>& words, bool storeWordIds) {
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
		if (storeWordIds) nodes[u].terminalWordIds.push_back(static_cast<int>(wid));
	}
	return nodes;
}

FlatTrie flattenTrie(const std::vector<CpuNode>& nodes, const std::vector<std::string>& words) {
	const int N = static_cast<int>(nodes.size());
	FlatTrie ft;
	ft.alphaMask.assign(N, 0);
	ft.childBase.assign(N, 0);
	ft.isTerminal.assign(N, 0);
	ft.termOffset.assign(N, -1);
	ft.termCount.assign(N, 0);
    ft.childIndex.assign(static_cast<size_t>(N) * kAlphabet, -1);

	int totalChildren = 0;
	for (int u = 0; u < N; ++u) {
		int mask = 0;
		for (const auto& kv : nodes[u].child) {
			mask |= (1 << kv.first);
		}
		ft.alphaMask[u] = mask;
		ft.isTerminal[u] = nodes[u].isTerminal ? 1 : 0;
		totalChildren += static_cast<int>(nodes[u].child.size());
	}
	ft.childIds.resize(totalChildren);

    int running = 0;
    for (int u = 0; u < N; ++u) {
		ft.childBase[u] = running;
		if (!nodes[u].child.empty()) {
			// sort by letter id to keep deterministic order
			std::vector<std::pair<int,int>> items(nodes[u].child.begin(), nodes[u].child.end());
			std::sort(items.begin(), items.end(), [](auto&a, auto&b){return a.first<b.first;});
			for (auto &p : items) {
				ft.childIds[running++] = p.second;
                // direct child index
                ft.childIndex[static_cast<size_t>(u) * kAlphabet + static_cast<size_t>(p.first)] = p.second;
			}
		}
	}

	// terminal lists
	for (int u = 0; u < N; ++u) {
		if (!nodes[u].terminalWordIds.empty()) {
			ft.termOffset[u] = static_cast<int>(ft.termIds.size());
			ft.termCount[u] = static_cast<int16_t>(nodes[u].terminalWordIds.size());
			for (int id : nodes[u].terminalWordIds) ft.termIds.push_back(id);
		}
	}

	// Precompute per-node terminal score sums
	ft.termScoreSum.assign(N, 0);
	if (!ft.termIds.empty()) {
		std::vector<int> wordScores(words.size());
		for (size_t i = 0; i < words.size(); ++i) {
			int effectiveLength = 0;
			for (char c : words[i]) {
				if (c == 'q') {
					effectiveLength += 2; // treat 'q' as 'qu'
				} else {
					effectiveLength += 1;
				}
			}
			wordScores[i] = scorePoints(effectiveLength);
		}
		for (int u = 0; u < N; ++u) {
			int cnt = static_cast<int>(ft.termCount[u]);
			int off = ft.termOffset[u];
			if (cnt > 0 && off >= 0) {
				int sum = 0;
				for (int i = 0; i < cnt; ++i) sum += wordScores[ft.termIds[off + i]];
				ft.termScoreSum[u] = sum;
			}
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
