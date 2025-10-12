#include "trie.hpp"

#include <algorithm>
#include <cstdint>
#include <unordered_set>
#include <vector>

namespace boggle_cpu {

static inline int popcount32(uint32_t x) {
	return __builtin_popcount(x);
}

// Compute child node from node u and letter id c
static inline int trieNext(const FlatTrie& ft, int u, int c) {
	int32_t mask = ft.alphaMask[u];
	if (((mask >> c) & 1) == 0) return -1;
	uint32_t lowerMask = (c == 0) ? 0u : ((1u << c) - 1u);
	uint32_t lower = static_cast<uint32_t>(mask) & lowerMask;
	int rank = popcount32(lower);
	int base = ft.childBase[u];
	return ft.childIds[base + rank];
}

std::vector<int32_t> solveBoards(const FlatTrie& ft, const std::vector<int32_t>& boards /* B*16 */) {
	const int boardSize = 4;
	const int numCells = boardSize * boardSize;
	const int maxDeg = 8;
	const int B = static_cast<int>(boards.size()) / numCells;
	auto neighbors = computeNeighborMatrix(boardSize); // [numCells*8]

	std::vector<int32_t> scores(B, 0);

	// For each board: BFS/DFS frontier expansion with visited-bitmask per path
	for (int b = 0; b < B; ++b) {
		std::unordered_set<int64_t> seenBoardNodes; // composite key (node)
		// Initialize frontier from all 16 start positions
		struct State { int pos; int node; uint32_t visited; };
		std::vector<State> frontier;
		frontier.reserve(16);
		for (int p = 0; p < numCells; ++p) {
			int ch = boards[b * numCells + p];
			int child = trieNext(ft, 0, ch);
			if (child >= 0) {
				frontier.push_back({p, child, (1u << p)});
				if (ft.isTerminal[child]) {
					seenBoardNodes.insert(static_cast<int64_t>(child));
				}
			}
		}

		while (!frontier.empty()) {
			State cur = frontier.back();
			frontier.pop_back();

			const int32_t* nbr = &neighbors[cur.pos * maxDeg];
			for (int k = 0; k < maxDeg; ++k) {
				int np = nbr[k];
				if (np < 0) break; // neighbors padded with -1 at the end
				if ((cur.visited >> np) & 1u) continue; // already visited
				int ch = boards[b * numCells + np];
				int child = trieNext(ft, cur.node, ch);
				if (child < 0) continue;
				uint32_t vis = cur.visited | (1u << np);
				frontier.push_back({np, child, vis});
				if (ft.isTerminal[child]) {
					seenBoardNodes.insert(static_cast<int64_t>(child));
				}
			}
		}

		// Sum node-level terminal scores
		int64_t sum = 0;
		for (int64_t node : seenBoardNodes) sum += ft.termScoreSum[static_cast<size_t>(node)];
		scores[b] = static_cast<int32_t>(sum);
	}

	return scores;
}

} // namespace boggle_cpu
