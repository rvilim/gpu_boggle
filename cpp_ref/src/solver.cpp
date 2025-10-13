#include "trie.hpp"

#include <algorithm>
#include <cstdint>
#include <unordered_set>
#include <vector>

namespace boggle_cpu {
// Compute child node from node u and letter id c
static inline int trieNext(const FlatTrie& ft, int u, int c) {
    return ft.childIndex[u * 26 + c];
}

std::vector<int32_t> solveBoards(const FlatTrie& ft, const std::vector<int32_t>& boards, int32_t boardWidth, int32_t boardHeight) {
	const int numCells = boardWidth*boardHeight;
	const int maxDeg = 8;
	const int B = boards.size() / numCells;
    auto neighbours = computeNeighbourMatrix(boardWidth, boardHeight);

    std::vector<int32_t> scores(B, 0);
    std::vector<uint32_t> lastScoredBoardNum(ft.isTerminal.size(), 0);
    uint32_t boardNum = 1;

	struct State { int pos; int node; uint32_t visited; };
	std::vector<State> frontier;
	frontier.reserve(16);

	// For each board: BFS/DFS frontier expansion with visited-bitmask per path
	for (int b = 0; b < B; ++b) {
        if (++boardNum == 0) { // wrap
            std::fill(lastScoredBoardNum.begin(), lastScoredBoardNum.end(), 0);
            boardNum = 1;
        }
		// Initialize frontier from all start positions
		for (int p = 0; p < numCells; ++p) {
			int ch = boards[b * numCells + p];
			int child = trieNext(ft, 0, ch);
			if (child >= 0) {
				frontier.push_back({p, child, (1u << p)});
                if (ft.isTerminal[child] && lastScoredBoardNum[child] != boardNum) {
                    scores[b] += ft.termScore[child];
                    lastScoredBoardNum[child] = boardNum;
                }
			}
		}

		while (!frontier.empty()) {
			State cur = frontier.back();
			frontier.pop_back();

			const int32_t* nbr = &neighbours[cur.pos * maxDeg];
			for (int k = 0; k < maxDeg; ++k) {
				int np = nbr[k];
				if (np < 0) break; // neighbours padded with -1 at the end
				if ((cur.visited >> np) & 1u) continue; // already visited
				int ch = boards[b * numCells + np];
				int child = trieNext(ft, cur.node, ch);
				if (child < 0) continue;
				uint32_t vis = cur.visited | (1u << np);
				frontier.push_back({np, child, vis});
                if (ft.isTerminal[child] && lastScoredBoardNum[child] != boardNum) {
                    scores[b] += ft.termScore[child];
                    lastScoredBoardNum[child] = boardNum;
                }
			}
		}
	}
	return scores;
}

}