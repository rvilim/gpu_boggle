#include "trie.hpp"

#include <algorithm>
#include <cstdint>
#include <unordered_set>
#include <vector>
#include <iostream>

namespace boggle_cpu {


template<typename VisMask>
static std::vector<int32_t> solveBoardsImpl(
	const FlatTrie& ft,
    const std::vector<uint8_t>& boards,
	int32_t boardWidth,
	int32_t boardHeight,
    const std::vector<uint16_t>& neighbours,
    const std::vector<uint8_t>& neighbourDegrees) {
	const int numCells = boardWidth*boardHeight;
	const int maxDeg = 8;
	const int B = boards.size() / numCells;
	// Pointer to the root row of the trie (node 0)
	const int32_t* rootRow = ft.nodes.empty() ? nullptr : ft.nodes[0].childIndex;

	std::vector<int32_t> scores(B, 0);
	std::vector<uint32_t> lastScoredBoardNum(ft.nodes.size(), 0);
    uint64_t boardNum = 1;

	struct State { int pos; int node; VisMask visited; };
	std::vector<State> frontier;
	frontier.reserve(2048);

	// For each board: BFS/DFS frontier expansion with visited-bitmask per path
	for (int b = 0; b < B; ++b) {
		frontier.clear();
        const uint8_t* boardBase = boards.data() + static_cast<size_t>(b) * static_cast<size_t>(numCells);

		// Initialize frontier from all start positions
		for (int p = 0; p < numCells; ++p) {
			int child = rootRow ? rootRow[boardBase[p]] : -1;
			if (child >= 0) {
				frontier.push_back({p, child, static_cast<VisMask>(VisMask(1) << p)});
			}
		}

		while (!frontier.empty()) {
			State cur = frontier.back();
			frontier.pop_back();

			{
				int32_t ts = ft.nodes[static_cast<size_t>(cur.node)].termScore;
				if (ts != 0 && lastScoredBoardNum[cur.node] != boardNum) {
					scores[b] += ts;
					lastScoredBoardNum[cur.node] = boardNum;
				}
			}

			const int32_t* childRow = ft.nodes[static_cast<size_t>(cur.node)].childIndex;
            const uint16_t* nbr = &neighbours[cur.pos * maxDeg];

            for (int k = 0; k < neighbourDegrees[cur.pos]; ++k) {
				int np = nbr[k];
				VisMask mask = (VisMask(1) << np);
				if (cur.visited & mask) continue; // already visited
                uint32_t letter = boardBase[np];
				int child = childRow[letter];
				if (child < 0) continue;
				VisMask vis = static_cast<VisMask>(cur.visited | mask);
				frontier.push_back({np, child, vis});
			}
		}
	}
	return scores;
}

// std::vector<int32_t> solveBoards(const FlatTrie& ft, const std::vector<int32_t>& boards, int32_t boardWidth, int32_t boardHeight) {
// 	const int numCells = boardWidth*boardHeight;
// 	auto nd = computeNeighbours(boardWidth, boardHeight);
// 	const std::vector<int32_t>& neighbours = nd.first;
// 	const std::vector<int32_t>& neighbourDegrees = nd.second;
// 	if (numCells <= 32) {
// 		return solveBoardsImpl<uint32_t>(ft, boards, boardWidth, boardHeight, neighbours, neighbourDegrees);
// 	} else {
// 		return solveBoardsImpl<uint64_t>(ft, boards, boardWidth, boardHeight, neighbours, neighbourDegrees);
// 	}
// }

std::vector<int32_t> solveBoards(
    const FlatTrie& ft,
    const std::vector<uint8_t>& boards,
    int32_t boardWidth,
    int32_t boardHeight,
    const std::vector<uint16_t>& neighbours,
    const std::vector<uint8_t>& neighbourDegrees) {
    const int numCells = boardWidth*boardHeight;
    if (numCells <= 32) {
        return solveBoardsImpl<uint32_t>(ft, boards, boardWidth, boardHeight, neighbours, neighbourDegrees);
    } else {
        return solveBoardsImpl<uint64_t>(ft, boards, boardWidth, boardHeight, neighbours, neighbourDegrees);
    }
}

}