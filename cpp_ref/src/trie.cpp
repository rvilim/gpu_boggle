#include "trie.hpp"

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <stdexcept>

namespace boggle_cpu {


int scorePoints(const std::string &word) {
	int length = 0;
	for (char c : word) {
        if (c=='q'){
            length+=2;
        }else{
            length++;
        }
	}

	if (length < 3) return 0; // probably not needed because we filtered earlier
	if (length <= 4) return 1;
	if (length == 5) return 2;
	if (length == 6) return 3;
	if (length == 7) return 5;
	return 11;
}

std::vector<CpuNode> buildCpuTrie(const std::vector<std::string>& words) {
	std::vector<CpuNode> nodes;
	nodes.emplace_back();
	for (size_t wid = 0; wid < words.size(); ++wid) {
        
		int u = 0;
		for (char ch : words[wid]) {
			int lid = letterId(ch);
			if (lid < 0 || lid > 25) {
				throw std::runtime_error(std::string("letter out of range in word ") + words[wid]);
			}
		// Check if current node already has a child for this letter
		auto it = nodes[u].child.find(lid);
		if (it == nodes[u].child.end()) {
			// Child doesn't exist - create a new node
			size_t v = nodes.size();  // Index for the new node
			nodes[u].child.emplace(lid, v);           // Link current node to new node via this letter
			nodes.emplace_back();                     // Actually create the new empty node
			u = v;                                    // Move to the new node
		} else {
			// Child already exists - just follow the existing link
			u = it->second;
		}
		}
		nodes[u].isTerminal = true;
		nodes[u].termId = wid;
	}
	return nodes;
}


FlatTrie flattenTrie(const std::vector<CpuNode>& nodes, const std::vector<std::string>& words) {
	const size_t N = nodes.size();
	FlatTrie ft;

	// Allocate and initialize
	ft.nodes.resize(N);
	for (size_t u = 0; u < N; ++u) {
		ft.nodes[u].isTerminal = nodes[u].isTerminal ? 1u : 0u;
		ft.nodes[u].termScore = 0;
		// init childIndex row to -1
		for (int c = 0; c < nAlphabet; ++c) {
			ft.nodes[u].childIndex[c] = -1;
		}
	}

	// Fill direct childIndex mapping
	for (size_t u = 0; u < N; ++u) {
		for (const auto& kv : nodes[u].child) {
			int letter = static_cast<int>(kv.first);
			int v = static_cast<int>(kv.second);
			ft.nodes[u].childIndex[letter] = v;
		}
	}

	// Precompute per-node terminal scores
	std::vector<int> wordScores(words.size());
	for (size_t i = 0; i < words.size(); ++i) {
		wordScores[i] = scorePoints(words[i]);
	}
	for (size_t u = 0; u < N; ++u) {
		if (nodes[u].isTerminal && nodes[u].termId >= 0) {
			ft.nodes[u].termScore = wordScores[static_cast<size_t>(nodes[u].termId)];
		}
	}
	return ft;
}

std::pair<std::vector<uint16_t>, std::vector<uint8_t>> computeNeighbours(int32_t boardWidth, int32_t boardHeight) {
    const int32_t numCells = boardWidth * boardHeight;
    const int32_t maxDeg = 8;
    std::vector<uint16_t> neighbors(static_cast<size_t>(numCells) * maxDeg, 0);
    std::vector<uint8_t> degrees(static_cast<size_t>(numCells), 0);

    for (int32_t idx = 0; idx < numCells; ++idx) {
        int32_t r = idx / boardWidth;
        int32_t c = idx % boardWidth;
        int32_t write = 0;

        for (int32_t dr = -1; dr <= 1; ++dr) {
            for (int32_t dc = -1; dc <= 1; ++dc) {
                if (dr == 0 && dc == 0) continue;
                int32_t rr = r + dr;
                int32_t cc = c + dc;
                if (rr >= 0 && rr < boardHeight && cc >= 0 && cc < boardWidth) {
                    neighbors[static_cast<size_t>(idx) * maxDeg + write] = static_cast<uint16_t>(rr * boardWidth + cc);
                    ++write;
                }
            }
        }
        degrees[static_cast<size_t>(idx)] = static_cast<uint8_t>(write);
    }

    return {std::move(neighbors), std::move(degrees)};
}

}