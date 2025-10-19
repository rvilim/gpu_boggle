

#include "solver.hpp"
#include "trie.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <random>
#include <string>
#include <vector>

using namespace boggle_cpu;

static std::vector<std::string> readWords(const std::string& path) {
	std::ifstream in(path);
	if (!in) {
		throw std::runtime_error("Failed to open words file: " + path);
	}
	std::vector<std::string> words;
	std::string line;
	while (std::getline(in, line)) {
		if (!line.empty() && line.back() == '\r') line.pop_back();
		

		// Convert to lowercase and validate characters
		std::string lower;
		for (char c : line) {
			char lc = std::tolower(c);
			if (lc < 'a' || lc > 'z') {
				throw std::runtime_error("Invalid character in word: " + line);
			}
			lower += lc;
		}
		
        if (lower.size()<=2) continue;
        
		// Skip words with 'q' not followed by 'u'
		bool valid = true;
		for (size_t i = 0; i < lower.size(); ++i) {
			if (lower[i] == 'q') {
				if (i + 1 >= lower.size() || lower[i + 1] != 'u') {
					valid = false;
					break;
				}
			}
		}
		if (!valid) continue;
		
		// Replace all "qu" with "q" (q implicitly means qu in Boggle)
		std::string processed;
		for (size_t i = 0; i < lower.size(); ++i) {
			if (lower[i] == 'q' && i + 1 < lower.size() && lower[i + 1] == 'u') {
				processed += 'q';  // Add 'q', skip the 'u'
				++i;  // Skip next character (the 'u')
			} else {
				processed += lower[i];
			}
		}
		
		words.push_back(processed);
	}
	return words;
}

static void printBoard(const std::vector<uint8_t>& boards, int boardIdx, int boardWidth, int boardHeight) {
	int numCells = boardWidth * boardHeight;
	for (int i = 0; i < numCells; i++) {
		int idx = boardIdx * numCells + i;
		char letter = 'a' + static_cast<char>(boards[idx]);
		std::cout << letter;
	}
	std::cout << std::endl;
}

static std::vector<uint8_t> generateRandomBoards(int B, int width, int height, int seed = 42) {
	int numCells = width * height;
    std::vector<uint8_t> boards(B * numCells);


    std::mt19937 rng(seed);
    std::uniform_int_distribution<int32_t> dist(0, 25);
    for (int i = 0; i < B * numCells; ++i) {
     boards[i] = static_cast<uint8_t>(dist(rng));
    }

	// const char* pattern = "perslatgsineters"; // 16 letters
	// const int patternLen = 16;

    // const char* pattern = "ligdrmanesietildsracsepes"; // 16 letters
	// const int patternLen = 16;

    


	// for (int b = 0; b < B; ++b) {
	// 	for (int i = 0; i < numCells; ++i) {
	// 		char c = pattern[i % patternLen];
	// 		boards[b * numCells + i] = letterId(c);
	// 	}
	// }
	return boards;
}


int main(int argc, char** argv) {
	std::string filename = (argc > 1) ? argv[1] : "enable2k.txt";
	int32_t B = (argc > 2) ? std::stoi(argv[2]) : 1000000;
	int32_t boardWidth = (argc > 3) ? std::stoi(argv[3]) : 4;
	int32_t boardHeight = (argc > 4) ? std::stoi(argv[4]) : 4;

	auto words = readWords(filename);
	auto nodes = buildCpuTrie(words);
	auto flat = flattenTrie(nodes, words);

    std::vector<uint8_t> boards = generateRandomBoards(B, boardWidth, boardHeight);

    // Precompute neighbours outside the timed region
    auto nd = computeNeighbours(boardWidth, boardHeight);
    const std::vector<uint16_t>& neighbours = nd.first;
    const std::vector<uint8_t>& neighbourDegrees = nd.second;

    auto t0 = std::chrono::high_resolution_clock::now();
    auto scores = solveBoards(flat, boards, boardWidth, boardHeight, neighbours, neighbourDegrees);
    auto t1 = std::chrono::high_resolution_clock::now();
	double seconds = std::chrono::duration<double>(t1 - t0).count();
	double boardsPerSec = B / seconds;

	int boards_to_print = std::min(10, B);
	for (int i = 0; i < boards_to_print; ++i) {
		std::cout << "Board " << i << " (Score: " << scores[i] << ")\n";
		printBoard(boards, i, boardWidth, boardHeight);
		std::cout << "\n";
	}

	std::cout << "========================================\n";
	std::cout << "Boards: " << B << "\n";
	std::cout << "Time: " << seconds << " s\n";
	std::cout << "Performance: " << boardsPerSec << " boards/sec\n";
	return 0;
}
