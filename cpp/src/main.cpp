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
		words.push_back(line);
	}
	return words;
}

static void printBoard(const std::vector<int32_t>& boards, int boardIdx) {
	for (int i = 0; i < 16; i++) {
		int idx = boardIdx * 16 + i;
		char letter = 'a' + static_cast<char>(boards[idx]);
		std::cout << letter;
	}
	std::cout << std::endl;
}

int main(int argc, char** argv) {
	std::string filename = (argc > 1) ? argv[1] : "enable2k.txt";
	int B = (argc > 2) ? std::stoi(argv[2]) : 1000;

	auto words = readWords(filename);
	auto nodes = buildCpuTrie(words, /*storeWordIds=*/true);
	auto flat = flattenTrie(nodes, words);

	std::vector<int32_t> boards(B * 16);
	std::mt19937 rng(42);
	std::uniform_int_distribution<int> dist(0, 25);
	for (int i = 0; i < B * 16; ++i) boards[i] = static_cast<int32_t>(dist(rng));

	auto t0 = std::chrono::high_resolution_clock::now();
	auto scores = solveBoards(flat, boards);
	auto t1 = std::chrono::high_resolution_clock::now();
	double seconds = std::chrono::duration<double>(t1 - t0).count();
	double boardsPerSec = B / seconds;

	int boards_to_print = std::min(10, B);
	for (int i = 0; i < boards_to_print; ++i) {
		std::cout << "Board " << i << " (Score: " << scores[i] << ")\n";
		printBoard(boards, i);
		std::cout << "\n";
	}

	std::cout << "========================================\n";
	std::cout << "Boards: " << B << "\n";
	std::cout << "Time: " << seconds << " s\n";
	std::cout << "Performance: " << boardsPerSec << " boards/sec\n";
	return 0;
}
