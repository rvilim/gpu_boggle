#include "trie.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <random>
#include <string>
#include <unordered_set>
#include <vector>

extern "C" __global__ void explore_kernel(
    const int32_t* boards,
    int B,
    const int32_t* neighbors,
    const int32_t* alphaMask,
    const int32_t* childBase,
    const int32_t* childIds,
    const uint8_t* isTerminal,
    const int32_t* termScoreSum,
    int Nnodes,
    int64_t* outKeys,
    int32_t* outCount);

#define CUDA_CHECK(ans)                                                      \
    {                                                                        \
        cudaError_t err = (ans);                                             \
        if (err != cudaSuccess) {                                            \
            std::cerr << "CUDA error: " << cudaGetErrorString(err) << "\n"; \
            std::exit(1);                                                    \
        }                                                                    \
    }

using namespace boggle;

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
    for (int i=0;i<16;i++){
        int idx = boardIdx * 16 + i;
        char letter = 'a' + static_cast<char>(boards[idx]);
        std::cout<<letter;
    }
    std::cout<<std::endl;
}

int main(int argc, char** argv) {
    std::string filename = (argc > 1) ? argv[1] : "enable2k.txt";

    // Build trie
    auto words = readWords(filename);
    auto nodes = buildCpuTrie(words, /*storeWordIds=*/true);
    auto flat = flattenTrie(nodes, words);

    // Prepare boards
    int B = 10000000;
    int boards_to_print=10;
    std::vector<int32_t> boards(B * 16);
    std::mt19937 rng(42);
    std::uniform_int_distribution<int> dist(0, 25);
    for (int i = 0; i < B * 16; ++i) boards[i] = static_cast<int32_t>(dist(rng));

    // Neighbors for 4x4
    auto neighbors = computeNeighborMatrix(4); // [16*8]

    // Device buffers
    int Nnodes = static_cast<int>(flat.alphaMask.size());

    int32_t *dBoards = nullptr, *dNeighbors = nullptr, *dAlpha = nullptr, *dBase = nullptr, *dChild = nullptr, *dTermScore = nullptr;
    uint8_t* dTermFlags = nullptr;
    int64_t* dOutKeys = nullptr;
    int32_t* dOutCount = nullptr;

    CUDA_CHECK(cudaMalloc(&dBoards, boards.size() * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&dNeighbors, neighbors.size() * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&dAlpha, flat.alphaMask.size() * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&dBase, flat.childBase.size() * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&dChild, flat.childIds.size() * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&dTermFlags, flat.isTerminal.size() * sizeof(uint8_t)));
    CUDA_CHECK(cudaMalloc(&dTermScore, flat.termScoreSum.size() * sizeof(int32_t)));

    // Worst-case, we could hit many nodes; allocate a generous buffer
    size_t maxOut = static_cast<size_t>(B) * 16 * 32; // heuristic upper bound
    CUDA_CHECK(cudaMalloc(&dOutKeys, maxOut * sizeof(int64_t)));
    CUDA_CHECK(cudaMalloc(&dOutCount, sizeof(int32_t)));

    CUDA_CHECK(cudaMemcpy(dBoards, boards.data(), boards.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dNeighbors, neighbors.data(), neighbors.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dAlpha, flat.alphaMask.data(), flat.alphaMask.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dBase, flat.childBase.data(), flat.childBase.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dChild, flat.childIds.data(), flat.childIds.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dTermFlags, flat.isTerminal.data(), flat.isTerminal.size() * sizeof(uint8_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dTermScore, flat.termScoreSum.data(), flat.termScoreSum.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

    CUDA_CHECK(cudaMemset(dOutCount, 0, sizeof(int32_t)));

    // Launch kernel
    int threads = 256;
    int blocks = (B * 16 + threads - 1) / threads;

    // Create CUDA events for timing
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    // Record start time
    CUDA_CHECK(cudaEventRecord(start));

    explore_kernel<<<blocks, threads>>>(
        dBoards, B, dNeighbors, dAlpha, dBase, dChild, dTermFlags, dTermScore, Nnodes, dOutKeys, dOutCount);
    CUDA_CHECK(cudaGetLastError());

    // Record stop time
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));

    // Calculate elapsed time
    float milliseconds = 0;
    CUDA_CHECK(cudaEventElapsedTime(&milliseconds, start, stop));
    float seconds = milliseconds / 1000.0f;
    float boardsPerSec = B / seconds;

    CUDA_CHECK(cudaDeviceSynchronize());

    // Copy back results
    int32_t outCount = 0;
    CUDA_CHECK(cudaMemcpy(&outCount, dOutCount, sizeof(int32_t), cudaMemcpyDeviceToHost));
    outCount = std::max(0, outCount);
    if (outCount > static_cast<int32_t>(maxOut)) outCount = static_cast<int32_t>(maxOut);
    std::vector<int64_t> keys(outCount);
    CUDA_CHECK(cudaMemcpy(keys.data(), dOutKeys, outCount * sizeof(int64_t), cudaMemcpyDeviceToHost));

    // Deduplicate keys and aggregate per-board sums on host (simple and fast enough)
    std::sort(keys.begin(), keys.end());
    keys.erase(std::unique(keys.begin(), keys.end()), keys.end());

    std::vector<int64_t> perBoard(B, 0);
    for (int64_t key : keys) {
        int boardId = static_cast<int>(key / Nnodes);
        int nodeId = static_cast<int>(key % Nnodes);
        perBoard[boardId] += flat.termScoreSum[nodeId];

    }

    // Print each board with its score
    for (int i = 0; i < boards_to_print; ++i) {
        std::cout << "Board " << i << " (Score: " << perBoard[i] << "):\n";
        printBoard(boards, i);
        std::cout << "\n";
    }

    // Print summary and throughput info
    std::cout << "========================================\n";
    std::cout << "Boards: " << B << ", unique (board,node) hits: " << keys.size() << "\n";
    std::cout << "Kernel time: " << milliseconds << " ms (" << seconds << " s)\n";
    std::cout << "Performance: " << boardsPerSec << " boards/sec\n";

    // Cleanup
    cudaFree(dBoards);
    cudaFree(dNeighbors);
    cudaFree(dAlpha);
    cudaFree(dBase);
    cudaFree(dChild);
    cudaFree(dTermFlags);
    cudaFree(dTermScore);
    cudaFree(dOutKeys);
    cudaFree(dOutCount);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);

    return 0;
}
