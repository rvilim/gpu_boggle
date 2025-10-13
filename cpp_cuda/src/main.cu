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
#include <chrono>
#include <thrust/device_ptr.h>
#include <thrust/device_vector.h>
#include <thrust/sort.h>
#include <thrust/unique.h>
#include <thrust/iterator/transform_iterator.h>
#include <thrust/reduce.h>
#include <thrust/fill.h>
#include <thrust/scatter.h>
#include <thrust/execution_policy.h>
#include <cub/cub.cuh>

extern "C" __global__ void explore_kernel(
    const int32_t* boards,
    int B,
    const int32_t* neighbors,
    const int32_t* childIndex,
    const uint8_t* isTerminal,
    const int32_t* termScore,
    int Nnodes,
    int64_t* perBoardScores);

extern "C" __global__ void fill_boards_kernel(
    int32_t* boards,
    int B,
    uint64_t seed);

// no postprocessing needed in the direct scoring path

#define CUDA_CHECK(ans)                                                      \
    {                                                                        \
        cudaError_t err = (ans);                                             \
        if (err != cudaSuccess) {                                            \
            std::cerr << "CUDA error: " << cudaGetErrorString(err) << "\n"; \
            std::exit(1);                                                    \
        }                                                                    \
    }

using namespace boggle;

// Device functors used by Thrust; defined at file scope to avoid NVCC issues
struct KeyToBoard {
    int64_t N;
    __host__ __device__ int64_t operator()(int64_t key) const {
        return key / N;
    }
};

struct KeyToScore {
    int64_t N;
    const int32_t* scores;
    __host__ __device__ int64_t operator()(int64_t key) const {
        int64_t node = key % N;
        return static_cast<int64_t>(scores[node]);
    }
};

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
}

int main(int argc, char** argv) {
    std::string filename = (argc > 1) ? argv[1] : "enable2k.txt";

    // Build trie
    auto words = readWords(filename);
    auto nodes = buildCpuTrie(words, /*storeWordIds=*/false);
    auto flat = flattenTrie(nodes, words);

    // Batch size and preview count
    int B = 3000000;
    int boards_to_print = 10;
    int print_every = 100; // print boards every N batches

    // Neighbors for 4x4
    auto neighbors = computeNeighborMatrix(4); // [16*8]

    // Device buffers
    int Nnodes = static_cast<int>(flat.isTerminal.size());

    int32_t *dBoards = nullptr, *dNeighbors = nullptr, *dChildIndex = nullptr, *dTermScore = nullptr;
    uint8_t* dTermFlags = nullptr;
    int64_t* dPerBoardScores = nullptr;

    CUDA_CHECK(cudaMalloc(&dBoards, static_cast<size_t>(B) * 16 * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&dNeighbors, neighbors.size() * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&dChildIndex, flat.childIndex.size() * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&dTermFlags, flat.isTerminal.size() * sizeof(uint8_t)));
    CUDA_CHECK(cudaMalloc(&dTermScore, flat.termScore.size() * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&dPerBoardScores, static_cast<size_t>(B) * sizeof(int64_t)));

    // Boards are generated on device per-iteration
    CUDA_CHECK(cudaMemcpy(dNeighbors, neighbors.data(), neighbors.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dChildIndex, flat.childIndex.data(), flat.childIndex.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dTermFlags, flat.isTerminal.data(), flat.isTerminal.size() * sizeof(uint8_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dTermScore, flat.termScore.data(), flat.termScore.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

    // Launch kernel
    int threads = 256;
    int blocks = (B * 16 + threads - 1) / threads;

    // Create stream and timing events
    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreate(&stream));
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    // Preallocate device buffers for postprocessing results
    // No postprocessing buffers needed

    auto wallStart = std::chrono::high_resolution_clock::now();
    int64_t totalBoardsProcessed = 0;
    int64_t iter = 0;

    while (true) {
        // 1) Generate random boards on device
        uint64_t seed = 0x12345678ABCDEF00ULL ^ static_cast<uint64_t>(iter * 1315423911ULL);
        fill_boards_kernel<<<blocks, threads, 0, stream>>>(dBoards, B, seed);

        // 2) Reset per-board scores and run kernel
        CUDA_CHECK(cudaMemsetAsync(dPerBoardScores, 0, static_cast<size_t>(B) * sizeof(int64_t), stream));
        CUDA_CHECK(cudaEventRecord(start, stream));
        explore_kernel<<<blocks, threads, 0, stream>>>(
            dBoards, B, dNeighbors, dChildIndex, dTermFlags, dTermScore, Nnodes, dPerBoardScores);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaEventRecord(stop, stream));

        // 4) Copy and print preview boards and scores every N batches
        if (boards_to_print > 0 && (iter % print_every == 0)) {
            std::vector<int32_t> boardsPreview(static_cast<size_t>(boards_to_print) * 16);
            CUDA_CHECK(cudaMemcpy(boardsPreview.data(), dBoards, static_cast<size_t>(boards_to_print) * 16 * sizeof(int32_t), cudaMemcpyDeviceToHost));
            std::vector<int64_t> scoresPreview(static_cast<size_t>(boards_to_print));
            CUDA_CHECK(cudaMemcpy(scoresPreview.data(), dPerBoardScores, static_cast<size_t>(boards_to_print) * sizeof(int64_t), cudaMemcpyDeviceToHost));
            for (int i = 0; i < boards_to_print; ++i) {
                // std::cout << "Board " << i << " (Score: " << scoresPreview[i] << "):\n";
                printBoard(boardsPreview, i);
                std::cout<<": "<<scoresPreview[i]<<std::endl;
            }
        }

        // 5) Metrics
        float kernelMs = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&kernelMs, start, stop));
        float gpuPostMs = 0.0f;

        totalBoardsProcessed += B;
        iter += 1;

        auto wallNow = std::chrono::high_resolution_clock::now();
        double wallSec = std::chrono::duration<double>(wallNow - wallStart).count();
        double kernelThroughput = static_cast<double>(B) / (kernelMs / 1000.0);
        double e2eThroughput = static_cast<double>(B) / ((kernelMs + gpuPostMs) / 1000.0);
        double rollingThroughput = static_cast<double>(totalBoardsProcessed) / wallSec;

        std::cout << "batch " << iter
                  << ": out=" << outCount
                  << ", kernel_ms=" << kernelMs
                  << ", kernel_bps=" << kernelThroughput
                  << ", e2e_bps=" << e2eThroughput
                  << ", rolling_bps=" << rollingThroughput
                  << "\n";
        std::cout.flush();
    }

    // Cleanup
    cudaFree(dBoards);
    cudaFree(dNeighbors);
    cudaFree(dChildIndex);
    cudaFree(dTermFlags);
    cudaFree(dTermScore);
    cudaFree(dPerBoardScores);
    // Unreachable in infinite loop, but kept for completeness
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    cudaStreamDestroy(stream);

    return 0;
}
