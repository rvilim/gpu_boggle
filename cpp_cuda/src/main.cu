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
    const int32_t* termScoreSum,
    int Nnodes,
    int numCells,
    int64_t* outKeys,
    int32_t* outCount);

extern "C" __global__ void fill_boards_kernel(
    int32_t* boards,
    int B,
    int numCells,
    uint64_t seed);

// Map unique composite keys to (boardId, value=termScore[nodeId])
__global__ void mapKeysToBoardAndValue(
    const int64_t* __restrict__ keys,
    int32_t n,
    int32_t Nnodes,
    const int32_t* __restrict__ termScore,
    int32_t* __restrict__ outBoardIds,
    int64_t* __restrict__ outValues) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;
    for (int i = idx; i < n; i += stride) {
        int64_t key = keys[i];
        int32_t boardId = static_cast<int32_t>(key / static_cast<int64_t>(Nnodes));
        int32_t nodeId = static_cast<int32_t>(key % static_cast<int64_t>(Nnodes));
        outBoardIds[i] = boardId;
        outValues[i] = static_cast<int64_t>(termScore[nodeId]);
    }
}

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
        // lowercase and validate
        std::string lower;
        lower.reserve(line.size());
        for (char c : line) {
            char lc = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
            if (lc < 'a' || lc > 'z') {
                throw std::runtime_error(std::string("Invalid character in word: ") + line);
            }
            lower.push_back(lc);
        }
        // filter out length <= 2
        if (lower.size() <= 2) continue;
        // reject 'q' not followed by 'u'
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
        // replace "qu" with 'q'
        std::string processed;
        processed.reserve(lower.size());
        for (size_t i = 0; i < lower.size(); ++i) {
            if (lower[i] == 'q' && i + 1 < lower.size() && lower[i + 1] == 'u') {
                processed.push_back('q');
                ++i;
            } else {
                processed.push_back(lower[i]);
            }
        }
        words.push_back(processed);
    }
    return words;
}

static void printBoard(const std::vector<int32_t>& boards, int boardIdx, int numCells) {
    for (int i=0;i<numCells;i++){
        int idx = boardIdx * numCells + i;
        char letter = 'a' + static_cast<char>(boards[idx]);
        std::cout<<letter;
    }
}

int main(int argc, char** argv) {
    std::string filename = (argc > 1) ? argv[1] : "enable2k.txt";
    int boardSize = (argc > 2) ? std::max(2, std::min(8, std::atoi(argv[2]))) : 4;
    int numCells = boardSize * boardSize;

    // Build trie
    auto words = readWords(filename);
    auto nodes = buildCpuTrie(words, /*storeWordIds=*/true);
    auto flat = flattenTrie(nodes, words);

    // Batch size and preview count
    int B = 1000000;
    int boards_to_print = 10;
    int print_every = 100; // print boards every N batches

    // Neighbors for boardSize
    auto neighbors = computeNeighborMatrix(boardSize); // [numCells*8]

    // Device buffers
    int Nnodes = static_cast<int>(flat.alphaMask.size());

    int32_t *dBoards = nullptr, *dNeighbors = nullptr, *dAlpha = nullptr, *dBase = nullptr, *dChild = nullptr, *dTermScore = nullptr;
    int32_t *dChildIndex = nullptr;
    uint8_t* dTermFlags = nullptr;
    int64_t* dOutKeys = nullptr;
    int32_t* dOutCount = nullptr;

    CUDA_CHECK(cudaMalloc(&dBoards, static_cast<size_t>(B) * numCells * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&dNeighbors, neighbors.size() * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&dAlpha, flat.alphaMask.size() * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&dBase, flat.childBase.size() * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&dChild, flat.childIds.size() * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&dChildIndex, flat.childIndex.size() * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&dTermFlags, flat.isTerminal.size() * sizeof(uint8_t)));
    CUDA_CHECK(cudaMalloc(&dTermScore, flat.termScoreSum.size() * sizeof(int32_t)));

    // Worst-case, we could hit many nodes; allocate a generous buffer
    size_t maxOut = static_cast<size_t>(B) * static_cast<size_t>(numCells) * 32; // heuristic upper bound
    CUDA_CHECK(cudaMalloc(&dOutKeys, maxOut * sizeof(int64_t)));
    CUDA_CHECK(cudaMalloc(&dOutCount, sizeof(int32_t)));

    // Boards are generated on device per-iteration
    CUDA_CHECK(cudaMemcpy(dNeighbors, neighbors.data(), neighbors.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dAlpha, flat.alphaMask.data(), flat.alphaMask.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dBase, flat.childBase.data(), flat.childBase.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dChild, flat.childIds.data(), flat.childIds.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dChildIndex, flat.childIndex.data(), flat.childIndex.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dTermFlags, flat.isTerminal.data(), flat.isTerminal.size() * sizeof(uint8_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dTermScore, flat.termScoreSum.data(), flat.termScoreSum.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

    CUDA_CHECK(cudaMemset(dOutCount, 0, sizeof(int32_t)));

    // Launch kernel
    int threads = 256;
    int blocks = (B * numCells + threads - 1) / threads;

    // Create stream and timing events
    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreate(&stream));
    cudaEvent_t start, stop, postStartEv, postStopEv;
    cudaEvent_t sortStartEv, sortStopEv;
    cudaEvent_t uniqStartEv, uniqStopEv;
    cudaEvent_t reduceStartEv, reduceStopEv;
    cudaEvent_t zeroStartEv, zeroStopEv;
    cudaEvent_t scatterStartEv, scatterStopEv;
    cudaEvent_t mapStartEv, mapStopEv;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    CUDA_CHECK(cudaEventCreate(&postStartEv));
    CUDA_CHECK(cudaEventCreate(&postStopEv));
    CUDA_CHECK(cudaEventCreate(&sortStartEv));
    CUDA_CHECK(cudaEventCreate(&sortStopEv));
    CUDA_CHECK(cudaEventCreate(&uniqStartEv));
    CUDA_CHECK(cudaEventCreate(&uniqStopEv));
    CUDA_CHECK(cudaEventCreate(&reduceStartEv));
    CUDA_CHECK(cudaEventCreate(&reduceStopEv));
    CUDA_CHECK(cudaEventCreate(&zeroStartEv));
    CUDA_CHECK(cudaEventCreate(&zeroStopEv));
    CUDA_CHECK(cudaEventCreate(&scatterStartEv));
    CUDA_CHECK(cudaEventCreate(&scatterStopEv));
    CUDA_CHECK(cudaEventCreate(&mapStartEv));
    CUDA_CHECK(cudaEventCreate(&mapStopEv));

    // Preallocate device buffers for postprocessing results
    thrust::device_vector<int32_t> dUniqueBoardIds(maxOut);
    thrust::device_vector<int64_t> dBoardAggregates(maxOut);
    thrust::device_vector<int64_t> dPerBoard(static_cast<size_t>(B));

    // CUB temp and working buffers (persistent)
    int64_t* dKeysAlt = nullptr;
    int32_t* dBoardIds = nullptr;
    int64_t* dValues = nullptr;
    int32_t* dNumUniqueDev = nullptr;
    int32_t* dNumBoardsDev = nullptr;
    void* dTempSort = nullptr; size_t tempSortBytes = 0;
    void* dTempUnique = nullptr; size_t tempUniqueBytes = 0;
    void* dTempReduce = nullptr; size_t tempReduceBytes = 0;

    CUDA_CHECK(cudaMalloc(&dKeysAlt, maxOut * sizeof(int64_t)));
    CUDA_CHECK(cudaMalloc(&dBoardIds, maxOut * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&dValues, maxOut * sizeof(int64_t)));
    CUDA_CHECK(cudaMalloc(&dNumUniqueDev, sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&dNumBoardsDev, sizeof(int32_t)));

    // Query and allocate CUB temp storage at max sizes
    cub::DeviceRadixSort::SortKeys(nullptr, tempSortBytes, dOutKeys, dKeysAlt, static_cast<int>(maxOut), 0, 64, stream);
    CUDA_CHECK(cudaMalloc(&dTempSort, tempSortBytes));
    cub::DeviceSelect::Unique(nullptr, tempUniqueBytes, dKeysAlt, dOutKeys, dNumUniqueDev, static_cast<int>(maxOut), stream);
    CUDA_CHECK(cudaMalloc(&dTempUnique, tempUniqueBytes));
    cub::DeviceReduce::ReduceByKey(nullptr, tempReduceBytes,
        dBoardIds, thrust::raw_pointer_cast(dUniqueBoardIds.data()),
        dValues, thrust::raw_pointer_cast(dBoardAggregates.data()),
        dNumBoardsDev,
        cub::Sum(),
        static_cast<int>(maxOut),
        stream);
    CUDA_CHECK(cudaMalloc(&dTempReduce, tempReduceBytes));

    auto wallStart = std::chrono::high_resolution_clock::now();
    int64_t totalBoardsProcessed = 0;
    int64_t iter = 0;

    while (true) {
        // 1) Generate random boards on device
        uint64_t seed = 0x12345678ABCDEF00ULL ^ static_cast<uint64_t>(iter * 1315423911ULL);
        fill_boards_kernel<<<blocks, threads, 0, stream>>>(dBoards, B, numCells, seed);

        // 2) Reset output counter and run kernel
        CUDA_CHECK(cudaMemsetAsync(dOutCount, 0, sizeof(int32_t), stream));
        CUDA_CHECK(cudaEventRecord(start, stream));
        explore_kernel<<<blocks, threads, 0, stream>>>(
            dBoards, B, dNeighbors, dChildIndex, dTermFlags, dTermScore, Nnodes, numCells, dOutKeys, dOutCount);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaEventRecord(stop, stream));

        // Read back emitted key count
        int32_t outCount = 0;
        CUDA_CHECK(cudaMemcpyAsync(&outCount, dOutCount, sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        if (outCount < 0) outCount = 0;
        if (outCount > static_cast<int32_t>(maxOut)) outCount = static_cast<int32_t>(maxOut);

        // 3) GPU postprocess with CUB: sort -> unique -> map -> reduce_by_key -> scatter
        CUDA_CHECK(cudaEventRecord(postStartEv, stream));
        // Sort keys into dKeysAlt
        CUDA_CHECK(cudaEventRecord(sortStartEv, stream));
        cub::DeviceRadixSort::SortKeys(dTempSort, tempSortBytes, dOutKeys, dKeysAlt, outCount, 0, 64, stream);
        CUDA_CHECK(cudaEventRecord(sortStopEv, stream));
        // Unique sorted keys into dOutKeys, get count in dNumUniqueDev
        CUDA_CHECK(cudaEventRecord(uniqStartEv, stream));
        cub::DeviceSelect::Unique(dTempUnique, tempUniqueBytes, dKeysAlt, dOutKeys, dNumUniqueDev, outCount, stream);
        CUDA_CHECK(cudaEventRecord(uniqStopEv, stream));
        int32_t uniqueCount = 0;
        CUDA_CHECK(cudaMemcpyAsync(&uniqueCount, dNumUniqueDev, sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        // Map unique keys to (boardId, value)
        CUDA_CHECK(cudaEventRecord(mapStartEv, stream));
        {
            int tpb = 256;
            int grid = (uniqueCount + tpb - 1) / tpb;
            grid = grid > 0 ? grid : 1;
            mapKeysToBoardAndValue<<<grid, tpb, 0, stream>>>(dOutKeys, uniqueCount, Nnodes, dTermScore, dBoardIds, dValues);
            CUDA_CHECK(cudaGetLastError());
        }
        CUDA_CHECK(cudaEventRecord(mapStopEv, stream));
        // Reduce by key (boardId) summing values -> dUniqueBoardIds, dBoardAggregates
        CUDA_CHECK(cudaEventRecord(reduceStartEv, stream));
        cub::DeviceReduce::ReduceByKey(
            dTempReduce, tempReduceBytes,
            dBoardIds, thrust::raw_pointer_cast(dUniqueBoardIds.data()),
            dValues, thrust::raw_pointer_cast(dBoardAggregates.data()),
            dNumBoardsDev,
            cub::Sum(),
            uniqueCount,
            stream);
        CUDA_CHECK(cudaEventRecord(reduceStopEv, stream));
        int32_t numBoardsWithHits = 0;
        CUDA_CHECK(cudaMemcpyAsync(&numBoardsWithHits, dNumBoardsDev, sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        // Zero and scatter into dense per-board array
        CUDA_CHECK(cudaEventRecord(zeroStartEv, stream));
        CUDA_CHECK(cudaMemsetAsync(thrust::raw_pointer_cast(dPerBoard.data()), 0, static_cast<size_t>(B) * sizeof(int64_t), stream));
        CUDA_CHECK(cudaEventRecord(zeroStopEv, stream));
        CUDA_CHECK(cudaEventRecord(scatterStartEv, stream));
        thrust::scatter(thrust::cuda::par.on(stream),
                        dBoardAggregates.begin(), dBoardAggregates.begin() + numBoardsWithHits,
                        dUniqueBoardIds.begin(), dPerBoard.begin());
        CUDA_CHECK(cudaEventRecord(scatterStopEv, stream));
        CUDA_CHECK(cudaEventRecord(postStopEv, stream));
        CUDA_CHECK(cudaEventSynchronize(postStopEv));

        // 4) Copy and print preview boards and scores every N batches
        if (boards_to_print > 0 && (iter % print_every == 0)) {
            std::vector<int32_t> boardsPreview(static_cast<size_t>(boards_to_print) * static_cast<size_t>(numCells));
            CUDA_CHECK(cudaMemcpy(boardsPreview.data(), dBoards, static_cast<size_t>(boards_to_print) * static_cast<size_t>(numCells) * sizeof(int32_t), cudaMemcpyDeviceToHost));
            std::vector<int64_t> scoresPreview(static_cast<size_t>(boards_to_print));
            CUDA_CHECK(cudaMemcpy(scoresPreview.data(), thrust::raw_pointer_cast(dPerBoard.data()), static_cast<size_t>(boards_to_print) * sizeof(int64_t), cudaMemcpyDeviceToHost));
            for (int i = 0; i < boards_to_print; ++i) {
                // std::cout << "Board " << i << " (Score: " << scoresPreview[i] << "):\n";
                printBoard(boardsPreview, i, numCells);
                std::cout<<": "<<scoresPreview[i]<<std::endl;
            }
        }

        // 5) Metrics
        float kernelMs = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&kernelMs, start, stop));
        float gpuPostMs = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&gpuPostMs, postStartEv, postStopEv));
        float sortMs = 0.0f, uniqMs = 0.0f, mapMs = 0.0f, reduceMs = 0.0f, zeroMs = 0.0f, scatterMs = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&sortMs, sortStartEv, sortStopEv));
        CUDA_CHECK(cudaEventElapsedTime(&uniqMs, uniqStartEv, uniqStopEv));
        CUDA_CHECK(cudaEventElapsedTime(&mapMs, mapStartEv, mapStopEv));
        CUDA_CHECK(cudaEventElapsedTime(&reduceMs, reduceStartEv, reduceStopEv));
        CUDA_CHECK(cudaEventElapsedTime(&zeroMs, zeroStartEv, zeroStopEv));
        CUDA_CHECK(cudaEventElapsedTime(&scatterMs, scatterStartEv, scatterStopEv));

        totalBoardsProcessed += B;
        iter += 1;

        auto wallNow = std::chrono::high_resolution_clock::now();
        double wallSec = std::chrono::duration<double>(wallNow - wallStart).count();
        double kernelThroughput = static_cast<double>(B) / (kernelMs / 1000.0);
        double e2eThroughput = static_cast<double>(B) / ((kernelMs + gpuPostMs) / 1000.0);
        double rollingThroughput = static_cast<double>(totalBoardsProcessed) / wallSec;

        std::cout << "batch " << iter
                  << ": out=" << outCount
                  << ", uniq=" << uniqueCount
                  << ", kernel_ms=" << kernelMs
                  << ", post_ms=" << gpuPostMs
                  << " (sort=" << sortMs
                  << ", unique=" << uniqMs
                  << ", map=" << mapMs
                  << ", reduce=" << reduceMs
                  << ", zero=" << zeroMs
                  << ", scatter=" << scatterMs << ")"
                  << ", kernel_bps=" << kernelThroughput
                  << ", e2e_bps=" << e2eThroughput
                  << ", rolling_bps=" << rollingThroughput
                  << "\n";
        std::cout.flush();
    }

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
    cudaFree(dChildIndex);
    // Unreachable in infinite loop, but kept for completeness
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    cudaEventDestroy(postStartEv);
    cudaEventDestroy(postStopEv);
    cudaEventDestroy(sortStartEv);
    cudaEventDestroy(sortStopEv);
    cudaEventDestroy(uniqStartEv);
    cudaEventDestroy(uniqStopEv);
    cudaEventDestroy(mapStartEv);
    cudaEventDestroy(mapStopEv);
    cudaEventDestroy(reduceStartEv);
    cudaEventDestroy(reduceStopEv);
    cudaEventDestroy(zeroStartEv);
    cudaEventDestroy(zeroStopEv);
    cudaEventDestroy(scatterStartEv);
    cudaEventDestroy(scatterStopEv);
    cudaStreamDestroy(stream);

    return 0;
}
