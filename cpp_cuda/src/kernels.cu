#include <cuda_runtime.h>
#include <stdint.h>
#include <stdio.h>

extern "C" __global__ void explore_kernel(
    const int32_t* __restrict__ boards, // [B,numCells]
    int B,
    const int32_t* __restrict__ neighbors, // [numCells,8]
    const int32_t* __restrict__ childIndex, // [N*26]
    const uint8_t* __restrict__ isTerminal,
    const int32_t* __restrict__ termScoreSum,
    int Nnodes,
    int numCells,
    // outputs
    int64_t* __restrict__ outKeys, // composite board*N + node
    int32_t* __restrict__ outCount // single counter
) {
    // One thread per (board, start_cell)
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int total = B * numCells;
    if (tid >= total) return;

    int boardId = tid / numCells;
    int startPos = tid % numCells;

    // iterative DFS using a small stack
    const int MaxDeg = 8;
    const int MaxDepth = 64; // supports up to 8x8 boards

    // Position and trie node stacks
    int posStack[MaxDepth];
    int nodeStack[MaxDepth];
    uint64_t visitedMaskStack[MaxDepth];
    int edgeIdxStack[MaxDepth];

    // Root node is 0, step to first letter
    int c0 = boards[boardId * numCells + startPos];
    if (c0 < 0 || c0 >= 26) return;

    // Direct child lookup at root
    int child = childIndex[c0]; // node 0 * 26 + c0
    if (child < 0) return;

    int depth = 0;
    posStack[0] = startPos;
    nodeStack[0] = child;
    visitedMaskStack[0] = (1ull << startPos);
    edgeIdxStack[0] = 0;

    // If first node is terminal, record it
    if (isTerminal[child]) {
        int64_t key = static_cast<int64_t>(boardId) * static_cast<int64_t>(Nnodes) + static_cast<int64_t>(child);
        int idx = atomicAdd(outCount, 1);
        outKeys[idx] = key;
    }

    // neighbors layout: [numCells,8]
    while (depth >= 0) {
        int pos = posStack[depth];
        uint64_t visited = visitedMaskStack[depth];
        int e = edgeIdxStack[depth];
        if (e >= MaxDeg) {
            // backtrack
            --depth;
            continue;
        }
        int nextPos = neighbors[pos * MaxDeg + e];
        edgeIdxStack[depth] = e + 1;
        if (nextPos < 0) continue; // no edge
        if (visited & (1ull << nextPos)) continue; // already visited

        // letter at nextPos
        int ch = boards[boardId * numCells + nextPos];

        // Direct trie_next from nodeStack[depth]
        int u = nodeStack[depth];
        int v = childIndex[u * 26 + ch];
        if (v < 0) continue;

        // push
        int nd = depth + 1;
        if (nd < MaxDepth) {
            posStack[nd] = nextPos;
            nodeStack[nd] = v;
            visitedMaskStack[nd] = visited | (1ull << nextPos);
            edgeIdxStack[nd] = 0;
            depth = nd;
            if (isTerminal[v]) {
                int64_t key = static_cast<int64_t>(boardId) * static_cast<int64_t>(Nnodes) + static_cast<int64_t>(v);
                int idx = atomicAdd(outCount, 1);
                outKeys[idx] = key;
            }
        }
    }
}

// Simple xorshift64* RNG for device-side board generation
__device__ inline uint64_t xorshift64star(uint64_t x) {
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    return x * 2685821657736338717ULL;
}

extern "C" __global__ void fill_boards_kernel(
    int32_t* __restrict__ boards,
    int B,
    int numCells,
    uint64_t seed
) {
    int total = B * numCells;
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    for (int i = tid; i < total; i += gridDim.x * blockDim.x) {
        uint64_t x = seed ^ (0x9E3779B97F4A7C15ULL + static_cast<uint64_t>(i));
        x = xorshift64star(x);
        // Map to 0..25 uniformly
        int32_t v = static_cast<int32_t>(x % 26ULL);
        boards[i] = v;
    }
}
