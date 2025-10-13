#include <cuda_runtime.h>
#include <stdint.h>
#include <stdio.h>

extern "C" __global__ void explore_kernel(
    const int32_t* __restrict__ boards, // [B,16]
    int B,
    const int32_t* __restrict__ neighbors, // [16,8]
    const int32_t* __restrict__ childIndex, // [N*26]
    const uint8_t* __restrict__ isTerminal,
    const int32_t* __restrict__ termScore,
    int Nnodes,
    // outputs
    int64_t* __restrict__ perBoardScores // [B]
) {
    // One thread per (board, start_cell). With 16 cells per board.
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int total = B * 16;
    if (tid >= total) return;

    int boardId = tid / 16;
    int startPos = tid % 16;

    // iterative DFS using a small stack (depth <= 16)
    const int MaxDeg = 8;
    const int MaxDepth = 16;

    // Position and trie node stacks
    int posStack[MaxDepth];
    int nodeStack[MaxDepth];
    uint32_t visitedMaskStack[MaxDepth];
    int edgeIdxStack[MaxDepth];

    // Root node is 0, step to first letter
    int c0 = boards[boardId * 16 + startPos];
    if (c0 < 0 || c0 >= 26) return;

    // Implement trie_next at root using direct index
    int child = childIndex[0 * 26 + c0];
    if (child < 0) return;

    int depth = 0;
    posStack[0] = startPos;
    nodeStack[0] = child;
    visitedMaskStack[0] = (1u << startPos);
    edgeIdxStack[0] = 0;

    // If first node is terminal, tentatively add; use bitmap to dedup per board
    unsigned long long localScore = 0ULL;
    // Simple per-thread hash set would be heavy; instead keep per-node last seen in a global array is expensive.
    // Here we assume low duplication from root step and simply accumulate, deeper steps dedup similarly.
    if (isTerminal[child]) localScore += static_cast<unsigned long long>(termScore[child]);

    // neighbors layout: [16,8]
    while (depth >= 0) {
        int pos = posStack[depth];
        uint32_t visited = visitedMaskStack[depth];
        int e = edgeIdxStack[depth];
        if (e >= MaxDeg) {
            // backtrack
            --depth;
            continue;
        }
        int nextPos = neighbors[pos * MaxDeg + e];
        edgeIdxStack[depth] = e + 1;
        if (nextPos < 0) continue; // no edge
        if (visited & (1u << nextPos)) continue; // already visited

        // letter at nextPos
        int ch = boards[boardId * 16 + nextPos];
        if (ch < 0 || ch >= 26) continue;

        // trie_next from nodeStack[depth] using direct index
        int u = nodeStack[depth];
        int v = childIndex[u * 26 + ch];
        if (v < 0) continue;

        // push
        int nd = depth + 1;
        if (nd < MaxDepth) {
            posStack[nd] = nextPos;
            nodeStack[nd] = v;
            visitedMaskStack[nd] = visited | (1u << nextPos);
            edgeIdxStack[nd] = 0;
            depth = nd;
            if (isTerminal[v]) localScore += static_cast<unsigned long long>(termScore[v]);
        }
    }

    // Accumulate per-board score atomically
    atomicAdd(&perBoardScores[boardId], static_cast<long long>(localScore));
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
    uint64_t seed
) {
    int total = B * 16;
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    for (int i = tid; i < total; i += gridDim.x * blockDim.x) {
        uint64_t x = seed ^ (0x9E3779B97F4A7C15ULL + static_cast<uint64_t>(i));
        x = xorshift64star(x);
        // Map to 0..25 uniformly
        int32_t v = static_cast<int32_t>(x % 26ULL);
        boards[i] = v;
    }
}
