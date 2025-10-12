#include <cuda_runtime.h>
#include <stdint.h>
#include <stdio.h>

extern "C" __global__ void explore_kernel(
    const int32_t* __restrict__ boards, // [B,16]
    int B,
    const int32_t* __restrict__ neighbors, // [16,8]
    const int32_t* __restrict__ alphaMask,
    const int32_t* __restrict__ childBase,
    const int32_t* __restrict__ childIds,
    const uint8_t* __restrict__ isTerminal,
    const int32_t* __restrict__ termScoreSum,
    int Nnodes,
    // outputs
    int64_t* __restrict__ outKeys, // composite board*N + node
    int32_t* __restrict__ outCount // single counter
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

    // Implement trie_next at root
    int mask = alphaMask[0];
    int present = (mask >> c0) & 1;
    if (!present) return;

    // rank = popcount(mask & ((1<<c)-1))
    uint32_t lowerMask = (c0 == 0) ? 0u : ((1u << c0) - 1u);
    uint32_t lower = static_cast<uint32_t>(mask) & lowerMask;
    int rank = __popc(lower);

    int base = childBase[0];
    int child = childIds[base + rank];

    int depth = 0;
    posStack[0] = startPos;
    nodeStack[0] = child;
    visitedMaskStack[0] = (1u << startPos);
    edgeIdxStack[0] = 0;

    // If first node is terminal, record it
    if (isTerminal[child]) {
        int64_t key = static_cast<int64_t>(boardId) * static_cast<int64_t>(Nnodes) + static_cast<int64_t>(child);
        int idx = atomicAdd(outCount, 1);
        outKeys[idx] = key;
    }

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

        // trie_next from nodeStack[depth]
        int u = nodeStack[depth];
        int m = alphaMask[u];
        int pres = (m >> ch) & 1;
        if (!pres) continue;
        uint32_t lowerM = (ch == 0) ? 0u : ((1u << ch) - 1u);
        uint32_t low = static_cast<uint32_t>(m) & lowerM;
        int r = __popc(low);
        int b = childBase[u];
        int v = childIds[b + r];

        // push
        int nd = depth + 1;
        if (nd < MaxDepth) {
            posStack[nd] = nextPos;
            nodeStack[nd] = v;
            visitedMaskStack[nd] = visited | (1u << nextPos);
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
