Build (requires CUDA toolkit and an NVIDIA GPU; macOS is not supported for CUDA):

  mkdir -p build && cd build
  cmake -DCMAKE_BUILD_TYPE=Release ..
  cmake --build . -j

Run:

  ./boggle_cuda ../../enable2k.txt

Notes:
- The kernel launches one thread per starting cell and performs an iterative DFS up to depth 16 using a per-thread stack.
- It emits composite keys (boardId * Nnodes + nodeId), then the host deduplicates and sums node terminal-score sums to match the Python scoring behavior.
- Adjust -DCMAKE_CUDA_ARCHITECTURES for your GPU (e.g., 86 for Ampere).
- To change batch size, edit B in src/main.cpp.
