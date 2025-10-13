The idea of this algorithm is that we do one "step" in the trie over many many boards and many many current states. Lets pretend we only have one board:

Terminology:

- State: (board id, node index, visited)
- Frontier: The collection of states that can be "stepped" e.g. moved to the next position in the trie

We start out with only 16 states (in the case of 4x4, one for each possible word starting point) and apply the "step" algorithm to each once. Because we can go many ways from each position we may end up with more than 16 next "states", e.g. we are at the second level in the trie and at different positions on the board.

This collection of "states" I call the frontier, it will in general grow as we go, then shrink as words end/hit dead ends. Our algorith is going to focus on just moving all the points one "step". The key to this algorithm is that we want to do this in a branch free way so that it can run efficiently on a gpu.

## Core Arrays

```cpp
int32_t alphaMask[N];     // Bitmask of which letters are children
int32_t childBase[N];     // Starting index in childIds array
int32_t childIds[M];      // Flattened array of all child nodes
uint8_t isTerminal[N];    // 1 if this node represents a complete word
int32_t termScoreSum[N];  // Precomputed score for words ending at this node
```

## How to navigate the trie. 

- `alphaMask[u]` is a 32-bit integer where bit `c` is set (1) if letter `c` exists as a child
- Bitshifting `mask >> c` moves bit `c` to position 0
- AND-ing with 1 extracts that bit (e.g. is there a child for this letter)
- The **rank** is how many children come alphabetically before `c`
- We compute this by masking out all bits >= `c` and counting the remaining 1-bits
- `__popc()` (population count) efficiently counts set bits in hardware

The alphabetization is key here, it lets us find the child node childBase tells us at what index does the children of this node start at, then the number of set bits (after we bitshift to the child we care about) telsl us what we need to add to that offset in order to get to the child we want.

```cpp
// 1. Check if letter c exists as a child
int mask = alphaMask[u];
int present = (mask >> c) & 1;
if (!present) return -1;  // No such child

// 2. Compute the rank (index among children)
uint32_t lowerMask = (1u << c) - 1;        // Mask for all letters < c
uint32_t lower = mask & lowerMask;          // Keep only set bits below c
int rank = __popc(lower);                   // Count bits = rank

// 3. Index into childIds array
int base = childBase[u];
int child = childIds[base + rank];
```

**Example:**

If node `u` has children for letters [a, d, e, g] (indices 0, 3, 4, 6):
- `alphaMask[u] = 0b01011001` (bits 0,3,4,6 are set)
- `childBase[u] = 42` (children start at index 42)
- `childIds[42..45] = [node_a, node_d, node_e, node_g]`

To find child for letter 'e' (c=4):
1. `(mask >> 4) & 1 = (0b01011001 >> 4) & 1 = 0b0101 & 1 = 1` so this child exists
2. `lowerMask = (1 << 4) - 1 = 0b00001111`
3. `lower = 0b01011001 & 0b00001111 = 0b00001001`
4. `rank = __popc(0b00001001) = 2` (two bits set: positions 0 and 3)
5. `child = childIds[42 + 2] = childIds[44] = node_e`

This only works because we alphabetized the children. This means we can look up the offset (in the above example 42) then know its the second child past childBase[u] because once we did all the bitshift nonsense we had two set bits left,

## Visited Bitmask

Each path through the board maintains a 32-bit visited mask where bit `i` is set if board position `i` has been visited

### How the Frontier Works

1. Start from one of 16 positions, follow the first letter into the trie
2. At each depth, try all 8 possible neighbors
3. Skip neighbors that are:
   - Out of bounds (encoded as -1)
   - Already visited (check bitmask)
   - Not valid in the trie (bitshift check)
4. When we reach a terminal trie node, record it