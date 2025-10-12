# torch_trie_fixed.py
from dataclasses import dataclass
from typing import List, Dict
import torch
import torch.nn as nn
import sys 
from torch.profiler import profile, record_function, ProfilerActivity

torch.set_num_threads(1)

ALPHABET = "abcdefghijklmnopqrstuvwxyz"
LETTER2ID = {ch: i for i, ch in enumerate(ALPHABET)}

def letter_id(c: str) -> int:
    c = c.lower()
    return LETTER2ID.get(c, -1)

# Neighbor matrix for an n x n board, 8-connected, padded with -1 to width 8
def compute_neighbor_matrix(board_size: int, device: torch.device | str) -> torch.Tensor:
    num_cells = board_size * board_size
    max_deg = 8
    neighbors = torch.full((num_cells, max_deg), -1, dtype=torch.int32, device=device)
    for idx in range(num_cells):
        r, c = divmod(idx, board_size)
        nbrs = []
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                if dr == 0 and dc == 0:
                    continue
                rr, cc = r + dr, c + dc
                if 0 <= rr < board_size and 0 <= cc < board_size:
                    nbrs.append(rr * board_size + cc)
        neighbors[idx, : len(nbrs)] = torch.tensor(nbrs, dtype=torch.int32, device=device)
    return neighbors

# Boggle scoring by word length
def score_points(length: int) -> int:
    if length < 3:
        return 0
    if length <= 4:
        return 1
    if length == 5:
        return 2
    if length == 6:
        return 3
    if length == 7:
        return 5
    return 11

# SWAR popcount for int32 tensors
def popcount32(x: torch.Tensor) -> torch.Tensor:
    # All constants < 2^31, so int32 is safe.
    x = x - ((x >> 1) & torch.tensor(0x55555555, dtype=torch.int32, device=x.device))
    x = (x & torch.tensor(0x33333333, dtype=torch.int32, device=x.device)) + ((x >> 2) & torch.tensor(0x33333333, dtype=torch.int32, device=x.device))
    x = (x + (x >> 4)) & torch.tensor(0x0F0F0F0F, dtype=torch.int32, device=x.device)
    x = x + (x >> 8)
    x = x + (x >> 16)
    return x & torch.tensor(0x3F, dtype=torch.int32, device=x.device)

# ---- CPU trie build & flatten ----
@dataclass
class CpuNode:
    child: Dict[int, int]
    terminal_ids: List[int]
    is_terminal: bool = False

def build_cpu_trie(words: List[str], store_word_ids: bool = True) -> List[CpuNode]:
    nodes: List[CpuNode] = [CpuNode(child={}, terminal_ids=[])]  # root = 0
    for wid, w in enumerate(words):
        u = 0
        for ch in w:
            lid = letter_id(ch)
            if lid < 0:
                continue
            v = nodes[u].child.get(lid)
            if v is None:
                v = len(nodes)
                nodes[u].child[lid] = v
                nodes.append(CpuNode(child={}, terminal_ids=[]))
            u = v
        nodes[u].is_terminal = True
        if store_word_ids:
            nodes[u].terminal_ids.append(wid)
    return nodes

@dataclass
class FlatTrie:
    alpha_mask: torch.Tensor   # [N] int32
    child_base: torch.Tensor   # [N] int32
    is_terminal: torch.Tensor  # [N] uint8
    child_ids: torch.Tensor    # [M] int32
    term_offset: torch.Tensor  # [N] int32 (-1 if none)
    term_ids: torch.Tensor     # [T] int32
    term_count: torch.Tensor   # [N] int16
    term_score_sum: torch.Tensor  # [N] int32 (sum of scores of terminal words)

def flatten_trie(nodes: List[CpuNode]) -> FlatTrie:
    N = len(nodes)
    alpha_mask = torch.zeros(N, dtype=torch.int32)
    child_base = torch.zeros(N, dtype=torch.int32)
    is_terminal = torch.zeros(N, dtype=torch.uint8)
    term_offset = torch.full((N,), -1, dtype=torch.int32)
    term_count  = torch.zeros(N, dtype=torch.int16)

    total_children = 0
    for u, node in enumerate(nodes):
        mask = 0
        for lid in node.child.keys():
            mask |= (1 << lid)
        alpha_mask[u] = mask
        is_terminal[u] = 1 if node.is_terminal else 0
        total_children += len(node.child)

    child_ids = torch.empty(total_children, dtype=torch.int32)

    running = 0
    for u, node in enumerate(nodes):
        child_base[u] = running
        if node.child:
            for _, cid in sorted(node.child.items()):  # (lid, child_id)
                child_ids[running] = cid
                running += 1

    all_terms: List[int] = []
    for u, node in enumerate(nodes):
        if node.terminal_ids:
            term_offset[u] = len(all_terms)
            term_count[u] = len(node.terminal_ids)
            all_terms.extend(node.terminal_ids)
    term_ids = torch.tensor(all_terms, dtype=torch.int32) if all_terms else torch.empty(0, dtype=torch.int32)

    # Precompute per-node sum of terminal word scores
    # We do not yet know words; filled later in build_trie once words are available.
    term_score_sum = torch.zeros(N, dtype=torch.int32)

    return FlatTrie(alpha_mask, child_base, is_terminal, child_ids, term_offset, term_ids, term_count, term_score_sum)

# ---- Torch Module wrapper ----
class TorchTrie(nn.Module):
    def __init__(self, flat: FlatTrie, device: str | torch.device = "cpu"):
        super().__init__()
        self.register_buffer("alpha_mask",  flat.alpha_mask.to(device))   # int32
        self.register_buffer("child_base",  flat.child_base.to(device))   # int32
        self.register_buffer("is_terminal", flat.is_terminal.to(device))  # uint8
        self.register_buffer("child_ids",   flat.child_ids.to(device))    # int32
        self.register_buffer("term_offset", flat.term_offset.to(device))  # int32
        self.register_buffer("term_ids",    flat.term_ids.to(device))     # int32
        self.register_buffer("term_count",  flat.term_count.to(device))   # int16
        self.register_buffer("term_score_sum", flat.term_score_sum.to(device)) # int32

    @torch.no_grad()
    def trie_next(self, u: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        """
        u: [K] int (node IDs)
        c: [K] int (letter IDs, 0..25)
        returns: [K] int32 child node id (or -1 if absent)
        """
        # indices must be long for advanced indexing / gather
        u_idx = u.to(self.alpha_mask.device, dtype=torch.long)
        c   = c.to(self.alpha_mask.device, dtype=torch.int32)

        mask = self.alpha_mask[u_idx]  # int32

        present = (mask >> c) & 1  # int32 {0,1}

        ones = torch.ones_like(c, dtype=torch.int32, device=mask.device)
        lower_mask = (ones << c) - ones
        lower = mask & lower_mask

        rank = popcount32(lower)  # int32
        base = self.child_base[u_idx]  # int32
        idx  = (base + rank).to(torch.long)

        # Default = -1 (absent)
        child = torch.full_like(mask, -1, dtype=torch.int32, device=mask.device)
        sel = present.to(torch.bool)
        # Use gather instead of index_select on a filtered view to be robust
        child[sel] = self.child_ids.gather(0, idx[sel])
        return child  # int32

    @torch.no_grad()
    def is_term(self, u: torch.Tensor) -> torch.Tensor:
        u_idx = u.to(self.is_terminal.device, dtype=torch.long)
        return self.is_terminal[u_idx].to(torch.bool)

    @torch.no_grad()
    def terminal_word_ids(self, u: torch.Tensor) -> List[List[int]]:
        u_idx = u.to(self.term_offset.device, dtype=torch.long)
        off = self.term_offset[u_idx]   # int32
        cnt = self.term_count[u_idx]    # int16
        out = []
        for o, c in zip(off.tolist(), cnt.tolist()):
            if o < 0 or c == 0:
                out.append([])
            else:
                out.append(self.term_ids[o:o+c].tolist())
        return out

def solve_boards(boards):
    # Batched, vectorized exploration across all boards in PyTorch space.
    # Uses globals `trie` and `words` initialized by build_trie in __main__
    device = trie.alpha_mask.device  # type: ignore[name-defined]

    # Precompute neighbor matrix for a 4x4 board: [16, 8] with -1 padding
    board_size = 4
    num_cells = 16
    max_deg = 8
    B = len(boards)
    with record_function("compute_neighbor_matrix"):
        neighbors = compute_neighbor_matrix(board_size=board_size, device=device)

    # If we only need scores, we can avoid expanding to word IDs.
    # We'll accumulate (board_id, node_id) to dedupe, then sum node-level terminal scores.
    found_board_nodes_list: List[torch.Tensor] = []  # flattened pairs using composite key board*N + node

    # Initialize frontier from all starting cells across all boards
    # K0 = B * 16
    with record_function("init_frontier"):
        board_ids = (
            torch.arange(B, dtype=torch.int32, device=device)
            .unsqueeze(1)
            .expand(B, num_cells)
            .reshape(-1)
        )

        positions = torch.arange(num_cells, dtype=torch.int32, device=device).repeat(B)
        root_nodes = torch.zeros_like(positions, dtype=torch.int32, device=device)
        start_chars = boards[board_ids.to(torch.long), positions.to(torch.long)]
        
        # Initialize from all valid starting letters directly (inputs are guaranteed valid)
        child_nodes = trie.trie_next(root_nodes, start_chars)  # type: ignore[name-defined]
        ok = child_nodes >= 0
        board_ids = board_ids[ok]
        positions = positions[ok]
        trie_nodes = child_nodes[ok]
        visited_mask = (torch.ones_like(positions, dtype=torch.int32) << positions)  # one-hot bit

    # Expand frontier until exhaustion
    while trie_nodes.numel() > 0:
        print(trie_nodes.numel())
        K = trie_nodes.shape[0]

        # Check terminals and collect word ids per board
        with record_function("terminal_check"):
            term_flags = trie.is_term(trie_nodes.to(torch.long))  # type: ignore[name-defined]
            if term_flags.any():
                idx = torch.nonzero(term_flags, as_tuple=False).view(-1)
                if idx.numel() > 0:
                    term_nodes = trie_nodes[idx]  # type: ignore[name-defined]
                    term_board_ids = board_ids[idx].to(torch.int64)
                    # Composite key (board, node) so we can dedupe before summing node-level scores
                    # N = number of trie nodes is len(trie.alpha_mask)
                    num_nodes = trie.alpha_mask.shape[0]  # type: ignore[name-defined]
                    pair_keys = term_board_ids * int(num_nodes) + term_nodes.to(torch.int64)
                    found_board_nodes_list.append(pair_keys)

        # Neighbor expansion: each state branches to up to 8 neighbors
        with record_function("neighbor_expand_setup"):
            nbrs = neighbors[positions.to(torch.long)]  # [K, 8]
            valid_nbr = nbrs >= 0
            
            # Mask out already visited cells
            # For bit test, expand visited_mask to [K, 8]
            vm = visited_mask.unsqueeze(1).expand(-1, max_deg)
            # Safe shift: fill invalid nbrs with zero to avoid negative shift; will be masked out later
            nbrs_clamped = torch.where(valid_nbr, nbrs, torch.zeros_like(nbrs))
            already = ((vm >> nbrs_clamped) & 1).to(torch.bool)
            can_go = valid_nbr & (~already)

        if not can_go.any():
            break

        # Flatten expansions
        with record_function("flatten_and_select"):
            rep = max_deg
            flat_board = board_ids.repeat_interleave(rep)
            flat_pos = nbrs.reshape(-1)
            flat_can = can_go.reshape(-1)
            sel = flat_can
            if not sel.any():
                break
            parent_rep = board_ids.shape[0]
            flat_parent_idx = torch.arange(parent_rep, device=device, dtype=torch.int32).repeat_interleave(rep)
            flat_parent_idx = flat_parent_idx[sel]

            next_board = flat_board[sel]
            next_pos = flat_pos[sel]
            next_chars = boards[next_board.to(torch.long), next_pos.to(torch.long)]

            parent_nodes = trie_nodes[flat_parent_idx.to(torch.long)]

        with record_function("trie_next"):
            child_nodes = trie.trie_next(parent_nodes, next_chars)  # type: ignore[name-defined]
        ok = child_nodes >= 0
        if not ok.any():
            break

        with record_function("update_frontier"):
            board_ids = next_board[ok]
            positions = next_pos[ok]
            trie_nodes = child_nodes[ok]
            parent_vm = visited_mask[flat_parent_idx.to(torch.long)][ok]
            visited_mask = parent_vm | (torch.ones_like(positions, dtype=torch.int32) << positions)

    # Compute per-board scores from found (board,node) pairs entirely on device
    if len(found_board_nodes_list) == 0:
        return [0 for _ in range(B)]

    with record_function("aggregate_scores"):
        all_keys = torch.cat(found_board_nodes_list)
        if all_keys.numel() == 0:
            return [0 for _ in range(B)]

        uniq_keys = torch.unique(all_keys)
        num_nodes = trie.alpha_mask.shape[0]  # type: ignore[name-defined]
        boards_u = (uniq_keys // int(num_nodes)).to(torch.long)
        nodes_u = (uniq_keys % int(num_nodes)).to(torch.long)
        per_board_scores = torch.zeros(B, dtype=torch.int32, device=device)
        # Sum node-level terminal score sums
        per_board_scores.index_add_(0, boards_u, trie.term_score_sum[nodes_u])  # type: ignore[name-defined]
        return per_board_scores.tolist()

def build_trie(device, filename):
    with open(filename) as f:
        words = [line.rstrip('\n') for line in f]

    print(words[:10])
    cpu_nodes = build_cpu_trie(words, store_word_ids=True)
    flat = flatten_trie(cpu_nodes)
    # Fill term_score_sum now that we know per-word lengths
    if flat.term_ids.numel() > 0:
        # Build per-word scores on CPU for simplicity
        word_scores_cpu = torch.tensor([score_points(len(w)) for w in words], dtype=torch.int32)
        # For each node u with term_count>0, sum scores of its term ids slice
        term_score_sum = torch.zeros_like(flat.term_score_sum)
        for u in range(flat.alpha_mask.shape[0]):
            cnt = int(flat.term_count[u].item())
            off = int(flat.term_offset[u].item())
            if cnt > 0 and off >= 0:
                ids = flat.term_ids[off:off+cnt].to(torch.long)
                term_score_sum[u] = word_scores_cpu[ids].sum().to(torch.int32)
        flat.term_score_sum = term_score_sum
    
    trie = TorchTrie(flat, device=device).eval()
    return trie, words

if __name__ == "__main__":
    device = 'cpu'
    profile_enabled = False
    if '--profile' in sys.argv:
        profile_enabled = True
        sys.argv.remove('--profile')

    filename = sys.argv[1] if len(sys.argv) > 1 else 'enable2k.txt'
    trie, words = build_trie(filename=filename, device = device)

    import time
    import numpy as np

    N = 1000

    # boards = torch.tensor([[letter_id(ch) for ch in 'perslatgsineters']])
    boards_np = np.random.choice(list(ALPHABET), size=(N, 16))
    boards = [''.join(row) for row in boards_np]
    
    boards = torch.tensor(
        [[letter_id(ch) for ch in b.lower()] for b in boards],
        dtype=torch.int32,
        device=device,
    )

    s = time.time()
    if profile_enabled:
        with profile(activities=[ProfilerActivity.CPU], record_shapes=True, with_stack=True, profile_memory=True) as prof:
            print(solve_boards(boards))
        duration = time.time()-s
        print(f'{N/duration} boards/sec')
        print(prof.key_averages().table(sort_by="cpu_time_total", row_limit=40))
        try:
            prof.export_chrome_trace("torch_profile.json")
            print("Exported Chrome trace to torch_profile.json")
        except Exception as e:
            print(f"Failed to export chrome trace: {e}")
    else:
        print(solve_boards(boards))
        duration = time.time()-s
        print(f'{N/duration} boards/sec')




    # results = solve_board(trie, words, 'atebmogggggggggg', device=device)
    # print("found:", results)
    # # Query: from root (0), follow letters 'b' and 'a' in batch
    # u = torch.tensor([0, 0], dtype=torch.int32, device=device)
    # c = torch.tensor([letter_id('b'), letter_id('a')], dtype=torch.int32, device=device)
    # nxt = trie.trie_next(u, c)   # -> child node IDs (or 0xFFFFFFFF if missing)
    # print("next:", nxt.tolist())

    # c = torch.tensor([letter_id('a'), letter_id('g')], dtype=torch.int32, device=device)
    # nxt = trie.trie_next(nxt,c)
    # print("next:", nxt.tolist())

    # c = torch.tensor([letter_id('t'), letter_id('o')], dtype=torch.int32, device=device)
    # nxt = trie.trie_next(nxt,c)
    # print("next:", nxt.tolist())

    # Check terminals
    # print("is_terminal(next):", trie.is_term(nxt.to(torch.long)).tolist())

