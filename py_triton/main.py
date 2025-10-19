import argparse
import time
from dataclasses import dataclass
from typing import Dict, List, Tuple

import torch

try:
	import triton
	import triton.language as tl
except Exception as e:  # pragma: no cover
	triton = None
	tl = None


# -----------------------------
# CPU-side preprocessing
# -----------------------------

ALPHABET = 26


def letter_id(c: str) -> int:
	lc = c.lower()
	if lc < 'a' or lc > 'z':
		return -1
	return ord(lc) - ord('a')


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


@dataclass
class CpuNode:
	child: Dict[int, int]
	is_terminal: bool = False
	term_id: int = -1


@dataclass
class FlatTrie:
	is_terminal: List[int]
	term_score: List[int]
	child_index: List[int]  # length N*26, row-major


def read_words(path: str) -> List[str]:
	words: List[str] = []
	with open(path, 'r', encoding='utf-8') as f:
		for line in f:
			line = line.strip().lower()
			if not line:
				continue
			# keep letters a-z only
			ok = True
			for ch in line:
				if ch < 'a' or ch > 'z':
					ok = False
					break
			if not ok:
				continue
			words.append(line)
	return words


def build_cpu_trie(words: List[str]) -> List[CpuNode]:
	nodes: List[CpuNode] = [CpuNode(child={})]  # root at 0
	for wid, w in enumerate(words):
		u = 0
		for ch in w:
			lid = letter_id(ch)
			if lid < 0:
				continue
			v = nodes[u].child.get(lid, -1)
			if v == -1:
				v = len(nodes)
				nodes[u].child[lid] = v
				nodes.append(CpuNode(child={}))
			u = v
		nodes[u].is_terminal = True
		nodes[u].term_id = wid
	return nodes


def flatten_trie(nodes: List[CpuNode], words: List[str]) -> FlatTrie:
	N = len(nodes)
	is_terminal = [0] * N
	term_score = [0] * N
	child_index = [-1] * (N * ALPHABET)
	for u, node in enumerate(nodes):
		is_terminal[u] = 1 if node.is_terminal else 0
		for letter, v in node.child.items():
			child_index[u * ALPHABET + letter] = v
	# precompute scores per terminal node
	word_scores = [score_points(len(w)) for w in words]
	for u, node in enumerate(nodes):
		if node.is_terminal and node.term_id >= 0:
			term_score[u] = word_scores[node.term_id]
	return FlatTrie(is_terminal=is_terminal, term_score=term_score, child_index=child_index)


def compute_neighbor_matrix(board_size: int) -> torch.Tensor:
	# shape [16, 8] for board_size=4, padded with -1
	max_deg = 8
	num_cells = board_size * board_size
	neighbors = torch.full((num_cells, max_deg), -1, dtype=torch.int32)
	write_counts = [0] * num_cells
	for idx in range(num_cells):
		r = idx // board_size
		c = idx % board_size
		w = 0
		for dr in (-1, 0, 1):
			for dc in (-1, 0, 1):
				if dr == 0 and dc == 0:
					continue
				rr = r + dr
				cc = c + dc
				if 0 <= rr < board_size and 0 <= cc < board_size:
					neighbors[idx, w] = rr * board_size + cc
					w += 1
		write_counts[idx] = w
	return neighbors


# -----------------------------
# Triton kernel
# -----------------------------

if triton is not None:

	@triton.jit
	def explore_kernel(
		boards_ptr,  # int32 [B*16]
		B,  # int32 scalar
		neighbors_ptr,  # int32 [16*8]
		child_index_ptr,  # int32 [N*26]
		is_terminal_ptr,  # uint8 [N]
		term_score_ptr,  # int32 [N]
		Nnodes,  # int32
		per_board_scores_ptr  # int64 [B]
	):
		pid = tl.program_id(axis=0)
		# one program per (board, start_cell)
		board_id = pid // 16
		start_pos = pid % 16

		# guard out-of-range
		if board_id >= B:
			return

		# constants
		MAX_DEG = 8
		MAX_DEPTH = 16

		# stacks
		pos_stack = tl.zeros([MAX_DEPTH], dtype=tl.int32)
		node_stack = tl.zeros([MAX_DEPTH], dtype=tl.int32)
		visited_stack = tl.zeros([MAX_DEPTH], dtype=tl.uint32)
		edge_idx_stack = tl.zeros([MAX_DEPTH], dtype=tl.int32)

		# read first char
		c0 = tl.load(boards_ptr + board_id * 16 + start_pos)
		# root is 0
		child = tl.load(child_index_ptr + c0)  # 0*26 + c0
		# invalid start
		if child < 0:
			return

		depth = 0
		pos_stack = tl.store(pos_stack + 0, start_pos)
		node_stack = tl.store(node_stack + 0, child)
		visited_stack = tl.store(visited_stack + 0, (tl.uint32(1) << tl.uint32(start_pos)))
		edge_idx_stack = tl.store(edge_idx_stack + 0, 0)

		# early score
		local_score = tl.zeros((), dtype=tl.int64)
		if tl.load(is_terminal_ptr + child) != 0:
			local_score += tl.load(term_score_ptr + child, mask=None, other=0).to(tl.int64)

		# iterative DFS
		while True:
			if depth < 0:
				break

			pos = tl.load(pos_stack + depth)
			visited = tl.load(visited_stack + depth)
			e = tl.load(edge_idx_stack + depth)

			if e >= MAX_DEG:
				depth -= 1
				continue

			next_pos = tl.load(neighbors_ptr + pos * MAX_DEG + e)
			# advance edge
			ted_plus = e + 1
			edge_idx_stack = tl.store(edge_idx_stack + depth, ed_plus)

			if next_pos < 0:
				continue
			mask_bit = tl.uint32(1) << tl.uint32(next_pos)
			if (visited & mask_bit) != 0:
				continue

			ch = tl.load(boards_ptr + board_id * 16 + next_pos)
			u = tl.load(node_stack + depth)
			v = tl.load(child_index_ptr + u * 26 + ch)
			if v < 0:
				continue

			nd = depth + 1
			if nd < MAX_DEPTH:
				pos_stack = tl.store(pos_stack + nd, next_pos)
				node_stack = tl.store(node_stack + nd, v)
				visited_stack = tl.store(visited_stack + nd, visited | mask_bit)
				edge_idx_stack = tl.store(edge_idx_stack + nd, 0)
				depth = nd
				if tl.load(is_terminal_ptr + v) != 0:
					local_score += tl.load(term_score_ptr + v, mask=None, other=0).to(tl.int64)

		# atomic add per-board
		tl.atomic_add(per_board_scores_ptr + board_id, local_score)


# -----------------------------
# Driver
# -----------------------------


def print_board(boards: torch.Tensor, idx: int) -> None:
	row = boards[idx].tolist()
	letters = ''.join(chr(ord('a') + int(v)) for v in row)
	print(letters)


def main() -> None:
	parser = argparse.ArgumentParser()
	parser.add_argument('--words', type=str, default='enable2k.txt')
	parser.add_argument('--B', type=int, default=3_000_000)
	parser.add_argument('--device', type=str, default='cuda')
	parser.add_argument('--print-every', type=int, default=100)
	parser.add_argument('--preview', type=int, default=10)
	args = parser.parse_args()

	if triton is None:
		raise RuntimeError('Triton is not installed. Please install triton to run this script.')

	device = torch.device(args.device)
	if device.type == 'cuda' and not torch.cuda.is_available():
		raise RuntimeError('CUDA device not available')

	# build trie on CPU
	words = read_words(args.words)
	nodes = build_cpu_trie(words)
	flat = flatten_trie(nodes, words)

	is_terminal = torch.tensor(flat.is_terminal, dtype=torch.uint8, device=device)
	term_score = torch.tensor(flat.term_score, dtype=torch.int32, device=device)
	child_index = torch.tensor(flat.child_index, dtype=torch.int32, device=device)

	neighbors_cpu = compute_neighbor_matrix(board_size=4)
	neighbors = neighbors_cpu.to(device)

	B = int(args.B)
	threads = 256
	blocks = (B * 16 + threads - 1) // threads

	# main loop
	stream = torch.cuda.current_stream() if device.type == 'cuda' else None
	iter_idx = 0
	total_processed = 0
	wall_start = time.perf_counter()

	while True:
		# 1) generate random boards on device [B, 16]
		boards = torch.randint(0, ALPHABET, (B, 16), dtype=torch.int32, device=device)
		per_board_scores = torch.zeros((B,), dtype=torch.int64, device=device)

		# 2) run kernel
		if device.type == 'cuda':
			start_ev = torch.cuda.Event(enable_timing=True)
			stop_ev = torch.cuda.Event(enable_timing=True)
			start_ev.record()

		grid = (B * 16,)
		explore_kernel[grid](
			boards.view(-1),
			B,
			neighbors.view(-1),
			child_index,
			is_terminal,
			term_score,
			len(flat.is_terminal),
			per_board_scores,
		)

		if device.type == 'cuda':
			stop_ev.record()
			torch.cuda.synchronize()
			kernel_ms = start_ev.elapsed_time(stop_ev)
		else:
			# CPU timing fallback
			stream.synchronize() if stream is not None else None
			kernel_ms = 0.0

		# 3) preview printing
		if args.preview > 0 and (iter_idx % args.print_every == 0):
			preview_n = min(args.preview, B)
			boards_preview = boards[:preview_n].to('cpu')
			scores_preview = per_board_scores[:preview_n].to('cpu')
			for i in range(preview_n):
				print_board(boards_preview, i)
				print(f": {int(scores_preview[i].item())}")

		# 4) metrics
		total_processed += B
		iter_idx += 1
		wall_now = time.perf_counter()
		wall_sec = wall_now - wall_start
		kernel_bps = (B / (kernel_ms / 1000.0)) if kernel_ms > 0 else float('nan')
		rolling_bps = total_processed / wall_sec if wall_sec > 0 else 0.0

		print(
			f"batch {iter_idx}: kernel_ms={kernel_ms:.3f}, "
			f"kernel_bps={kernel_bps:.0f}, rolling_bps={rolling_bps:.0f}"
		)
		# flush to see progress
		try:
			import sys
			sys.stdout.flush()
		except Exception:
			pass


if __name__ == '__main__':
	main()
