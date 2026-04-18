# Creates binary and chain tree datasets for the neigbors matching problem.

from __future__ import annotations

import itertools
import math
import random

import numpy as np
import torch
from torch import Tensor
from torch_geometric.data import Data
from torch_geometric.utils import add_remaining_self_loops


class _BaseTreeDataset:

    depth: int
    num_nodes: int
    edges: list[list[int]]
    leaf_indices: list[int]
    _leaf_map: dict[int, int]

    def _build_tree(self) -> tuple[int, list[list[int]], list[int]]:
        raise NotImplementedError

    def _edge_index(self) -> Tensor:
        ei = torch.tensor(self.edges, dtype=torch.long).t().contiguous()
        ei, _ = add_remaining_self_loops(ei)
        return ei

    def generate_data(self, train_fraction: float) -> tuple[list[Data], list[Data], int, int]:
        num_leaves = len(self.leaf_indices)

        # Number of examples in each dataset depedning on depth of tree.
        target_sizes = {
            2: 96,
            3: 2000,
            4: 4000,
            5: 8000,
            6: 8000
        }

        total_samples_needed = target_sizes.get(self.depth, 32000)
        num_perms_needed = total_samples_needed // num_leaves

        if self.depth > 3:
            permutations = [
                np.random.permutation(range(1, num_leaves + 1))
                for _ in range(num_perms_needed)
            ]
        else:
            all_possible = list(itertools.permutations(range(1, num_leaves + 1)))
            permutations = random.sample(all_possible, min(num_perms_needed, len(all_possible)))

        combinations = itertools.chain.from_iterable(
            zip(range(1, num_leaves + 1), itertools.repeat(perm))
            for perm in permutations
        )

        edge_index = self._edge_index()
        root_mask = torch.zeros(self.num_nodes, dtype=torch.bool)
        root_mask[0] = True

        leaf_map = self._leaf_map
        node_is_leaf = [False] * self.num_nodes
        node_leaf_num = [0] * self.num_nodes
        for i in range(1, self.num_nodes):
            if i in leaf_map:
                node_is_leaf[i] = True
                node_leaf_num[i] = leaf_map[i]

        data_list: list[Data] = []
        for selected_key, values in combinations:
            nodes = torch.zeros(self.num_nodes, 2, dtype=torch.long)
            nodes[0, 0] = selected_key
            for i in range(1, self.num_nodes):
                if node_is_leaf[i]:
                    ln = node_leaf_num[i]
                    nodes[i, 0] = ln + 1
                    nodes[i, 1] = values[ln]

            y = int(values[selected_key - 1])
            data_list.append(Data(x=nodes, edge_index=edge_index, root_mask=root_mask, y=y))

        in_dim = num_leaves
        out_dim = num_leaves
        return data_list, [], in_dim, out_dim


class TreeDataset(_BaseTreeDataset):

    def __init__(self, depth: int):
        self.depth = depth
        self.num_nodes, self.edges, self.leaf_indices = self._build_tree()
        self._leaf_map: dict[int, int] = {
            idx: num for num, idx in enumerate(self.leaf_indices)
        }

    def _build_tree(self) -> tuple[int, list[list[int]], list[int]]:
        max_node = 2 ** (self.depth + 1) - 2
        edges: list[list[int]] = []
        leaves: list[int] = []
        stack = [(0, max_node)]
        while stack:
            cur, mx = stack.pop()
            if cur == mx:
                leaves.append(cur)
                continue
            left = cur + 1
            right = cur + 1 + (mx - cur) // 2
            edges.append([left, cur])
            edges.append([right, cur])
            stack.append((right, mx))
            stack.append((left, right - 1))
        return max_node + 1, edges, leaves


class ChainTreeDataset(_BaseTreeDataset):

    def __init__(self, depth: int):
        self.depth = depth
        self.num_nodes, self.edges, self.leaf_indices = self._build_tree()
        self._leaf_map: dict[int, int] = {
            idx: num for num, idx in enumerate(self.leaf_indices)
        }

    def _build_tree(self) -> tuple[int, list[list[int]], list[int]]:
        num_leaves = 4
        edges: list[list[int]] = []

        for i in range(self.depth - 1):
            edges.append([i + 1, i])

        # All leaves are on last chain node
        last_chain_node = self.depth - 1
        leaves: list[int] = []
        for j in range(num_leaves):
            leaf_node = self.depth + j
            edges.append([leaf_node, last_chain_node])
            leaves.append(leaf_node)

        total_nodes = self.depth + num_leaves
        return total_nodes, edges, leaves
