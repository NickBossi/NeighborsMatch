# GNN class

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn, Tensor
from torch_geometric.data import Data

from src.config import GNNType


class GNNModel(nn.Module):

    def __init__(
        self,
        gnn_type: GNNType,
        num_layers: int,
        input_dim: int,
        hidden_dim: int,
        output_dim: int,
        last_layer_fa: bool = False,
        unroll: bool = False,
        layer_norm: bool = True,
        activation: bool = True,
        residual: bool = True,
    ):
        super().__init__()
        self.num_layers = num_layers
        self.last_layer_fa = last_layer_fa
        self.unroll = unroll
        self.use_layer_norm = layer_norm
        self.use_activation = activation
        self.use_residual = residual

        self.key_embed = nn.Embedding(input_dim + 1, hidden_dim)
        self.val_embed = nn.Embedding(input_dim + 1, hidden_dim)

        # GNN layers
        if unroll:
            self.convs = nn.ModuleList([gnn_type.make_layer(hidden_dim, hidden_dim)])
        else:
            self.convs = nn.ModuleList(
                [gnn_type.make_layer(hidden_dim, hidden_dim) for _ in range(num_layers)]
            )

        # Layer norms
        if layer_norm:
            self.norms = nn.ModuleList(
                [nn.LayerNorm(hidden_dim) for _ in range(num_layers)]
            )
        else:
            self.norms = nn.ModuleList()

        # Output projection
        self.out_proj = nn.Linear(hidden_dim, output_dim + 1, bias=False)

    def forward(self, data: Data) -> Tensor:
        x, edge_index, roots = data.x, data.edge_index, data.root_mask

        x = self.key_embed(x[:, 0]) + self.val_embed(x[:, 1])

        for i in range(self.num_layers):
            conv = self.convs[0] if self.unroll else self.convs[i]

            if self.last_layer_fa and i == self.num_layers - 1:
                root_indices = torch.nonzero(roots, as_tuple=False).squeeze(-1)
                target_roots = root_indices.index_select(0, data.batch)
                source_nodes = torch.arange(data.num_nodes, device=x.device)
                edges = torch.stack([source_nodes, target_roots], dim=0)
            else:
                edges = edge_index

            h = conv(x, edges)
            if self.use_activation:
                h = F.relu(h)
            x = x + h if self.use_residual else h
            if self.use_layer_norm:
                x = self.norms[i](x)

        return self.out_proj(x[roots])
