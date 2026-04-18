from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, auto

import torch
import torch.nn.functional as F
from torch import nn
from torch_geometric.nn import GCNConv, GATConv, GINConv, GatedGraphConv

SEED = 2026


def get_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


class GNNType(Enum):
    GCN = auto()
    GGNN = auto()
    GIN = auto()
    GAT = auto()

    @staticmethod
    def from_string(s: str) -> "GNNType":
        return GNNType[s.upper()]

    def make_layer(self, in_dim: int, out_dim: int) -> nn.Module:
        if self is GNNType.GCN:
            return GCNConv(in_dim, out_dim)
        if self is GNNType.GGNN:
            return GatedGraphConv(out_channels=out_dim, num_layers=1)
        if self is GNNType.GIN:
            mlp = nn.Sequential(
                nn.Linear(in_dim, out_dim),
                nn.BatchNorm1d(out_dim),
                nn.ReLU(),
                nn.Linear(out_dim, out_dim),
                nn.BatchNorm1d(out_dim),
                nn.ReLU(),
            )
            return GINConv(mlp)
        if self is GNNType.GAT:
            num_heads = 4
            return GATConv(in_dim, out_dim // num_heads, heads=num_heads)
        raise ValueError(f"Unknown GNN type: {self}")


class StopCriterion(Enum):
    TRAIN = auto()
    TEST = auto()

    @staticmethod
    def from_string(s: str) -> "StopCriterion":
        return StopCriterion[s.upper()]


@dataclass
class ExperimentConfig:
    gnn_type: GNNType = GNNType.GCN
    depth: int = 3
    num_layers: int | None = None
    hidden_dim: int = 16
    train_fraction: float = 0.8
    max_epochs: int = 50_000
    eval_every: int = 100
    batch_size: int = 1024
    accum_grad: int = 1
    lr: float = 1e-3
    patience: int = 20
    stop: StopCriterion = StopCriterion.TRAIN
    last_layer_fa: bool = False
    layer_norm: bool = True
    activation: bool = True
    residual: bool = True
    unroll: bool = False
    save_dir: str = "checkpoints"
    loader_workers: int = 0

    def effective_num_layers(self) -> int:
        return self.num_layers if self.num_layers is not None else self.depth + 1
