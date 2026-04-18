import torch
from typing import List
from torch.nn import ModuleList, Dropout, ReLU
from torch_geometric.nn import GCNConv
from torch_geometric.data import Data, InMemoryDataset


class GCN_FA(torch.nn.Module):
    def __init__(
        self, dataset: InMemoryDataset, hidden: List[int] = [64], dropout: float = 0.5
    ):
        super(GCN_FA, self).__init__()

        num_features = [dataset._data.x.shape[1]] + hidden + [dataset.num_classes]
        layers = []
        for in_features, out_features in zip(num_features[:-1], num_features[1:]):
            layers.append(GCNConv(in_features, out_features))

        self.layers = ModuleList(layers)

        self.reg_params = list(layers[0].parameters())
        self.non_reg_params = list([p for l in layers[1:] for p in l.parameters()])

        self.dropout = Dropout(p=dropout)
        self.act_fn = ReLU()

    def reset_parameters(self):
        for layer in self.layers:
            layer.reset_parameters()

    def _make_full_edge_index(self, num_nodes: int, device: torch.device) -> torch.Tensor:
        """Build edge_index for a complete graph on num_nodes nodes."""
        row = torch.arange(num_nodes, device=device).repeat_interleave(num_nodes)
        col = torch.arange(num_nodes, device=device).repeat(num_nodes)
        return torch.stack([row, col], dim=0)

    def forward(self, data: Data):
        x, edge_index, edge_attr = data.x, data.edge_index, data.edge_attr

        for i, layer in enumerate(self.layers):
            if i != len(self.layers) - 1:
                x = layer(x, edge_index, edge_weight=edge_attr)
                x = self.act_fn(x)
                x = self.dropout(x)
            else:
                # FA layer: run GCNConv on a fully-connected graph
                full_edge_index = self._make_full_edge_index(x.size(0), x.device)
                x = layer(x, full_edge_index)

        return torch.nn.functional.log_softmax(x, dim=1)
