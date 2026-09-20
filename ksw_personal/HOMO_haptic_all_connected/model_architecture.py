"""GCN for the homogeneous all-connected haptic graph representation."""

from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F
import torch_geometric.nn as pyg_nn
from torch_geometric.nn import SimpleConv


class HapticGCNEncoder(nn.Module):
    """Six-layer residual GCN using atomic number as its only node input."""

    def __init__(
        self,
        hidden_dim: int = 128,
        num_layers: int = 6,
        max_atomic_number: int = 118,
        bias: bool = False,
    ) -> None:
        super().__init__()
        if num_layers < 1:
            raise ValueError("num_layers must be at least 1.")

        # z=0 is reserved for padding/unknown. Actual '*' atoms are removed by
        # make_graph.py and therefore never reach this embedding.
        self.atom_embedding = nn.Embedding(
            max_atomic_number + 1, hidden_dim, padding_idx=0
        )
        self.message_passing = SimpleConv(aggr="sum", combine_root="sum")
        self.linears = nn.ModuleList(
            [pyg_nn.Linear(hidden_dim, hidden_dim, bias=bias) for _ in range(num_layers)]
        )
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.xavier_uniform_(self.atom_embedding.weight)
        with torch.no_grad():
            self.atom_embedding.weight[0].zero_()
        for layer in self.linears:
            nn.init.xavier_uniform_(layer.weight)
            if layer.bias is not None:
                nn.init.zeros_(layer.bias)

    def forward(self, data) -> torch.Tensor:
        if hasattr(data, "z"):
            atomic_numbers = data.z.view(-1).long()
        else:
            atomic_numbers = data.x.view(-1).long()

        if atomic_numbers.numel() and (
            atomic_numbers.min() < 0
            or atomic_numbers.max() >= self.atom_embedding.num_embeddings
        ):
            raise ValueError("An atomic number is outside the embedding range.")

        x = self.atom_embedding(atomic_numbers)
        for linear in self.linears:
            residual = x
            x = self.message_passing(x, data.edge_index)
            x = F.relu(linear(x))
            x = x + residual
        return x


class HapticAllConnectedGCN(nn.Module):
    """Graph-level regressor for HOMO/LUMO or configurable target count."""

    def __init__(
        self,
        output_dim: int = 2,
        hidden_dim: int = 128,
        num_layers: int = 6,
        dropout: float = 0.5,
    ) -> None:
        super().__init__()
        self.encoder = HapticGCNEncoder(
            hidden_dim=hidden_dim,
            num_layers=num_layers,
        )
        self.graph_mlp = nn.Sequential(
            pyg_nn.Linear(hidden_dim, 1024),
            nn.LeakyReLU(0.1),
            nn.BatchNorm1d(1024),
            pyg_nn.Linear(1024, 512),
            nn.LeakyReLU(0.1),
            nn.BatchNorm1d(512),
        )
        self.predictor = nn.Sequential(
            pyg_nn.Linear(512, 512),
            nn.LeakyReLU(0.1),
            nn.BatchNorm1d(512),
            pyg_nn.Linear(512, 256),
            nn.LeakyReLU(0.1),
            nn.BatchNorm1d(256),
            pyg_nn.Linear(256, 128),
            nn.LeakyReLU(0.1),
            nn.BatchNorm1d(128),
            nn.Dropout(dropout),
            pyg_nn.Linear(128, output_dim),
        )
        self.graph_mlp.apply(self._init_linear)
        self.predictor.apply(self._init_linear)

    @staticmethod
    def _init_linear(module: nn.Module) -> None:
        if isinstance(module, (nn.Linear, pyg_nn.Linear)):
            nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)

    def forward(self, data) -> torch.Tensor:
        node_embeddings = self.encoder(data)
        graph_embedding = pyg_nn.global_add_pool(node_embeddings, data.batch)
        return self.predictor(self.graph_mlp(graph_embedding))

