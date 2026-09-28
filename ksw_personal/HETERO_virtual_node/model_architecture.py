"""Relation-aware GCN for the haptic virtual-node graph representation."""

from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F
import torch_geometric.nn as pyg_nn
from torch_geometric.nn import SimpleConv


EDGE_COVALENT = 0
EDGE_COORDINATION = 1
EDGE_HAPTIC = 2


class HapticGCNEncoder(nn.Module):
    """Virtual-node GCN with separate transformations for three edge types."""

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

        self.atom_embedding = nn.Embedding(
            max_atomic_number + 1, hidden_dim, padding_idx=0
        )
        self.virtual_node_embedding = nn.Parameter(
            torch.empty(hidden_dim)
        )

        # Root 정보는 한 번만 더하고, 각 edge type의 message는 서로 다른
        # Linear layer를 통과시킨다.
        self.covalent_message_passing = SimpleConv(aggr="sum")
        self.coordination_message_passing = SimpleConv(aggr="sum")
        self.haptic_message_passing = SimpleConv(aggr="sum")
        self.root_linears = nn.ModuleList(
            [pyg_nn.Linear(hidden_dim, hidden_dim, bias=bias) for _ in range(num_layers)]
        )
        self.covalent_linears = nn.ModuleList(
            [pyg_nn.Linear(hidden_dim, hidden_dim, bias=bias) for _ in range(num_layers)]
        )
        self.coordination_linears = nn.ModuleList(
            [pyg_nn.Linear(hidden_dim, hidden_dim, bias=bias) for _ in range(num_layers)]
        )
        self.haptic_linears = nn.ModuleList(
            [pyg_nn.Linear(hidden_dim, hidden_dim, bias=bias) for _ in range(num_layers)]
        )

        self.root_linears.apply(self._init_weights)
        self.covalent_linears.apply(self._init_weights)
        self.coordination_linears.apply(self._init_weights)
        self.haptic_linears.apply(self._init_weights)
        self.reset_node_embedding_parameters()

    def reset_node_embedding_parameters(self) -> None:
        nn.init.xavier_uniform_(self.atom_embedding.weight)
        nn.init.xavier_uniform_(
            self.virtual_node_embedding.view(1, -1)
        )
        with torch.no_grad():
            self.atom_embedding.weight[0].zero_()


    def _init_weights(self, m):
        if isinstance(m ,(nn.Linear, pyg_nn.Linear)):
            nn.init.xavier_uniform_(m.weight)
            if m.bias is not None:
                nn.init.zeros_(m.bias)


    def forward(self, data) -> torch.Tensor:

        atomic_numbers = data.z.view(-1).long()

        if atomic_numbers.numel() and (
            atomic_numbers.min() < 0
            or atomic_numbers.max() >= self.atom_embedding.num_embeddings
        ):
            raise ValueError("An atomic number is outside the embedding range.")

        x = self.atom_embedding(atomic_numbers)
        if hasattr(data, "virtual_node_mask"):
            virtual_node_mask = data.virtual_node_mask.view(-1).bool()
            x = torch.where(
                virtual_node_mask.unsqueeze(-1),
                self.virtual_node_embedding.unsqueeze(0),
                x,
            )

        covalent_mask = data.edge_type == EDGE_COVALENT
        coordination_mask = data.edge_type == EDGE_COORDINATION
        haptic_mask = data.edge_type == EDGE_HAPTIC
        covalent_edge_index = data.edge_index[:, covalent_mask]
        coordination_edge_index = data.edge_index[:, coordination_mask]
        haptic_edge_index = data.edge_index[:, haptic_mask]

        for root_linear, covalent_linear, coordination_linear, haptic_linear in zip(
            self.root_linears,
            self.covalent_linears,
            self.coordination_linears,
            self.haptic_linears,
        ):
            residual = x
            covalent_message = self.covalent_message_passing(
                x, covalent_edge_index
            )
            coordination_message = self.coordination_message_passing(
                x, coordination_edge_index
            )
            haptic_message = self.haptic_message_passing(
                x, haptic_edge_index
            )
            x = (
                root_linear(x)
                + covalent_linear(covalent_message)
                + coordination_linear(coordination_message)
                + haptic_linear(haptic_message)
            )
            x = F.relu(x)
            x = x + residual
        return x


class HapticAllConnectedGCN(nn.Module):
    """Graph regressor using virtual nodes and relation-specific messages."""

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

