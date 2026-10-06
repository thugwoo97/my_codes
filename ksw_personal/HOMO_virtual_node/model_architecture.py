"""GCN for the homogeneous haptic virtual-node graph representation."""

from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F
import torch_geometric.nn as pyg_nn
from torch_geometric.nn import SimpleConv


class HapticGCNEncoder(nn.Module):
    """Residual GCN with atomic and trainable virtual-node embeddings."""

    def __init__(
        self,
        input_dim: int = 42,
        hidden_dim: int = 128,
        num_layers: int = 6,
        bias: bool = False,
    ) -> None:
        super().__init__()
        if num_layers < 1:
            raise ValueError("num_layers must be at least 1.")

        self.node_init = pyg_nn.Linear(input_dim, hidden_dim, bias=bias)
        '''
        # 가상 노드는 따로 학습 없이 리간드와 금속 정보를 취합하는 역할로 쓰고 싶어서 0벡터 상태 그대로 
        # 다른 노드들과 동일한 node_init MLP 통과시키도록 함
        self.virtual_node_embedding = nn.Parameter(torch.empty(hidden_dim))
        '''

        self.message_passing = SimpleConv(aggr="sum", combine_root="sum")
        self.linears = nn.ModuleList(
            [pyg_nn.Linear(hidden_dim, hidden_dim, bias=bias) for _ in range(num_layers)]
        )

        self.node_init.apply(self._init_weights)
        self.linears.apply(self._init_weights)
    """
        self.reset_node_embedding_parameters()

    def reset_node_embedding_parameters(self) -> None:
        nn.init.xavier_uniform_(self.virtual_node_embedding.view(1, -1))
        with torch.no_grad():
            self.atom_embedding.weight[0].zero_()
    """

    def _init_weights(self, m):
        if isinstance(m ,(nn.Linear, pyg_nn.Linear)):
            nn.init.xavier_uniform_(m.weight)
            if m.bias is not None:
                nn.init.zeros_(m.bias)


    def forward(self, data) -> torch.Tensor:

        x, edge_index = data.x, data.edge_index
        x = self.node_init(x)

        """
        if hasattr(data, "virtual_node_mask"):
            virtual_node_mask = data.virtual_node_mask.view(-1).bool()
            x = torch.where(
                virtual_node_mask.unsqueeze(-1),
                self.virtual_node_embedding.unsqueeze(0),
                x,
            )
            """

        for linear in self.linears:
            residual = x
            x = self.message_passing(x, edge_index)
            x = F.relu(linear(x))
            x = x + residual
        return x


class HapticAllConnectedGCN(nn.Module):
    """Graph-level regressor using haptic virtual nodes."""

    def __init__(
        self,
        output_dim: int = 1,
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

