'''
다른 각 graph에 대해 GCN을 통과시키고 이후 각 graph를 토큰 으로 삼아서 transformer를 통과시키는 모델 만들기 (pyg기반)
transformer에서 각 리간드의 순서에 영향을 받지 않도록 제작해야함. 즉 위치 정보는 따로 추가하지 않음.

'''

from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F
import torch_geometric.nn as pyg_nn
from torch_geometric.nn import SimpleConv
from torch_geometric.utils import to_dense_batch


# make_node_feature (51) + 금속 직접 연결 여부 one-hot (2)
NODE_FEATURE_DIM = 53

TOKEN_LIGAND = 0
TOKEN_METAL = 1


class FragmentGCNEncoder(nn.Module):
    """Residual GCN shared by the metal graph and every ligand graph."""

    def __init__(
        self,
        input_dim: int = NODE_FEATURE_DIM,
        hidden_dim: int = 128,
        num_layers: int = 6,
        bias: bool = False,
    ) -> None:
        super().__init__()
        if num_layers < 1:
            raise ValueError("num_layers must be at least 1.")

        self.node_init = pyg_nn.Linear(input_dim, hidden_dim, bias=bias)
        self.message_passing = SimpleConv(aggr="sum", combine_root="sum")
        self.linears = nn.ModuleList(
            [pyg_nn.Linear(hidden_dim, hidden_dim, bias=bias) for _ in range(num_layers)]
        )

        self.node_init.apply(self._init_weights)
        self.linears.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, (nn.Linear, pyg_nn.Linear)):
            nn.init.xavier_uniform_(m.weight)
            if m.bias is not None:
                nn.init.zeros_(m.bias)

    def forward(self, data) -> torch.Tensor:
        x, edge_index = data.x, data.edge_index
        x = self.node_init(x)

        for linear in self.linears:
            residual = x
            x = self.message_passing(x, edge_index)
            x = F.relu(linear(x))
            x = x + residual
        return x


class FragmentGraphTransformer(nn.Module):
    """GCN per fragment graph -> one token per graph -> Transformer -> regressor.

    위치 인코딩을 사용하지 않고, padding mask를 적용한 평균으로 토큰을 합치므로
    리간드 순서를 바꿔도 출력이 같다. 금속/리간드 구분은 순서가 아닌
    token type embedding으로만 준다.
    """

    def __init__(
        self,
        input_dim: int = NODE_FEATURE_DIM,
        output_dim: int = 2,
        hidden_dim: int = 128,
        num_gcn_layers: int = 6,
        num_transformer_layers: int = 2,
        num_heads: int = 8,
        transformer_dropout: float = 0.1,
        dropout: float = 0.5,
    ) -> None:
        super().__init__()
        if hidden_dim % num_heads != 0:
            raise ValueError("hidden_dim must be divisible by num_heads.")

        self.encoder = FragmentGCNEncoder(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            num_layers=num_gcn_layers,
        )
        self.token_type_embedding = nn.Embedding(2, hidden_dim)
        self.token_norm = nn.LayerNorm(hidden_dim)

        transformer_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=4 * hidden_dim,
            dropout=transformer_dropout,
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(
            transformer_layer, num_layers=num_transformer_layers
        )
        self.output_norm = nn.LayerNorm(hidden_dim)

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

    def fragment_tokens(self, data) -> tuple[torch.Tensor, torch.Tensor, int]:
        """Return ``(tokens, token_batch, batch_size)`` for a batched Data."""
        node_embeddings = self.encoder(data)

        batch = getattr(data, "batch", None)
        if batch is None:
            batch = torch.zeros(data.num_nodes, dtype=torch.long, device=data.x.device)

        num_fragments = data.num_fragments.view(-1)
        batch_size = num_fragments.size(0)
        fragment_offsets = torch.cumsum(num_fragments, dim=0) - num_fragments
        node_to_token = fragment_offsets[batch] + data.fragment_id
        num_tokens = int(num_fragments.sum())

        tokens = pyg_nn.global_add_pool(node_embeddings, node_to_token, size=num_tokens)
        token_types = data.fragment_is_metal.view(-1).long()
        tokens = tokens + self.token_type_embedding(token_types)

        token_batch = torch.repeat_interleave(
            torch.arange(batch_size, device=tokens.device), num_fragments
        )
        return tokens, token_batch, batch_size

    def forward(self, data) -> torch.Tensor:
        tokens, token_batch, batch_size = self.fragment_tokens(data)
        tokens = self.token_norm(tokens)

        # [num_tokens, H] -> [B, max_tokens, H], mask: 실제 토큰 True / padding False
        dense_tokens, token_mask = to_dense_batch(
            tokens, token_batch, batch_size=batch_size
        )
        encoded = self.transformer(dense_tokens, src_key_padding_mask=~token_mask)
        encoded = self.output_norm(encoded)

        mask = token_mask.unsqueeze(-1).to(encoded.dtype)
        complex_embedding = (encoded * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)
        return self.predictor(self.graph_mlp(complex_embedding))