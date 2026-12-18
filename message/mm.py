import os
import numpy as np
import pandas as pd
import torch

from rdkit import Chem
from ogb.utils import smiles2graph
from torch_geometric.data import Data, Dataset
from graphormer.data import register_dataset


DATA_DIR = "./data"
TARGET_COL = os.environ.get("TARGET_COL", "GAP")


class CompanyDataset(Dataset):

    def __init__(self, graphs):
        super().__init__(root=None)
        self.graphs = graphs

    def len(self):
        return len(self.graphs)

    def get(self, idx):
        return self.graphs[idx].clone()


@register_dataset("company")
def create_company_dataset():

    graphs = []
    split_indices = {}

    for split in ["train", "valid", "test"]:

        csv_path = os.path.join(DATA_DIR, f"{split}.csv")
        df = pd.read_csv(csv_path)

        # 칼럼 이름 대소문자 통일
        df.columns = df.columns.str.strip().str.upper()

        start_idx = len(graphs)

        if df.empty:
            raise ValueError(f"Empty dataset: {csv_path}")

        for i, row in df.iterrows():

            smiles = str(row["SMILES"])
            target = float(row[TARGET_COL])

            mol = Chem.MolFromSmiles(smiles)

            if mol is None:
                raise ValueError(
                    f"Invalid SMILES: {split}, row {i}"
                )

            if not np.isfinite(target):
                raise ValueError(
                    f"Invalid target: {split}, row {i}"
                )

            if len(Chem.GetMolFrags(mol)) != 1:
                raise ValueError(
                    f"Disconnected molecule: {split}, row {i}"
                )

            graph = smiles2graph(smiles)

            if not 2 <= graph["num_nodes"] <= 128:
                raise ValueError(
                    f"Unsupported molecule size: {split}, row {i}"
                )

            data = Data(
                x=torch.tensor(
                    graph["node_feat"],
                    dtype=torch.long
                ),
                edge_index=torch.tensor(
                    graph["edge_index"],
                    dtype=torch.long
                ),
                edge_attr=torch.tensor(
                    graph["edge_feat"],
                    dtype=torch.long
                ),
                y=torch.tensor(
                    [target],
                    dtype=torch.float32
                )
            )

            graphs.append(data)

        end_idx = len(graphs)

        split_indices[split] = torch.arange(
            start_idx, end_idx, dtype=torch.long
        )

        print(f"{split}: {len(df)} molecules")

    dataset = CompanyDataset(graphs)

    return {
        "dataset": dataset,
        "train_idx": split_indices["train"],
        "valid_idx": split_indices["valid"],
        "test_idx": split_indices["test"],
        "source": "pyg"
    }