from dataclasses import dataclass
from pathlib import Path

import torch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "Data"


@dataclass(frozen=True)
class TrainConfig:
    seed: int = 1
    hidden_dim: int = 256
    num_layers: int = 3
    batch_size: int = 512
    dropout_rate: float = 0.1
    epochs: int = 300
    learning_rate: float = 0.001
    knn_k: int = 10
    num_folds: int = 5
    lambda_supervised: float = 1.0
    lambda_contrastive: float = 0.1
    temperature: float = 0.1
    negative_ratio: int = 1


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
