from __future__ import annotations

import torch
import torch.nn as nn


class MultiTaskMLP(nn.Module):
    def __init__(
        self,
        n_features: int,
        task_names: list[str],
        hidden: int = 512,
        emb: int = 256,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.task_names = list(task_names)
        self.task_to_head = {task: f"task_{i}" for i, task in enumerate(self.task_names)}
        self.encoder = nn.Sequential(
            nn.Linear(n_features, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, emb),
            nn.ReLU(),
        )
        self.heads = nn.ModuleDict(
            {self.task_to_head[task]: nn.Linear(emb, 1) for task in self.task_names}
        )

    def forward_task(self, x: torch.Tensor, task: str) -> torch.Tensor:
        z = self.encoder(x)
        return self.heads[self.task_to_head[task]](z).squeeze(-1)


def freeze_encoder(model: MultiTaskMLP) -> None:
    for param in model.encoder.parameters():
        param.requires_grad = False
