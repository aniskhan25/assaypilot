from __future__ import annotations

import copy
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from assaypilot.eval import regression_metrics
from assaypilot.models import MultiTaskMLP, freeze_encoder
from assaypilot.utils import resolve_device, set_seed


TaskExample = tuple[int, str, float]


def build_task_examples(
    df: pd.DataFrame,
    task_names: list[str],
    allowed_idx: np.ndarray,
) -> list[TaskExample]:
    allowed = set(int(i) for i in allowed_idx)
    examples: list[TaskExample] = []
    for task in task_names:
        for idx in df.index[df[task].notna()].tolist():
            if int(idx) in allowed:
                examples.append((int(idx), task, float(df.loc[idx, task])))
    return examples


def standardize_column(df: pd.DataFrame, task: str, fit_idx: np.ndarray) -> None:
    y = pd.to_numeric(df.loc[fit_idx, task], errors="coerce").dropna().astype(float)
    mean = float(y.mean()) if len(y) else 0.0
    std = float(y.std()) if len(y) else 1.0
    if std == 0 or np.isnan(std):
        std = 1.0
    df[task] = (pd.to_numeric(df[task], errors="coerce") - mean) / std


def collate_examples(batch: list[TaskExample], x_array: np.ndarray) -> tuple[torch.Tensor, list[str], torch.Tensor]:
    idx = [item[0] for item in batch]
    tasks = [item[1] for item in batch]
    y = torch.tensor([item[2] for item in batch], dtype=torch.float32)
    x = torch.from_numpy(x_array[idx]).float()
    return x, tasks, y


def compute_mixed_task_loss(
    model: MultiTaskMLP,
    x: torch.Tensor,
    tasks: list[str],
    y: torch.Tensor,
) -> torch.Tensor:
    losses = []
    for task in sorted(set(tasks)):
        mask = torch.tensor([item == task for item in tasks], device=x.device, dtype=torch.bool)
        pred = model.forward_task(x[mask], task)
        losses.append(F.mse_loss(pred, y[mask]))
    return torch.stack(losses).mean()


def train_on_examples(
    model: MultiTaskMLP,
    x_array: np.ndarray,
    train_examples: list[TaskExample],
    device: torch.device,
    batch_size: int,
    epochs: int,
    lr: float,
    weight_decay: float,
    seed: int,
    val_examples: list[TaskExample] | None = None,
    patience: int | None = None,
) -> float:
    if not train_examples or epochs <= 0:
        return float("nan")

    generator = torch.Generator()
    generator.manual_seed(seed)
    loader = DataLoader(
        train_examples,
        batch_size=min(batch_size, len(train_examples)),
        shuffle=True,
        generator=generator,
        collate_fn=lambda batch: collate_examples(batch, x_array),
    )
    optimizer = torch.optim.AdamW(
        [param for param in model.parameters() if param.requires_grad],
        lr=lr,
        weight_decay=weight_decay,
    )
    best_loss = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    stale_epochs = 0

    for _ in range(epochs):
        model.train()
        train_losses = []
        for x_batch, tasks, y_batch in loader:
            x_batch = x_batch.to(device)
            y_batch = y_batch.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = compute_mixed_task_loss(model, x_batch, tasks, y_batch)
            loss.backward()
            optimizer.step()
            train_losses.append(float(loss.detach().cpu()))

        monitor_loss = float(np.mean(train_losses)) if train_losses else float("inf")
        if val_examples:
            monitor_loss = evaluate_examples_loss(model, x_array, val_examples, device, batch_size)

        if monitor_loss < best_loss:
            best_loss = monitor_loss
            best_state = copy.deepcopy(model.state_dict())
            stale_epochs = 0
        else:
            stale_epochs += 1

        if patience is not None and stale_epochs >= patience:
            break

    model.load_state_dict(best_state)
    return best_loss


@torch.no_grad()
def evaluate_examples_loss(
    model: MultiTaskMLP,
    x_array: np.ndarray,
    examples: list[TaskExample],
    device: torch.device,
    batch_size: int,
) -> float:
    if not examples:
        return float("nan")
    loader = DataLoader(
        examples,
        batch_size=min(batch_size, len(examples)),
        shuffle=False,
        collate_fn=lambda batch: collate_examples(batch, x_array),
    )
    model.eval()
    losses = []
    for x_batch, tasks, y_batch in loader:
        x_batch = x_batch.to(device)
        y_batch = y_batch.to(device)
        losses.append(float(compute_mixed_task_loss(model, x_batch, tasks, y_batch).cpu()))
    return float(np.mean(losses))


@torch.no_grad()
def predict_task(
    model: MultiTaskMLP,
    x_array: np.ndarray,
    idx: np.ndarray,
    task: str,
    device: torch.device,
    batch_size: int,
) -> np.ndarray:
    model.eval()
    preds = []
    for start in range(0, len(idx), batch_size):
        batch_idx = idx[start : start + batch_size]
        x_batch = torch.from_numpy(x_array[batch_idx]).float().to(device)
        preds.append(model.forward_task(x_batch, task).detach().cpu().numpy())
    return np.concatenate(preds)


@dataclass
class ExperimentResult:
    metrics: dict[str, float]
    pretrain_loss: float
    finetune_loss: float
    n_pretrain_examples: int


def run_one_experiment(
    x: np.ndarray,
    df: pd.DataFrame,
    target_task: str,
    pretrain_tasks: list[str],
    support_idx: np.ndarray,
    val_idx: np.ndarray,
    test_idx: np.ndarray,
    config: dict,
    seed: int,
) -> ExperimentResult:
    set_seed(seed)
    df = df.copy()
    train_cfg = config["training"]
    model_cfg = config["model"]
    device = resolve_device(train_cfg.get("device", "cpu"))

    task_names = list(dict.fromkeys(pretrain_tasks + [target_task]))
    model = MultiTaskMLP(
        n_features=x.shape[1],
        task_names=task_names,
        hidden=int(model_cfg["hidden_dim"]),
        emb=int(model_cfg["embedding_dim"]),
        dropout=float(model_cfg["dropout"]),
    ).to(device)

    train_idx = df.index[df["split"] == "train"].to_numpy(dtype=int)
    for task in pretrain_tasks:
        standardize_column(df, task, train_idx)
    standardize_column(df, target_task, support_idx)

    pretrain_examples = build_task_examples(df, pretrain_tasks, train_idx)
    pretrain_loss = train_on_examples(
        model=model,
        x_array=x,
        train_examples=pretrain_examples,
        device=device,
        batch_size=int(train_cfg["batch_size"]),
        epochs=int(train_cfg["pretrain_epochs"]) if pretrain_tasks else 0,
        lr=float(train_cfg["lr_pretrain"]),
        weight_decay=float(train_cfg["weight_decay"]),
        seed=seed,
        patience=None,
    )

    if pretrain_tasks and bool(train_cfg.get("freeze_encoder", True)):
        freeze_encoder(model)

    support_examples = build_task_examples(df, [target_task], support_idx)
    val_examples = build_task_examples(df, [target_task], val_idx)
    finetune_loss = train_on_examples(
        model=model,
        x_array=x,
        train_examples=support_examples,
        device=device,
        batch_size=int(train_cfg["batch_size"]),
        epochs=int(train_cfg["finetune_epochs"]),
        lr=float(train_cfg["lr_finetune"]),
        weight_decay=float(train_cfg["weight_decay"]),
        seed=seed + 17,
        val_examples=val_examples,
        patience=int(train_cfg["patience"]),
    )

    y_true = df.loc[test_idx, target_task].to_numpy(dtype=float)
    y_pred = predict_task(model, x, test_idx, target_task, device, int(train_cfg["batch_size"]))
    metrics = regression_metrics(y_true, y_pred)
    return ExperimentResult(
        metrics=metrics,
        pretrain_loss=pretrain_loss,
        finetune_loss=finetune_loss,
        n_pretrain_examples=len(pretrain_examples),
    )
