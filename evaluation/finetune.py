"""Full fine-tuning on a transfer dataset."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from evaluation.datasets import build_dataset, num_classes


class CosineWithWarmup:
    """Per-iteration cosine decay with linear warmup."""

    def __init__(self, optimizer, base_lr: float, warmup_iters: int,
                 total_iters: int, min_lr: float = 0.0):
        self.optimizer = optimizer
        self.base_lr = base_lr
        self.warmup_iters = max(warmup_iters, 0)
        self.total_iters = max(total_iters, self.warmup_iters + 1)
        self.min_lr = min_lr

    def lr_at(self, iteration: int) -> float:
        if iteration < self.warmup_iters:
            return self.base_lr * (iteration + 1) / self.warmup_iters
        progress = (iteration - self.warmup_iters) / (self.total_iters - self.warmup_iters)
        progress = min(max(progress, 0.0), 1.0)
        return self.min_lr + 0.5 * (self.base_lr - self.min_lr) * (1 + math.cos(math.pi * progress))

    def step(self, iteration: int) -> float:
        lr = self.lr_at(iteration)
        for group in self.optimizer.param_groups:
            group["lr"] = lr
        return lr


class ClassifierHead(nn.Module):
    """Backbone + linear head, with the pooling mode fixed at construction."""

    def __init__(self, encoder, n_classes: int, pool: str = "cls"):
        super().__init__()
        self.encoder = encoder
        self.pool = pool
        self.norm = nn.LayerNorm(encoder.embed_dim)
        self.head = nn.Linear(encoder.embed_dim, n_classes)
        nn.init.trunc_normal_(self.head.weight, std=0.01)
        nn.init.zeros_(self.head.bias)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        pooled = self.encoder.pool(self.encoder(images), mode=self.pool)
        return self.head(self.norm(pooled))


def finetune(encoder, cfg: dict, device: torch.device) -> dict:
    dataset_name = cfg["name"]
    img_size = int(cfg.get("img_size", 224))
    epochs = int(cfg.get("epochs", 50))
    batch_size = int(cfg.get("batch_size", 128))

    loaders = {
        split: DataLoader(
            build_dataset(dataset_name, split=split, img_size=img_size),
            batch_size=batch_size, shuffle=(split == "train"),
            num_workers=int(cfg.get("num_workers", 8)), pin_memory=True,
            drop_last=(split == "train"),
        )
        for split in ("train", "val")
    }

    model = ClassifierHead(encoder, num_classes(dataset_name),
                           pool=cfg.get("pool", "cls")).to(device)
    # No weight decay on 1-D parameters (norms, biases, positional embeddings),
    # as in every standard ViT recipe.
    decay, no_decay = [], []
    for param in model.parameters():
        if param.requires_grad:
            (decay if param.ndim > 1 else no_decay).append(param)
    optimizer = torch.optim.AdamW(
        [{"params": decay, "weight_decay": float(cfg.get("weight_decay", 0.05))},
         {"params": no_decay, "weight_decay": 0.0}],
        lr=float(cfg.get("lr", 1e-4)), betas=(0.9, 0.999),
    )
    iters = len(loaders["train"])
    scheduler = CosineWithWarmup(optimizer, base_lr=float(cfg.get("lr", 1e-4)),
                                 warmup_iters=int(cfg.get("warmup_epochs", 2)) * iters,
                                 total_iters=epochs * iters)
    label_smoothing = float(cfg.get("label_smoothing", 0.1))

    best = 0.0
    for epoch in range(epochs):
        model.train()
        for step, (images, labels) in enumerate(loaders["train"]):
            images, labels = images.to(device, non_blocking=True), labels.to(device)
            scheduler.step(epoch * iters + step)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                loss = F.cross_entropy(model(images), labels, label_smoothing=label_smoothing)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

        accuracy = evaluate_classifier(model, loaders["val"], device)
        best = max(best, accuracy)
        print(f"[epoch {epoch}] {dataset_name} top1={accuracy:.4f}  best={best:.4f}", flush=True)
    return {f"{dataset_name}/finetune/top1": accuracy,
            f"{dataset_name}/finetune/best_top1": best}


@torch.no_grad()
def evaluate_classifier(model, loader: DataLoader, device: torch.device) -> float:
    model.eval()
    correct = total = 0
    for images, labels in loader:
        images, labels = images.to(device, non_blocking=True), labels.to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            logits = model(images)
        correct += (logits.argmax(-1) == labels).sum().item()
        total += labels.numel()
    return correct / max(total, 1)
