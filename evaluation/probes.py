"""Linear probe and k-NN on frozen features."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from evaluation.datasets import build_dataset, num_classes


@torch.no_grad()
def extract_features(encoder, loader: DataLoader, device: torch.device,
                     pool: str = "cls", amp_dtype=torch.bfloat16):
    """Frozen features of a whole split, without masking. Returns (features, labels) on CPU."""
    encoder.eval()
    features, labels = [], []
    for batch in loader:
        images, target = batch[0].to(device, non_blocking=True), batch[1]
        with torch.autocast("cuda", dtype=amp_dtype, enabled=amp_dtype is not None
                            and device.type == "cuda"):
            encoded = encoder(images)
            pooled = encoder.pool(encoded, mode=pool)
        features.append(pooled.float().cpu())
        labels.append(torch.as_tensor(target).cpu())
    return torch.cat(features), torch.cat(labels)


# --------------------------------------------------------------------------- #
# Probes
# --------------------------------------------------------------------------- #

def linear_probe(train_features: torch.Tensor, train_labels: torch.Tensor,
                 val_features: torch.Tensor, val_labels: torch.Tensor,
                 n_classes: int, epochs: int = 100, lr: float = 1e-3,
                 weight_decay: float = 0.0, batch_size: int = 1024,
                 device: torch.device | None = None, probe_seed: int = 0) -> dict:
    """Linear classifier on frozen, pre-extracted features.

    Features are standardised with the TRAINING split's statistics only. `probe_seed` reseeds just
    before the classifier is built, so its initialisation and batch order are fixed.
    """
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(probe_seed)
    torch.cuda.manual_seed_all(probe_seed)
    mean, std = train_features.mean(0, keepdim=True), train_features.std(0, keepdim=True)
    std = std.clamp_min(1e-6)
    train_x = ((train_features - mean) / std).to(device)
    val_x = ((val_features - mean) / std).to(device)
    train_y, val_y = train_labels.to(device), val_labels.to(device)

    classifier = torch.nn.Linear(train_x.shape[1], n_classes).to(device)
    optimizer = torch.optim.AdamW(classifier.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best = 0.0
    for _ in range(epochs):
        classifier.train()
        perm = torch.randperm(train_x.shape[0], device=device)
        for start in range(0, perm.numel(), batch_size):
            idx = perm[start:start + batch_size]
            loss = F.cross_entropy(classifier(train_x[idx]), train_y[idx])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        scheduler.step()
        classifier.eval()
        with torch.no_grad():
            accuracy = (classifier(val_x).argmax(-1) == val_y).float().mean().item()
        best = max(best, accuracy)
    return {"linear_probe/top1": accuracy, "linear_probe/best_top1": best}


@torch.no_grad()
def knn_classify(train_features: torch.Tensor, train_labels: torch.Tensor,
                 val_features: torch.Tensor, val_labels: torch.Tensor,
                 n_classes: int, k: int = 20, temperature: float = 0.07,
                 device: torch.device | None = None, chunk: int = 512) -> dict:
    """Cosine-similarity weighted kNN, following the DINO evaluation protocol.

    Computed in chunks over the query split to bound memory.
    """
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_x = F.normalize(train_features.to(device), dim=-1)
    train_y = train_labels.to(device)
    val_x = F.normalize(val_features.to(device), dim=-1)
    val_y = val_labels.to(device)
    k = min(k, train_x.shape[0])

    correct = 0
    for start in range(0, val_x.shape[0], chunk):
        block = val_x[start:start + chunk]
        similarity = block @ train_x.T
        top_sim, top_idx = similarity.topk(k, dim=-1)
        weights = (top_sim / temperature).exp()
        neighbor_labels = train_y[top_idx]
        votes = torch.zeros(block.shape[0], n_classes, device=device)
        votes.scatter_add_(1, neighbor_labels, weights)
        correct += (votes.argmax(-1) == val_y[start:start + chunk]).sum().item()
    return {f"knn{k}/top1": correct / val_x.shape[0]}


def build_loaders(cfg: dict) -> dict:
    img_size = int(cfg.get("img_size", 224))
    batch_size = int(cfg.get("batch_size", 256))
    workers = int(cfg.get("num_workers", 8))
    loaders = {}
    for split in ("train", "val"):
        dataset = build_dataset(cfg["name"], split=split, img_size=img_size)
        loaders[split] = DataLoader(dataset, batch_size=batch_size, shuffle=False,
                                    num_workers=workers, pin_memory=True)
    return loaders


def evaluate_dataset(encoder, cfg: dict, device: torch.device) -> dict:
    """Linear probe and k-NN on one dataset, from the same frozen features."""
    dataset_name = cfg["name"]
    loaders = build_loaders(cfg)
    train_features, train_labels = extract_features(encoder, loaders["train"], device,
                                                    pool=cfg.get("pool", "cls"))
    val_features, val_labels = extract_features(encoder, loaders["val"], device,
                                                pool=cfg.get("pool", "cls"))
    result = linear_probe(train_features, train_labels, val_features, val_labels,
                          n_classes=num_classes(dataset_name),
                          epochs=int(cfg.get("probe_epochs", 100)), device=device,
                          probe_seed=int(cfg.get("probe_seed", 0)))
    result.update(knn_classify(train_features, train_labels, val_features, val_labels,
                               n_classes=num_classes(dataset_name),
                               k=int(cfg.get("knn_k", 20)), device=device))
    return {f"{dataset_name}/{k}": v for k, v in result.items()}
