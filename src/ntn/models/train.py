"""Training loop shared by the deep models: AdamW, cross-entropy, LR on plateau, early stopping."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from ntn.models.torch_data import batch_to_device
from ntn.utils.logging import get_logger

log = get_logger("train")


@dataclass
class TrainConfig:
    """Optimiser and stopping settings (Section 7.3 of the specification)."""

    lr: float = 1e-3
    weight_decay: float = 1e-4
    max_epochs: int = 60
    patience: int = 8
    lr_patience: int = 3
    lr_factor: float = 0.5


def run_epoch(model, loader, device, criterion, optimizer=None):
    """One pass over ``loader``; trains if an optimizer is given. Returns (loss, accuracy)."""
    train = optimizer is not None
    model.train(train)
    total, correct, loss_sum = 0, 0, 0.0
    with torch.set_grad_enabled(train):
        for iq, y in loader:
            x = batch_to_device(iq, device)
            y = y.to(device)
            logits = model(x)
            loss = criterion(logits, y)
            if train:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
            loss_sum += float(loss.detach()) * len(y)
            correct += int((logits.argmax(1) == y).sum())
            total += len(y)
    return loss_sum / total, correct / total


@torch.no_grad()
def predict_logits(model, loader, device) -> np.ndarray:
    """Logits for every sample of ``loader`` (in loader order)."""
    model.eval()
    out = [model(batch_to_device(iq, device)).float().cpu() for iq, _ in loader]
    return torch.cat(out).numpy()


def fit(
    model: nn.Module,
    train_loader,
    val_loader,
    device: torch.device,
    cfg: TrainConfig,
    checkpoint: Path,
    name: str,
) -> pd.DataFrame:
    """Train with early stopping on validation loss; the best weights are saved and restored.

    Returns the per-epoch log (epoch, train/val loss and accuracy, learning rate, seconds).
    """
    model.to(device)
    criterion = nn.CrossEntropyLoss()
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt, mode="min", factor=cfg.lr_factor, patience=cfg.lr_patience
    )
    best, wait, rows = float("inf"), 0, []
    for epoch in range(1, cfg.max_epochs + 1):
        t0 = time.perf_counter()
        tr_loss, tr_acc = run_epoch(model, train_loader, device, criterion, opt)
        va_loss, va_acc = run_epoch(model, val_loader, device, criterion)
        sched.step(va_loss)
        secs = time.perf_counter() - t0
        rows.append(
            {
                "epoch": epoch,
                "train_loss": tr_loss,
                "train_acc": tr_acc,
                "val_loss": va_loss,
                "val_acc": va_acc,
                "lr": opt.param_groups[0]["lr"],
                "seconds": secs,
            }
        )
        improved = va_loss < best - 1e-4
        if improved:
            best, wait = va_loss, 0
            torch.save(model.state_dict(), checkpoint)
        else:
            wait += 1
        log.info(
            "%s epoch %2d  train %.4f/%.3f  val %.4f/%.3f  lr %.1e  %.1fs%s",
            name,
            epoch,
            tr_loss,
            tr_acc,
            va_loss,
            va_acc,
            opt.param_groups[0]["lr"],
            secs,
            "  *" if improved else "",
        )
        if wait >= cfg.patience:
            log.info("%s: early stop after epoch %d (best val loss %.4f)", name, epoch, best)
            break
    model.load_state_dict(torch.load(checkpoint, map_location=device))
    return pd.DataFrame(rows)
