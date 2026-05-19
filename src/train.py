"""
train.py — Training loop for Hybrid ViT-DINO + CORAL

Features:
- Staged training: frozen backbone → partial unfreeze → full fine-tune
- Early stopping on validation macro-F1
- Learning rate scheduling with cosine annealing
- Checkpoint saving (best and last)
"""

import os
import torch
import torch.optim as optim
from sklearn.metrics import f1_score, accuracy_score

from src.models import ViT_DINO_CORAL, coral_predict
from src.losses import coral_loss
from src.dataset import build_dataloaders


def train_one_epoch(model, loader, optimizer, device):
    model.train()
    total_loss, n = 0.0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        loss = coral_loss(logits, y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * x.size(0)
        n += x.size(0)
    return total_loss / n


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    total_loss, n = 0.0, 0
    ys, ps = [], []
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        loss = coral_loss(logits, y)
        total_loss += loss.item() * x.size(0)
        n += x.size(0)
        ys.append(y.cpu())
        ps.append(coral_predict(logits).cpu())
    y_true = torch.cat(ys).numpy()
    y_pred = torch.cat(ps).numpy()
    return (
        total_loss / n,
        accuracy_score(y_true, y_pred),
        f1_score(y_true, y_pred, average="macro", zero_division=0),
    )


def train(
    data_root: str,
    output_dir: str = "./checkpoints",
    epochs: int = 50,
    batch_size: int = 32,
    lr: float = 1e-4,
    patience: int = 8,
    unfreeze_after: int = 10,
    num_workers: int = 2,
    seed: int = 42,
):
    """
    Full training pipeline.

    Stage 1 (epochs 1..unfreeze_after): frozen backbone, only CORAL head trained.
    Stage 2 (remaining epochs): last 4 transformer blocks + head fine-tuned.

    Args:
        data_root:     Path to CRC-HGD-v1 dataset.
        output_dir:    Directory to save checkpoints.
        epochs:        Total training epochs.
        batch_size:    Training batch size.
        lr:            Initial learning rate.
        patience:      Early stopping patience (macro-F1 on val).
        unfreeze_after: Epoch at which last-N blocks are unfrozen.
        num_workers:   DataLoader workers.
        seed:          Random seed.
    """
    os.makedirs(output_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    loaders, _ = build_dataloaders(data_root, batch_size, num_workers, seed)
    model = ViT_DINO_CORAL(num_classes=3, pretrained=True, freeze_backbone=True).to(device)

    optimizer = optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()), lr=lr, weight_decay=1e-4
    )
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_f1, bad_epochs = -1.0, 0
    history = {"train_loss": [], "val_loss": [], "val_acc": [], "val_f1": []}

    for epoch in range(1, epochs + 1):
        # Stage 2: unfreeze last 4 blocks
        if epoch == unfreeze_after + 1:
            print(f"\n[Epoch {epoch}] Unfreezing last 4 transformer blocks...")
            model.unfreeze_last_n_blocks(n=4)
            optimizer = optim.AdamW(
                filter(lambda p: p.requires_grad, model.parameters()),
                lr=lr / 10,
                weight_decay=1e-4,
            )
            scheduler = optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=epochs - epoch
            )

        train_loss = train_one_epoch(model, loaders["train"], optimizer, device)
        val_loss, val_acc, val_f1 = evaluate(model, loaders["val"], device)
        scheduler.step()

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)
        history["val_f1"].append(val_f1)

        print(
            f"Epoch {epoch:03d} | "
            f"train_loss={train_loss:.4f} | "
            f"val_loss={val_loss:.4f} | "
            f"val_acc={val_acc:.4f} | "
            f"val_macro_f1={val_f1:.4f}"
        )

        if val_f1 > best_f1:
            best_f1 = val_f1
            bad_epochs = 0
            torch.save(model.state_dict(), os.path.join(output_dir, "best_model.pth"))
            print(f"  ✔ Saved best model (val_macro_f1={best_f1:.4f})")
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                print(f"\nEarly stopping at epoch {epoch} (no improvement for {patience} epochs).")
                break

    print(f"\nTraining complete. Best val macro-F1: {best_f1:.4f}")
    return history


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Train ViT-DINO + CORAL for CRC Grading")
    parser.add_argument("--data_root", type=str, required=True)
    parser.add_argument("--output_dir", type=str, default="./checkpoints")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=8)
    args = parser.parse_args()

    train(
        data_root=args.data_root,
        output_dir=args.output_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        patience=args.patience,
    )
