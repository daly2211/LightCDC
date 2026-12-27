import argparse
import json
from timeit import default_timer as timer

import torch
import torch.nn as nn

from lightcdc.common import get_device, load_config, resolve_path, set_seed
from lightcdc.data import build_train_val_loaders
from lightcdc.model import build_lightcdc
from lightcdc.transforms import build_eval_transform, build_train_transform


def train_step(model, dataloader, loss_fn, optimizer, device):
    model.train()
    train_loss, train_acc = 0.0, 0.0
    for X, y in dataloader:
        X, y = X.to(device), y.to(device)
        y_pred = model(X)
        loss = loss_fn(y_pred, y)
        train_loss += loss.item()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        y_pred_class = torch.argmax(torch.softmax(y_pred, dim=1), dim=1)
        train_acc += (y_pred_class == y).sum().item() / len(y_pred)
    return train_loss / len(dataloader), train_acc / len(dataloader)


def val_step(model, dataloader, loss_fn, device):
    model.eval()
    val_loss, val_acc = 0.0, 0.0
    with torch.inference_mode():
        for X, y in dataloader:
            X, y = X.to(device), y.to(device)
            logits = model(X)
            loss = loss_fn(logits, y)
            val_loss += loss.item()
            preds = logits.argmax(dim=1)
            val_acc += (preds == y).sum().item() / len(preds)
    return val_loss / len(dataloader), val_acc / len(dataloader)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--output-root", default="runs")
    args = parser.parse_args()

    cfg = load_config(args.config)
    run_name = args.run_name or cfg["run_name"]
    run_dir = resolve_path(args.output_root) / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    (run_dir / "config_used.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    log_file = open(run_dir / "train.log", "w", encoding="utf-8")

    def log(message):
        print(message, flush=True)
        log_file.write(message + "\n")
        log_file.flush()

    set_seed(cfg["seed"])
    device = get_device()

    model_cfg = cfg["model"]
    pretrained = model_cfg["pretrained"] is not None
    model = build_lightcdc(
        num_classes=model_cfg["num_classes"],
        pretrained=pretrained,
        freeze_backbone=model_cfg["freeze_backbone"],
        fc_hidden=model_cfg["fc_hidden"],
        dropout=model_cfg["dropout"],
    ).to(device)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    log(f"Device: {device} | Total params: {total_params:,} | Trainable params: {trainable_params:,}")
    log(f"Augmentation policy: {cfg['augmentation']['policy']}")

    full, train_loader, val_loader = build_train_val_loaders(
        cfg,
        build_train_transform(cfg),
        build_eval_transform(cfg),
    )
    log(f"Train images: {len(train_loader.dataset)} | Val images: {len(val_loader.dataset)} | Classes: {full.class_to_idx}")

    loss_fn = nn.CrossEntropyLoss()
    train_cfg = cfg["train"]
    optimizer = torch.optim.Adam(
        [p for p in model.parameters() if p.requires_grad],
        lr=train_cfg["lr"],
        weight_decay=train_cfg["weight_decay"],
    )

    epochs = train_cfg["epochs"]
    patience = train_cfg["early_stopping"]["patience"]
    min_delta = train_cfg["early_stopping"]["min_delta"]

    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    best_val_loss = float("inf")
    best_epoch = 0
    early_stopping_counter = 0

    start = timer()
    for epoch in range(epochs):
        train_loss, train_acc = train_step(model, train_loader, loss_fn, optimizer, device)
        val_loss, val_acc = val_step(model, val_loader, loss_fn, device)

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        improved = val_loss <= best_val_loss - min_delta
        if improved:
            best_val_loss = val_loss
            best_epoch = epoch + 1
            early_stopping_counter = 0
            torch.save(model.state_dict(), run_dir / "best_model.pth")
        else:
            early_stopping_counter += 1

        log(
            f"Epoch {epoch + 1:03d}/{epochs} | train_loss {train_loss:.4f} | train_acc {train_acc * 100:.2f}% "
            f"| val_loss {val_loss:.4f} | val_acc {val_acc * 100:.2f}% | ES counter {early_stopping_counter}"
            + (" | saved best" if improved else "")
        )

        if early_stopping_counter > patience:
            log(f"Early stopping triggered after epoch {epoch + 1}")
            break

    elapsed = timer() - start
    summary = {
        "run_name": run_name,
        "config": json.dumps(cfg),
        "device": str(device),
        "total_params": total_params,
        "trainable_params": trainable_params,
        "epochs_run": len(history["train_loss"]),
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        "total_seconds": elapsed,
        "history": history,
    }
    (run_dir / "history.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    log(f"Training finished in {elapsed:.1f}s | best epoch {best_epoch} | best val loss {best_val_loss:.4f}")
    log_file.close()


if __name__ == "__main__":
    main()
