import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)

from lightcdc.common import PROJECT_ROOT, get_device, load_config, resolve_path, set_seed
from lightcdc.corruptions import DeterministicCorruption
from lightcdc.data import build_test_loader
from lightcdc.model import build_lightcdc
from lightcdc.transforms import build_eval_transform


def collect_predictions(model, loader, device):
    model.eval()
    labels, preds, probs = [], [], []
    with torch.inference_mode():
        for X, y in loader:
            X = X.to(device)
            logits = model(X)
            probability = torch.softmax(logits, dim=1).cpu()
            labels.extend(y.tolist())
            preds.extend(probability.argmax(dim=1).tolist())
            probs.append(probability.numpy())
    return np.asarray(labels), np.asarray(preds), np.concatenate(probs, axis=0)


def compute_metrics(labels, preds, class_names):
    n_classes = len(class_names)
    precision, recall, f1, support = precision_recall_fscore_support(
        labels, preds, labels=list(range(n_classes)), zero_division=0
    )
    per_class = {
        name: {
            "precision": float(precision[i]),
            "recall": float(recall[i]),
            "f1": float(f1[i]),
            "support": int(support[i]),
        }
        for i, name in enumerate(class_names)
    }
    return {
        "n_samples": int(len(labels)),
        "accuracy": float(accuracy_score(labels, preds)),
        "macro_f1": float(f1_score(labels, preds, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(labels, preds, average="weighted", zero_division=0)),
        "macro_precision": float(np.mean(precision)),
        "macro_recall": float(np.mean(recall)),
        "per_class": per_class,
        "confusion_matrix": confusion_matrix(labels, preds, labels=list(range(n_classes))).tolist(),
        "class_order": list(class_names),
    }


def relative_image_path(path):
    p = Path(path).resolve()
    try:
        return p.relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return p.as_posix()


def write_predictions(path, loader, labels, preds, probs, class_names):
    samples = loader.dataset.samples
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["image", "label", "prediction"] + [f"prob_{name}" for name in class_names])
        for i, (image_path, _) in enumerate(samples):
            writer.writerow(
                [relative_image_path(image_path), class_names[labels[i]], class_names[preds[i]]]
                + [f"{float(probs[i][j]):.6f}" for j in range(len(class_names))]
            )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output-dir", default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg["seed"])
    device = get_device()

    model_cfg = cfg["model"]
    model = build_lightcdc(
        num_classes=model_cfg["num_classes"],
        pretrained=False,
        freeze_backbone=model_cfg["freeze_backbone"],
        fc_hidden=model_cfg["fc_hidden"],
        dropout=model_cfg["dropout"],
    )
    state = torch.load(resolve_path(args.checkpoint), map_location=device, weights_only=True)
    model.load_state_dict(state)
    model.to(device)

    run_dir = (
        resolve_path(args.output_dir)
        if args.output_dir
        else resolve_path("runs") / cfg["run_name"]
    )
    run_dir.mkdir(parents=True, exist_ok=True)

    clean_transform = build_eval_transform(cfg)
    severity = cfg["evaluation"]["severity"]
    conditions = [("clean", None)] + [(name, name) for name in cfg["evaluation"]["corruptions"]]

    results = {"run_name": cfg["run_name"], "checkpoint": str(args.checkpoint), "severity": severity, "conditions": {}}
    rows = []

    for condition_name, corruption_name in conditions:
        if corruption_name is None:
            transform = clean_transform
        else:
            transform = build_eval_transform(cfg, DeterministicCorruption(corruption_name, severity))
        loader = build_test_loader(cfg, transform)
        class_names = loader.dataset.classes
        labels, preds, probs = collect_predictions(model, loader, device)
        metrics = compute_metrics(labels, preds, class_names)
        results["conditions"][condition_name] = metrics
        rows.append({
            "condition": condition_name,
            "n_samples": metrics["n_samples"],
            "accuracy": round(metrics["accuracy"] * 100, 2),
            "macro_f1": round(metrics["macro_f1"] * 100, 2),
            "weighted_f1": round(metrics["weighted_f1"] * 100, 2),
            "macro_precision": round(metrics["macro_precision"] * 100, 2),
            "macro_recall": round(metrics["macro_recall"] * 100, 2),
        })
        write_predictions(run_dir / f"predictions_{condition_name}.csv", loader, labels, preds, probs, class_names)
        print(
            f"{condition_name:10s} | n={metrics['n_samples']} | acc={metrics['accuracy'] * 100:.2f}% "
            f"| macro-F1={metrics['macro_f1'] * 100:.2f}% | weighted-F1={metrics['weighted_f1'] * 100:.2f}%",
            flush=True,
        )

    (run_dir / "evaluation.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    with open(run_dir / "evaluation.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved evaluation to {run_dir}", flush=True)


if __name__ == "__main__":
    main()
