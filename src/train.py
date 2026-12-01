import argparse
import csv
import json
import os
import random
import math
import platform
import hashlib
import re
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    # Aim for repeatability. This can reduce training speed slightly.
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def mixup_batch(images, labels, alpha):
    """MixUp (Zhang et al., 2018): one Beta(alpha, alpha) coefficient per batch.
    Pair examples by random permutation. Reference: https://github.com/facebookresearch/mixup-cifar10
    """
    lam = float(np.random.beta(alpha, alpha))
    index = torch.randperm(images.size(0), device=images.device)
    mixed_images = lam * images + (1.0 - lam) * images[index]
    return mixed_images, labels, labels[index], lam


def train_one_epoch(net, loader, criterion, optimizer, device, max_batches=None,
                    mixup_alpha=0.0):
    net.train()  # Enable training behavior, e.g. BatchNorm updates.
    loss_sum = 0.0
    correct = 0
    total = 0

    for batch_idx, (images, labels) in enumerate(loader):
        if max_batches is not None and batch_idx >= max_batches:
            break

        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad()
        if mixup_alpha > 0:
            # MixUp: use mixed images and a weighted sum of two cross-entropy losses.
            mixed_images, labels_a, labels_b, lam = mixup_batch(images, labels, mixup_alpha)
            outputs = net(mixed_images)
            loss = lam * criterion(outputs, labels_a) + (1.0 - lam) * criterion(outputs, labels_b)
        else:
            outputs = net(images)              # Original baseline path
            loss = criterion(outputs, labels)  # Cross-entropy loss
        loss.backward()                    # Compute gradients
        optimizer.step()                   # Update parameters

        n = labels.size(0)
        loss_sum += loss.item() * n
        if mixup_alpha > 0:
            # Weighted accuracy on mixed images, NOT ordinary clean training accuracy.
            predictions = outputs.argmax(dim=1)
            correct += (lam * (predictions == labels_a).sum().item()
                        + (1.0 - lam) * (predictions == labels_b).sum().item())
        else:
            correct += (outputs.argmax(dim=1) == labels).sum().item()
        total += n

    return loss_sum / total, 100.0 * correct / total


@torch.no_grad()
def evaluate(net, loader, criterion, device, max_batches=None):
    net.eval()  # Disable training behavior; use BatchNorm running statistics.
    loss_sum = 0.0
    correct = 0
    total = 0

    for batch_idx, (images, labels) in enumerate(loader):
        if max_batches is not None and batch_idx >= max_batches:
            break

        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        outputs = net(images)
        loss = criterion(outputs, labels)

        n = labels.size(0)
        loss_sum += loss.item() * n
        correct += (outputs.argmax(dim=1) == labels).sum().item()
        total += n

    return loss_sum / total, 100.0 * correct / total


def save_checkpoint(path, state):
    """Atomically replace a checkpoint to protect the previous saved epoch."""
    temporary_path = path.with_suffix(".tmp")
    torch.save(state, temporary_path)
    os.replace(temporary_path, path)


def save_history(path, history):
    fieldnames = ["epoch", "lr", "train_loss", "train_acc", "val_loss", "val_acc"]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(history)


def save_curves(result_dir, history, mixup_alpha=0.0):
    try:
        import matplotlib
        matplotlib.use("Agg")  # Save figures without opening a GUI.
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed: CSV is saved, but figures are skipped.")
        return

    epochs = [row["epoch"] for row in history]

    plt.figure()
    plt.plot(epochs, [row["train_loss"] for row in history],
             label="Training (MixUp)" if mixup_alpha > 0 else "Training")
    plt.plot(epochs, [row["val_loss"] for row in history], label="Validation")
    plt.xlabel("Epoch")
    plt.ylabel("Cross-entropy loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig(result_dir / "loss_curve.png", dpi=160)
    plt.close()

    plt.figure()
    plt.plot(epochs, [row["train_acc"] for row in history],
             label="Training (MixUp weighted accuracy)" if mixup_alpha > 0 else "Training")
    plt.plot(epochs, [row["val_acc"] for row in history], label="Validation")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy (%)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(result_dir / "accuracy_curve.png", dpi=160)
    plt.close()


def main():
    parser = argparse.ArgumentParser(description="FYP CIFAR-10 ResNet-18 regularisation experiments")
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lr", type=float, default=0.1)
    parser.add_argument("--momentum", type=float, default=0.9)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--mixup-alpha", type=float, default=0.0)
    parser.add_argument("--validation-only", action="store_true",
                        help="Skip official test set evaluation during hyperparameter selection")
    parser.add_argument("--experiment", type=str, default="B0")
    parser.add_argument("--resume", action="store_true", help="Continue from the last completed epoch")
    parser.add_argument("--smoke-test", action="store_true", help="Only 4 training and 2 validation batches")
    args = parser.parse_args()

    # Protect the named configurations in the supervisor's experimental plan.
    if not all(math.isfinite(x) for x in (args.weight_decay, args.dropout, args.mixup_alpha)):
        parser.error("Regularisation parameters must be finite")
    if args.weight_decay < 0 or args.mixup_alpha < 0 or not 0 <= args.dropout < 1:
        parser.error("Require weight decay >= 0, MixUp alpha >= 0 and 0 <= dropout < 1")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", args.experiment):
        parser.error("Invalid experiment name")
    expected = {
        "B0": (0.0, 0.0, 0.0),
        "W1": (1e-4, 0.0, 0.0), "W2": (5e-4, 0.0, 0.0),
        "D1": (0.0, 0.2, 0.0), "D2": (0.0, 0.5, 0.0),
        "M1": (0.0, 0.0, 0.2), "M2": (0.0, 0.0, 1.0),
    }
    actual = (args.weight_decay, args.dropout, args.mixup_alpha)
    if args.experiment in expected and actual != expected[args.experiment]:
        parser.error(f"{args.experiment} requires (weight decay, dropout, MixUp alpha) = {expected[args.experiment]}")

    if args.epochs < 1:
        parser.error("--epochs must be at least 1")
    if args.resume and args.smoke_test:
        parser.error("Do not combine --resume with --smoke-test")
    total_epochs = 1 if args.smoke_test else args.epochs

    # dataset.py uses root='./data', so keep the working directory at project root.
    project_root = Path(__file__).resolve().parent.parent
    os.chdir(project_root)

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda" and not args.smoke_test:
        raise RuntimeError("CUDA GPU not found. Run official 200-epoch training on your GPU server.")
    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))
    else:
        print("Device: CPU (smoke test only)")

    # Import AFTER setting seeds: dataset.py currently contains top-level loading/debug code.
    from dataset import train_loader, val_loader, test_loader
    from models.resnet import ResNet18

    net = ResNet18(dropout=args.dropout).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(
        net.parameters(), lr=args.lr, momentum=args.momentum,
        weight_decay=args.weight_decay,
    )
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_epochs)

    name = f"{args.experiment}_seed{args.seed}"
    if args.smoke_test:
        name = f"smoke_test_{name}"
    result_dir = project_root / "results" / name
    checkpoint_dir = project_root / "checkpoints" / name
    result_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    last_path = checkpoint_dir / "last.pth"
    best_path = checkpoint_dir / "best.pth"
    history_path = result_dir / "history.csv"

    import torchvision

    config = {
        "experiment": args.experiment,
        "architecture": "ResNet18 (kuangliu/pytorch-cifar)",
        "dataset": "CIFAR-10",
        "train_size": len(train_loader.dataset),
        "val_size": len(val_loader.dataset),
        "test_size": len(test_loader.dataset),
        "batch_size": train_loader.batch_size,
        "split_seed": 42,  # Fixed by src/dataset.py
        "seed": args.seed,
        "epochs": total_epochs,
        "learning_rate": args.lr,
        "momentum": args.momentum,
        "weight_decay": args.weight_decay,
        "dropout": args.dropout,
        "dropout_location": "after_flatten_before_linear",
        "mixup_alpha": args.mixup_alpha,
        "train_acc_definition": "mixup_weighted" if args.mixup_alpha > 0 else "online_augmented",
        "optimizer": "SGD",
        "validation_only": args.validation_only,
        "augmentation": {"random_crop": 32, "padding": 4, "horizontal_flip_p": 0.5},
        "normalization_mean": [0.4914, 0.4822, 0.4465],
        "normalization_std": [0.2023, 0.1994, 0.2010],
        "scheduler": "CosineAnnealingLR",
        "smoke_test": args.smoke_test,
        "torch_version": torch.__version__,
        "torchvision_version": torchvision.__version__,
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "cuda_version": torch.version.cuda,
        "cudnn_version": torch.backends.cudnn.version(),
        "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        "cudnn_deterministic": torch.backends.cudnn.deterministic,
        "cudnn_benchmark": torch.backends.cudnn.benchmark,
        "source_sha256": {
            str(path.relative_to(project_root)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in (Path(__file__).resolve(), project_root / "src/dataset.py",
                         project_root / "src/models/resnet.py")
        },
    }

    start_epoch = 0
    best_val_acc = -1.0
    best_epoch = 0
    history = []

    if args.resume:
        if not last_path.exists():
            raise FileNotFoundError(f"No checkpoint to resume: {last_path}")
        # Only load checkpoints created by you; weights_only=False permits Python RNG state.
        state = torch.load(last_path, map_location=device, weights_only=False)
        for key in ("experiment", "seed", "epochs", "learning_rate", "momentum",
                    "weight_decay", "dropout", "mixup_alpha", "batch_size", "train_size", "val_size", "split_seed"):
            if state["config"][key] != config[key]:
                raise ValueError(f"Resume configuration mismatch: {key}")

        if "source_sha256" in state["config"] and state["config"]["source_sha256"] != config["source_sha256"]:
            raise ValueError("Resume source code mismatch")
        net.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        start_epoch = state["epoch"]
        best_val_acc = state["best_val_acc"]
        best_epoch = state["best_epoch"]
        history = state["history"]
        random.setstate(state["random_state"])
        np.random.set_state(state["numpy_state"])
        torch.set_rng_state(state["torch_rng_state"].cpu())
        if device.type == "cuda" and state["cuda_rng_state"] is not None:
            torch.cuda.set_rng_state_all([
                s.cpu() for s in state["cuda_rng_state"]
            ])
        print(f"Resuming from completed epoch {start_epoch}/{args.epochs}")
        save_history(history_path, history)
    else:
        if not args.smoke_test and (last_path.exists() or history_path.exists()):
            raise FileExistsError(
                f"Experiment {name} already has results. Use --resume or a different --experiment name."
            )
        with (result_dir / "config.json").open("w", encoding="utf-8") as f:
            json.dump(config, f, indent=2, ensure_ascii=False)

    print(f"Experiment: {name} | device: {device} | epochs: {total_epochs}")
    print(f"Train/Val/Test: {config['train_size']}/{config['val_size']}/{config['test_size']}")
    print(f"Weight decay: {args.weight_decay} | Dropout: {args.dropout} | MixUp alpha: {args.mixup_alpha}")

    max_train_batches = 4 if args.smoke_test else None
    max_val_batches = 2 if args.smoke_test else None

    for epoch in range(start_epoch, total_epochs):
        lr_now = optimizer.param_groups[0]["lr"]
        train_loss, train_acc = train_one_epoch(
            net, train_loader, criterion, optimizer, device, max_train_batches,
            mixup_alpha=args.mixup_alpha
        )
        val_loss, val_acc = evaluate(
            net, val_loader, criterion, device, max_val_batches
        )
        scheduler.step()

        row = {
            "epoch": epoch + 1,
            "lr": lr_now,
            "train_loss": train_loss,
            "train_acc": train_acc,
            "val_loss": val_loss,
            "val_acc": val_acc,
        }
        history.append(row)
        print(
            f"Epoch {epoch + 1:3d}/{total_epochs} | "
            f"lr {lr_now:.5f} | "
            f"train loss {train_loss:.4f}, acc {train_acc:.2f}% | "
            f"val loss {val_loss:.4f}, acc {val_acc:.2f}%",
            flush=True,
        )

        improved = val_acc > best_val_acc
        if improved:
            best_val_acc = val_acc
            best_epoch = epoch + 1

        state = {
            "epoch": epoch + 1,  # Number of COMPLETED epochs
            "model": net.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "best_val_acc": best_val_acc,
            "best_epoch": best_epoch,
            "history": history,
            "config": config,
            "random_state": random.getstate(),
            "numpy_state": np.random.get_state(),
            "torch_rng_state": torch.get_rng_state(),
            "cuda_rng_state": torch.cuda.get_rng_state_all() if device.type == "cuda" else None,
        }
        if improved:
            save_checkpoint(best_path, state)
        save_checkpoint(last_path, state)
        save_history(history_path, history)
        if (epoch + 1) % 10 == 0 or epoch + 1 == total_epochs:
            save_curves(result_dir, history, args.mixup_alpha)

    if args.smoke_test:
        print(f"SMOKE TEST PASSED. Results saved under {result_dir}.")
        return

    # Save validation results separately; do not use the test set to choose hyperparameters.
    with (result_dir / "final_validation.json").open("w", encoding="utf-8") as f:
        json.dump({"best_epoch": best_epoch, "best_val_acc": best_val_acc,
                   "best_val_loss": history[best_epoch - 1]["val_loss"]}, f, indent=2)
    if args.validation_only:
        print(f"Completed. Best validation: {best_val_acc:.2f}% at epoch {best_epoch}.")
        print("Official test evaluation deferred.")
        return

    # Test ONLY ONCE after training, using the checkpoint chosen by validation accuracy.
    best = torch.load(best_path, map_location=device, weights_only=False)
    net.load_state_dict(best["model"])
    test_loss, test_acc = evaluate(net, test_loader, criterion, device)
    final_metrics = {
        "best_epoch": best_epoch,
        "best_val_acc": best_val_acc,
        "test_loss": test_loss,
        "test_acc": test_acc,
    }
    with (result_dir / "final_test.json").open("w", encoding="utf-8") as f:
        json.dump(final_metrics, f, indent=2)
    print(f"Completed. Best validation: {best_val_acc:.2f}% at epoch {best_epoch}.")
    print(f"Final test accuracy: {test_acc:.2f}% | test loss: {test_loss:.4f}")
    print(f"Results: {result_dir}\nCheckpoints: {checkpoint_dir}")


if __name__ == "__main__":
    main()