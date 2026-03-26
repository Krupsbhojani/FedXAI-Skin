"""Local training baseline for federated learning comparison.

Trains one EfficientNet-B0 per hospital client on its local data only,
establishing the performance ceiling achievable without federation.
Also trains a centralized model as the theoretical upper bound.
"""

import argparse
import json
import logging
import pathlib
import random
import time
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import yaml
from torch.utils.data import ConcatDataset, DataLoader

from data.partition import get_client_datasets, get_val_dataset
from models.efficientnet import build_model

logger = logging.getLogger(__name__)


def _configure_logging(level: str) -> None:
    """Configure root logging.

    Args:
        level: Logging level string.
    """
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s | %(name)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def _set_seeds(seed: int) -> None:
    """Set all random seeds for reproducibility.

    Args:
        seed: Integer seed value.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _resolve_device(config: dict) -> torch.device:
    """Resolve compute device from config.

    Args:
        config: Configuration dict.

    Returns:
        torch.device instance.
    """
    if config["device"] == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(config["device"])


def train_one_client(
    client_id: int,
    train_dataset: torch.utils.data.Dataset,
    val_dataset: torch.utils.data.Dataset,
    config: dict,
    device: torch.device,
    num_epochs: int,
) -> Dict:
    """Train a fresh EfficientNet-B0 on a single client's local data.

    Args:
        client_id: Client identifier (integer).
        train_dataset: Training data for this client.
        val_dataset: Shared validation dataset for evaluation.
        config: Configuration dict.
        device: Compute device.
        num_epochs: Number of training epochs.

    Returns:
        Dict with client_id, num_samples, final_train_acc, final_val_acc,
        train_loss_history, val_acc_history.

    Notes:
        This baseline represents a hospital that refuses to share data —
        it can only learn from its own (potentially skewed) data.
    """
    num_workers = 2 if device.type == "cuda" else 0
    use_amp = config.get("use_mixed_precision", False) and device.type == "cuda"

    train_loader = DataLoader(
        train_dataset,
        batch_size=config["batch_size"],
        shuffle=True,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=config["batch_size"],
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
    )

    model = build_model(config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"])
    criterion = nn.CrossEntropyLoss()
    scaler = torch.cuda.amp.GradScaler() if use_amp else None

    train_loss_history: List[float] = []
    train_acc_history: List[float] = []
    val_acc_history: List[float] = []

    for epoch in range(num_epochs):
        model.train()
        epoch_loss = 0.0
        epoch_correct = 0
        epoch_samples = 0

        for batch in train_loader:
            images = batch[0].to(device)
            labels = batch[1].squeeze().long().to(device)

            optimizer.zero_grad()

            if scaler is not None:
                with torch.cuda.amp.autocast():
                    outputs = model(images)
                    loss = criterion(outputs, labels)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                outputs = model(images)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()

            batch_sz = images.size(0)
            epoch_loss += loss.item() * batch_sz
            epoch_correct += (outputs.argmax(dim=1) == labels).sum().item()
            epoch_samples += batch_sz

        train_acc = epoch_correct / max(epoch_samples, 1)
        train_loss = epoch_loss / max(epoch_samples, 1)
        train_loss_history.append(train_loss)
        train_acc_history.append(train_acc)

        # Validation
        model.eval()
        val_correct = 0
        val_samples = 0
        with torch.no_grad():
            for batch in val_loader:
                images = batch[0].to(device)
                labels = batch[1].squeeze().long().to(device)
                outputs = model(images)
                val_correct += (outputs.argmax(dim=1) == labels).sum().item()
                val_samples += images.size(0)

        val_acc = val_correct / max(val_samples, 1)
        val_acc_history.append(val_acc)

        logger.info(
            "Client %d | epoch %d/%d | train_loss=%.4f | train_acc=%.4f | val_acc=%.4f",
            client_id, epoch + 1, num_epochs, train_loss, train_acc, val_acc,
        )

    return {
        "client_id": client_id,
        "num_samples": len(train_dataset),
        "final_train_acc": float(train_acc_history[-1] if train_acc_history else 0.0),
        "final_val_acc": float(val_acc_history[-1] if val_acc_history else 0.0),
        "train_loss_history": train_loss_history,
        "train_acc_history": train_acc_history,
        "val_acc_history": val_acc_history,
    }


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments.

    Returns:
        Namespace with config, epochs, device.
    """
    parser = argparse.ArgumentParser(
        description="Train local baselines (one model per hospital client)"
    )
    parser.add_argument(
        "--config",
        type=str,
        default="config.yaml",
        help="Path to config.yaml",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=10,
        help="Number of training epochs per client (default: 10)",
    )
    parser.add_argument(
        "--device",
        type=str,
        choices=["auto", "cuda", "cpu"],
        default=None,
        help="Override config device",
    )
    return parser.parse_args()


def main() -> None:
    """Run local baseline training for all clients and centralized upper bound."""
    args = parse_args()

    with open(args.config, "r") as f:
        config = yaml.safe_load(f)

    if args.device is not None:
        config["device"] = args.device

    _configure_logging(config.get("log_level", "INFO"))
    _set_seeds(config["seed"])

    device = _resolve_device(config)
    logger.info("Device: %s", device)

    output_dir = pathlib.Path(config["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Partitioning DermaMNIST...")
    client_datasets = get_client_datasets(config)

    logger.info("Loading validation dataset...")
    val_dataset = get_val_dataset(config)

    results: List[Dict] = []
    num_clients = config["num_clients"]

    logger.info("=== Local Baseline Training (%d epochs per client) ===", args.epochs)
    wall_start = time.time()

    for client_id in range(num_clients):
        logger.info(
            "--- Client %d / %d ---", client_id + 1, num_clients
        )
        result = train_one_client(
            client_id=client_id,
            train_dataset=client_datasets[client_id],
            val_dataset=val_dataset,
            config=config,
            device=device,
            num_epochs=args.epochs,
        )
        results.append(result)
        logger.info(
            "Client %d done | val_acc=%.4f | samples=%d",
            client_id, result["final_val_acc"], result["num_samples"],
        )

    # Centralized upper bound: pool all client data
    logger.info("--- Centralized upper bound ---")
    all_data = ConcatDataset(client_datasets)
    centralized_result = train_one_client(
        client_id=-1,
        train_dataset=all_data,
        val_dataset=val_dataset,
        config=config,
        device=device,
        num_epochs=args.epochs,
    )
    centralized_result["client_id"] = "centralized"
    results.append(centralized_result)

    wall_elapsed = time.time() - wall_start
    logger.info("All local training done in %.1f seconds", wall_elapsed)

    # Save results
    save_path = output_dir / "local_baseline_results.json"
    with open(save_path, "w") as f:
        json.dump(results, f, indent=2)
    logger.info("Results saved to %s", save_path)

    # Print summary table
    _print_summary_table(results, num_clients)


def _print_summary_table(results: List[Dict], num_clients: int) -> None:
    """Print a formatted comparison table to stdout.

    Args:
        results: List of per-client result dicts (last entry is centralized).
        num_clients: Number of federated clients.
    """
    header = f"{'Client':<10} {'Samples':>8} {'Train Acc':>10} {'Val Acc':>10}"
    separator = "-" * len(header)

    print("\n" + separator)
    print(header)
    print(separator)

    client_val_accs = []
    for r in results:
        cid = r["client_id"]
        if cid == "centralized":
            continue
        n = r["num_samples"]
        train_hist = r.get("train_acc_history", [])
        val_hist = r.get("val_acc_history", [])
        final_train = train_hist[-1] if train_hist else r.get("final_train_acc", 0.0)
        final_val = val_hist[-1] if val_hist else r.get("final_val_acc", 0.0)
        client_val_accs.append(final_val)

        print(f"{cid:<10} {n:>8} {final_train:>10.3f} {final_val:>10.3f}")

    # Mean row
    if client_val_accs:
        mean_val = np.mean(client_val_accs)
        print(separator)
        print(f"{'Mean':<10} {'—':>8} {'—':>10} {mean_val:>10.3f}")

    # Centralized row
    for r in results:
        if r["client_id"] == "centralized":
            train_hist = r.get("train_acc_history", [])
            val_hist = r.get("val_acc_history", [])
            ctrain = train_hist[-1] if train_hist else r.get("final_train_acc", 0.0)
            cval = val_hist[-1] if val_hist else r.get("final_val_acc", 0.0)
            print(f"{'Centralized':<10} {r['num_samples']:>8} {ctrain:>10.3f} {cval:>10.3f}")

    print(separator)
    print()
    logger.info(
        "Local baseline mean val_acc=%.4f | Centralized val_acc shown above",
        np.mean(client_val_accs) if client_val_accs else 0.0,
    )


if __name__ == "__main__":
    main()
