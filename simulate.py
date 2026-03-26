"""Main entry point for federated learning simulation.

Runs a sequential in-process FL simulation (no Ray) so that PyTorch can
access the GPU directly without subprocess DLL inheritance issues on Windows.
All Flower NumPyClient and strategy interfaces are preserved — only the
simulation loop is custom.
"""

import argparse
import logging
import pathlib
import random
import time
from typing import Dict, List, Tuple

import numpy as np
import torch
import yaml

from data.partition import get_client_datasets
from fl.client import FedXAIClient
from fl.server import build_round_callback, save_results
from models.efficientnet import build_model, get_model_parameters

logger = logging.getLogger(__name__)


def _configure_logging(level: str) -> None:
    """Configure root logging with a consistent format.

    Args:
        level: Logging level string (e.g., 'INFO', 'DEBUG').
    """
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s | %(name)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def _set_seeds(seed: int) -> None:
    """Set all random seeds for reproducibility.

    Args:
        seed: Integer seed value from config.

    Notes:
        Setting deterministic mode may reduce performance on some GPUs
        but is required for reproducible FL experiments.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    logger.info("Random seeds set to %d", seed)


def _find_bn_indices(layer_names: List[str]) -> List[int]:
    """Return parameter indices corresponding to batch normalisation layers.

    Args:
        layer_names: Ordered list of model state_dict keys.

    Returns:
        List of integer indices where the layer name contains a BN keyword.
    """
    bn_keywords = ("bn", "norm", "_bn", "batch_norm")
    return [
        i for i, name in enumerate(layer_names)
        if any(kw in name.lower() for kw in bn_keywords)
    ]


def _fedavg_aggregate(
    fit_results: List[Tuple[List[np.ndarray], int]],
    strategy: str,
    bn_indices: List[int],
    client_bn_cache: Dict[int, Dict[int, np.ndarray]],
    client_ids: List[int],
) -> List[np.ndarray]:
    """Weighted-average parameter aggregation with optional BN exclusion.

    Args:
        fit_results: List of (params, num_samples) from each client.
        strategy: 'fedavg', 'fedprox', or 'fedbn'.
        bn_indices: Parameter indices for BN layers (used by FedBN).
        client_bn_cache: Per-client BN parameter snapshots for FedBN.
        client_ids: Client IDs in same order as fit_results.

    Returns:
        Aggregated global parameter list.

    Notes:
        FedProx aggregation is identical to FedAvg on the server —
        the proximal term is applied client-side only.
        FedBN skips BN layers so each client keeps its own statistics.
    """
    total_samples = sum(n for _, n in fit_results)
    weights = [n / total_samples for _, n in fit_results]

    aggregated = [
        sum(w * params[i] for w, (params, _) in zip(weights, fit_results))
        for i in range(len(fit_results[0][0]))
    ]

    # FedBN: restore BN layers from first client (placeholder — each client
    # will use its own BN params injected before the next fit() call)
    if strategy == "fedbn" and bn_indices and fit_results:
        first_params = fit_results[0][0]
        for idx in bn_indices:
            if idx < len(aggregated):
                aggregated[idx] = first_params[idx].copy()

    return aggregated


def _inject_bn_params(
    global_params: List[np.ndarray],
    client_id: int,
    bn_indices: List[int],
    client_bn_cache: Dict[int, Dict[int, np.ndarray]],
) -> List[np.ndarray]:
    """Replace global BN parameters with a client's own cached BN params.

    Args:
        global_params: Current global model parameters.
        client_id: Which client's BN params to inject.
        bn_indices: Indices of BN layers.
        client_bn_cache: Stores {client_id: {param_idx: array}}.

    Returns:
        Parameter list with client-local BN layers restored.
    """
    if client_id not in client_bn_cache:
        return global_params
    params = [p.copy() for p in global_params]
    client_bn = client_bn_cache[client_id]
    for idx in bn_indices:
        if idx in client_bn:
            params[idx] = client_bn[idx]
    return params


def run_simulation(
    clients: List[FedXAIClient],
    config: dict,
    layer_names: List[str],
    global_params: List[np.ndarray],
    results_store: dict,
) -> None:
    """Run the federated learning simulation sequentially in-process.

    Args:
        clients: List of instantiated FedXAIClient objects.
        config: Configuration dict.
        layer_names: Model state_dict key names (for BN identification).
        global_params: Initial global model parameters.
        results_store: Mutable dict populated with per-round metrics.

    Notes:
        Sequential in-process execution avoids Ray subprocess DLL issues
        on Windows while preserving full GPU access via PyTorch directly.
        All three strategies (FedAvg / FedProx / FedBN) are handled here.
    """
    strategy = config["strategy"]
    num_rounds = config["num_rounds"]
    bn_indices = _find_bn_indices(layer_names) if strategy == "fedbn" else []
    client_bn_cache: Dict[int, Dict[int, np.ndarray]] = {}

    round_callback = build_round_callback(config, results_store)

    for round_num in range(1, num_rounds + 1):
        logger.info("=" * 60)
        logger.info("Round %d / %d  [%s]", round_num, num_rounds, strategy.upper())
        logger.info("=" * 60)

        fit_config = {
            "server_round": round_num,
            "strategy": strategy,
            "fedprox_mu": config["fedprox_mu"],
        }
        eval_config = {"server_round": round_num}

        # ── FIT ──────────────────────────────────────────────────────────
        fit_results: List[Tuple[List[np.ndarray], int]] = []
        for client in clients:
            params_to_send = (
                _inject_bn_params(global_params, client.client_id, bn_indices, client_bn_cache)
                if strategy == "fedbn"
                else global_params
            )
            updated_params, num_samples, fit_metrics = client.fit(params_to_send, fit_config)
            fit_results.append((updated_params, num_samples))

            # Cache client BN params for next round (FedBN)
            if strategy == "fedbn" and bn_indices:
                client_bn_cache[client.client_id] = {
                    idx: updated_params[idx].copy() for idx in bn_indices
                }

            logger.info(
                "Round %d | Client %d fit | samples=%d | loss=%.4f | acc=%.4f",
                round_num, client.client_id, num_samples,
                fit_metrics.get("train_loss", 0.0),
                fit_metrics.get("train_acc", 0.0),
            )

        # ── AGGREGATE ────────────────────────────────────────────────────
        global_params = _fedavg_aggregate(
            fit_results, strategy, bn_indices, client_bn_cache,
            [c.client_id for c in clients],
        )
        logger.info("Round %d | Parameters aggregated", round_num)

        # ── EVALUATE ─────────────────────────────────────────────────────
        eval_losses: List[float] = []
        eval_accs: List[float] = []
        eval_weights: List[int] = []

        for client in clients:
            params_to_send = (
                _inject_bn_params(global_params, client.client_id, bn_indices, client_bn_cache)
                if strategy == "fedbn"
                else global_params
            )
            loss, num_samples, eval_metrics = client.evaluate(params_to_send, eval_config)
            eval_losses.append(loss * num_samples)
            eval_accs.append(eval_metrics.get("val_acc", 0.0) * num_samples)
            eval_weights.append(num_samples)

        total_eval = sum(eval_weights)
        avg_loss = sum(eval_losses) / total_eval if total_eval else 0.0
        avg_acc = sum(eval_accs) / total_eval if total_eval else 0.0

        logger.info(
            "Round %d | Aggregated eval | val_loss=%.4f | val_acc=%.4f",
            round_num, avg_loss, avg_acc,
        )

        # ── ROUND CALLBACK (SSIM + FedXAI map) ───────────────────────────
        round_callback(round_num, global_params, {})

        # Inject aggregated accuracy into results_store
        if round_num in results_store:
            results_store[round_num]["val_acc"] = float(avg_acc)
            results_store[round_num]["val_loss"] = float(avg_loss)
        else:
            results_store[round_num] = {
                "val_acc": float(avg_acc),
                "val_loss": float(avg_loss),
                "ssim_mean": 0.0,
                "ssim_std": 0.0,
                "weight_divergence": 0.0,
            }


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments.

    Returns:
        Parsed argument namespace with config, strategy, rounds, device.
    """
    parser = argparse.ArgumentParser(
        description="FedXAI-Skin: Federated Learning with Explanation Consistency"
    )
    parser.add_argument(
        "--config",
        type=str,
        default="config.yaml",
        help="Path to config.yaml",
    )
    parser.add_argument(
        "--strategy",
        type=str,
        choices=["fedavg", "fedprox", "fedbn"],
        default=None,
        help="Override config strategy",
    )
    parser.add_argument(
        "--rounds",
        type=int,
        default=None,
        help="Override config num_rounds",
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
    """Run the federated simulation end-to-end."""
    args = parse_args()

    with open(args.config, "r") as f:
        config = yaml.safe_load(f)

    # Apply CLI overrides
    if args.strategy is not None:
        config["strategy"] = args.strategy
    if args.rounds is not None:
        config["num_rounds"] = args.rounds
    if args.device is not None:
        config["device"] = args.device

    _configure_logging(config.get("log_level", "INFO"))
    _set_seeds(config["seed"])

    # Create output directories
    output_dir = pathlib.Path(config["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "saliency").mkdir(parents=True, exist_ok=True)

    logger.info(
        "=== FedXAI-Skin Simulation ===\n"
        "  Strategy:    %s\n"
        "  Num clients: %d\n"
        "  Num rounds:  %d\n"
        "  Device:      %s\n"
        "  Alpha:       %.2f",
        config["strategy"],
        config["num_clients"],
        config["num_rounds"],
        config["device"],
        config["dirichlet_alpha"],
    )

    # Partition data
    logger.info("Partitioning DermaMNIST with Dirichlet alpha=%.2f...", config["dirichlet_alpha"])
    client_datasets = get_client_datasets(config)

    # Build initial model and extract parameters
    initial_model = build_model(config)
    global_params = get_model_parameters(initial_model)
    layer_names = list(initial_model.state_dict().keys())
    del initial_model

    # Instantiate all clients (in-process, GPU-accessible)
    clients = [
        FedXAIClient(
            client_id=i,
            dataset=client_datasets[i],
            config=config,
        )
        for i in range(config["num_clients"])
    ]
    logger.info("Instantiated %d clients on device: %s", len(clients), clients[0].device)

    results_store: dict = {}

    logger.info("Starting sequential in-process simulation (no Ray)...")
    wall_start = time.time()

    run_simulation(clients, config, layer_names, global_params, results_store)

    wall_elapsed = time.time() - wall_start
    logger.info("Simulation complete in %.1f seconds (%.1f min)", wall_elapsed, wall_elapsed / 60)

    save_results(results_store, config)

    results_path = output_dir / f"{config['strategy']}_results.json"
    logger.info("Results saved to %s", results_path)
    logger.info("Run 'python evaluate.py' to generate comparison plots.")


if __name__ == "__main__":
    main()
