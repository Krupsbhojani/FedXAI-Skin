"""Flower server configuration with FedAvg, FedProx, and FedBN strategies.

Implements round callbacks that aggregate saliency maps, compute SSIM,
and accumulate results for post-hoc analysis.
"""

import json
import logging
import pathlib
from collections import OrderedDict
from typing import Callable, Dict, List, Optional, Tuple, Union

import flwr as fl
import numpy as np
from flwr.common import FitRes, Parameters, Scalar
from flwr.server.client_proxy import ClientProxy

from xai.fedxai import aggregate_saliency_maps, save_fedxai_map, save_saliency_grid
from xai.gradcam_utils import compute_explanation_drift, compute_ssim_matrix

logger = logging.getLogger(__name__)


def get_strategy(
    config: dict,
    results_store: dict,
    layer_names: Optional[List[str]] = None,
) -> fl.server.strategy.Strategy:
    """Build the Flower aggregation strategy from config.

    Args:
        config: Configuration dict loaded from config.yaml.
        results_store: Mutable dict populated by the round callback.
        layer_names: Model state_dict keys (required for FedBN to identify
                     BN layers). Pass model.state_dict().keys() from simulate.py.

    Returns:
        Configured Flower strategy object.

    Notes:
        FedProx aggregation is identical to FedAvg on the server — the proximal
        term lives entirely in the client training loop. The distinction is
        that clients receive the 'fedprox' strategy flag via fit_config and
        apply the regularization locally.

    Raises:
        ValueError: If config['strategy'] is not recognized.
    """
    strategy_name = config["strategy"]

    def fit_config_fn(server_round: int) -> dict:
        """Pass strategy and hyperparameters to clients each round."""
        return {
            "server_round": server_round,
            "strategy": config["strategy"],
            "fedprox_mu": config["fedprox_mu"],
        }

    def eval_config_fn(server_round: int) -> dict:
        """Pass round number to clients for saliency map naming."""
        return {"server_round": server_round}

    common_kwargs = dict(
        fraction_fit=1.0,
        fraction_evaluate=1.0,
        min_fit_clients=config["num_clients"],
        min_evaluate_clients=config["num_clients"],
        min_available_clients=config["num_clients"],
        on_fit_config_fn=fit_config_fn,
        on_evaluate_config_fn=eval_config_fn,
        evaluate_fn=build_round_callback(config, results_store),
    )

    if strategy_name in ("fedavg", "fedprox"):
        # FedProx server aggregation is identical to FedAvg
        strategy = fl.server.strategy.FedAvg(**common_kwargs)
        logger.info("Using %s strategy (FedAvg aggregation on server)", strategy_name)

    elif strategy_name == "fedbn":
        strategy = FedBN(layer_names=layer_names or [], **common_kwargs)
        logger.info("Using FedBN strategy (BN layers kept local)")

    else:
        raise ValueError(
            f"Strategy '{strategy_name}' not recognized. "
            "Choose: fedavg | fedprox | fedbn"
        )

    return strategy


class FedBN(fl.server.strategy.FedAvg):
    """FedAvg variant that excludes batch normalization layers from aggregation.

    BN layers are kept local to each client to capture client-specific
    feature statistics, which is beneficial under non-IID conditions.

    Args:
        layer_names: List of model state_dict keys in order. Used to
                     identify BN layer parameter indices.
        **kwargs: Additional arguments forwarded to FedAvg.

    Notes:
        Because Flower works with parameter lists (not named dicts), we
        maintain an index-to-layer-name mapping and skip BN-related indices
        during aggregation.
    """

    def __init__(self, layer_names: List[str], **kwargs) -> None:
        """Initialize FedBN with layer name index mapping."""
        super().__init__(**kwargs)
        self.layer_names = layer_names
        self._bn_indices = self._find_bn_indices(layer_names)
        logger.info(
            "FedBN: identified %d BN parameter tensors to keep local",
            len(self._bn_indices),
        )

    @staticmethod
    def _find_bn_indices(layer_names: List[str]) -> set:
        """Find parameter indices corresponding to batch normalization layers.

        Args:
            layer_names: Ordered list of model state_dict keys.

        Returns:
            Set of integer indices where layer name contains 'bn' or 'norm'.

        Notes:
            EfficientNet uses '_bn' and 'norm' in its BN layer names.
        """
        bn_keywords = ("bn", "norm", "_bn", "batch_norm")
        indices = set()
        for idx, name in enumerate(layer_names):
            name_lower = name.lower()
            if any(kw in name_lower for kw in bn_keywords):
                indices.add(idx)
        return indices

    def aggregate_fit(
        self,
        server_round: int,
        results: List[Tuple[ClientProxy, FitRes]],
        failures: List[Union[Tuple[ClientProxy, FitRes], BaseException]],
    ) -> Tuple[Optional[Parameters], Dict[str, Scalar]]:
        """Aggregate parameters, skipping BN layers to keep them local.

        Args:
            server_round: Current federation round.
            results: List of (client_proxy, fit_result) tuples.
            failures: List of failed client results.

        Returns:
            Tuple of (aggregated_parameters, aggregated_metrics).

        Notes:
            When BN indices are unknown (empty layer_names), falls back to
            standard FedAvg aggregation for safety.
        """
        if not self._bn_indices:
            logger.warning(
                "FedBN: no BN indices found, falling back to standard FedAvg"
            )
            return super().aggregate_fit(server_round, results, failures)

        # Use FedAvg to get the base aggregated parameters
        aggregated_params, metrics = super().aggregate_fit(
            server_round, results, failures
        )

        if aggregated_params is None:
            return aggregated_params, metrics

        # For BN layers: instead of the FedAvg aggregate, use the first
        # client's local BN parameters (they will be overwritten locally anyway)
        if results:
            # Get first client's parameters as reference for BN layers
            first_client_params = fl.common.parameters_to_ndarrays(
                results[0][1].parameters
            )
            agg_arrays = fl.common.parameters_to_ndarrays(aggregated_params)

            for bn_idx in self._bn_indices:
                if bn_idx < len(agg_arrays) and bn_idx < len(first_client_params):
                    # Keep first client BN — clients will use their own during
                    # local training anyway; server broadcasts a "placeholder"
                    agg_arrays[bn_idx] = first_client_params[bn_idx]

            aggregated_params = fl.common.ndarrays_to_parameters(agg_arrays)

        return aggregated_params, metrics


def build_round_callback(
    config: dict,
    results_store: dict,
) -> Callable:
    """Build the evaluate_fn callback for post-round XAI analysis.

    Args:
        config: Configuration dict.
        results_store: Mutable dict accumulating per-round results.

    Returns:
        A Flower evaluate_fn compatible callable.

    Notes:
        This callback aggregates client saliency maps saved to disk,
        computes SSIM consistency, and builds the FedXAI global map.
        It runs after EVERY round, giving per-round SSIM trajectory.
    """
    output_dir = pathlib.Path(config["output_dir"])

    def evaluate_fn(
        server_round: int,
        parameters: fl.common.NDArrays,
        config_dict: dict,
    ) -> Optional[Tuple[float, dict]]:
        """Post-round callback: aggregate saliency, compute SSIM, store results.

        Args:
            server_round: Current round number (1-indexed).
            parameters: Global model parameters (unused here).
            config_dict: Config dict from Flower (unused here).

        Returns:
            None (Flower expects Optional[Tuple[float, dict]] for centralized eval).
        """
        saliency_dir = output_dir / "saliency"

        # Load all client saliency maps for this round
        client_maps: Dict[int, np.ndarray] = {}
        client_images: Dict[int, np.ndarray] = {}

        for client_id in range(config["num_clients"]):
            saliency_path = saliency_dir / f"client_{client_id}_round_{server_round}.npy"
            images_path = saliency_dir / f"client_{client_id}_round_{server_round}_images.npy"

            if saliency_path.exists():
                client_maps[client_id] = np.load(saliency_path)
            else:
                logger.warning(
                    "Round %d: saliency map missing for client %d",
                    server_round, client_id,
                )

            if images_path.exists():
                client_images[client_id] = np.load(images_path)

        if len(client_maps) < 2:
            logger.warning(
                "Round %d: fewer than 2 client maps available, skipping SSIM",
                server_round,
            )
            results_store[server_round] = {
                "ssim_mean": 0.0,
                "ssim_std": 0.0,
                "val_acc": 0.0,
                "weight_divergence": 0.0,
            }
            return None

        # Compute pairwise SSIM
        maps_list = [client_maps[cid] for cid in sorted(client_maps.keys())]
        mean_ssim, std_ssim = compute_ssim_matrix(maps_list, config)

        # Sample counts for weighted FedXAI aggregation
        sample_counts = {cid: len(maps) for cid, maps in client_maps.items()}
        total_samples = max(sum(sample_counts.values()), 1)
        weights = {cid: cnt / total_samples for cid, cnt in sample_counts.items()}

        # Aggregate FedXAI global map
        try:
            fedxai_map = aggregate_saliency_maps(client_maps, weights)
            save_fedxai_map(fedxai_map, server_round, str(output_dir))
        except Exception as exc:
            logger.warning("FedXAI aggregation failed: %s", exc)

        # Save saliency grid
        try:
            save_saliency_grid(
                client_maps,
                client_images if client_images else None,
                server_round,
                str(output_dir),
            )
        except Exception as exc:
            logger.warning("Saliency grid save failed: %s", exc)

        results_store[server_round] = {
            "ssim_mean": float(mean_ssim),
            "ssim_std": float(std_ssim),
            "val_acc": 0.0,  # Populated from aggregated_evaluate results
            "weight_divergence": 0.0,
        }

        logger.info(
            "Round %d | SSIM mean=%.4f ± %.4f",
            server_round, mean_ssim, std_ssim,
        )

        return None

    return evaluate_fn


def save_results(results_store: dict, config: dict) -> None:
    """Persist aggregated round results to a JSON file.

    Args:
        results_store: Dict mapping round -> {ssim_mean, ssim_std, val_acc, ...}.
        config: Configuration dict.

    Notes:
        Results are saved under the strategy name so fedavg and fedprox
        outputs coexist without overwriting each other.
    """
    strategy = config["strategy"]
    output_dir = pathlib.Path(config["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    ssim_scores = [
        results_store[r]["ssim_mean"]
        for r in sorted(results_store.keys())
    ]

    drift_metrics = compute_explanation_drift(ssim_scores) if ssim_scores else {}

    output = {
        "strategy": strategy,
        "config": {
            k: v for k, v in config.items()
            if k not in ("output_dir",)
        },
        "rounds": {},
        "drift": drift_metrics,
    }

    for rnd in sorted(results_store.keys()):
        entry = dict(results_store[rnd])
        output["rounds"][str(rnd)] = entry

    save_path = output_dir / f"{strategy}_results.json"
    with open(save_path, "w") as f:
        json.dump(output, f, indent=2)

    logger.info("Results saved to %s", save_path)
