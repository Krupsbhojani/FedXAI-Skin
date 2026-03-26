"""FedXAI: Federated explanation aggregation and visualization.

Computes the global consensus saliency map by weighted aggregation of
per-client Grad-CAM maps, and saves visualization grids per round.
"""

import logging
import pathlib
from typing import Dict, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

logger = logging.getLogger(__name__)


def aggregate_saliency_maps(
    client_maps_dict: Dict[int, np.ndarray],
    weights: Dict[int, float],
) -> np.ndarray:
    """Compute the FedXAI weighted consensus saliency map.

    Args:
        client_maps_dict: {client_id: saliency_array} where each array
            has shape (N, 224, 224).
        weights: {client_id: float} where values sum to 1.0.
            Typically weight = num_samples / total_samples.

    Returns:
        Aggregated saliency map of shape (224, 224), normalized to [0, 1].

    Notes:
        The FedXAI global explanation is a data-weighted consensus map.
        Clients with more training samples contribute proportionally more,
        reflecting the heterogeneous data volumes across hospitals.
    """
    if not client_maps_dict:
        raise ValueError("client_maps_dict is empty — cannot aggregate.")

    fedxai_map = None

    for client_id, maps in client_maps_dict.items():
        weight = weights.get(client_id, 0.0)
        client_mean = maps.mean(axis=0)  # (H, W)
        weighted = weight * client_mean

        if fedxai_map is None:
            fedxai_map = weighted
        else:
            fedxai_map = fedxai_map + weighted

    if fedxai_map is None:
        raise ValueError("Aggregation produced no output.")

    # Normalize to [0, 1]
    map_min = fedxai_map.min()
    map_max = fedxai_map.max()
    if map_max - map_min > 1e-8:
        fedxai_map = (fedxai_map - map_min) / (map_max - map_min)
    else:
        fedxai_map = np.zeros_like(fedxai_map)

    logger.info(
        "FedXAI map aggregated from %d clients | range=[%.4f, %.4f]",
        len(client_maps_dict),
        float(fedxai_map.min()),
        float(fedxai_map.max()),
    )
    return fedxai_map.astype(np.float32)


def save_saliency_grid(
    client_maps: Dict[int, np.ndarray],
    original_images: Optional[Dict[int, np.ndarray]],
    round_num: int,
    output_dir: str,
) -> None:
    """Save a grid showing per-client saliency overlays for a training round.

    Args:
        client_maps: {client_id: saliency_array (N, H, W)}.
        original_images: {client_id: image_array (N, 3, H, W)} or None.
            If None, a blank background is used.
        round_num: Current federation round number.
        output_dir: Root output directory path.

    Notes:
        Visual inspection of per-client saliency grids is the primary
        diagnostic for explanation consistency — a researcher can immediately
        see whether Hospital 1 and Hospital 5 attend to the same lesion region.
    """
    client_ids = sorted(client_maps.keys())
    num_clients = len(client_ids)

    if num_clients == 0:
        logger.warning("No client maps to save for round %d", round_num)
        return

    n_rows = 2 if original_images else 1
    # Extra 0.6 width for the colorbar column
    fig, axes = plt.subplots(
        n_rows, num_clients,
        figsize=(num_clients * 3.2 + 0.8, n_rows * 3 + 1),
        squeeze=False,
    )
    fig.suptitle(f"Saliency maps — Round {round_num}", fontsize=13, y=1.02)

    for col_idx, client_id in enumerate(client_ids):
        saliency = client_maps[client_id]  # (N, H, W)
        mean_saliency = saliency[0]  # use first sample for display

        if original_images and client_id in original_images:
            img_array = original_images[client_id]  # (N, 3, H, W)
            # Convert first sample to (H, W, 3) and unnormalize for display
            img = img_array[0]  # (3, H, W)
            img = np.transpose(img, (1, 2, 0))  # (H, W, 3)
            # Undo ImageNet normalization for display
            mean = np.array([0.485, 0.456, 0.406])
            std = np.array([0.229, 0.224, 0.225])
            img = img * std + mean
            img = np.clip(img, 0, 1)

            # Row 0: original image
            axes[0, col_idx].imshow(img)
            axes[0, col_idx].set_title(f"Hospital {client_id}", fontsize=9)
            axes[0, col_idx].axis("off")

            # Row 1: saliency overlay
            axes[1, col_idx].imshow(img)
            overlay = axes[1, col_idx].imshow(
                mean_saliency,
                cmap="jet",
                alpha=0.5,
                vmin=0,
                vmax=1,
            )
            axes[1, col_idx].axis("off")
        else:
            # No original images — show saliency map only
            axes[0, col_idx].imshow(mean_saliency, cmap="jet", vmin=0, vmax=1)
            axes[0, col_idx].set_title(f"Hospital {client_id}", fontsize=9)
            axes[0, col_idx].axis("off")

    # Add colorbar in a dedicated axes so it doesn't compress client columns
    fig.subplots_adjust(right=0.88)
    cbar_ax = fig.add_axes([0.90, 0.15, 0.02, 0.7])
    fig.colorbar(
        plt.cm.ScalarMappable(
            cmap="jet",
            norm=plt.Normalize(vmin=0, vmax=1),
        ),
        cax=cbar_ax,
        label="Saliency intensity",
    )

    save_path = pathlib.Path(output_dir) / "saliency" / f"grid_round_{round_num}.png"
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saliency grid saved to %s", save_path)


def save_fedxai_map(
    aggregated_map: np.ndarray,
    round_num: int,
    output_dir: str,
) -> None:
    """Save the FedXAI global consensus saliency map for a training round.

    Args:
        aggregated_map: Global saliency map of shape (H, W), in [0, 1].
        round_num: Current federation round number.
        output_dir: Root output directory path.

    Notes:
        The FedXAI global map is the key novel output of this project —
        a weighted consensus explanation reflecting data heterogeneity
        across federated hospital clients.
    """
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(aggregated_map, cmap="viridis", vmin=0, vmax=1)
    fig.colorbar(im, ax=ax, label="Saliency intensity")
    ax.set_title(f"FedXAI global explanation — Round {round_num}", fontsize=12)
    ax.axis("off")

    save_path = (
        pathlib.Path(output_dir) / "saliency" / f"fedxai_global_round_{round_num}.png"
    )
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("FedXAI global map saved to %s", save_path)
