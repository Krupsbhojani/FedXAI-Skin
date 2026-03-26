"""Grad-CAM generation and SSIM-based explanation consistency measurement.

Provides utilities to generate saliency maps per client, compute pairwise
SSIM across clients, and quantify explanation drift over training rounds.
"""

import logging
from typing import Dict, List, Tuple

import numpy as np
import torch
from skimage.metrics import structural_similarity as ssim
from skimage.transform import resize

logger = logging.getLogger(__name__)


def generate_client_gradcam(
    model: torch.nn.Module,
    images: torch.Tensor,
    device: torch.device,
    config: dict,
) -> np.ndarray:
    """Generate Grad-CAM saliency maps for a batch of images.

    Args:
        model: Trained EfficientNet-B0 model.
        images: Input batch tensor of shape (N, 3, H, W).
        device: Torch device for inference.
        config: Configuration dict loaded from config.yaml.

    Returns:
        Float32 numpy array of shape (N, 224, 224) with saliency maps
        normalized to [0, 1].

    Notes:
        We use the predicted class (argmax) as the Grad-CAM target rather
        than ground truth labels. This is correct for explanation consistency
        research: we measure whether hospitals agree on what the model
        attends to for its own predictions, not whether they agree on labels.
    """
    from pytorch_grad_cam import GradCAM
    from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

    img_size: int = config["img_size"]

    # Target the last MBConv block — version-safe indexing
    target_layers = [model.features[-1]]

    model.eval()
    images = images.to(device)

    with GradCAM(model=model, target_layers=target_layers) as cam:
        # Determine predicted classes (no gradient needed here)
        with torch.no_grad():
            outputs = model(images)
        predicted_classes = outputs.argmax(dim=1).cpu().numpy()

        targets = [ClassifierOutputTarget(int(c)) for c in predicted_classes]
        grayscale_cams = cam(input_tensor=images, targets=targets)
        # grayscale_cams: (N, H, W), already in [0, 1]

    # Resize each map to (img_size, img_size) for consistent SSIM comparison
    resized = np.stack([
        resize(
            grayscale_cams[i],
            (img_size, img_size),
            anti_aliasing=True,
            preserve_range=True,
        ).astype(np.float32)
        for i in range(grayscale_cams.shape[0])
    ], axis=0)

    return resized


def compute_ssim_matrix(
    maps_list: List[np.ndarray],
    config: dict = None,
) -> Tuple[float, float]:
    """Compute pairwise SSIM between all client saliency maps.

    Args:
        maps_list: List of saliency map arrays, one per client.
                   Each array has shape (N, H, W).
        config: Configuration dict. If None, uses ssim_window_size=11.

    Returns:
        Tuple of (mean_pairwise_ssim, std_pairwise_ssim).
        Higher SSIM indicates more consistent explanations across hospitals.

    Notes:
        SSIM is preferred over pixel-level MSE because it captures
        perceptual similarity — two maps can be spatially shifted and
        still be semantically consistent, which MSE would penalize harshly.
    """
    win_size = config["ssim_window_size"] if config else 11
    num_clients = len(maps_list)

    # Compute per-client mean saliency map
    client_means = [maps.mean(axis=0) for maps in maps_list]  # each (H, W)

    pairwise_scores: List[float] = []
    score_matrix = np.zeros((num_clients, num_clients))

    for i in range(num_clients):
        for j in range(i + 1, num_clients):
            map_a = client_means[i].astype(np.float64)
            map_b = client_means[j].astype(np.float64)

            # Ensure win_size is odd and <= min(H, W)
            h, w = map_a.shape
            effective_win = min(win_size, h, w)
            if effective_win % 2 == 0:
                effective_win -= 1
            effective_win = max(effective_win, 3)

            score = ssim(
                map_a,
                map_b,
                data_range=1.0,
                win_size=effective_win,
            )
            pairwise_scores.append(score)
            score_matrix[i, j] = score
            score_matrix[j, i] = score

    if not pairwise_scores:
        return 0.0, 0.0

    mean_ssim = float(np.mean(pairwise_scores))
    std_ssim = float(np.std(pairwise_scores))

    # Log pairwise SSIM matrix
    header = "     " + "  ".join(f"C{j:02d}" for j in range(num_clients))
    logger.info("Pairwise SSIM matrix:\n%s", header)
    for i in range(num_clients):
        row = f"C{i:02d}  " + "  ".join(
            f"{score_matrix[i, j]:.3f}" for j in range(num_clients)
        )
        logger.info(row)
    logger.info(
        "Mean pairwise SSIM: %.4f ± %.4f", mean_ssim, std_ssim
    )

    return mean_ssim, std_ssim


def compute_explanation_drift(round_ssim_scores: List[float]) -> dict:
    """Fit a linear trend to per-round SSIM scores to quantify drift.

    Args:
        round_ssim_scores: List of mean SSIM floats, one per training round.

    Returns:
        Dict with keys:
            drift_slope (float): Linear trend slope.
            drift_direction (str): 'improving', 'degrading', or 'stable'.
            first_round_ssim (float): SSIM at round 1.
            last_round_ssim (float): SSIM at final round.
            total_change (float): Last minus first SSIM.

    Notes:
        Explanation drift is the key research metric: a degrading SSIM slope
        means hospitals are progressively diverging in what image regions they
        attend to, which breaks clinical interpretability of the global model.
    """
    if len(round_ssim_scores) < 2:
        return {
            "drift_slope": 0.0,
            "drift_direction": "stable",
            "first_round_ssim": round_ssim_scores[0] if round_ssim_scores else 0.0,
            "last_round_ssim": round_ssim_scores[-1] if round_ssim_scores else 0.0,
            "total_change": 0.0,
        }

    rounds = np.arange(len(round_ssim_scores), dtype=float)
    scores = np.array(round_ssim_scores, dtype=float)

    coeffs = np.polyfit(rounds, scores, deg=1)
    slope = float(coeffs[0])

    if abs(slope) < 0.005:
        direction = "stable"
    elif slope > 0:
        direction = "improving"
    else:
        direction = "degrading"

    result = {
        "drift_slope": slope,
        "drift_direction": direction,
        "first_round_ssim": float(scores[0]),
        "last_round_ssim": float(scores[-1]),
        "total_change": float(scores[-1] - scores[0]),
    }
    logger.info(
        "Explanation drift analysis: slope=%.5f direction=%s "
        "first=%.4f last=%.4f",
        slope,
        direction,
        scores[0],
        scores[-1],
    )
    return result


def compute_weight_divergence(
    client_weights_list: List[List[np.ndarray]],
    global_weights: List[np.ndarray],
) -> float:
    """Compute mean L2 weight divergence between clients and the global model.

    Args:
        client_weights_list: List of per-client parameter lists (numpy arrays).
        global_weights: Global model parameters as list of numpy arrays.

    Returns:
        Mean L2 norm of client-global weight differences.

    Notes:
        Weight divergence is a standard client-drift diagnostic in FL papers.
        High divergence indicates that local training is pulling clients apart,
        which is exactly what FedProx's proximal term counteracts.
    """
    divergences = [
        float(
            np.sqrt(
                sum(
                    np.linalg.norm(cw - gw) ** 2
                    for cw, gw in zip(client_w, global_weights)
                )
            )
        )
        for client_w in client_weights_list
    ]
    mean_div = float(np.mean(divergences))
    logger.debug("Weight divergences per client: %s | mean: %.4f", divergences, mean_div)
    return mean_div
