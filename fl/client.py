"""Flower federated learning client with FedProx, FedBN, and Grad-CAM XAI.

Each client represents a hospital with its own non-IID data slice.
Grad-CAM saliency maps are generated and saved to disk each round.
"""

import logging
import pathlib
from typing import Dict, List, Tuple

import flwr as fl
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split

from models.efficientnet import build_model, get_model_parameters, set_model_parameters
from xai.gradcam_utils import generate_client_gradcam

logger = logging.getLogger(__name__)


def _resolve_device(config: dict) -> torch.device:
    """Resolve the compute device from config.

    Args:
        config: Configuration dict.

    Returns:
        torch.device for model and tensor placement.

    Notes:
        'auto' selects CUDA if available, else CPU.
    """
    if config["device"] == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(config["device"])


class FedXAIClient(fl.client.NumPyClient):
    """Flower NumPyClient for federated skin cancer classification.

    Implements FedAvg, FedProx (via proximal term), and FedBN (via
    skipping BN parameter aggregation on server side). Generates and
    saves Grad-CAM saliency maps to disk each evaluation round.

    Args:
        client_id: Integer identifier for this client (0-indexed).
        dataset: Torch Dataset slice for this client's training data.
        config: Configuration dict loaded from config.yaml.
    """

    def __init__(
        self,
        client_id: int,
        dataset: torch.utils.data.Dataset,
        config: dict,
    ) -> None:
        """Initialize client with model, data loaders, and device."""
        self.client_id = client_id
        self.config = config
        self.device = _resolve_device(config)

        self.model = build_model(config).to(self.device)

        num_workers = 2 if self.device.type == "cuda" else 0

        # 80/20 train/val split from client's local data
        n_val = max(1, int(0.2 * len(dataset)))
        n_train = len(dataset) - n_val
        train_ds, val_ds = random_split(
            dataset,
            [n_train, n_val],
            generator=torch.Generator().manual_seed(config["seed"] + client_id),
        )

        self.train_loader = DataLoader(
            train_ds,
            batch_size=config["batch_size"],
            shuffle=True,
            num_workers=num_workers,
            pin_memory=(self.device.type == "cuda"),
        )
        self.val_loader = DataLoader(
            val_ds,
            batch_size=config["batch_size"],
            shuffle=False,
            num_workers=num_workers,
            pin_memory=(self.device.type == "cuda"),
        )

        use_amp = (
            config.get("use_mixed_precision", False)
            and self.device.type == "cuda"
        )
        self.scaler = torch.cuda.amp.GradScaler() if use_amp else None

        logger.info(
            "Client %d initialized | device=%s | train=%d | val=%d | amp=%s",
            client_id,
            self.device,
            n_train,
            n_val,
            use_amp,
        )

    def fit(
        self,
        parameters: List[np.ndarray],
        fit_config: dict,
    ) -> Tuple[List[np.ndarray], int, dict]:
        """Train the local model for one federation round.

        Args:
            parameters: Global model parameters from the server.
            fit_config: Round config dict; includes 'strategy', 'fedprox_mu',
                        'server_round'.

        Returns:
            Tuple of (updated_parameters, num_samples, metrics_dict).

        Notes:
            FedProx adds a proximal regularization term that keeps the local
            model close to the global model, counteracting client drift caused
            by non-IID data distributions.
        """
        set_model_parameters(self.model, parameters)
        strategy = fit_config.get("strategy", self.config["strategy"])
        mu = float(fit_config.get("fedprox_mu", self.config["fedprox_mu"]))
        local_epochs = self.config["local_epochs"]

        # Capture global parameters for proximal term BEFORE any updates
        global_params = [p.detach().clone() for p in self.model.parameters()]

        optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=self.config["learning_rate"],
        )
        criterion = nn.CrossEntropyLoss()

        self.model.train()
        total_loss = 0.0
        total_correct = 0
        total_samples = 0

        for epoch in range(local_epochs):
            epoch_loss = 0.0
            epoch_correct = 0
            epoch_samples = 0

            for batch in self.train_loader:
                images, labels = batch[0].to(self.device), batch[1].to(self.device)
                labels = labels.squeeze().long()

                optimizer.zero_grad()

                if self.scaler is not None:
                    with torch.cuda.amp.autocast():
                        outputs = self.model(images)
                        ce_loss = criterion(outputs, labels)
                        loss = self._compute_loss(
                            ce_loss, strategy, mu, global_params
                        )
                    self.scaler.scale(loss).backward()
                    self.scaler.step(optimizer)
                    self.scaler.update()
                else:
                    outputs = self.model(images)
                    ce_loss = criterion(outputs, labels)
                    loss = self._compute_loss(
                        ce_loss, strategy, mu, global_params
                    )
                    loss.backward()
                    optimizer.step()

                batch_size = images.size(0)
                preds = outputs.argmax(dim=1)
                epoch_loss += loss.item() * batch_size
                epoch_correct += (preds == labels).sum().item()
                epoch_samples += batch_size

            epoch_acc = epoch_correct / max(epoch_samples, 1)
            epoch_avg_loss = epoch_loss / max(epoch_samples, 1)

            if strategy == "fedprox":
                proximal_val = float(
                    (mu / 2) * sum(
                        torch.norm(p - p0) ** 2
                        for p, p0 in zip(self.model.parameters(), global_params)
                    )
                )
                logger.info(
                    "Client %d | epoch %d/%d | loss=%.4f | acc=%.4f | proximal=%.6f",
                    self.client_id, epoch + 1, local_epochs,
                    epoch_avg_loss, epoch_acc, proximal_val,
                )
            else:
                logger.info(
                    "Client %d | epoch %d/%d | loss=%.4f | acc=%.4f",
                    self.client_id, epoch + 1, local_epochs,
                    epoch_avg_loss, epoch_acc,
                )

            total_loss += epoch_loss
            total_correct += epoch_correct
            total_samples += epoch_samples

        train_loss = total_loss / max(total_samples, 1)
        train_acc = total_correct / max(total_samples, 1)

        metrics = {
            "train_loss": float(train_loss),
            "train_acc": float(train_acc),
            "client_id": float(self.client_id),
        }

        return get_model_parameters(self.model), len(self.train_loader.dataset), metrics

    def _compute_loss(
        self,
        ce_loss: torch.Tensor,
        strategy: str,
        mu: float,
        global_params: List[torch.Tensor],
    ) -> torch.Tensor:
        """Compute strategy-specific loss.

        Args:
            ce_loss: Cross-entropy loss tensor.
            strategy: 'fedavg', 'fedprox', or 'fedbn'.
            mu: Proximal penalty coefficient.
            global_params: Detached copy of global model parameters.

        Returns:
            Total loss tensor.

        Notes:
            FedBN uses standard CE loss because BN layers are kept local
            and not aggregated — no proximal term needed.
        """
        if strategy == "fedprox":
            proximal = (mu / 2) * sum(
                torch.norm(p - p0) ** 2
                for p, p0 in zip(self.model.parameters(), global_params)
            )
            return ce_loss + proximal
        # fedavg and fedbn both use standard CE
        return ce_loss

    def evaluate(
        self,
        parameters: List[np.ndarray],
        eval_config: dict,
    ) -> Tuple[float, int, dict]:
        """Evaluate the global model locally and save Grad-CAM saliency maps.

        Args:
            parameters: Global model parameters from the server.
            eval_config: Evaluation config dict; includes 'server_round'.

        Returns:
            Tuple of (val_loss, num_val_samples, metrics_dict).

        Notes:
            Saliency maps are saved to disk rather than returned through
            Flower metrics because Flower metrics only accepts scalar values.
            Arrays passed through metrics would silently fail or raise errors.
        """
        set_model_parameters(self.model, parameters)
        self.model.eval()

        criterion = nn.CrossEntropyLoss()
        total_loss = 0.0
        total_correct = 0
        total_samples = 0

        gradcam_images = None

        with torch.no_grad():
            for batch_idx, batch in enumerate(self.val_loader):
                images, labels = batch[0].to(self.device), batch[1].to(self.device)
                labels = labels.squeeze().long()

                outputs = self.model(images)
                loss = criterion(outputs, labels)
                preds = outputs.argmax(dim=1)

                batch_size = images.size(0)
                total_loss += loss.item() * batch_size
                total_correct += (preds == labels).sum().item()
                total_samples += batch_size

                # Capture first batch of up to 8 images for Grad-CAM
                if batch_idx == 0:
                    gradcam_images = images[:8].cpu()

        val_loss = total_loss / max(total_samples, 1)
        val_acc = total_correct / max(total_samples, 1)

        # Generate and save Grad-CAM saliency maps
        round_num = eval_config.get("server_round", 0)
        if gradcam_images is not None and len(gradcam_images) > 0:
            try:
                saliency_maps = generate_client_gradcam(
                    self.model, gradcam_images, self.device, self.config
                )
                save_path = (
                    pathlib.Path(self.config["output_dir"])
                    / "saliency"
                    / f"client_{self.client_id}_round_{round_num}.npy"
                )
                save_path.parent.mkdir(parents=True, exist_ok=True)
                np.save(save_path, saliency_maps)

                # Also save original images for grid visualization
                img_save_path = (
                    pathlib.Path(self.config["output_dir"])
                    / "saliency"
                    / f"client_{self.client_id}_round_{round_num}_images.npy"
                )
                np.save(img_save_path, gradcam_images.numpy())

                logger.info(
                    "Client %d | round %d | saliency saved to %s",
                    self.client_id, round_num, save_path,
                )
            except Exception as exc:
                logger.warning(
                    "Client %d | Grad-CAM failed: %s", self.client_id, exc
                )

        logger.info(
            "Client %d | round %d | val_loss=%.4f | val_acc=%.4f | samples=%d",
            self.client_id, round_num, val_loss, val_acc, total_samples,
        )

        metrics = {
            "val_loss": float(val_loss),
            "val_acc": float(val_acc),
            "client_id": float(self.client_id),
        }

        return float(val_loss), total_samples, metrics
