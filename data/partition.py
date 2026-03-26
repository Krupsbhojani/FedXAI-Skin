"""Non-IID data partitioning for federated learning simulation.

Uses Dirichlet distribution to create heterogeneous label distributions
across clients, mimicking real-world hospital data skew.
"""

import logging
import pathlib
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import Dataset, Subset
from torchvision import transforms

logger = logging.getLogger(__name__)


def _build_transform(img_size: int) -> transforms.Compose:
    """Build the standard ImageNet-normalized transform for EfficientNet input.

    Args:
        img_size: Target image size (square).

    Returns:
        A torchvision Compose transform pipeline.

    Notes:
        ImageNet statistics are used because EfficientNet-B0 is pretrained
        on ImageNet. Using the same normalization is critical for transfer
        learning convergence.
    """
    return transforms.Compose([
        transforms.Resize((img_size, img_size),
                          interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])


def get_client_datasets(config: dict) -> List[Subset]:
    """Partition the DermaMNIST training set across clients using Dirichlet sampling.

    Args:
        config: Configuration dict loaded from config.yaml.

    Returns:
        List of Subset objects, one per client, with non-IID label distributions.

    Notes:
        The Dirichlet alpha controls heterogeneity: lower alpha = more skew.
        This mimics real-world multi-hospital settings where each site
        specializes in different skin condition subtypes.
    """
    from medmnist import DermaMNIST

    num_clients: int = config["num_clients"]
    num_classes: int = config["num_classes"]
    alpha: float = config["dirichlet_alpha"]
    seed: int = config["seed"]
    output_dir = pathlib.Path(config["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    transform = _build_transform(config["img_size"])

    logger.info("Loading DermaMNIST training split...")
    dataset = DermaMNIST(split="train", transform=transform, download=True)

    # Labels have shape (N, 1) — squeeze to (N,)
    labels = np.array(dataset.labels).squeeze()
    n_samples = len(labels)
    logger.info("Total training samples: %d", n_samples)

    # Dirichlet partition
    rng = np.random.default_rng(seed)
    proportions = rng.dirichlet(
        alpha=[alpha] * num_classes,
        size=num_clients,
    )  # shape: (num_clients, num_classes)

    # Build per-client index lists
    client_indices: List[List[int]] = [[] for _ in range(num_clients)]

    for class_idx in range(num_classes):
        class_sample_indices = np.where(labels == class_idx)[0]
        rng.shuffle(class_sample_indices)

        # Determine chunk sizes proportional to Dirichlet draws
        class_props = proportions[:, class_idx]
        class_props = class_props / class_props.sum()  # re-normalize
        splits = (class_props * len(class_sample_indices)).astype(int)

        # Adjust for rounding: ensure total == len(class_sample_indices)
        remainder = len(class_sample_indices) - splits.sum()
        for i in range(remainder):
            splits[i % num_clients] += 1

        start = 0
        for client_i, count in enumerate(splits):
            client_indices[client_i].extend(
                class_sample_indices[start : start + count].tolist()
            )
            start += count

    # Log per-client class distributions
    class_distribution: Dict[int, np.ndarray] = {}
    for client_i, indices in enumerate(client_indices):
        client_labels = labels[indices]
        counts = np.bincount(client_labels, minlength=num_classes)
        class_distribution[client_i] = counts
        logger.info(
            "Client %d | samples=%d | class_counts=%s",
            client_i,
            len(indices),
            dict(enumerate(counts.tolist())),
        )

    # Save partition distribution plot
    _save_partition_plot(class_distribution, num_classes, output_dir)

    subsets = [
        Subset(dataset, indices) for indices in client_indices
    ]
    return subsets


def get_val_dataset(config: dict) -> Dataset:
    """Load the DermaMNIST validation split for centralized evaluation.

    Args:
        config: Configuration dict loaded from config.yaml.

    Returns:
        Full DermaMNIST validation dataset (not partitioned).

    Notes:
        Centralized validation ensures all strategies are evaluated on
        the same held-out distribution, enabling fair comparison.
    """
    from medmnist import DermaMNIST

    transform = _build_transform(config["img_size"])
    dataset = DermaMNIST(split="val", transform=transform, download=True)
    logger.info("Validation dataset loaded: %d samples", len(dataset))
    return dataset


def _save_partition_plot(
    class_distribution: Dict[int, np.ndarray],
    num_classes: int,
    output_dir: pathlib.Path,
) -> None:
    """Save a stacked bar chart visualizing the non-IID partition.

    Args:
        class_distribution: {client_id: array of per-class counts}.
        num_classes: Number of classes.
        output_dir: Directory to save the plot.

    Notes:
        This plot is the primary visual proof that the Dirichlet partition
        creates genuine label skew across clients.
    """
    class_names = [
        "Actinic keratosis",
        "Basal cell carcinoma",
        "Benign keratosis",
        "Dermatofibroma",
        "Melanoma",
        "Melanocytic nevi",
        "Vascular lesion",
    ]
    colors = plt.cm.Set3(np.linspace(0, 1, num_classes))

    num_clients = len(class_distribution)
    fig, ax = plt.subplots(figsize=(max(8, num_clients * 1.5), 6))

    bottoms = np.zeros(num_clients)
    x = np.arange(num_clients)

    for class_idx in range(num_classes):
        counts = np.array([
            class_distribution[c][class_idx] for c in range(num_clients)
        ])
        ax.bar(
            x,
            counts,
            bottom=bottoms,
            color=colors[class_idx],
            label=class_names[class_idx] if class_idx < len(class_names) else f"Class {class_idx}",
            edgecolor="white",
            linewidth=0.5,
        )
        bottoms += counts

    ax.set_xlabel("Hospital client", fontsize=12)
    ax.set_ylabel("Sample count", fontsize=12)
    ax.set_title(
        "Non-IID data distribution across hospital clients\n"
        f"(Dirichlet alpha={class_distribution[0].sum()})",
        fontsize=13,
    )
    ax.set_xticks(x)
    ax.set_xticklabels([f"Client {i}" for i in range(num_clients)])
    ax.legend(
        loc="upper right",
        fontsize=8,
        title="Skin lesion class",
        title_fontsize=9,
    )
    ax.grid(axis="y", alpha=0.3)

    save_path = output_dir / "partition_distribution.png"
    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("Partition distribution plot saved to %s", save_path)


if __name__ == "__main__":
    import yaml

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(name)s | %(levelname)s | %(message)s",
    )

    with open("config.yaml", "r") as f:
        cfg = yaml.safe_load(f)

    logger.info("=== Partition summary ===")
    client_datasets = get_client_datasets(cfg)

    print("\nPartition summary:")
    print(f"{'Client':<8} {'Samples':>8}")
    print("-" * 18)
    for i, ds in enumerate(client_datasets):
        print(f"{i:<8} {len(ds):>8}")
    print(f"\nTotal: {sum(len(d) for d in client_datasets)} samples")
    print(f"Plot saved to {cfg['output_dir']}partition_distribution.png")
