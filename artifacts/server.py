"""Server-side evaluation and configuration utilities."""

from typing import Callable, Dict, List, Tuple, Optional
from collections import OrderedDict

import torch
from torch import nn
from torch.utils.data import DataLoader

from flwr.common.typing import NDArrays, Scalar
from flwr.common import Metrics, ndarrays_to_parameters
from artifacts.models import test, test_flair


# ==========================================================
# Fit Config Generators
# ==========================================================

def fedpft_get_on_fit_config_fn(
    n_mixtures: int,
    cov_type: str,
    seed: int,
    tol: float,
    max_iter: int,
) -> Callable[[int], Dict[str, str]]:
    """Return FedPFT client config function."""

    def fit_config(server_round: int) -> Dict[str, str]:
        return {
            "n_mixtures": str(n_mixtures),
            "cov_type": cov_type,
            "seed": str(seed),
            "tol": str(tol),
            "max_iter": str(max_iter),
        }

    return fit_config


def fedavg_get_on_fit_config_fn(
    learning_rate: float,
    num_epochs: int,
    max_images: int,
) -> Callable[[int], Dict[str, str]]:
    """Return FedAvg/FedProx client config function."""

    def fit_config(server_round: int) -> Dict[str, str]:
        return {
            "lr": str(learning_rate),
            "num_epochs": str(num_epochs),
            "max_images": str(max_images),
        }

    return fit_config


# ==========================================================
# Weighted Metric Aggregation
# ==========================================================

def weighted_average(
    metrics: List[Tuple[int, Metrics]]
) -> Metrics:
    """Aggregate metrics with weighted average."""

    total_examples = sum(n for n, _ in metrics)

    weighted = {}

    for num_examples, metric in metrics:
        for key, value in metric.items():
            weighted[key] = weighted.get(key, 0.0) + \
                num_examples * float(value)

    for key in weighted:
        weighted[key] /= total_examples

    with open("weighted_metrics.txt", "a") as f:
        f.write(f"Total examples: {total_examples}\n")
        for k, v in weighted.items():
            f.write(f"{k}: {v}\n")
        f.write("\n")

    return weighted


# ==========================================================
# Server-side Evaluation
# ==========================================================

def get_evaluate_fn(
    model: torch.nn.Module,
    centralized_data,
    dataset_name: str,
    num_classes: int,
    device: torch.device,
):
    """Return server-side evaluation function."""

    feature_extractor = model
    val_loader = DataLoader(centralized_data, batch_size=16)

    classifier_head = nn.Linear(
        feature_extractor.hidden_dimension,
        num_classes,
    )

    def evaluate(
        server_round: int,
        parameters: NDArrays,
        config: Dict[str, Scalar],
    ) -> Optional[Tuple[float, Dict[str, Scalar]]]:

        # Load classifier parameters
        state_dict = OrderedDict(
            {
                k: torch.tensor(v)
                for k, v in zip(
                    classifier_head.state_dict().keys(),
                    parameters,
                )
            }
        )
        classifier_head.load_state_dict(state_dict, strict=True)

        if dataset_name == "flair":

            (
                loss,
                micro_precision,
                micro_recall,
                micro_f1,
                micro_ap,
                macro_precision,
                macro_recall,
                macro_f1,
                macro_ap,
                hamming,
                subset_acc,
            ) = test_flair(
                classifier_head=classifier_head,
                dataloader=val_loader,
                feature_extractor=feature_extractor,
                device=device,
            )

            metrics = {
                "loss": loss,
                "micro_precision": micro_precision,
                "micro_recall": micro_recall,
                "micro_f1": micro_f1,
                "micro_average_precision": micro_ap,
                "macro_precision": macro_precision,
                "macro_recall": macro_recall,
                "macro_f1": macro_f1,
                "macro_average_precision": macro_ap,
                "hamming": hamming,
                "subset_acc": subset_acc,
            }

        else:

            (
                loss,
                accuracy,
                precision,
                recall,
                f1,
                hamming,
                subset_acc,
                balanced_accuracy,
                top5_accuracy,
            ) = test(
                classifier_head=classifier_head,
                dataloader=val_loader,
                feature_extractor=feature_extractor,
                device=device,
            )

            metrics = {
                "loss": loss,
                "accuracy": accuracy,
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "hamming": hamming,
                "subset_acc": subset_acc,
                "balanced_accuracy": balanced_accuracy,
                "top5_accuracy": top5_accuracy,
            }

        with open("metrics.txt", "a") as f:
            f.write(f"Round {server_round}: {metrics}\n")

        return loss, metrics

    return evaluate


# ==========================================================
# Initial Parameters (Legacy Helper)
# ==========================================================

def get_initial_parameters(
    model: torch.nn.Module,
    num_classes: int,
):
    """Return randomly initialized classifier head parameters."""

    classifier_head = nn.Linear(
        model.hidden_dimension,
        num_classes,
    )

    params = [
        val.cpu().numpy()
        for _, val in classifier_head.state_dict().items()
    ]

    return ndarrays_to_parameters(params)