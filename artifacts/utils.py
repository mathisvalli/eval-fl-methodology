"""Utility functions."""

from dataclasses import dataclass
from typing import List, Iterable
import os
import re
import shutil
from glob import glob

import numpy as np
from numpy.typing import NDArray
from sklearn.mixture import GaussianMixture
import psutil


# ==========================================================
# GMM Utilities
# ==========================================================

@dataclass
class GMMParameters:
    """Container for GMM parameters."""

    label: NDArray
    means: NDArray
    weights: NDArray
    covariances: NDArray
    num_samples: NDArray


def gmmparam_to_ndarrays(gmm: GMMParameters) -> List[NDArray]:
    return [
        gmm.label,
        gmm.means,
        gmm.weights,
        gmm.covariances,
        gmm.num_samples,
    ]


def ndarrays_to_gmmparam(ndarrays: Iterable[NDArray]) -> GMMParameters:
    return GMMParameters(
        label=ndarrays[0],
        means=ndarrays[1],
        weights=ndarrays[2],
        covariances=ndarrays[3],
        num_samples=ndarrays[4],
    )


def learn_gmm(
    features: NDArray,
    labels: NDArray,
    n_mixtures: int,
    cov_type: str,
    seed: int,
    tol: float = 1e-12,
    max_iter: int = 1000,
) -> List[GMMParameters]:
    """Fit one GMM per class label."""

    gmm_list = []

    for label in np.unique(labels):
        cond_features = features[label == labels]

        if len(cond_features) <= n_mixtures:
            continue

        gmm = GaussianMixture(
            n_components=n_mixtures,
            covariance_type=cov_type,
            random_state=seed,
            tol=tol,
            max_iter=max_iter,
        )

        gmm.fit(cond_features)

        gmm_list.append(
            GMMParameters(
                label=np.array(label),
                means=gmm.means_.astype("float16"),
                weights=gmm.weights_.astype("float16"),
                covariances=gmm.covariances_.astype("float16"),
                num_samples=np.array(len(cond_features)),
            )
        )

    return gmm_list


def chunks(lst, chunk_size):
    """Yield successive chunk_size-sized chunks from list."""
    for i in range(0, len(lst), chunk_size):
        yield lst[i:i + chunk_size]


# ==========================================================
# Log Filename Utilities
# ==========================================================

def extract_name(full_name: str) -> str:
    return full_name.split(".")[-1]


def camel_to_snake(name: str) -> str:
    s1 = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", name)
    return s1.lower()


def sanitize_filename(filename: str) -> str:
    invalid_chars = r'<>:"/\|?*'
    for char in invalid_chars:
        filename = filename.replace(char, "_")

    return re.sub(r"[^A-Za-z0-9_\-\.]", "", filename)


def generate_log_filename(cfg) -> str:
    model_name = extract_name(cfg.model.feature_extractor._target_)
    dataset_name = cfg.dataset.name
    strategy_name = extract_name(cfg.strategy._target_)

    strategy_name_snake = camel_to_snake(strategy_name)

    filename = (
        f"DATASET_{dataset_name}_"
        f"MODEL_{model_name}_"
        f"STRATEGY_{strategy_name_snake}.log"
    )

    return sanitize_filename(filename)


# ==========================================================
# Output Directory Utilities
# ==========================================================

def read_output_dir_from_file(
    filename: str = "output_dir.txt"
) -> str:

    file_path = os.path.join(os.getcwd(), filename)

    if not os.path.exists(file_path):
        raise FileNotFoundError(file_path)

    with open(file_path, "r") as f:
        lines = f.readlines()

    if not lines:
        raise ValueError(f"{filename} is empty.")

    return lines[-1].strip()


def write_output_dir_to_file(
    output_dir: str,
    filename: str = "output_dir.txt",
):

    file_path = os.path.join(os.getcwd(), filename)

    with open(file_path, "a") as f:
        f.write(f"{output_dir}\n")


def move_files_to_output_dir(
    file_extensions: List[str],
    output_dir_file: str = "output_dir.txt",
):

    output_dir = read_output_dir_from_file(output_dir_file)

    os.makedirs(output_dir, exist_ok=True)

    working_dir = os.getcwd()

    for ext in file_extensions:
        pattern = os.path.join(working_dir, f"*{ext}")
        for file_path in glob(pattern):

            file_name = os.path.basename(file_path)

            if file_name == output_dir_file:
                continue

            dest_path = os.path.join(output_dir, file_name)
            shutil.move(file_path, dest_path)


# ==========================================================
# Network Usage Tracking
# ==========================================================

def get_network_usage(server_round: int) -> None:
    """Append network I/O counters to file."""

    net_io = psutil.net_io_counters(pernic=True, nowrap=True)

    with open("network_usage.txt", "a") as f:
        f.write(f"{server_round}, {net_io}\n")