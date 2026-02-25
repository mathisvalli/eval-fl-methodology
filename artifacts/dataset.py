"""Dataset creation utilities."""

from typing import Callable, Dict
from logging import INFO, DEBUG
import json
import random
import time

import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision import transforms

from flwr.common.logger import log
from flwr_datasets.federated_dataset import FederatedDataset
from flwr_datasets.partitioner import (
    DirichletPartitioner,
    NaturalIdPartitioner,
    GroupedNaturalIdPartitioner,
)
from flwr_datasets.utils import divide_dataset
from sklearn.preprocessing import MultiLabelBinarizer


# ==========================================================
# Standard Dataset (Single-label)
# ==========================================================

class Dataset:
    """Federated dataset wrapper."""

    def __init__(
        self,
        dataset: str,
        num_clients: int,
        batch_size: int,
        dirichlet_alpha: float,
        partition_by: str,
        partitioner_type: str,
        image_column_name: str,
        transform: transforms.Compose,
        image_input_size: int,
        seed: int = 0,
        split_size: float = 0.8,
        cache_dir: str = None,
        **kwargs,
    ) -> None:

        self.dataset = dataset
        self.num_clients = num_clients
        self.batch_size = batch_size
        self.dirichlet_alpha = dirichlet_alpha
        self.partition_by = partition_by
        self.partitioner_type = partitioner_type
        self.image_column_name = image_column_name
        self.transform = transform
        self.image_input_size = image_input_size
        self.seed = seed
        self.split_size = split_size
        self.cache_dir = cache_dir
        self.kwargs = kwargs

    # ------------------------------------------------------

    def get_loaders(self):

        if self.partitioner_type == "dirichlet":
            partitioner = DirichletPartitioner(
                num_partitions=self.num_clients,
                partition_by=self.partition_by,
                alpha=self.dirichlet_alpha,
                min_partition_size=10,
                self_balancing=True,
            )

        elif self.partitioner_type == "natural_id":
            partitioner = NaturalIdPartitioner(
                partition_by=self.partition_by
            )

        elif self.partitioner_type == "country211":
            partitioner = GroupedNaturalIdPartitioner(
                partition_by=self.partition_by,
                group_size=4,
                sort_unique_ids=True,
                mode="allow-smaller",
            )

        else:
            raise ValueError(
                f"Unsupported partitioner type: {self.partitioner_type}"
            )

        fds = FederatedDataset(
            dataset=self.dataset,
            partitioners={"train": partitioner},
            cache_dir=self.cache_dir,
        )

        trainloaders, testloaders = [], []

        for partition_id in range(self.num_clients):
            partition = fds.load_partition(partition_id)
            partition = partition.with_transform(
                self.apply_batch_transforms()
            )

            if len(partition) < 10:
                train_partition = partition
                test_partition = partition
            else:
                partition = partition.train_test_split(
                    train_size=self.split_size,
                    seed=self.seed,
                )
                train_partition = partition["train"]
                test_partition = partition["test"]

            trainloaders.append(
                DataLoader(train_partition, batch_size=self.batch_size)
            )
            testloaders.append(
                DataLoader(test_partition, batch_size=self.batch_size)
            )

        # Centralized evaluation split
        fds_central = FederatedDataset(
            dataset=self.dataset,
            partitioners={"train": 10},
            cache_dir=self.cache_dir,
        )

        centralized_data = fds_central.load_split("test")
        centralized_data = centralized_data.with_transform(
            self.apply_batch_transforms()
        )

        useless_data, centralized_data = divide_dataset(
            dataset=centralized_data,
            division=[0.9, 0.1],
        )

        lengths = [len(loader.dataset) for loader in trainloaders]

        log(INFO, f"Dirichlet alpha: {self.dirichlet_alpha}")

        for idx, L in enumerate(lengths):
            log(INFO, f"[Client {idx:02d}] trainloader size = {L}")

        log(INFO, f"Average size: {np.mean(lengths):.2f} ± {np.std(lengths):.2f}")

        return trainloaders, testloaders, centralized_data

    # ------------------------------------------------------

    def apply_batch_transforms(self) -> Callable[[Dict], Dict]:

        def batch_transform(batch):
            batch_img = []

            for img in batch[self.image_column_name]:
                img = img.resize(
                    (self.image_input_size, self.image_input_size)
                )
                if img.mode == "L":
                    img = img.convert("RGB")

                img = img.convert("RGB")
                img = self.transform(img)
                batch_img.append(img)

            batch_label = list(batch[self.partition_by])

            return {"img": batch_img, "label": batch_label}

        return batch_transform


# ==========================================================
# Flair Dataset (Multi-label)
# ==========================================================

def create_balanced_subset(
    centralized_data,
    num_classes,
    limit_per_label=20,
):

    label_to_indices = {l: [] for l in range(num_classes)}

    for idx, example in enumerate(centralized_data):
        labels = example["label"]
        for label_id in range(num_classes):
            if labels[label_id] == 1:
                label_to_indices[label_id].append(idx)

    selected_indices = set()

    for label_id in range(num_classes):
        indices = label_to_indices[label_id]
        random.shuffle(indices)
        selected_indices.update(indices[:limit_per_label])

    return [centralized_data[i] for i in selected_indices]


# ----------------------------------------------------------

class Datasetflair:

    def __init__(
        self,
        dataset: str,
        num_classes: int,
        num_clients: int,
        batch_size: int,
        dirichlet_alpha: float,
        partition_by: str,
        partitioner_type: str,
        image_column_name: str,
        transform: transforms.Compose,
        image_input_size: int,
        seed: int = 0,
        cache_dir: str = None,
        **kwargs,
    ) -> None:

        self.dataset = dataset
        self.num_classes = num_classes
        self.num_clients = num_clients
        self.batch_size = batch_size
        self.dirichlet_alpha = dirichlet_alpha
        self.partition_by = partition_by
        self.partitioner_type = partitioner_type
        self.image_column_name = image_column_name
        self.transform = transform
        self.image_input_size = image_input_size
        self.seed = seed
        self.cache_dir = cache_dir

        self.mlb = MultiLabelBinarizer()
        self._fit_mlb()

    # ------------------------------------------------------

    def _fit_mlb(self):
        possible_labels = self._get_possible_labels()
        self.mlb.fit([possible_labels])

    def _get_possible_labels(self):

        if self.num_classes == 17:
            return [
                "structure", "equipment", "material", "outdoor",
                "plant", "food", "animal", "liquid", "art",
                "interior_room", "light", "recreation",
                "celebration", "fire", "music", "games", "religion"
            ]

        if self.num_classes == 1628:
            with open(
                "artifacts/conf/dataset/flair_fine_grained_labels_list.txt",
                "r",
            ) as file:
                return json.load(file)

        raise ValueError("Unsupported number of classes")

    # ------------------------------------------------------

    def get_loaders(self):

        if self.partitioner_type == "dirichlet":
            partitioner = DirichletPartitioner(
                num_partitions=self.num_clients,
                partition_by=self.partition_by,
                alpha=self.dirichlet_alpha,
                min_partition_size=10,
                self_balancing=True,
            )
        elif self.partitioner_type == "natural_id":
            partitioner = NaturalIdPartitioner(
                partition_by="user_id"
            )
        else:
            raise ValueError(
                f"Unsupported partitioner type: {self.partitioner_type}"
            )

        fds = FederatedDataset(
            dataset=self.dataset,
            partitioners={"train": partitioner},
            cache_dir=self.cache_dir,
        )

        trainloaders, testloaders = [], []

        for partition_id in range(self.num_clients):

            partition = fds.load_partition(partition_id)
            partition = partition.with_transform(
                self.apply_batch_transforms()
            )

            trainloaders.append(
                DataLoader(partition, batch_size=self.batch_size)
            )
            testloaders.append(
                DataLoader(partition, batch_size=self.batch_size)
            )

        fds_central = FederatedDataset(
            dataset=self.dataset,
            partitioners={"train": 10},
            cache_dir=self.cache_dir,
        )

        centralized_data = fds_central.load_split("test")
        centralized_data = centralized_data.with_transform(
            self.apply_batch_transforms()
        )

        _, centralized_data = divide_dataset(
            dataset=centralized_data,
            division=[0.8, 0.2],
        )

        balanced_subset = create_balanced_subset(
            centralized_data,
            self.num_classes,
            limit_per_label=20,
        )

        lengths = [len(loader.dataset) for loader in trainloaders]

        log(INFO, f"Dirichlet alpha: {self.dirichlet_alpha}")
        log(INFO, f"Average size: {np.mean(lengths):.2f}")

        return trainloaders, testloaders, balanced_subset

    # ------------------------------------------------------

    def apply_batch_transforms(self) -> Callable[[Dict], Dict]:

        def batch_transform(batch):

            batch_img = []

            for img in batch[self.image_column_name]:
                img = img.resize(
                    (self.image_input_size, self.image_input_size)
                )

                if img.mode == "L":
                    img = img.convert("RGB")

                img = self.transform(img)
                batch_img.append(img)

            batch_label = batch[self.partition_by]

            transformed_labels = [
                self.mlb.transform([labels])[0]
                for labels in batch_label
            ]

            batch_label = torch.tensor(
                np.array(transformed_labels)
            ).float()

            return {"img": batch_img, "label": batch_label}

        return batch_transform