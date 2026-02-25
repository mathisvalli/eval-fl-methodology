"""Client definitions for FL training."""

from collections import OrderedDict
from typing import Callable, Dict, List, Tuple

import socket
import torch
import flwr as fl

from logging import INFO
from flwr.common.logger import log
from flwr.common.typing import NDArrays, Scalar
from flwr.common import Context

from torch import nn
from torch.utils.data import DataLoader
from omegaconf import DictConfig
from hydra.utils import instantiate

from artifacts.models import (
    extract_features,
    test,
    test_flair,
    train,
    train_flair,
    train_oort,
    train_oort_flair,
    compute_label_entropy,
    compute_label_entropy_flair,
)
from artifacts.utils import gmmparam_to_ndarrays, learn_gmm


# ==========================================================
# Base Client
# ==========================================================

class FedPFTClient(fl.client.NumPyClient):
    """Base client with frozen feature extractor."""

    def __init__(
        self,
        trainloader: DataLoader,
        testloader: DataLoader,
        feature_extractor: torch.nn.Module,
        num_classes: int,
        device: torch.device,
    ) -> None:

        self.trainloader = trainloader
        self.testloader = testloader
        self.feature_extractor = feature_extractor
        self.device = device

        self.classifier_head = nn.Linear(
            feature_extractor.hidden_dimension,
            num_classes,
        )

    # ------------------------------------------------------

    def get_parameters(self, config) -> NDArrays:
        return [
            val.cpu().numpy()
            for _, val in self.classifier_head.state_dict().items()
        ]

    def set_parameters(self, parameters: NDArrays) -> None:
        params_dict = zip(
            self.classifier_head.state_dict().keys(),
            parameters,
        )
        state_dict = OrderedDict(
            {k: torch.tensor(v) for k, v in params_dict}
        )
        self.classifier_head.load_state_dict(state_dict, strict=True)

    # ------------------------------------------------------
    # FedPFT (GMM-based)
    # ------------------------------------------------------

    def fit(
        self,
        parameters: NDArrays,
        config: Dict[str, Scalar],
    ) -> Tuple[NDArrays, int, Dict]:

        features, labels = extract_features(
            self.trainloader,
            self.feature_extractor,
            self.device,
        )

        gmm_list = learn_gmm(
            features=features,
            labels=labels,
            n_mixtures=int(config["n_mixtures"]),
            cov_type=str(config["cov_type"]),
            seed=int(config["seed"]),
            tol=float(config["tol"]),
            max_iter=int(config["max_iter"]),
        )

        arrays = [
            array
            for gmm in gmm_list
            for array in gmmparam_to_ndarrays(gmm)
        ]

        return arrays, 0, {}

    # ------------------------------------------------------

    def evaluate(
        self,
        parameters: NDArrays,
        config: Dict[str, Scalar],
    ) -> Tuple[float, int, Dict]:

        self.set_parameters(parameters)

        (
            loss,
            accuracy,
            _,
            _,
            f1,
            hamming,
            subset_acc,
            balanced_accuracy,
            top5_accuracy,
        ) = test(
            self.classifier_head,
            self.testloader,
            self.feature_extractor,
            self.device,
        )

        return loss, len(self.testloader.dataset), {
            "accuracy": accuracy,
            "f1": f1,
            "hamming": hamming,
            "subset_acc": subset_acc,
            "balanced_accuracy": balanced_accuracy,
            "top5_accuracy": top5_accuracy,
        }


# ==========================================================
# FedAvg / FedProx
# ==========================================================

class FedAvgClient(FedPFTClient):

    def fit(self, parameters, config):
        self.set_parameters(parameters)

        opt = torch.optim.AdamW(
            self.classifier_head.parameters(),
            lr=float(config["lr"]),
        )

        train(
            classifier_head=self.classifier_head,
            dataloader=self.trainloader,
            feature_extractor=self.feature_extractor,
            device=self.device,
            max_images=int(config["max_images"]),
            num_epochs=int(config["num_epochs"]),
            opt=opt,
        )

        return (
            self.get_parameters({}),
            len(self.trainloader.dataset),
            {"device_info": socket.gethostname()},
        )


class FedProxClient(FedPFTClient):

    def fit(self, parameters, config):
        self.set_parameters(parameters)

        global_params = [
            p.clone().detach()
            for p in self.classifier_head.parameters()
        ]

        opt = torch.optim.AdamW(
            self.classifier_head.parameters(),
            lr=float(config["lr"]),
        )

        train(
            classifier_head=self.classifier_head,
            dataloader=self.trainloader,
            feature_extractor=self.feature_extractor,
            device=self.device,
            max_images=int(config["max_images"]),
            num_epochs=int(config["num_epochs"]),
            opt=opt,
            proximal_mu=float(config.get("proximal_mu", 0.0)),
            global_params=global_params,
        )

        return (
            self.get_parameters({}),
            len(self.trainloader.dataset),
            {"device_info": socket.gethostname()},
        )


# ==========================================================
# Flair (Multi-label)
# ==========================================================

class FlairClient(FedPFTClient):

    def fit(self, parameters, config):
        self.set_parameters(parameters)

        opt = torch.optim.AdamW(
            self.classifier_head.parameters(),
            lr=float(config["lr"]),
        )

        train_flair(
            classifier_head=self.classifier_head,
            dataloader=self.trainloader,
            feature_extractor=self.feature_extractor,
            device=self.device,
            num_epochs=int(config["num_epochs"]),
            max_images=int(config["max_images"]),
            opt=opt,
        )

        return (
            self.get_parameters({}),
            len(self.trainloader.dataset),
            {"device_info": socket.gethostname()},
        )

    def evaluate(self, parameters, config):
        self.set_parameters(parameters)

        results = test_flair(
            self.classifier_head,
            self.testloader,
            self.feature_extractor,
            self.device,
        )

        loss = results[0]

        return loss, len(self.testloader.dataset), {
            "loss": results[0],
            "precision": results[1],
            "recall": results[2],
            "f1": results[3],
            "average_precision": results[4],
            "hamming": results[9],
            "subset_acc": results[10],
        }


# ==========================================================
# Oort Variants
# ==========================================================

class OortFedAvgClient(FedPFTClient):

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.label_entropy = compute_label_entropy(self.trainloader)

    def fit(self, parameters, config):
        self.set_parameters(parameters)

        opt = torch.optim.AdamW(
            self.classifier_head.parameters(),
            lr=float(config["lr"]),
        )

        utility, cost = train_oort(
            classifier_head=self.classifier_head,
            dataloader=self.trainloader,
            feature_extractor=self.feature_extractor,
            device=self.device,
            max_images=int(config["max_images"]),
            num_epochs=int(config["num_epochs"]),
            opt=opt,
            label_entropy=self.label_entropy,
        )

        return (
            self.get_parameters({}),
            len(self.trainloader.dataset),
            {
                "utility": utility,
                "cost": cost,
                "label_entropy": self.label_entropy,
                "device_info": socket.gethostname(),
            },
        )


class OortFedProxClient(OortFedAvgClient):

    def fit(self, parameters, config):
        self.set_parameters(parameters)

        global_params = [
            p.clone().detach()
            for p in self.classifier_head.parameters()
        ]

        opt = torch.optim.AdamW(
            self.classifier_head.parameters(),
            lr=float(config["lr"]),
        )

        utility, cost = train_oort(
            classifier_head=self.classifier_head,
            dataloader=self.trainloader,
            feature_extractor=self.feature_extractor,
            device=self.device,
            max_images=int(config["max_images"]),
            num_epochs=int(config["num_epochs"]),
            opt=opt,
            proximal_mu=float(config.get("proximal_mu", 0.0)),
            global_params=global_params,
            label_entropy=self.label_entropy,
        )

        return (
            self.get_parameters({}),
            len(self.trainloader.dataset),
            {
                "utility": utility,
                "cost": cost,
                "label_entropy": self.label_entropy,
                "device_info": socket.gethostname(),
            },
        )


# ==========================================================
# Client Factory
# ==========================================================

def generate_client_fn(
    client_cfg: DictConfig,
    trainloaders: List[DataLoader],
    testloaders: List[DataLoader],
    feature_extractor: torch.nn.Module,
    num_classes: int,
    device: torch.device,
) -> Callable[[Context], fl.client.Client]:

    def client_fn(context: Context):

        partition_id = context.node_config.get(
            "partition-id",
            context.node_id,
        )

        client = instantiate(
            client_cfg,
            trainloader=trainloaders[int(partition_id)],
            testloader=testloaders[int(partition_id)],
            feature_extractor=feature_extractor,
            num_classes=num_classes,
            device=device,
        )

        return client.to_client()

    return client_fn