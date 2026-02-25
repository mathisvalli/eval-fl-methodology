"""FedPFT and Oort-based strategies."""

from typing import Dict, List, Optional, Tuple, Union
from logging import INFO

import torch
from torch.utils.data import DataLoader
from sklearn.mixture import GaussianMixture as GMM

import flwr as fl
from flwr.common import (
    FitRes,
    Parameters,
    Scalar,
    ndarrays_to_parameters,
    parameters_to_ndarrays,
)
from flwr.server.client_proxy import ClientProxy
from flwr.server.strategy import FedAvg, FedProx, FedYogi
from flwr.common.logger import log
from omegaconf import DictConfig

from artifacts.custom_client_manager import OortCustomClientManager
from artifacts.models import train
from artifacts.utils import chunks, ndarrays_to_gmmparam


# ==========================================================
# FedPFT Strategy
# ==========================================================

class FedPFT(FedAvg):
    """
    Implementation of FedPFT:
    https://arxiv.org/abs/2402.01862
    """

    def __init__(
        self,
        *args,
        num_classes: int,
        feature_dimension: int,
        server_opt: DictConfig,
        server_batch_size: int,
        num_epochs: int,
        device: torch.device,
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)

        self.num_classes = num_classes
        self.feature_dimension = feature_dimension
        self.server_opt = server_opt
        self.server_batch_size = server_batch_size
        self.num_epochs = num_epochs
        self.device = device

    # ------------------------------------------------------

    def aggregate_fit(
        self,
        server_round: int,
        results: List[Tuple[ClientProxy, FitRes]],
        failures: List[Union[Tuple[ClientProxy, FitRes], BaseException]],
    ) -> Tuple[Optional[Parameters], Dict[str, Scalar]]:

        if not self.accept_failures and failures:
            raise RuntimeError("Failures occurred and accept_failures=False")

        config = self.on_fit_config_fn(server_round) if self.on_fit_config_fn else {}

        synthetic_dataset = []

        for _, fit_res in results:

            ndarrays = parameters_to_ndarrays(fit_res.parameters)
            gmm_params = [
                ndarrays_to_gmmparam(arr)
                for arr in chunks(ndarrays, 5)
            ]

            for gmm_param in gmm_params:

                gmm = GMM(
                    n_components=int(config["n_mixtures"]),
                    covariance_type=config["cov_type"],
                    random_state=int(config["seed"]),
                    tol=float(config["tol"]),
                    max_iter=int(config["max_iter"]),
                )

                gmm.means_ = gmm_param.means.astype("float32")
                gmm.weights_ = gmm_param.weights.astype("float32")
                gmm.covariances_ = gmm_param.covariances.astype("float32")

                syn_features, _ = gmm.sample(gmm_param.num_samples)

                syn_features = torch.tensor(
                    syn_features, dtype=torch.float32
                )
                labels = torch.tensor(
                    [int(gmm_param.label)] * int(gmm_param.num_samples)
                )

                synthetic_dataset.extend(
                    [{"img": f, "label": l} for f, l in zip(syn_features, labels)]
                )

        synthetic_loader = DataLoader(
            synthetic_dataset,
            batch_size=self.server_batch_size,
            shuffle=True,
        )

        classifier_head = torch.nn.Linear(
            self.feature_dimension,
            self.num_classes,
        )

        opt = torch.optim.AdamW(
            classifier_head.parameters(),
            lr=self.server_opt.lr,
        )

        train(
            classifier_head=classifier_head,
            dataloader=synthetic_loader,
            opt=opt,
            num_epochs=self.num_epochs,
            device=self.device,
            max_images=len(synthetic_dataset),
        )

        params = [
            val.cpu().numpy()
            for _, val in classifier_head.state_dict().items()
        ]

        return ndarrays_to_parameters(params), {}


# ==========================================================
# Oort-Aware Strategies
# ==========================================================

class _OortMixin:
    """Shared logic for updating Oort client metrics."""

    def _update_oort_metrics(self, results):

        if not isinstance(self.client_manager, OortCustomClientManager):
            return

        for client_proxy, fit_res in results:
            cid = client_proxy.cid
            utility = fit_res.metrics.get("utility", 1.0)
            cost = fit_res.metrics.get("cost", 1.0)

            self.client_manager.update_client_metrics(
                cid,
                utility,
                cost,
            )


class OortFedAvg(_OortMixin, FedAvg):

    def __init__(self, *args, client_manager=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.client_manager = client_manager

    def aggregate_fit(self, server_round, results, failures):
        self._update_oort_metrics(results)
        return super().aggregate_fit(server_round, results, failures)


class OortFedProx(_OortMixin, FedProx):

    def __init__(self, *args, client_manager=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.client_manager = client_manager

    def aggregate_fit(self, server_round, results, failures):
        self._update_oort_metrics(results)
        return super().aggregate_fit(server_round, results, failures)


class OortFedYogi(_OortMixin, FedYogi):

    def __init__(self, *args, client_manager=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.client_manager = client_manager

    def aggregate_fit(self, server_round, results, failures):
        self._update_oort_metrics(results)
        return super().aggregate_fit(server_round, results, failures)