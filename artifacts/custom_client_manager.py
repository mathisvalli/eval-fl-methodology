"""Custom Flower client managers (Random + Oort-based)."""

import random
import time
from typing import List, Optional

import flwr as fl
from flwr.server.client_proxy import ClientProxy
from flwr.server.client_manager import SimpleClientManager
from flwr.server.criterion import Criterion
from flwr.common.logger import log
from logging import INFO, DEBUG

from artifacts.utils import get_network_usage


# ==========================================================
# Random Client Manager
# ==========================================================

class CustomClientManager(SimpleClientManager):
    """Reproducible random client sampling manager."""

    def __init__(
        self,
        server_round: int = 0,
        seed: int = 42,
        file_path: str = "client_selection_counts.txt",
    ):
        super().__init__()

        self.server_round = server_round
        self.seed = seed
        self.file_path = file_path

        self.client_selection_count = {}

        random.seed(self.seed)

    # ------------------------------------------------------

    def sample(
        self,
        num_clients: int,
        min_num_clients: Optional[int] = None,
        criterion: Optional[Criterion] = None,
    ) -> List[ClientProxy]:

        self.server_round += 1

        if min_num_clients is None:
            min_num_clients = num_clients

        # Wait for enough clients
        while len(self.clients) < min_num_clients:
            with open("num_clients_available.txt", "a") as f:
                f.write(
                    f"{time.strftime('%Y-%m-%d %H:%M:%S')} - "
                    f"Available: {len(self.clients)}, "
                    f"Required: {min_num_clients}\n"
                )
            time.sleep(10)

        self.wait_for(min_num_clients)

        available_cids = list(self.clients.keys())

        if criterion is not None:
            available_cids = [
                cid for cid in available_cids
                if criterion.select(self.clients[cid])
            ]

        if len(available_cids) < num_clients:
            log(INFO, "Not enough clients available.")
            return []

        # Reproducible per-round sampling
        random.seed(self.server_round + self.seed)
        sampled_cids = random.sample(available_cids, num_clients)

        log(INFO, f"[Round {self.server_round}] Sampled: {sampled_cids}")

        get_network_usage(self.server_round)

        for cid in sampled_cids:
            self.client_selection_count[cid] = \
                self.client_selection_count.get(cid, 0) + 1

        self._save_selection_counts()

        return [self.clients[cid] for cid in sampled_cids]

    # ------------------------------------------------------

    def _save_selection_counts(self) -> None:
        with open(self.file_path, "w") as f:
            for cid, count in self.client_selection_count.items():
                f.write(
                    f"Client ID: {cid}, "
                    f"Selection Count: {count}\n"
                )


# ==========================================================
# Oort Client Manager
# ==========================================================

class OortCustomClientManager(SimpleClientManager):
    """
    Simplified Oort-style sampling with:
      - Utility/Cost scoring
      - Fairness regularization
      - Exploration probability
    """

    def __init__(
        self,
        server_round: int = 0,
        seed: int = 42,
        file_path: str = "client_selection_counts.txt",
        fairness_lambda: float = 0.1,
        exploration_ratio: float = 0.2,
    ):
        super().__init__()

        self.server_round = server_round
        self.seed = seed
        self.file_path = file_path

        self.fairness_lambda = fairness_lambda
        self.exploration_ratio = exploration_ratio

        self.client_metrics = {}           # cid -> (utility, cost)
        self.client_selection_count = {}   # cid -> int

        random.seed(self.seed)

        log(INFO, f"OortManager initialized "
                  f"(lambda={fairness_lambda}, "
                  f"exploration={exploration_ratio})")

    # ------------------------------------------------------

    def update_client_metrics(
        self,
        client_id: str,
        utility: float,
        cost: float,
    ) -> None:
        self.client_metrics[client_id] = (utility, cost)

    # ------------------------------------------------------

    def sample(
        self,
        num_clients: int,
        min_num_clients: Optional[int] = None,
        criterion: Optional[Criterion] = None,
    ) -> List[ClientProxy]:

        self.server_round += 1

        if min_num_clients is None:
            min_num_clients = num_clients

        while len(self.clients) < min_num_clients:
            with open("num_clients_available.txt", "a") as f:
                f.write(
                    f"{time.strftime('%Y-%m-%d %H:%M:%S')} - "
                    f"Available: {len(self.clients)}, "
                    f"Required: {min_num_clients}\n"
                )
            time.sleep(10)

        self.wait_for(min_num_clients)

        available_cids = list(self.clients.keys())

        if criterion is not None:
            available_cids = [
                cid for cid in available_cids
                if criterion.select(self.clients[cid])
            ]

        if len(available_cids) < num_clients:
            log(INFO, "Not enough clients available.")
            return []

        # Exploration vs exploitation
        explore = random.random() < self.exploration_ratio

        if explore:
            random.seed(self.server_round + self.seed)
            sampled_cids = random.sample(available_cids, num_clients)
            log(INFO, f"[Round {self.server_round}] Random exploration.")
        else:
            sampled_cids = self._pick_top_clients(
                available_cids,
                num_clients,
            )
            log(INFO, f"[Round {self.server_round}] Oort selection.")

        get_network_usage(self.server_round)

        for cid in sampled_cids:
            self.client_selection_count[cid] = \
                self.client_selection_count.get(cid, 0) + 1

        self._save_selection_counts()

        return [self.clients[cid] for cid in sampled_cids]

    # ------------------------------------------------------

    def _pick_top_clients(
        self,
        available_cids: List[str],
        num_clients: int,
    ) -> List[str]:

        scored = [
            (cid, self._score_client(cid))
            for cid in available_cids
        ]

        scored.sort(key=lambda x: x[1], reverse=True)

        return [cid for cid, _ in scored[:num_clients]]

    # ------------------------------------------------------

    def _score_client(self, cid: str) -> float:
        """
        score = (utility / cost)
                * 1 / (fairness_lambda + selection_count)
        """

        utility, cost = self.client_metrics.get(cid, (1.0, 1.0))
        selection_count = self.client_selection_count.get(cid, 0)

        eps = 1e-9

        fairness = 1.0 / (
            self.fairness_lambda + selection_count + eps
        )

        return (utility / (cost + eps)) * fairness

    # ------------------------------------------------------

    def _save_selection_counts(self) -> None:
        with open(self.file_path, "w") as f:
            for cid in self.client_selection_count:
                count = self.client_selection_count[cid]
                utility, cost = self.client_metrics.get(cid, (1.0, 1.0))

                f.write(
                    f"Client ID: {cid}, "
                    f"Selection Count: {count}, "
                    f"Utility: {utility:.4f}, "
                    f"Cost: {cost:.4f}\n"
                )