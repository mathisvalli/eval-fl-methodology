"""Custom Flower server with detailed message logging."""

from datetime import datetime
from typing import Optional, Tuple, Dict, List, Union

from logging import INFO
from flwr.common.logger import log

from flwr.common import (
    FitRes,
    EvaluateRes,
    Parameters,
    Scalar,
)

from flwr.common.parameter import parameters_to_ndarrays
from flwr.common.serde import (
    fit_ins_to_proto,
    fit_res_to_proto,
    evaluate_ins_to_proto,
    evaluate_res_to_proto,
    parameters_to_proto,
)

from flwr.server.server import Server, fit_clients, evaluate_clients
from flwr.server.client_proxy import ClientProxy


# ==========================================================
# Type Aliases
# ==========================================================

FitResultsAndFailures = Tuple[
    List[Tuple[ClientProxy, FitRes]],
    List[Union[Tuple[ClientProxy, FitRes], BaseException]],
]

EvaluateResultsAndFailures = Tuple[
    List[Tuple[ClientProxy, EvaluateRes]],
    List[Union[Tuple[ClientProxy, EvaluateRes], BaseException]],
]


# ==========================================================
# Custom Server
# ==========================================================

class CustomServer(Server):
    """Server that logs raw and protobuf message sizes."""

    def __init__(
        self,
        *args,
        log_file: str = "message_log.txt",
        max_images: int,
        local_epochs: int,
        **kwargs,
    ) -> None:

        super().__init__(*args, **kwargs)

        self.log_file = log_file
        self.client_id_map = {}
        self.client_counter = 0
        self.max_images = max_images
        self.local_epochs = local_epochs

        self._initialize_log()

    # ------------------------------------------------------

    def _initialize_log(self) -> None:
        headers = [
            "server_round",
            "sender",
            "receiver",
            "client_id",
            "raw_size_bytes",
            "proto_size_bytes",
            "instruction",
            "training_time",
            "evaluation_time",
            "num_samples",
            "device_info",
            "ip",
            "port",
            "timestamp",
            "mapped_client_id",
        ]
        with open(self.log_file, "w") as f:
            f.write(",".join(headers) + "\n")

    # ------------------------------------------------------

    def _get_client_id(self, client) -> str:
        """Map client UUID to simple readable ID."""

        if hasattr(client, "cid"):
            cid = client.cid
        else:
            cid = str(client)

        if cid not in self.client_id_map:
            self.client_id_map[cid] = f"Client {self.client_counter}"
            self.client_counter += 1

        return self.client_id_map[cid]

    # ------------------------------------------------------

    def log_message(
        self,
        server_round: int,
        sender: str,
        receiver: str,
        instruction: str,
        raw_size_bytes: int,
        proto_size_bytes: int,
        client_id: Optional[str] = None,
        training_time: Optional[float] = None,
        evaluation_time: Optional[float] = None,
        ip: Optional[str] = None,
        port: Optional[int] = None,
        num_samples: Optional[int] = None,
        device_info: Optional[str] = None,
        client_cid: Optional[str] = None,
    ) -> None:

        timestamp = datetime.now().strftime("%H:%M:%S")

        columns = [
            str(server_round),
            sender,
            receiver,
            str(client_id or ""),
            str(raw_size_bytes),
            str(proto_size_bytes),
            instruction,
            str(training_time or ""),
            str(evaluation_time or ""),
            str(num_samples or ""),
            str(device_info or ""),
            str(ip or ""),
            str(port or ""),
            timestamp,
            str(client_cid or ""),
        ]

        with open(self.log_file, "a") as logfile:
            logfile.write(",".join(columns) + "\n")

    # ======================================================
    # FIT ROUND
    # ======================================================

    def fit_round(
        self,
        server_round: int,
        timeout: Optional[float],
    ) -> Optional[
        Tuple[Optional[Parameters], Dict[str, Scalar], FitResultsAndFailures]
    ]:

        # Model raw size
        param_arrays = parameters_to_ndarrays(self.parameters)
        raw_size = sum(arr.nbytes for arr in param_arrays)

        log(INFO, f"[ROUND {server_round}] Model raw size: {raw_size} bytes")

        client_instructions = self.strategy.configure_fit(
            server_round=server_round,
            parameters=self.parameters,
            client_manager=self._client_manager,
        )

        if not client_instructions:
            log(INFO, "No clients selected for fit")
            return None

        # Log outgoing instructions
        for client_proxy, fit_ins in client_instructions:

            fit_ins_proto = fit_ins_to_proto(fit_ins)
            proto_bytes = len(fit_ins_proto.SerializeToString())

            param_arrays = parameters_to_ndarrays(fit_ins.parameters)
            raw_bytes = sum(arr.nbytes for arr in param_arrays)

            mapped_client_id = self._get_client_id(client_proxy)

            self.log_message(
                server_round,
                "Server",
                "Client",
                "FitIns",
                raw_bytes,
                proto_bytes,
                client_id=client_proxy.cid,
                client_cid=mapped_client_id,
            )

        # Execute fit
        results, failures = fit_clients(
            client_instructions=client_instructions,
            max_workers=self.max_workers,
            timeout=timeout,
            group_id=server_round,
        )

        total_data_processed = 0

        # Log incoming results
        for client_proxy, fit_res in results:

            fit_res_proto = fit_res_to_proto(fit_res)
            proto_bytes = len(fit_res_proto.SerializeToString())

            param_arrays = parameters_to_ndarrays(fit_res.parameters)
            raw_bytes = sum(arr.nbytes for arr in param_arrays)

            if fit_res.num_examples is not None:
                adjusted = min(fit_res.num_examples, self.max_images)
                fit_res.num_examples = adjusted
                total_data_processed += adjusted * self.local_epochs

            mapped_client_id = self._get_client_id(client_proxy)

            self.log_message(
                server_round,
                "Client",
                "Server",
                "FitRes",
                raw_bytes,
                proto_bytes,
                client_id=client_proxy.cid,
                num_samples=fit_res.num_examples,
                client_cid=mapped_client_id,
            )

        with open("datapoint_processed.txt", "a") as f:
            f.write(
                f"Round: {server_round}, "
                f"data_processed: {total_data_processed}\n"
            )

        parameters_aggregated, metrics_aggregated = (
            self.strategy.aggregate_fit(
                server_round,
                results,
                failures,
            )
        )

        if parameters_aggregated:
            proto = parameters_to_proto(parameters_aggregated)
            log(
                INFO,
                f"[ROUND {server_round}] "
                f"Aggregated size: {len(proto.SerializeToString())} bytes",
            )

        return parameters_aggregated, metrics_aggregated, (
            results,
            failures,
        )

    # ======================================================
    # EVALUATE ROUND
    # ======================================================

    def evaluate_round(
        self,
        server_round: int,
        timeout: Optional[float],
    ) -> Optional[
        Tuple[
            Optional[float],
            Dict[str, Scalar],
            EvaluateResultsAndFailures,
        ]
    ]:

        client_instructions = self.strategy.configure_evaluate(
            server_round=server_round,
            parameters=self.parameters,
            client_manager=self._client_manager,
        )

        if not client_instructions:
            log(INFO, f"[ROUND {server_round}] No evaluation clients")
            return None

        # Log outgoing
        for client_proxy, evaluate_ins in client_instructions:

            proto = evaluate_ins_to_proto(evaluate_ins)
            proto_bytes = len(proto.SerializeToString())

            param_arrays = parameters_to_ndarrays(
                evaluate_ins.parameters
            )
            raw_bytes = sum(arr.nbytes for arr in param_arrays)

            mapped_client_id = self._get_client_id(client_proxy)

            self.log_message(
                server_round,
                "Server",
                "Client",
                "EvaluateIns",
                raw_bytes,
                proto_bytes,
                client_id=client_proxy.cid,
                client_cid=mapped_client_id,
            )

        results, failures = evaluate_clients(
            client_instructions=client_instructions,
            max_workers=self.max_workers,
            timeout=timeout,
            group_id=server_round,
        )

        # Log incoming
        for client_proxy, eval_res in results:

            proto = evaluate_res_to_proto(eval_res)
            proto_bytes = len(proto.SerializeToString())

            raw_bytes = 0
            if eval_res.parameters:
                param_arrays = parameters_to_ndarrays(
                    eval_res.parameters
                )
                raw_bytes = sum(arr.nbytes for arr in param_arrays)

            mapped_client_id = self._get_client_id(client_proxy)

            self.log_message(
                server_round,
                "Client",
                "Server",
                "EvaluateRes",
                raw_bytes,
                proto_bytes,
                client_id=client_proxy.cid,
                client_cid=mapped_client_id,
            )

        loss, metrics = self.strategy.aggregate_evaluate(
            server_round,
            results,
            failures,
        )

        return loss, metrics, (results, failures)