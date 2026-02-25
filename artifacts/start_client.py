"""Run FL with frozen, pre-trained models."""

import socket
from pathlib import Path
import sys
import flwr as fl
import hydra
import torch
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf
from flwr.common.logger import configure
import time

sys.path.append(str(Path(__file__).resolve().parent.parent))

from artifacts.client import (
    FedAvgClient,
    FlairClient,
    OortFedAvgClient,
    OortFedProxClient,
    FedProxClient,
    FlairProxClient,
    FlairOortClient,
)

from artifacts.utils import move_files_to_output_dir, write_output_dir_to_file

# ============================================
# Main FL client logic
# ============================================

@hydra.main(config_path="conf", config_name="base", version_base=None)
def main(cfg: DictConfig) -> None:
    """Run federated learning with frozen, pre-trained models."""

    hostname = socket.gethostname()
    log_file_name = f"client_{cfg.cid}_{hostname}.log"
    configure(identifier="", filename=log_file_name)

    max_retries = 10
    for attempt in range(max_retries):
        try:
            print(OmegaConf.to_yaml(cfg))

            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

            trainloaders, testloaders, _ = instantiate(
                cfg.dataset,
                transform=cfg.model.transform,
                image_input_size=cfg.model.image_input_size,
            ).get_loaders()

            output_dir = hydra.core.hydra_config.HydraConfig.get().runtime.output_dir
            print(f"Output directory: {output_dir}")
            write_output_dir_to_file(output_dir)

            if cfg.client._target_ == "artifacts.client.FlairClient":
                client = FlairClient(
                    trainloader=trainloaders[int(cfg.cid)],
                    testloader=testloaders[int(cfg.cid)],
                    feature_extractor=instantiate(cfg.model.feature_extractor),
                    num_classes=cfg.dataset.num_classes,
                    device=device,
                ).to_client()

            elif cfg.client._target_ == "artifacts.client.FedProxClient":
                client = FedProxClient(
                    trainloader=trainloaders[int(cfg.cid)],
                    testloader=testloaders[int(cfg.cid)],
                    feature_extractor=instantiate(cfg.model.feature_extractor),
                    num_classes=cfg.dataset.num_classes,
                    device=device,
                ).to_client()

            elif cfg.client._target_ == "artifacts.client.FlairProxClient":
                client = FlairProxClient(
                    trainloader=trainloaders[int(cfg.cid)],
                    testloader=testloaders[int(cfg.cid)],
                    feature_extractor=instantiate(cfg.model.feature_extractor),
                    num_classes=cfg.dataset.num_classes,
                    device=device,
                ).to_client()

            elif cfg.client._target_ == "artifacts.client.FlairOortClient":
                client = FlairOortClient(
                    trainloader=trainloaders[int(cfg.cid)],
                    testloader=testloaders[int(cfg.cid)],
                    feature_extractor=instantiate(cfg.model.feature_extractor),
                    num_classes=cfg.dataset.num_classes,
                    device=device,
                ).to_client()

            elif cfg.client._target_ == "artifacts.client.OortFedAvgClient":
                client = OortFedAvgClient(
                    trainloader=trainloaders[int(cfg.cid)],
                    testloader=testloaders[int(cfg.cid)],
                    feature_extractor=instantiate(cfg.model.feature_extractor),
                    num_classes=cfg.dataset.num_classes,
                    device=device,
                ).to_client()

            elif cfg.client._target_ == "artifacts.client.OortFedProxClient":
                client = OortFedProxClient(
                    trainloader=trainloaders[int(cfg.cid)],
                    testloader=testloaders[int(cfg.cid)],
                    feature_extractor=instantiate(cfg.model.feature_extractor),
                    num_classes=cfg.dataset.num_classes,
                    device=device,
                ).to_client()

            else:
                client = FedAvgClient(
                    trainloader=trainloaders[int(cfg.cid)],
                    testloader=testloaders[int(cfg.cid)],
                    feature_extractor=instantiate(cfg.model.feature_extractor),
                    num_classes=cfg.dataset.num_classes,
                    device=device,
                ).to_client()

            fl.client.start_client(
                server_address=cfg.server_address,
                client=client,
            )

            break

        except Exception as e:
            print(f"Attempt {attempt + 1} failed: {e}")
            if attempt < max_retries - 1:
                time.sleep(5)
            else:
                raise


# ============================================
# Profiling + Custom Hardware Tracking
# ============================================

import cpuinfo
import cProfile
import logging
from artifacts.trackers import (
    GPUTracker,
    CPUTracker,
    DRAMTracker,
    detect_nvidia_gpus,
    detect_rapl_domains,
)

if __name__ == "__main__":

    hostname = socket.gethostname()

    args = sys.argv
    cid = None
    for arg in args:
        if arg.startswith("cid="):
            cid = arg.split("=")[1]
            break

    if cid is None:
        raise ValueError("Client ID (cid) not provided. Please pass `cid=<id>`.")

    # Flower logger formatting
    flower_logger = logging.getLogger("flwr")
    flower_logger.handlers.clear()
    flower_logger.propagate = False

    handler = logging.StreamHandler()
    handler.setLevel(logging.INFO)
    formatter = logging.Formatter(
        f"%(asctime)s [%(name)s][%(levelname)s ({hostname})]: %(message)s"
    )
    handler.setFormatter(formatter)
    flower_logger.addHandler(handler)
    flower_logger.setLevel(logging.INFO)

    # -------------------------------
    # Custom hardware trackers
    # -------------------------------

    gpu_tracker = None
    if detect_nvidia_gpus() > 0:
        gpu_tracker = GPUTracker(
            interval=5,
            output_file=f"gpu_power_client_{cid}_{hostname}.txt",
        )
        gpu_tracker.start()

    cpu_domains, dram_domains = detect_rapl_domains()

    cpu_trackers = []
    for i, (energy_file, max_file) in enumerate(cpu_domains):
        ct = CPUTracker(
            interval=5,
            cpu_number=i,
            output_file=f"cpu_power_client_{cid}_{hostname}_domain{i}.txt",
            rapl_path=energy_file,
            wraparound_limit_path=max_file,
        )
        ct.start()
        cpu_trackers.append(ct)

    dram_trackers = []
    for i, (energy_file, max_file) in enumerate(dram_domains):
        dt = DRAMTracker(
            interval=5,
            output_file=f"dram_power_client_{cid}_{hostname}_domain{i}.txt",
            rapl_path=energy_file,
            wraparound_limit_path=max_file,
        )
        dt.start()
        dram_trackers.append(dt)

    # -------------------------------
    # Profile main()
    # -------------------------------

    profiler = cProfile.Profile()
    profiler.enable()

    main()

    profiler.disable()

    # -------------------------------
    # Stop trackers
    # -------------------------------

    if gpu_tracker is not None:
        gpu_tracker.stop()

    for t in cpu_trackers:
        t.stop()
    for t in dram_trackers:
        t.stop()

    # Energy summary (RAPL-based)
    JOULES_PER_KWH = 3_600_000.0

    total_cpu_kwh = sum(t.get_total_energy_j() for t in cpu_trackers) / JOULES_PER_KWH
    total_dram_kwh = sum(t.get_total_energy_j() for t in dram_trackers) / JOULES_PER_KWH

    total_gpu_kwh = 0.0
    if gpu_tracker is not None:
        total_gpu_kwh = gpu_tracker.get_total_energy_j() / JOULES_PER_KWH

    with open(f"custom_trackers_energy_client_{cid}_{hostname}.txt", "w") as rep:
        rep.write(f"CPU total energy (kWh):  {total_cpu_kwh:.6f}\n")
        rep.write(f"DRAM total energy (kWh): {total_dram_kwh:.6f}\n")
        rep.write(f"GPU total energy (kWh):  {total_gpu_kwh:.6f}\n")

    # Dump profiler stats
    profiler.dump_stats(f"profiling_results_CLIENT_{cid}_{hostname}.prof")

    # Move output files
    move_files_to_output_dir([".txt", ".log", ".prof"])