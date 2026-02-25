"""Run FL with frozen, pre-trained models."""

from pathlib import Path
import sys
import socket
import time
import os
import logging

import flwr as fl
import hydra
import torch
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf
from flwr.common.logger import configure, log
from logging import INFO

sys.path.append(str(Path(__file__).resolve().parent.parent))

from artifacts.server import get_evaluate_fn
from artifacts.custom_server import CustomServer
from artifacts.models import get_initial_parameters_v2
from artifacts.custom_client_manager import (
    CustomClientManager,
    OortCustomClientManager,
)
from artifacts.utils import generate_log_filename, move_files_to_output_dir, write_output_dir_to_file

# ============================================
# Main FL server logic
# ============================================

@hydra.main(config_path="conf", config_name="base", version_base=None)
def main(cfg: DictConfig) -> None:
    """Run federated learning server."""

    hostname = socket.gethostname()
    log_file_name = f"server_{hostname}.log"
    configure(identifier="", filename=log_file_name)

    # Save config
    with open("config.txt", "w") as config_file:
        config_file.write(OmegaConf.to_yaml(cfg))

    log(INFO, OmegaConf.to_yaml(cfg))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Prepare dataset
    trainloaders, testloaders, centralized_data = instantiate(
        cfg.dataset,
        transform=cfg.model.transform,
        image_input_size=cfg.model.image_input_size,
    ).get_loaders()

    # ---------------------------------------
    # Oort strategies
    # ---------------------------------------
    if cfg.strategy._target_ in [
        "artifacts.strategy.OortFedAvg",
        "artifacts.strategy.OortFedYogi",
        "artifacts.strategy.OortFedProx",
    ]:

        client_manager = OortCustomClientManager()

        strategy = instantiate(
            cfg.strategy,
            client_manager=client_manager,
            evaluate_fn=get_evaluate_fn(
                model=instantiate(cfg.model.feature_extractor),
                centralized_data=centralized_data,
                dataset_name=cfg.dataset.name,
                num_classes=cfg.dataset.num_classes,
                device=device,
            ),
            initial_parameters=get_initial_parameters_v2(
                model=instantiate(cfg.model.feature_extractor),
                num_classes=cfg.dataset.num_classes,
                name=cfg.model.name,
            ),
        )

    # ---------------------------------------
    # Standard strategies
    # ---------------------------------------
    else:

        client_manager = CustomClientManager()

        strategy = instantiate(
            cfg.strategy,
            evaluate_fn=get_evaluate_fn(
                model=instantiate(cfg.model.feature_extractor),
                centralized_data=centralized_data,
                dataset_name=cfg.dataset.name,
                num_classes=cfg.dataset.num_classes,
                device=device,
            ),
            initial_parameters=get_initial_parameters_v2(
                model=instantiate(cfg.model.feature_extractor),
                num_classes=cfg.dataset.num_classes,
                name=cfg.model.name,
            ),
        )

    output_dir = hydra.core.hydra_config.HydraConfig.get().runtime.output_dir
    log(INFO, f"Output directory: {output_dir}")
    write_output_dir_to_file(output_dir)

    log_file_name = generate_log_filename(cfg)

    custom_server_instance = CustomServer(
        strategy=strategy,
        client_manager=client_manager,
        log_file=log_file_name,
        max_images=cfg.max_images,
        local_epochs=cfg.local_epochs,
    )

    # Start server
    fl.server.app.start_server(
        config=fl.server.ServerConfig(num_rounds=cfg.num_rounds),
        server_address=cfg.server_address,
        server=custom_server_instance,
    )


# ============================================
# Profiling + Hardware Tracking
# ============================================

import cpuinfo
import cProfile
from artifacts.trackers import (
    GPUTracker,
    CPUTracker,
    DRAMTracker,
    detect_nvidia_gpus,
    detect_rapl_domains,
)

if __name__ == "__main__":

    hostname = socket.gethostname()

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
    # Start hardware trackers
    # -------------------------------

    gpu_tracker = None
    if detect_nvidia_gpus() > 0:
        gpu_tracker = GPUTracker(interval=5)
        gpu_tracker.start()

    cpu_domains, dram_domains = detect_rapl_domains()

    cpu_trackers = []
    for i, (energy_file, max_file) in enumerate(cpu_domains):
        ct = CPUTracker(
            interval=5,
            cpu_number=i,
            rapl_path=energy_file,
            wraparound_limit_path=max_file,
            output_file=f"server_{hostname}_cpu_{i}.txt",
        )
        ct.start()
        cpu_trackers.append(ct)

    dram_trackers = []
    for i, (energy_file, max_file) in enumerate(dram_domains):
        dt = DRAMTracker(
            interval=5,
            rapl_path=energy_file,
            wraparound_limit_path=max_file,
            output_file=f"server_{hostname}_dram_{i}.txt",
        )
        dt.start()
        dram_trackers.append(dt)

    overall_start_time = time.time()

    profiler = cProfile.Profile()
    profiler.enable()

    main()

    profiler.disable()

    overall_end_time = time.time()
    total_time_sec = overall_end_time - overall_start_time

    # -------------------------------
    # Stop trackers
    # -------------------------------

    if gpu_tracker is not None:
        gpu_tracker.stop()

    for t in cpu_trackers:
        t.stop()

    for d in dram_trackers:
        d.stop()

    # -------------------------------
    # Energy summary (RAPL-based)
    # -------------------------------

    JOULES_PER_KWH = 3_600_000.0

    gpu_kwh = 0.0
    if gpu_tracker is not None:
        gpu_kwh = gpu_tracker.get_total_energy_j() / JOULES_PER_KWH

    cpu_kwh = sum(t.get_total_energy_j() for t in cpu_trackers) / JOULES_PER_KWH
    dram_kwh = sum(t.get_total_energy_j() for t in dram_trackers) / JOULES_PER_KWH

    power_report_name = f"server_{hostname}_power_report.txt"
    with open(power_report_name, "w") as rep:
        rep.write(f"Host: {hostname}\n")
        rep.write(f"Total Training Time (sec): {total_time_sec:.2f}\n")
        rep.write(f"CPU total energy (kWh): {cpu_kwh:.6f}\n")
        rep.write(f"DRAM total energy (kWh): {dram_kwh:.6f}\n")
        rep.write(f"GPU total energy (kWh): {gpu_kwh:.6f}\n")

    # Save profiling results
    profiler.dump_stats("profiling_results_SERVER.prof")

    move_files_to_output_dir([".txt", ".log", ".prof"])

    with open("fini.fini", "w") as f:
        f.write("fini")