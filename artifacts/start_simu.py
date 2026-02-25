"""Run FL with frozen, pre-trained models."""

import pickle
from pathlib import Path
import sys
import flwr as fl
import hydra
import torch
from hydra.core.hydra_config import HydraConfig
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf

sys.path.append(str(Path(__file__).resolve().parent.parent))


from artifacts.server import get_evaluate_fn
from artifacts.custom_server import CustomServer
from artifacts.models import get_initial_parameters_v2
from artifacts.custom_client_manager import CustomClientManager, OortCustomClientManager
from artifacts.utils import generate_log_filename, move_files_to_output_dir, write_output_dir_to_file
# pylint: disable=too-many-locals
from codecarbon import OfflineEmissionsTracker  # Import codecarbon for energy tracking
from flwr.common.logger import configure, log
from logging import INFO, DEBUG, WARNING
from artifacts.client import generate_client_fn
from artifacts.custom_server import CustomServer
from artifacts.server import get_evaluate_fn
from artifacts.models import get_initial_parameters_v2
from artifacts.custom_client_manager import CustomClientManager, OortCustomClientManager
from artifacts.utils import generate_log_filename, move_files_to_output_dir, write_output_dir_to_file



@hydra.main(config_path="conf", config_name="base", version_base=None)
def main(cfg: DictConfig) -> None:
    """Run federated learning with frozen, pre-trained models.

    Parameters
    ----------
    cfg : DictConfig
        An omegaconf object that stores the hydra config.
    """

    # essaie changement de nom log file ....
    hostname = socket.gethostname()
    log_file_name = f"server_{cfg.cid}_{hostname}.log"
    configure(identifier=f"", filename=log_file_name)


    logging.getLogger("flwr").info("This is an INFO-level message.")
    logging.getLogger("flwr").debug("This is a DEBUG-level message.")





    # Save the configuration to a file
    with open("config.txt", "w") as config_file:
        config_file.write(OmegaConf.to_yaml(cfg))


    if cfg.strategy._target_ == "artifacts.strategy.OortFedAvg" or cfg.strategy._target_ == "artifacts.strategy.OortFedYogi" or cfg.strategy._target_ == "artifacts.strategy.OortFedProx":
        # Print Config
        log(INFO, OmegaConf.to_yaml(cfg))


        client_manager = OortCustomClientManager()


        # Set device
        # device = torch.device(cfg.device)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


        # Prepare dataset
        trainloaders, testloaders, centralized_data = instantiate(
            cfg.dataset,
            transform=cfg.model.transform,
            image_input_size=cfg.model.image_input_size,
        ).get_loaders()

        # Define clients
        client_fn = generate_client_fn(
            client_cfg=cfg.client,
            trainloaders=trainloaders,
            testloaders=testloaders,
            feature_extractor=instantiate(cfg.model.feature_extractor),
            num_classes=cfg.dataset.num_classes,
            device=device,
        )


        strategy = instantiate(
            cfg.strategy,
            client_manager=client_manager,
            evaluate_fn=get_evaluate_fn(model=instantiate(cfg.model.feature_extractor),
                                        centralized_data=centralized_data, dataset_name=cfg.dataset.name,
                                        num_classes=cfg.dataset.num_classes, device=device),
            initial_parameters=get_initial_parameters_v2(model=instantiate(cfg.model.feature_extractor),
                                                         num_classes=cfg.dataset.num_classes, name=cfg.model.name)
        )

        # print(f"Working directory : {os.getcwd()}")
        log(INFO, f"Output directory  : {hydra.core.hydra_config.HydraConfig.get().runtime.output_dir}")
        write_output_dir_to_file(hydra.core.hydra_config.HydraConfig.get().runtime.output_dir)

        log_file_name = generate_log_filename(cfg)
        custom_server_instance = CustomServer(strategy=strategy, client_manager=client_manager,
                                              log_file=log_file_name, max_images=cfg.max_images,
                                              local_epochs=cfg.local_epochs)


        # Start simulation
        history = fl.simulation.start_simulation(
            client_fn=client_fn,
            num_clients=cfg.num_clients,
            config=fl.server.ServerConfig(num_rounds=cfg.num_rounds),
            # strategy=strategy,
            client_resources={"num_cpus": cfg.num_cpus, "num_gpus": 0.1},
            # client_manager=CustomClientManager(),
            server=custom_server_instance,
        )

    else:
        # Print Config
        log(INFO, OmegaConf.to_yaml(cfg))

        # Set device
        # device = torch.device(cfg.device)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Prepare dataset
        trainloaders, testloaders, centralized_data = instantiate(
            cfg.dataset,
            transform=cfg.model.transform,
            image_input_size=cfg.model.image_input_size,
        ).get_loaders()

        # Define clients
        client_fn = generate_client_fn(
            client_cfg=cfg.client,
            trainloaders=trainloaders,
            testloaders=testloaders,
            feature_extractor=instantiate(cfg.model.feature_extractor),
            num_classes=cfg.dataset.num_classes,
            device=device,
        )


        strategy = instantiate(
            cfg.strategy,
            evaluate_fn=get_evaluate_fn(model=instantiate(cfg.model.feature_extractor),
                                        centralized_data=centralized_data, dataset_name=cfg.dataset.name,
                                        num_classes=cfg.dataset.num_classes, device=device),
            initial_parameters=get_initial_parameters_v2(model=instantiate(cfg.model.feature_extractor),
                                                      num_classes=cfg.dataset.num_classes, name=cfg.model.name)
        )

        # print(f"Working directory : {os.getcwd()}")
        log(INFO, f"Output directory  : {hydra.core.hydra_config.HydraConfig.get().runtime.output_dir}")
        write_output_dir_to_file(hydra.core.hydra_config.HydraConfig.get().runtime.output_dir)

        log_file_name = generate_log_filename(cfg)
        custom_server_instance = CustomServer(strategy=strategy, client_manager=CustomClientManager(),
                                              log_file=log_file_name,max_images=cfg.max_images, local_epochs=cfg.local_epochs)

        # Start simulation
        history = fl.simulation.start_simulation(
            client_fn=client_fn,
            num_clients=cfg.num_clients,
            config=fl.server.ServerConfig(num_rounds=cfg.num_rounds),
            # strategy=strategy,
            client_resources={"num_cpus": cfg.num_cpus, "num_gpus": 1},
            # client_manager=CustomClientManager(),
            server=custom_server_instance,
        )

import cpuinfo
import cProfile
import pstats
import os
import logging
from collections import defaultdict
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import time
import socket
import sys
from artifacts.trackers import GPUTracker, CPUTracker, DRAMTracker, detect_nvidia_gpus, detect_rapl_domains

if __name__ == "__main__":

    # Start our hardware trackers
    hostname = socket.gethostname()

    flower_logger = logging.getLogger("flwr")
    flower_logger.handlers.clear()
    flower_logger.propagate = False

    handler = logging.StreamHandler()
    handler.setLevel(logging.INFO)
    formatter = logging.Formatter(f"%(asctime)s [%(name)s][%(levelname)s ({hostname})]: %(message)s")
    handler.setFormatter(formatter)
    flower_logger.addHandler(handler)

    flower_logger.setLevel(logging.INFO)

    # Configuration for code profiling
    top_n = 20
    project_directory = os.path.abspath(os.getcwd())
    venv_path = os.path.join(project_directory, 'venv')


    # ------------------------

    # 1) Detect GPU
    gpu_tracker = None
    if detect_nvidia_gpus() > 0:
        gpu_tracker = GPUTracker(interval=5)
        gpu_tracker.start()

    # 2) Detect RAPL CPU/DRAM domains
    cpu_domains, dram_domains = detect_rapl_domains()
    cpu_trackers = []
    for i, (energy_file, max_file) in enumerate(cpu_domains):
        ct = CPUTracker(interval=5,
                        cpu_number=i,  # or 0 if you prefer
                        rapl_path=energy_file,
                        wraparound_limit_path=max_file,
                        output_file=f"server_{hostname}_cpu_{i}_power.txt")
        ct.start()
        cpu_trackers.append(ct)

    dram_trackers = []
    for i, (energy_file, max_file) in enumerate(dram_domains):
        dt = DRAMTracker(interval=5,
                         rapl_path=energy_file,
                         wraparound_limit_path=max_file,
                         output_file=f"server_{hostname}_dram_{i}_power.txt")
        dt.start()
        dram_trackers.append(dt)

    # Record the overall start time
    overall_start_time = time.time()

    # ------------------------
    # Profile main()
    profiler = cProfile.Profile()
    profiler.enable()

    # Run the FL server code
    main()

    profiler.disable()

    # Record end time
    overall_end_time = time.time()
    total_time_sec = overall_end_time - overall_start_time

    # ------------------------
    # Stop hardware trackers
    if gpu_tracker is not None:
        gpu_tracker.stop()
    for t in cpu_trackers:
        t.stop()
    for d in dram_trackers:
        d.stop()

    # Stop CodeCarbon tracker
    # tracker.stop()

    # ------------------------
    # Summarize hardware tracker energy usage in kWh
    # 1 kWh = 3.6e6 Joules
    JOULES_PER_KWH = 3_600_000.0

    # GPU (if present)
    gpu_joules = 0.0
    if gpu_tracker is not None:
        gpu_joules = gpu_tracker.get_total_energy_j()

    # CPUs
    cpu_joules = sum(ct.get_total_energy_j() for ct in cpu_trackers)
    # DRAM
    dram_joules = sum(dt.get_total_energy_j() for dt in dram_trackers)

    gpu_kwh = gpu_joules / JOULES_PER_KWH
    cpu_kwh = cpu_joules / JOULES_PER_KWH
    dram_kwh = dram_joules / JOULES_PER_KWH

    # Write a final summary to hostname_power_report.txt
    power_report_name = f"server_{hostname}_power_report.txt"
    with open(power_report_name, "w") as rep:
        rep.write(f"Host: {hostname}\n")
        rep.write(f"Total Training Time (sec): {total_time_sec:.2f}\n")
        rep.write(f"CPU total energy (kWh): {cpu_kwh:.6f}\n")
        rep.write(f"DRAM total energy (kWh): {dram_kwh:.6f}\n")
        rep.write(f"GPU total energy (kWh): {gpu_kwh:.6f}\n")

    log(INFO, f"\n=== {power_report_name} ===")
    log(INFO, f"Host: {hostname}")
    log(INFO, f"Training Time: {total_time_sec:.2f} sec")
    log(INFO, f"CPU Energy:  {cpu_kwh:.6f} kWh")
    log(INFO, f"DRAM Energy: {dram_kwh:.6f} kWh")
    log(INFO, f"GPU  Energy: {gpu_kwh:.6f} kWh")


    gpu_info = "No GPU"
    if torch.cuda.is_available():
        gpu_info = torch.cuda.get_device_name(0)
    cpu_info = cpuinfo.get_cpu_info()

    # Save profiling results
    profiling_results = "profiling_results_SERVER.prof"
    profiler.dump_stats(profiling_results)

    # Move logs/files to output dir
    file_extensions = ['.txt', '.log', '.prof', '.png', '.csv']
    move_files_to_output_dir(file_extensions)

    # Create a "fini.fini" file to signal done
    with open("fini.fini", "w") as f:
        f.write("fini")