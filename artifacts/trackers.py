"""Hardware power and usage tracking utilities (GPU, CPU, DRAM)."""

import os
import re
import time
import threading
import subprocess
import psutil

from flwr.common.logger import log
from logging import DEBUG


# ==========================================================
# GPU Tracker
# ==========================================================

class GPUTracker:
    """Track GPU power draw (W) and utilization (%) using nvidia-smi."""

    def __init__(self, interval=1, output_file="gpu_power_and_usage.txt"):
        self.interval = interval
        self.output_file = output_file

        self.samples = []  # (timestamp, [power_w], [usage_percent])

        self._stop_event = threading.Event()
        self._thread = threading.Thread(
            target=self._track,
            daemon=True,
        )

    def _track(self):

        with open(self.output_file, "a") as f:

            while not self._stop_event.is_set():

                try:
                    cmd = [
                        "nvidia-smi",
                        "--query-gpu=power.draw,utilization.gpu",
                        "--format=csv,noheader,nounits",
                    ]

                    output = subprocess.check_output(cmd, encoding="utf-8")
                    lines = output.strip().split("\n")

                    powers, usages = [], []

                    for line in lines:
                        p_str, u_str = line.split(",")
                        powers.append(float(p_str.strip()))
                        usages.append(float(u_str.strip()))

                    ts = time.time()
                    self.samples.append((ts, powers, usages))

                    msg = (
                        f"[{time.ctime(ts)}] "
                        f"GPU power: {powers} W | "
                        f"GPU usage: {usages} %"
                    )

                    log(DEBUG, msg)
                    f.write(msg + "\n")
                    f.flush()

                except subprocess.CalledProcessError:
                    pass

                time.sleep(self.interval)

    def start(self):
        if not self._thread.is_alive():
            self._stop_event.clear()
            self._thread.start()

    def stop(self):
        self._stop_event.set()
        self._thread.join()

    def get_samples(self):
        return self.samples

    def get_total_energy_j(self):
        """Numerical integration of GPU power over time."""
        if len(self.samples) < 2:
            return 0.0

        total_j = 0.0

        for i in range(len(self.samples) - 1):
            t0, p0_list, _ = self.samples[i]
            t1, p1_list, _ = self.samples[i + 1]

            dt = t1 - t0

            for gpu_idx in range(len(p0_list)):
                avg_power = 0.5 * (
                    p0_list[gpu_idx] + p1_list[gpu_idx]
                )
                total_j += avg_power * dt

        return total_j


# ==========================================================
# CPU Tracker (RAPL)
# ==========================================================

class CPUTracker:
    """Track CPU package energy (RAPL) and per-core usage."""

    def __init__(
        self,
        interval=1,
        cpu_number=0,
        output_file="cpu_power_and_usage.txt",
        rapl_path="/sys/class/powercap/intel-rapl:0/energy_uj",
        wraparound_limit_path="/sys/class/powercap/intel-rapl:0/max_energy_range_uj",
    ):
        self.interval = interval
        self.cpu_number = cpu_number
        self.output_file = output_file
        self.rapl_path = rapl_path

        self.total_energy_j = 0.0
        self.samples = []  # (timestamp, power_w, usage_percent)

        self.wraparound_limit = None
        if os.path.exists(wraparound_limit_path):
            try:
                with open(wraparound_limit_path, "r") as f:
                    self.wraparound_limit = int(f.read().strip())
            except ValueError:
                pass

        self._stop_event = threading.Event()
        self._thread = threading.Thread(
            target=self._track,
            daemon=True,
        )

    def _read_energy_uj(self):
        with open(self.rapl_path, "r") as f:
            return int(f.read().strip())

    def _track(self):

        with open(self.output_file, "a") as f:

            prev_energy = self._read_energy_uj()
            prev_time = time.time()

            while not self._stop_event.is_set():

                usage_list = psutil.cpu_percent(
                    interval=self.interval,
                    percpu=True,
                )

                cpu_usage = (
                    usage_list[self.cpu_number]
                    if self.cpu_number < len(usage_list)
                    else psutil.cpu_percent(interval=None)
                )

                now_energy = self._read_energy_uj()
                now_time = time.time()

                diff_uj = now_energy - prev_energy

                if diff_uj < 0 and self.wraparound_limit:
                    diff_uj += self.wraparound_limit

                diff_j = diff_uj / 1_000_000.0
                dt = now_time - prev_time

                self.total_energy_j += diff_j

                power_w = diff_j / dt if dt > 0 else 0.0

                self.samples.append((now_time, power_w, cpu_usage))

                msg = (
                    f"[{time.ctime(now_time)}] "
                    f"CPU power: {power_w:.2f} W | "
                    f"CPU usage (core {self.cpu_number}): {cpu_usage:.2f}%"
                )

                log(DEBUG, msg)
                f.write(msg + "\n")
                f.flush()

                prev_energy = now_energy
                prev_time = now_time

    def start(self):
        if not self._thread.is_alive():
            self._stop_event.clear()
            self._thread.start()

    def stop(self):
        self._stop_event.set()
        self._thread.join()

    def get_samples(self):
        return self.samples

    def get_total_energy_j(self):
        return self.total_energy_j


# ==========================================================
# DRAM Tracker (RAPL)
# ==========================================================

class DRAMTracker:
    """Track DRAM energy (RAPL) and system memory usage."""

    def __init__(
        self,
        interval=1,
        output_file="dram_power_and_usage.txt",
        rapl_path="/sys/class/powercap/intel-rapl:1/energy_uj",
        wraparound_limit_path="/sys/class/powercap/intel-rapl:1/max_energy_range_uj",
    ):
        self.interval = interval
        self.output_file = output_file
        self.rapl_path = rapl_path

        self.total_energy_j = 0.0
        self.samples = []  # (timestamp, power_w, mem_percent)

        self.wraparound_limit = None
        if os.path.exists(wraparound_limit_path):
            try:
                with open(wraparound_limit_path, "r") as f:
                    self.wraparound_limit = int(f.read().strip())
            except ValueError:
                pass

        self._stop_event = threading.Event()
        self._thread = threading.Thread(
            target=self._track,
            daemon=True,
        )

    def _read_energy_uj(self):
        with open(self.rapl_path, "r") as f:
            return int(f.read().strip())

    def _track(self):

        with open(self.output_file, "a") as f:

            prev_energy = self._read_energy_uj()
            prev_time = time.time()

            while not self._stop_event.is_set():

                time.sleep(self.interval)

                now_energy = self._read_energy_uj()
                now_time = time.time()

                diff_uj = now_energy - prev_energy

                if diff_uj < 0 and self.wraparound_limit:
                    diff_uj += self.wraparound_limit

                diff_j = diff_uj / 1_000_000.0
                dt = now_time - prev_time

                self.total_energy_j += diff_j

                power_w = diff_j / dt if dt > 0 else 0.0
                mem_usage = psutil.virtual_memory().percent

                self.samples.append((now_time, power_w, mem_usage))

                msg = (
                    f"[{time.ctime(now_time)}] "
                    f"DRAM power: {power_w:.2f} W | "
                    f"System RAM usage: {mem_usage:.2f}%"
                )

                log(DEBUG, msg)
                f.write(msg + "\n")
                f.flush()

                prev_energy = now_energy
                prev_time = now_time

    def start(self):
        if not self._thread.is_alive():
            self._stop_event.clear()
            self._thread.start()

    def stop(self):
        self._stop_event.set()
        self._thread.join()

    def get_samples(self):
        return self.samples

    def get_total_energy_j(self):
        return self.total_energy_j


# ==========================================================
# Detection Utilities
# ==========================================================

def detect_rapl_domains():
    """Detect CPU and DRAM RAPL domains under /sys/class/powercap."""

    base_path = "/sys/class/powercap"
    cpu_domains = []
    dram_domains = []

    if not os.path.isdir(base_path):
        return cpu_domains, dram_domains

    pattern = re.compile(r"^intel-rapl.*")

    for entry in os.listdir(base_path):

        full_path = os.path.join(base_path, entry)

        if not pattern.match(entry) or not os.path.isdir(full_path):
            continue

        energy_file = os.path.join(full_path, "energy_uj")
        max_file = os.path.join(full_path, "max_energy_range_uj")
        name_file = os.path.join(full_path, "name")

        if not os.path.exists(energy_file):
            continue

        name_content = ""
        if os.path.exists(name_file):
            with open(name_file, "r") as nf:
                name_content = nf.read().strip().lower()

        if "dram" in name_content:
            dram_domains.append((energy_file, max_file))
        else:
            cpu_domains.append((energy_file, max_file))

    return cpu_domains, dram_domains


def detect_nvidia_gpus():
    """Return number of NVIDIA GPUs detected via nvidia-smi."""

    try:
        cmd = [
            "nvidia-smi",
            "--query-gpu=index",
            "--format=csv,noheader,nounits",
        ]
        output = subprocess.check_output(cmd, encoding="utf-8")
        return len(output.strip().split("\n"))
    except Exception:
        return 0