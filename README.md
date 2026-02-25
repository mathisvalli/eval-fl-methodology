# Federated Learning Evaluation Artifact

This repository contains the experimental artifacts of the paper:

**“Evaluating Federated Learning Beyond Simulation: A Deployment-Aware Methodology.”**

It provides:
* Experiment configurations (datasets, models, strategies)
* Logs and processed statistics for all runs
* Scripts for post-processing runtime, communication, network, and energy metrics

---

## What This Repository Contains

### 1. FL Implementation

The `artifacts/` directory includes:

* Server and client implementations
* Strategies (FedAvg, FedProx, Oort, FLAIR, etc.)
* Dataset and model definitions
* Tracking and logging utilities

Experiments can be executed in:

* **Real distributed mode**
* **Simulation mode**

---

### 2. Experiment Runs

All experiment outputs are stored under:

```
artifacts/plot/experiments/run_<name>/
```

Each run contains:

* Raw logs
* Per-round statistics
* Per-client statistics
* Aggregated run-level statistics
* Generated plots

---

### 3. Post-Processing Pipeline

Scripts under:

```
artifacts/plot/scripts/
```

Extract and compute:

* Training, communication, idle, and evaluation time
* Network usage (MB sent/received)
* Energy consumption (kWh via power trace integration)
* Variance and dispersion metrics

---

## Purpose

This artifact enables:

* Reproducible evaluation of FL strategies
* System-level analysis beyond simulation
* Comparison between simulation and real deployments
* Deployment-aware analysis of runtime, communication, and energy
