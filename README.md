# Federated Learning Evaluation Artifact

This repository contains the experimental artifacts of the paper:

**“Evaluating Federated Learning Beyond Simulation: A Deployment-Aware Methodology.”**

It provides:

* Experiment configurations (datasets, models, strategies)
* Execution scripts (simulation and real deployment)
* Post-processing tools for runtime, communication, network, and energy analysis

Large experiment logs are distributed separately (see **Experimental Logs** section below).

---

## Repository Structure

### 1. FL Implementation

The `artifacts/` directory includes:

* Server and client implementations
* Strategies (FedAvg, FedProx, Oort, FLAIR, etc.)
* Dataset and model definitions
* Tracking and logging utilities

Experiments can be executed in:

* Real distributed mode
* Simulation mode

---

### 2. Post-Processing Pipeline

Scripts under:

```
artifacts/plot/scripts/
```

Compute:

* Training, communication, idle, and evaluation time
* Network usage (MB sent/received)
* Energy consumption (kWh via power trace integration)
* Variance and dispersion metrics

---

## Experimental Logs

Full experiment logs (~4GB uncompressed) are not stored directly in the repository to keep it lightweight.

They are provided as a compressed archive attached to the GitHub Release:

```
experiments_logs.tar.xz
```

The archive was created using high-compression `xz`:

```bash
tar -c artifacts/plot/experiments/ | xz -9 -T0 > experiments_logs.tar.xz
```

---

## Download Logs

1. Go to the repository **Releases** page.
2. Download `experiments_logs.tar.xz`.

---

## Extract Logs (Linux)

```bash
tar -xJf experiments_logs.tar.xz
```

This will recreate:

```
artifacts/plot/experiments/
```

---

## Purpose

This artifact enables:

* Reproducible evaluation of FL strategies
* System-level analysis beyond simulation
* Direct comparison between simulation and real deployments
* Deployment-aware analysis of runtime, communication, and energy
