# MPCRL - SAC + MPC for Wind Farm Wake Steering

This project implements a **Soft Actor-Critic (SAC)** agent that collaborates with a model-predictive controller (MPC) to maximize wind farm power through wake steering. The SAC policy learns to estimate wind conditions (direction, speed, turbulence intensity) which are then fed to the MPC controller for optimal yaw angle optimization.

---

## Quick Start

```bash
git clone https://github.com/<your-user>/mpcrl.git
cd mpcrl
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .

# Launch the SAC + MPC training loop
python train_sac_mpc.py --track

# For cluster execution with run-checking
python train_sac_mpc.py --cluster --track
```

### Configuration

Set the `DATA_PATH` environment variable to point to your turbulence box data:

```bash
export DATA_PATH=/path/to/your/Boxes/V80env/
```

---

## Repository Layout

### Main Training & Evaluation Scripts

| Path | Description |
|------|-------------|
| `train_sac_mpc.py` | Main entry point for SAC + MPC training loop |
| `eval_sac_mpc.py` | Evaluate trained SAC + MPC agents on wind scenarios |
| `eval_sac_RL.py` | Evaluate trained SAC agents (yaw-based control) |
| `eval_mpc_baselines.py` | Evaluate MPC baseline agents (Oracle, FrontTurbine, SimpleEstimator) |
| `eval_greedy_baseline.py` | Evaluate greedy baseline (no control) |
| `mpc_baseline_agents.py` | Baseline agent implementations for comparison |
| `benchmark_optimizers.py` | Benchmark different optimization methods for MPC |

### Core Package

| Path | Description |
|------|-------------|
| `mpcrl/` | Core MPC utilities, environment wrappers, and configuration |
| `mpcrl/mpc.py` | Wind farm MPC model, optimization functions, and yaw control |
| `mpcrl/environment.py` | SAC training environment (MPCenv) |
| `mpcrl/environment_eval.py` | Evaluation environment (MPCenvEval) |
| `mpcrl/config.py` | Configuration utilities |
| `mpcrl/validation/` | Hyperparameter validation and visualization tools |
| `config.py` | Path configuration for data and model directories |

### Data & Documentation

| Path | Description |
|------|-------------|
| `data/` | Wind-field inputs used by the SAC workflow (NetCDF, etc.) |
| `examples/` | Example Jupyter notebooks demonstrating MPCRL usage |
| `EVALUATION_SUMMARY.md` | Complete guide to the evaluation framework and baselines |
| `How to Eval.md` | Quick reference for evaluating trained agents |

---

## Training

Train an SAC agent with MPC-based control:

```bash
# Basic training
python train_sac_mpc.py --total_timesteps 500000 --num_envs 4

# With MPC environment (agent predicts wind conditions for MPC)
python train_sac_mpc.py --use_MPC 1 --track

# With standard yaw-based control
python train_sac_mpc.py --use_MPC 0 --track

# Cluster mode (checks for existing runs, uses cluster paths)
python train_sac_mpc.py --cluster --use_MPC 1 --track
```

Key training arguments:
- `--use_MPC`: 1 for MPC environment, 0 for standard yaw control
- `--total_timesteps`: Total training steps
- `--num_envs`: Number of parallel environments
- `--track`: Enable Weights & Biases logging
- `--cluster`: Enable cluster mode with run-checking

---

## Evaluating Models

After training an agent, evaluate it against baselines using the evaluation scripts. See `EVALUATION_SUMMARY.md` for a complete guide or `How to Eval.md` for a quick reference.

**Example evaluation workflow:**

```bash
# Evaluate trained SAC+MPC agent
python eval_sac_mpc.py --model_folder SAC1006

# Evaluate trained SAC agent (yaw-based)
python eval_sac_RL.py --model_folder SAC2001

# Evaluate baselines
python eval_greedy_baseline.py
python eval_mpc_baselines.py --agent_type oracle
python eval_mpc_baselines.py --agent_type front_turbine
python eval_mpc_baselines.py --agent_type simple_estimator
```

---

## Examples and Notebooks

The `examples/` directory contains Jupyter notebooks demonstrating the MPCRL package. See `examples/README.md` for details on running the notebooks.

---

## Project Structure

```
mpcrl/
├── config.py              # Path configuration
├── train_sac_mpc.py       # Main training script
├── eval_*.py              # Evaluation scripts
├── mpcrl/                 # Core package
│   ├── __init__.py
│   ├── mpc.py             # MPC model and optimization
│   ├── environment.py     # Training environment
│   ├── environment_eval.py# Evaluation environment
│   └── config.py          # Environment configuration
├── data/                  # Wind field data
├── examples/              # Jupyter notebooks
└── evals/                 # Evaluation results (generated)
```

---

## Contributing

Issues and pull requests are welcome. When contributing:
1. Follow the existing code style
2. Add tests for new functionality
3. Update documentation as needed
