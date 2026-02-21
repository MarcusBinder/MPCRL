# MPCRL

**Combining Reinforcement Learning with Model Predictive Control for Wind Farm Wake Steering**

An RL agent learns to estimate wind conditions from turbine measurements, then feeds those estimates to an MPC controller that optimizes yaw angles using a physics-based wake model. The result: near-optimal wake steering without requiring perfect wind knowledge.

---

## Architecture

<p align="center">
  <img src="figs/architecture.png" alt="SAC-MPC Architecture" width="450">
</p>

The RL agent (SAC) observes the wind farm state **s**<sub>env</sub> and outputs estimated wind conditions **s&#770;**<sup>MPC</sup> (wind direction, wind speed, turbulence intensity). These estimates are passed to the MPC controller, which uses an internal wake model and optimization to compute yaw angles **&gamma;** for each turbine.

---

## Key Results

### SAC-MPC matches idealized MPC performance

<p align="center">
  <img src="figs/percentage_increase_over_greedy_control.png" alt="Performance over greedy control" width="600">
</p>

SAC-MPC achieves approximately **20% power improvement** over greedy (no-steering) control, matching the performance of an idealized MPC that has perfect wind knowledge. Pure RL (SAC-RL) is more volatile and converges to a lower optimum.

### Wake fields are nearly identical to the oracle

<p align="center">
  <img src="figs/flow_plot_compare.png" alt="Wake field comparison" width="600">
</p>

The flow fields produced by SAC-MPC (bottom) closely match those from the idealized MPC (top), confirming that the learned wind estimates lead to equivalent steering strategies.

### Smooth, structured yaw control

<p align="center">
  <img src="figs/yaw_over_time.png" alt="Yaw angles over time" width="700">
</p>

SAC-MPC produces clean, step-like yaw trajectories (left) similar to the idealized MPC (right). In contrast, SAC-RL (center) outputs noisy, oscillating commands — a consequence of directly learning yaw angles without MPC structure.

### Near-zero constraint violations

<p align="center">
  <img src="figs/violations.png" alt="Constraint violations" width="600">
</p>

SAC-MPC maintains near-zero yaw constraint violations throughout training thanks to MPC's built-in constraints. SAC-RL initially violates constraints in ~23% of steps and slowly improves, but never fully eliminates violations.

### Learned wind estimation tracks true conditions

<p align="center">
  <img src="figs/believed.png" alt="Wind condition estimation" width="400">
</p>

The SAC agent learns to estimate wind direction, wind speed, and turbulence intensity (solid lines) that track the true values (dashed lines). The estimates adapt over time as conditions change, enabling the MPC to optimize accordingly.

---

## Method

1. **RL estimates wind conditions** — A Soft Actor-Critic (SAC) agent observes turbine power outputs and estimates three wind parameters: direction, speed, and turbulence intensity
2. **MPC optimizes yaw angles** — Given the estimated wind conditions, an MPC controller solves a constrained optimization problem over a receding horizon using an analytical wake model
3. **Physics-based wake model evaluates power** — The wind farm simulator (based on the FLORIDyn dynamic wake model) computes actual power production and provides the reward signal

This separation of concerns means the RL agent only needs to learn a 3-dimensional estimation problem rather than directly controlling all turbine yaw angles — dramatically reducing the action space and improving sample efficiency.

---

## Getting Started

```bash
git clone https://github.com/marcusm111/MPCRL.git
cd MPCRL
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt && pip install -e .

# Set path to wind turbulence data
export DATA_PATH=/path/to/your/Boxes/V80env/

# Train SAC-MPC
python train_sac_mpc.py --use_MPC 1 --total_timesteps 500000 --num_envs 4 --track
```

---

## Project Structure

```
MPCRL/
├── train_sac_mpc.py               # Main SAC + MPC training loop
├── eval_sac_mpc.py                # Evaluate trained SAC-MPC agents
├── eval_sac_RL.py                 # Evaluate trained SAC-RL agents
├── eval_mpc_baselines.py          # Evaluate MPC baselines (oracle, front-turbine, simple)
├── eval_greedy_baseline.py        # Evaluate greedy (no-steering) baseline
├── mpc_baseline_agents.py         # Baseline agent implementations
├── benchmark_optimizers.py        # MPC optimizer benchmarking
├── config.py                      # Path configuration
├── mpcrl/
│   ├── mpc.py                     # MPC model, wake model, optimization
│   ├── environment.py             # SAC training environment
│   ├── environment_eval.py        # Evaluation environment
│   ├── config.py                  # Environment configuration
│   └── validation/                # Hyperparameter validation and visualization
├── figs/                          # Result figures
├── data/                          # Wind-field input data
└── examples/                      # Usage examples
```

---

## Evaluation

Evaluate trained agents against baselines:

```bash
python eval_sac_mpc.py --model_folder SAC6020      # SAC + MPC agent
python eval_sac_RL.py --model_folder SAC2001        # SAC-only agent
python eval_mpc_baselines.py --agent_type oracle    # MPC with perfect knowledge
python eval_greedy_baseline.py                      # No-steering baseline
```
