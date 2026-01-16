"""
SAC (Soft Actor-Critic) training script for MPC-based wind farm control.

This script trains an RL agent to predict wind conditions that are fed to an MPC
controller for optimal wake steering. The agent learns to estimate wind direction,
wind speed, and turbulence intensity from observations.

Based on CleanRL's SAC implementation:
https://docs.cleanrl.dev/rl-algorithms/sac/#sac_continuous_actionpy

Usage:
    # Local training (with wandb tracking)
    python train_sac_mpc.py --track

    # Cluster training (checks for existing runs, uses cluster paths)
    python train_sac_mpc.py --cluster --track

    # Training with specific hyperparameters
    python train_sac_mpc.py --total_timesteps 500000 --num_envs 4 --use_MPC 1
"""

import os
import random
import time
from dataclasses import dataclass
from copy import deepcopy
import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import tyro
from stable_baselines3.common.buffers import ReplayBuffer
from torch.utils.tensorboard import SummaryWriter
import copy
from typing import Literal
from collections import deque

from mpcrl import MPCenv, make_config
from config import get_turbbox_path

from WindGym import WindFarmEnv, FarmEval
from WindGym.wrappers import RecordEpisodeVals
from WindGym.utils.generate_layouts import generate_square_grid, generate_cirular_farm
import pickle


@dataclass
class Args:
    # Execution mode
    cluster: bool = False
    """if toggled, runs in cluster mode with run-checking and cluster paths"""
    verbose: bool = True
    """if toggled, debug information will be printed"""
    run_folder: str = "runs"
    """the folder where to save the runs"""
    max_eps: int = 30
    """the maximum number of inflow passes"""
    exp_name: str = os.path.basename(__file__)[: -len(".py")]
    """the name of this experiment"""
    save_interval: int = 1_000_000
    """the interval to save the model"""
    seed: int = 1
    """seed of the experiment"""
    torch_deterministic: bool = True
    """if toggled, `torch.backends.cudnn.deterministic=False`"""
    cuda: bool = True
    """if toggled, cuda will be enabled by default"""
    track: bool = False
    """if toggled, this experiment will be tracked with Weights and Biases"""
    wandb_project_name: str = "MPC_RL"
    """the wandb's project name"""
    wandb_entity: str = None
    """the entity (team) of wandb's project"""
    save_model: int = 1
    """whether to save model into the `run_folder/{run_name}` folder"""
    turbtype: str = "DTU10MW"
    """the type of the wind turbine"""
    TI_type: str = "None"
    """the type of the turbulence model"""
    dt_sim: int = 10
    """the time step of the simulation"""
    dt_env: int = 60
    """the time step of the environment"""
    yaw_step: float = 0.5
    """the yaw step of the environment"""
    save_init: int = 1
    """if toggled, the initial model will be saved to the `{run_folder}/{run_name}` folder"""
    farm_layout: str = "3x1"
    """farm layout: '3x1' or '3x3'"""
    yaw_soft_threshold: float = 30.0
    """soft threshold for yaw violation tracking"""
    use_MPC: int = 0
    """if 1, use MPC environment; if 0, use standard yaw-based environment"""
    pen_type: str = "None"
    """penalty type: 'None' or 'change'"""
    rew_type: str = "Power_avg"
    """reward type for power calculation"""

    # Algorithm specific arguments
    total_timesteps: int = 100_000
    """total timesteps of the experiments"""
    num_envs: int = 1
    """the number of parallel game environments"""
    buffer_size: int = int(1e6)
    """the replay memory buffer size"""
    gamma: float = 0.99
    """the discount factor gamma"""
    tau: float = 0.005
    """target smoothing coefficient (default: 0.005)"""
    batch_size: int = 256
    """the batch size of sample from the reply memory"""
    learning_starts: int = 1000
    """timestep to start learning"""
    policy_lr: float = 3e-4
    """the learning rate of the policy network optimizer"""
    q_lr: float = 1e-3
    """the learning rate of the Q network optimizer"""
    policy_frequency: int = 2
    """the frequency of training policy (delayed)"""
    target_network_frequency: int = 1
    """the frequency of updates for the target networks"""
    alpha: float = 0.2
    """Entropy regularization coefficient."""
    autotune: bool = True
    """automatic tuning of the entropy coefficient"""
    NetComplexity: Literal["default", "large", "small", "medium", "extra_large", "wide", "deep"] = "default"
    """network size preset"""


class ViolationTracker:
    """
    Tracks yaw angle violations during training.

    Note that this is per farm, not per turbine. So 17% yaw violations means
    that 17% of all actions exceeded the threshold, not 17% of all turbines.
    """
    def __init__(self, num_envs, at_limit_threshold=29.95,
                 soft_threshold=25.0, buffer_length=100):
        self.num_envs = num_envs
        self.at_limit_threshold = at_limit_threshold
        self.soft_threshold = soft_threshold
        # Per-episode counters
        self.episode_at_limit = np.zeros(num_envs, dtype=np.int32)
        self.episode_soft_violations = np.zeros(num_envs, dtype=np.int32)
        self.episode_steps = np.zeros(num_envs, dtype=np.int32)
        # Moving average queues
        self.at_limit_queue = deque(maxlen=buffer_length)
        self.soft_violations_queue = deque(maxlen=buffer_length)
        self.at_limit_pct_queue = deque(maxlen=buffer_length)
        self.soft_violations_pct_queue = deque(maxlen=buffer_length)
        # Cumulative counters (never reset)
        self.cumulative_at_limit = 0
        self.cumulative_soft_violations = 0
        self.cumulative_steps = 0
        self.cumulative_episodes = 0

    def update(self, yaw_angles, dones):
        if yaw_angles.ndim == 1:
            yaw_angles = yaw_angles.reshape(self.num_envs, -1)
        at_limit_mask = np.abs(yaw_angles) >= self.at_limit_threshold
        soft_mask = np.abs(yaw_angles) >= self.soft_threshold
        at_limit_count = np.sum(at_limit_mask, axis=1)
        soft_count = np.sum(soft_mask, axis=1)
        # Per-episode accumulation
        self.episode_at_limit += at_limit_count
        self.episode_soft_violations += soft_count
        self.episode_steps += 1
        # Cumulative accumulation
        self.cumulative_at_limit += np.sum(at_limit_count)
        self.cumulative_soft_violations += np.sum(soft_count)
        self.cumulative_steps += self.num_envs
        # Episode end handling
        if np.any(dones):
            for env_idx in np.where(dones)[0]:
                total_at_limit = self.episode_at_limit[env_idx]
                total_soft = self.episode_soft_violations[env_idx]
                total_actions = max(1, self.episode_steps[env_idx]) * yaw_angles.shape[1]
                self.at_limit_queue.append(total_at_limit)
                self.soft_violations_queue.append(total_soft)
                self.at_limit_pct_queue.append((total_at_limit / max(1, total_actions)) * 100)
                self.soft_violations_pct_queue.append((total_soft / max(1, total_actions)) * 100)
                self.cumulative_episodes += 1
                self.episode_at_limit[env_idx] = 0
                self.episode_soft_violations[env_idx] = 0
                self.episode_steps[env_idx] = 0

    def get_stats(self):
        # Per-episode stats
        if len(self.at_limit_queue) == 0:
            per_ep = {'at_limit_mean': 0.0, 'soft_violations_mean': 0.0,
                     'at_limit_pct_mean': 0.0, 'soft_violations_pct_mean': 0.0}
        else:
            per_ep = {
                'at_limit_mean': np.mean(self.at_limit_queue),
                'soft_violations_mean': np.mean(self.soft_violations_queue),
                'at_limit_pct_mean': np.mean(self.at_limit_pct_queue),
                'soft_violations_pct_mean': np.mean(self.soft_violations_pct_queue),
            }
        # Cumulative stats
        cumul = {
            'cumulative_at_limit': self.cumulative_at_limit,
            'cumulative_soft_violations': self.cumulative_soft_violations,
            'cumulative_episodes': self.cumulative_episodes,
            'cumulative_steps': self.cumulative_steps,
            'at_limit_per_1000_steps': (self.cumulative_at_limit / max(1, self.cumulative_steps) * 1000),
            'soft_violations_per_1000_steps': (self.cumulative_soft_violations / max(1, self.cumulative_steps) * 1000),
        }
        return {**per_ep, **cumul}


def make_env(args, wind_turbine, seed):
    """Create a training environment."""
    if args.farm_layout == "3x1":
        x_pos, y_pos = generate_square_grid(turbine=wind_turbine(),
                                            nx=3, ny=1,
                                            xDist=5, yDist=5)
    elif args.farm_layout == "3x3":
        x_pos, y_pos = generate_square_grid(turbine=wind_turbine(),
                                            nx=3, ny=3,
                                            xDist=5, yDist=5)

    config_dict = make_config()

    if args.pen_type == "change":
        config_dict["act_pen"]["action_penalty"] = 0.05
        config_dict["act_pen"]["action_penalty_type"] = "Change"

    config_dict["power_def"]["Power_reward"] = args.rew_type

    turbbox_path = get_turbbox_path()

    if args.use_MPC:
        env = MPCenv(turbine=wind_turbine(),
                     n_passthrough=args.max_eps,
                     x_pos=x_pos,
                     y_pos=y_pos,
                     ws_scaling_min=6, ws_scaling_max=15,
                     wd_scaling_min=270-30, wd_scaling_max=270+30,
                     ti_scaling_min=0.01, ti_scaling_max=0.15,
                     TurbBox=turbbox_path,
                     config=config_dict,
                     turbtype=args.TI_type,
                     dt_sim=args.dt_sim,
                     dt_env=args.dt_env,
                     yaw_step_sim=args.yaw_step*args.dt_sim,
                     )
    else:
        config_dict["ActionMethod"] = "yaw"
        env = WindFarmEnv(turbine=wind_turbine(),
                         n_passthrough=args.max_eps,
                         x_pos=x_pos,
                         y_pos=y_pos,
                         ws_scaling_min=6, ws_scaling_max=15,
                         wd_scaling_min=270-30, wd_scaling_max=270+30,
                         ti_scaling_min=0.01, ti_scaling_max=0.15,
                         TurbBox=turbbox_path,
                         config=config_dict,
                         turbtype=args.TI_type,
                         dt_sim=args.dt_sim,
                         dt_env=args.dt_env,
                         yaw_step_sim=args.yaw_step*args.dt_sim,
                         )

    env.action_space.seed(seed)
    return env


class SoftQNetwork(nn.Module):
    """Soft Q-Network for SAC."""
    def __init__(self, env, hidden_sizes):
        super().__init__()
        obs_dim = int(np.array(env.single_observation_space.shape).prod())
        act_dim = int(np.prod(env.single_action_space.shape))
        in_dim = obs_dim + act_dim

        layers = []
        prev = in_dim
        for h in hidden_sizes:
            layers.append(nn.Linear(prev, h))
            layers.append(nn.ReLU())
            prev = h
        self.backbone = nn.Sequential(*layers) if layers else nn.Identity()
        self.q_head = nn.Linear(prev, 1)

    def forward(self, x, a):
        x = torch.cat([x, a], 1)
        x = self.backbone(x)
        x = self.q_head(x)
        return x


LOG_STD_MAX = 2
LOG_STD_MIN = -5


class Actor(nn.Module):
    """Actor network for SAC."""
    def __init__(self, env, hidden_sizes):
        super().__init__()
        obs_dim = int(np.array(env.single_observation_space.shape).prod())
        act_dim = int(np.prod(env.single_action_space.shape))

        layers = []
        prev = obs_dim
        for h in hidden_sizes:
            layers.append(nn.Linear(prev, h))
            layers.append(nn.ReLU())
            prev = h
        self.backbone = nn.Sequential(*layers) if layers else nn.Identity()
        last_dim = prev if hidden_sizes else obs_dim

        self.fc_mean = nn.Linear(last_dim, act_dim)
        self.fc_logstd = nn.Linear(last_dim, act_dim)
        # action rescaling
        self.register_buffer(
            "action_scale",
            torch.tensor(
                (env.single_action_space.high - env.single_action_space.low) / 2.0,
                dtype=torch.float32,
            ),
        )
        self.register_buffer(
            "action_bias",
            torch.tensor(
                (env.single_action_space.high + env.single_action_space.low) / 2.0,
                dtype=torch.float32,
            ),
        )

    def forward(self, x):
        x = self.backbone(x)
        mean = self.fc_mean(x)
        log_std = self.fc_logstd(x)
        log_std = torch.tanh(log_std)
        log_std = LOG_STD_MIN + 0.5 * (LOG_STD_MAX - LOG_STD_MIN) * (log_std + 1)
        return mean, log_std

    def get_action(self, x):
        mean, log_std = self(x)
        std = log_std.exp()
        normal = torch.distributions.Normal(mean, std)
        x_t = normal.rsample()
        y_t = torch.tanh(x_t)
        action = y_t * self.action_scale + self.action_bias
        log_prob = normal.log_prob(x_t)
        log_prob -= torch.log(self.action_scale * (1 - y_t.pow(2)) + 1e-6)
        log_prob = log_prob.sum(1, keepdim=True)
        mean = torch.tanh(mean) * self.action_scale + self.action_bias
        return action, log_prob, mean


def save_model(args, run_name, actor, qf1, qf2, step_number):
    """Save the model checkpoint."""
    model_path = f"{args.run_folder}/{run_name}/{args.exp_name}_{step_number}.pt"
    torch.save((actor.state_dict(), qf1.state_dict(), qf2.state_dict()), model_path)
    print(f"Model saved to {model_path}")


def make_eval_env(args, wind_turbine, idx):
    """Create an evaluation environment."""
    config = make_config()

    x_pos, y_pos = generate_square_grid(turbine=wind_turbine(),
                                        nx=3, ny=1,
                                        xDist=5, yDist=5)

    ws_list = [9, 9, 9]
    wd_list = [265, 270, 275]

    turbbox_path = get_turbbox_path()

    env = FarmEval(turbine=wind_turbine(),
                   yaw_init="Zeros",
                   TurbBox=turbbox_path,
                   reset_init=False,
                   x_pos=x_pos,
                   y_pos=y_pos,
                   config=config,
                   turbtype=args.TI_type,
                   dt_sim=args.dt_sim,
                   dt_env=args.dt_env,
                   yaw_step_sim=args.yaw_step,
                   )

    ws = ws_list[idx]
    wd = wd_list[idx]
    env.set_wind_vals(ws=ws, ti=0.05, wd=wd)
    return env


def evaluate(args, trained_agent, hidden_sizes, n_envs=3, n_steps=400):
    """Evaluate the trained agent."""
    if args.turbtype == "DTU10MW":
        from py_wake.examples.data.dtu10mw import DTU10MW as wind_turbine
    elif args.turbtype == "V80":
        from py_wake.examples.data.hornsrev1 import V80 as wind_turbine

    eval_envs = gym.vector.AsyncVectorEnv(
        [lambda idx=idx: make_eval_env(args, wind_turbine, idx) for idx in range(n_envs)],
        autoreset_mode=gym.vector.AutoresetMode.SAME_STEP,
    )
    eval_envs = RecordEpisodeVals(eval_envs)

    device = torch.device("cuda" if torch.cuda.is_available() and args.cuda else "cpu")

    eval_agent = Actor(eval_envs, hidden_sizes=hidden_sizes).to(device)
    eval_agent.load_state_dict(trained_agent.state_dict())
    eval_agent.eval()

    obs, _ = eval_envs.reset()
    total_power = 0

    for _ in range(n_steps):
        actions, _, _ = eval_agent.get_action(torch.Tensor(obs).to(device))
        next_obs, _, _, _, infos = eval_envs.step(actions.detach().numpy())
        obs = next_obs
        total_power += infos["Power agent"].sum()

    eval_score = total_power / eval_envs.num_envs / eval_envs.single_action_space.shape[0] / n_steps

    eval_envs.close()
    del eval_envs
    del eval_agent

    return eval_score


def check_existing_run(args, run_name):
    """Check if a run already exists and is finished (cluster mode only)."""
    if not args.cluster:
        return False

    try:
        import wandb
        api = wandb.Api(timeout=300)
        runs = api.runs(f"manils-danmarks-tekniske-universitet-dtu/{args.wandb_project_name}")
        matched = [r for r in runs if r.name == run_name]

        if not matched:
            print(f"No existing run with name={run_name}")
            return False

        run = matched[0]
        print(f"Found run {run.id} with state={run.state}")
        if run.state == "finished":
            print("Run already finished, skipping")
            return True
        else:
            print("Run not finished, continuing")
            return False
    except Exception as e:
        print(f"Could not check for existing runs: {e}")
        return False


def main():
    import stable_baselines3 as sb3

    if sb3.__version__ < "2.0":
        raise ValueError(
            "Ongoing migration: run the following command to install the new dependencies:\n"
            "poetry run pip install \"stable_baselines3==2.0.0a1\""
        )

    args = tyro.cli(Args)
    run_name = f"{args.exp_name}"
    args.algo = 'SAC'

    # Create run folder
    os.makedirs(args.run_folder, exist_ok=True)

    # Check for existing run (cluster mode)
    if check_existing_run(args, run_name):
        return

    # Initialize wandb tracking
    if args.track:
        import wandb
        wandb.init(
            project=args.wandb_project_name,
            entity=args.wandb_entity,
            sync_tensorboard=True,
            config=vars(args),
            name=run_name,
            monitor_gym=True,
            save_code=True,
        )

    writer = SummaryWriter(f"{args.run_folder}/{run_name}")
    writer.add_text(
        "hyperparameters",
        "|param|value|\n|-|-|\n%s" % (
            "\n".join([f"|{key}|{value}|" for key, value in vars(args).items()])),
    )

    # Seeding
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.deterministic = args.torch_deterministic

    eval_freq = 50_000_000  # Evaluation frequency
    next_eval = eval_freq

    device = torch.device("cuda" if torch.cuda.is_available() and args.cuda else "cpu")

    # Import wind turbine
    if args.turbtype == "DTU10MW":
        from py_wake.examples.data.dtu10mw import DTU10MW as wind_turbine
    elif args.turbtype == "V80":
        from py_wake.examples.data.hornsrev1 import V80 as wind_turbine

    print("Creating environments...")
    envs = gym.vector.AsyncVectorEnv(
        [lambda i=i: make_env(args, wind_turbine, args.seed + i) for i in range(args.num_envs)],
        autoreset_mode=gym.vector.AutoresetMode.SAME_STEP,
    )
    envs = RecordEpisodeVals(envs)
    print("Environments created and wrapped")

    config_used = make_config()
    yaw_max = config_used["farm"]["yaw_max"]

    violation_tracker = ViolationTracker(
        num_envs=args.num_envs,
        at_limit_threshold=yaw_max - 0.05,
        soft_threshold=args.yaw_soft_threshold,
    )

    assert isinstance(envs.single_action_space, gym.spaces.Box), "Only continuous action space is supported"

    max_action = float(envs.single_action_space.high[0])

    architectures = {
        "small": [128, 128],
        "medium": [256, 256],
        "default": [256, 256],
        "large": [512, 256, 128],
        "extra_large": [1024, 512, 256, 128],
        "wide": [512, 512, 512],
        "deep": [256, 256, 256, 256]
    }
    net_arch = architectures[args.NetComplexity]

    actor = Actor(envs, hidden_sizes=net_arch).to(device)
    qf1 = SoftQNetwork(envs, hidden_sizes=net_arch).to(device)
    qf2 = SoftQNetwork(envs, hidden_sizes=net_arch).to(device)

    if args.save_init:
        save_model(args, run_name, actor, qf1, qf2, 0)

    # Setup target networks
    qf1_target = SoftQNetwork(envs, hidden_sizes=net_arch).to(device)
    qf2_target = SoftQNetwork(envs, hidden_sizes=net_arch).to(device)
    qf1_target.load_state_dict(qf1.state_dict())
    qf2_target.load_state_dict(qf2.state_dict())

    q_optimizer = optim.Adam(list(qf1.parameters()) + list(qf2.parameters()), lr=args.q_lr)
    actor_optimizer = optim.Adam(list(actor.parameters()), lr=args.policy_lr)

    # Automatic entropy tuning
    if args.autotune:
        target_entropy = -torch.prod(torch.Tensor(envs.single_action_space.shape).to(device)).item()
        log_alpha = torch.zeros(1, requires_grad=True, device=device)
        alpha = log_alpha.exp().item()
        a_optimizer = optim.Adam([log_alpha], lr=args.q_lr)
    else:
        alpha = args.alpha

    envs.single_observation_space.dtype = np.float32
    rb = ReplayBuffer(
        args.buffer_size,
        envs.single_observation_space,
        envs.single_action_space,
        device,
        n_envs=args.num_envs,
        handle_timeout_termination=False,
    )

    start_time = time.time()
    global_step = 0
    num_steps = args.total_timesteps // args.num_envs

    print(f"Running for {num_steps} steps")
    print(f"Total timesteps: {args.total_timesteps}")
    print(f"Num envs: {args.num_envs}")

    save_interval = args.save_interval
    next_save = save_interval

    step_reward_window = deque(maxlen=1000)

    obs, _ = envs.reset(seed=args.seed)
    print("Environments reset, starting training")

    for update in range(num_steps + 2):
        # Action selection
        if global_step < args.learning_starts:
            actions = np.array([envs.single_action_space.sample() for _ in range(envs.num_envs)])
        else:
            actions, _, _ = actor.get_action(torch.Tensor(obs).to(device))
            actions = actions.detach().cpu().numpy()

        global_step += args.num_envs

        # Execute action
        next_obs, rewards, terminations, truncations, infos = envs.step(actions)

        # Track per-step rewards
        step_reward_window.extend(np.array(rewards).flatten().tolist())

        # Track violations
        if "yaw angles agent" in infos:
            violation_tracker.update(infos["yaw angles agent"], terminations | truncations)

        # Log episode metrics
        if "final_info" in infos:
            writer.add_scalar("charts/episodic_return", np.mean(envs.return_queue), global_step)
            writer.add_scalar("charts/episodic_length", np.mean(envs.length_queue), global_step)
            writer.add_scalar("charts/episodic_power", np.mean(envs.mean_power_queue), global_step)
            writer.add_scalar("charts/episodic_power_nowake", np.mean(envs.mean_power_queue_nowake), global_step)
            writer.add_scalar("charts/episodic_yaw", np.mean(envs.total_yaw_travel_queue), global_step)

            if hasattr(envs, 'mean_power_queue_baseline'):
                writer.add_scalar("charts/episodic_power_baseline", np.mean(envs.mean_power_queue_baseline), global_step)

            stats = violation_tracker.get_stats()
            writer.add_scalar("violations/at_limit_count", stats['at_limit_mean'], global_step)
            writer.add_scalar("violations/soft_violations_count", stats['soft_violations_mean'], global_step)
            writer.add_scalar("violations/at_limit_pct", stats['at_limit_pct_mean'], global_step)
            writer.add_scalar("violations/soft_violations_pct", stats['soft_violations_pct_mean'], global_step)
            writer.add_scalar("violations/cumulative_at_limit_total", stats['cumulative_at_limit'], global_step)
            writer.add_scalar("violations/cumulative_soft_violations_total", stats['cumulative_soft_violations'], global_step)
            writer.add_scalar("violations/at_limit_per_1000_steps", stats['at_limit_per_1000_steps'], global_step)
            writer.add_scalar("violations/soft_violations_per_1000_steps", stats['soft_violations_per_1000_steps'], global_step)

        # Handle terminal observations
        real_next_obs = next_obs.copy()
        for idx, trunc in enumerate(truncations):
            if trunc:
                real_next_obs[idx] = infos["final_obs"][idx]

        rb.add(obs, real_next_obs, actions, rewards, terminations, infos)
        obs = next_obs

        # Training
        if global_step > args.learning_starts:
            data = rb.sample(args.batch_size)

            with torch.no_grad():
                next_state_actions, next_state_log_pi, _ = actor.get_action(data.next_observations)
                qf1_next_target = qf1_target(data.next_observations, next_state_actions)
                qf2_next_target = qf2_target(data.next_observations, next_state_actions)
                min_qf_next_target = torch.min(qf1_next_target, qf2_next_target) - alpha * next_state_log_pi
                next_q_value = data.rewards.flatten() + (1 - data.dones.flatten()) * args.gamma * min_qf_next_target.view(-1)

            qf1_a_values = qf1(data.observations, data.actions).view(-1)
            qf2_a_values = qf2(data.observations, data.actions).view(-1)
            qf1_loss = F.mse_loss(qf1_a_values, next_q_value)
            qf2_loss = F.mse_loss(qf2_a_values, next_q_value)
            qf_loss = qf1_loss + qf2_loss

            q_optimizer.zero_grad()
            qf_loss.backward()
            q_optimizer.step()

            if update % args.policy_frequency == 0:
                for _ in range(args.policy_frequency):
                    pi, log_pi, _ = actor.get_action(data.observations)
                    qf1_pi = qf1(data.observations, pi)
                    qf2_pi = qf2(data.observations, pi)
                    min_qf_pi = torch.min(qf1_pi, qf2_pi)
                    actor_loss = ((alpha * log_pi) - min_qf_pi).mean()

                    actor_optimizer.zero_grad()
                    actor_loss.backward()
                    actor_optimizer.step()

                    if args.autotune:
                        with torch.no_grad():
                            _, log_pi, _ = actor.get_action(data.observations)
                        alpha_loss = (-log_alpha.exp() * (log_pi + target_entropy)).mean()

                        a_optimizer.zero_grad()
                        alpha_loss.backward()
                        a_optimizer.step()
                        alpha = log_alpha.exp().item()

            # Update target networks
            if update % args.target_network_frequency == 0:
                for param, target_param in zip(qf1.parameters(), qf1_target.parameters()):
                    target_param.data.copy_(args.tau * param.data + (1 - args.tau) * target_param.data)
                for param, target_param in zip(qf2.parameters(), qf2_target.parameters()):
                    target_param.data.copy_(args.tau * param.data + (1 - args.tau) * target_param.data)

        # Logging
        if update % 5 == 0:
            if global_step > args.learning_starts:
                writer.add_scalar("losses/qf1_values", qf1_a_values.mean().item(), global_step)
                writer.add_scalar("losses/qf2_values", qf2_a_values.mean().item(), global_step)
                writer.add_scalar("losses/qf1_loss", qf1_loss.item(), global_step)
                writer.add_scalar("losses/qf2_loss", qf2_loss.item(), global_step)
                writer.add_scalar("losses/qf_loss", qf_loss.item() / 2.0, global_step)
                writer.add_scalar("losses/actor_loss", actor_loss.item(), global_step)
                writer.add_scalar("losses/alpha", alpha, global_step)

                if args.autotune:
                    writer.add_scalar("losses/alpha_loss", alpha_loss.item(), global_step)

            writer.add_scalar("charts/step_reward_mean_1000",
                            float(np.mean(step_reward_window)) if len(step_reward_window) > 0 else 0.0,
                            global_step)

            stats = violation_tracker.get_stats()
            writer.add_scalar("violations/cumulative_at_limit_total", stats['cumulative_at_limit'], global_step)
            writer.add_scalar("violations/cumulative_soft_violations_total", stats['cumulative_soft_violations'], global_step)
            writer.add_scalar("violations/at_limit_per_1000_steps", stats['at_limit_per_1000_steps'], global_step)
            writer.add_scalar("violations/soft_violations_per_1000_steps", stats['soft_violations_per_1000_steps'], global_step)

            if args.verbose:
                print(f"SPS: {int(global_step / (time.time() - start_time))}")

            writer.add_scalar("charts/SPS", int(global_step / (time.time() - start_time)), global_step)

        # Evaluation
        if global_step > next_eval:
            print(f"Evaluating at global step: {global_step}")
            eval_score = evaluate(args, actor, hidden_sizes=net_arch, n_envs=3, n_steps=400)
            print(f"Eval score: {eval_score}")
            writer.add_scalar("charts/eval_score", eval_score, global_step)
            next_eval += eval_freq

        # Save checkpoint
        if global_step >= next_save:
            if args.save_model:
                save_model(args, run_name, actor, qf1, qf2, global_step)
            next_save += save_interval

    print("Training finished.")
    if args.save_model:
        save_model(args, run_name, actor, qf1, qf2, global_step)

    envs.close()
    writer.close()


if __name__ == "__main__":
    main()
