import matplotlib.pyplot as plt
import os
import numpy as np


import xarray as xr
from pathos.pools import ProcessPool
from WindGym import AgentEvalFast
from WindGym import FarmEval
from WindGym.Agents import GreedyAgent, PyWakeAgent

from mpcrl import MPCenvEval, make_config
from config import get_turbbox_path, get_runs_mpc_dir
from simple_parsing import ArgumentParser
from torch.distributions.normal import Normal

import random
import time
from dataclasses import dataclass

import gymnasium as gym

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import tyro
from stable_baselines3.common.buffers import ReplayBuffer
from torch.utils.tensorboard import SummaryWriter

from WindGym import WindFarmEnv
import xarray as xr
import wandb


LOG_STD_MAX = 2
LOG_STD_MIN = -5

class Actor(nn.Module):
    def __init__(self, env, hidden_sizes=[256, 256]):
        super().__init__()

        self.model_type = "CleanRL"
        
        obs_dim = int(np.array(env.observation_space.shape).prod())
        act_dim = int(np.prod(env.action_space.shape))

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
                (env.action_space.high - env.action_space.low) / 2.0,
                dtype=torch.float32,
            ),
        )
        self.register_buffer(
            "action_bias",
            torch.tensor(
                (env.action_space.high + env.action_space.low) / 2.0,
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

    def get_action(self, x, deterministic=False):
        mean, log_std = self(x)
        std = log_std.exp()

        if deterministic:
            action = torch.tanh(mean) * self.action_scale + self.action_bias
            log_prob = None
            return action, log_prob, mean
        
        normal = torch.distributions.Normal(mean, std)
        x_t = normal.rsample()
        y_t = torch.tanh(x_t)
        action = y_t * self.action_scale + self.action_bias
        log_prob = normal.log_prob(x_t)
        log_prob -= torch.log(self.action_scale * (1 - y_t.pow(2)) + 1e-6)
        log_prob = log_prob.sum(1, keepdim=True)
        mean = torch.tanh(mean) * self.action_scale + self.action_bias
        return action, log_prob, mean


# NOTE: All evals should run with the power reward env.
# This speeds up the evaluation process.

def test_fun(arg):


    from WindGym import AgentEvalFast
    from WindGym import FarmEval
    from WindGym.utils.generate_layouts import generate_square_grid, generate_cirular_farm
    # from py_wake.examples.data.dtu10mw import DTU10MW as wind_turbine
    T_SIM = 1000  # Simulation time in seconds, 1 hour

    model_path = arg[0]
    wd = arg[1]
    ws = arg[2]
    ti = arg[3]
    eval_mode = arg[4]
    dt_sim = arg[5]
    dt_env = arg[6]
    yaw_step = arg[7]
    turbtype = arg[8]
    TI_type = arg[9]
    max_eps = arg[10]
    net_complexity = arg[11]
    box = arg[12]


    turbbox_path = get_turbbox_path(box)

    model_name = model_path.split('_')[0]
    step = int(model_path.split('_')[1].split('.')[0])

    model_folder = str(get_runs_mpc_dir() / model_name / model_path)

    # Import the correct wind turbine
    if turbtype == "DTU10MW":
        from py_wake.examples.data.dtu10mw import DTU10MW as wind_turbine
    elif turbtype == "V80":
        from py_wake.examples.data.hornsrev1 import V80 as wind_turbine

    turbine = wind_turbine()
    
    # Get the farm layout
    x_pos, y_pos = generate_square_grid(turbine=turbine,
                                        nx=3, ny=1,
                                        xDist=6, yDist=6)


    config_dict = make_config()
    config_dict["ActionMethod"] = "yaw"

    # print(f"Using: dt_sim={dt_sim}, dt_env={dt_env}, yaw_step={yaw_step}, turbtype={turbtype}, TI_type={TI_type}, max_eps={max_eps}, net_complexity={net_complexity}")

    env = FarmEval(
                turbine=turbine,
                n_passthrough=max_eps,
                x_pos=x_pos,
                y_pos=y_pos,
                ws_scaling_min=6, ws_scaling_max=15,  # wind speed scaling
                wd_scaling_min=270-30, wd_scaling_max=270+30,  # wind direction scaling
                ti_scaling_min=0.01, ti_scaling_max=0.15,  # turbulence intensity scaling
                TurbBox=get_turbbox_path(),
                config=config_dict,
                turbtype=TI_type,  # the type of turbulence.
                dt_sim=dt_sim,
                dt_env=dt_env,
                yaw_step_sim=yaw_step*dt_sim,
                   )

    device = torch.device("cpu")

    # Get the network architecture
    architectures = {
        "small": [128, 128],
        "medium": [256, 256],
        "default": [256, 256],
        "large": [512, 256, 128],
        "extra_large": [1024, 512, 256, 128],
        "wide": [512, 512, 512],
        "deep": [256, 256, 256, 256]
    }

    net_arch = architectures[net_complexity]

    model = Actor(env, hidden_sizes=net_arch).to(device)

    if os.path.exists(model_folder):
        print("Loading this model: ", model_folder)
        model.load_state_dict(torch.load(model_folder, weights_only=True, map_location=torch.device('cpu'))[0])
    else:
        print("Model not found: ", model_folder)
        raise FileNotFoundError(f"Model not found: {model_folder}")


    ds = AgentEvalFast(env, model,
                       model_step=step,
                       ws=ws, 
                       ti=ti,
                       wd=wd,
                       turbbox=box,  # BARE EN STRING
                       t_sim=T_SIM,
                       deterministic=eval_mode,
                       # debug=True,
                       )  # Default values
    return ds


@dataclass
class EvalArgs:
    """Arguments for evaluation"""
    model_folder: str = "HEJ:D"
    """the folder containing the trained model"""
    wandb_project: str = "MPC_RL"
    """the wandb project name to fetch run config from"""
    wandb_entity: str = None
    """the wandb entity name"""
    num_workers: int = 4
    """number of parallel workers for evaluation"""
    wdirs: list = None
    """wind directions to evaluate (default: [265, 270, 275])"""
    wss: list = None
    """wind speeds to evaluate (default: [9])"""
    TIs: list = None
    """turbulence intensities to evaluate (default: [0.05])"""
    boxes: list = None
    """turbulence boxes to evaluate (default: ["Random"])"""
    deterministic: bool = False
    """whether to use deterministic policy"""
    eval_all_checkpoints: bool = True
    """whether to evaluate all checkpoints or just the final one"""



if __name__ == '__main__':

    # Default evaluation conditions
    args = EvalArgs()

    parser = ArgumentParser()
    parser.add_arguments(EvalArgs, dest="eval_args")
    args = parser.parse_args()
    args = args.eval_args


    # Set default values if not provided
    wdirs = args.wdirs if args.wdirs is not None else [265, 270, 275]
    wss = args.wss if args.wss is not None else [10]
    TIs = args.TIs if args.TIs is not None else [0.07]
    BOXES = args.boxes if args.boxes is not None else ["Random"]
    deterministic_modes = [args.deterministic]

    if args.model_folder is None:
        print("Please provide a model folder to evaluate.")
        exit(1)
    # Check if the model folder exists
    model_folder = f"runs_MPC/{args.model_folder}"
    if not os.path.exists(model_folder):
        print(f"Model folder not found: {model_folder}")
        print("Please check the model folder path and try again.")
        exit(1)

    # Try to get config from wandb if available
    use_wandb = args.wandb_project is not None

    if use_wandb:
        api = wandb.Api()
        entity = args.wandb_entity if args.wandb_entity else "your-entity"
        project = args.wandb_project

        try:
            runs = api.runs(entity + "/" + project)

            # Find the run matching our model folder
            run = None
            for r in runs:
                if r.name == args.model_folder:
                    run = r
                    break

            if run is None:
                print(f"Warning: Could not find wandb run for {args.model_folder}")
                print("Using default config values")
                use_wandb = False
            else:
                print(f"Found wandb run: {run.name}")
                # Extract config from wandb
                dt_sim = run.config.get("dt_sim", 10)
                dt_env = run.config.get("dt_env", 30)
                yaw_step = run.config.get("yaw_step", 0.3)
                turbtype = run.config.get("turbtype", "DTU10MW")
                TI_type = run.config.get("TI_type", "None")
                max_eps = run.config.get("max_eps", 30)
                net_complexity = run.config.get("NetComplexity", "default")

                print(f"Loaded config from wandb for run: {run.name}")
        except Exception as e:
            print(f"Error accessing wandb: {e}")
            print("Using default config values")
            use_wandb = False

    # Use default values if wandb is not available
    if not use_wandb:
        print("not use_wandb")
        dt_sim = 5
        dt_env = 10
        yaw_step = 0.5
        turbtype = "DTU10MW"
        TI_type = "Random"
        max_eps = 30
        net_complexity = "default"
    print("TI_type:", TI_type)
    # Find all model files in the folder
    files = os.listdir(model_folder)
    model_files = [f for f in files if f.endswith(".pt")]

    if len(model_files) == 0:
        print(f"No model files found in: {model_folder}")
        exit(1)

    # Sort model files by step number
    model_files.sort(key=lambda x: int(x.split('_')[1].split('.')[0]))

    print("Found model files:")
    for f in model_files:
        print(f"  {f}")

    # Select which models to evaluate
    if args.eval_all_checkpoints:
        # Skip the second-to-last model (as in the original script)
        model_files_to_eval = [f for i, f in enumerate(model_files) if i != len(model_files) - 2]
    else:
        # Only evaluate the last checkpoint
        model_files_to_eval = [model_files[-1]]

    print("\nEvaluating these checkpoints:")
    for f in model_files_to_eval:
        print(f"  {f}")

    # Create all permutations of evaluation scenarios
    all_permutations = []
    for model_file in model_files_to_eval:
        for wdir in wdirs:
            for ws in wss:
                for ti in TIs:
                    for box in BOXES:
                        for eval_mode in deterministic_modes:
                            all_permutations.append([
                                model_file,
                                wdir,
                                ws,
                                ti,
                                eval_mode,
                                dt_sim,
                                dt_env,
                                yaw_step,
                                turbtype,
                                TI_type,
                                max_eps,
                                net_complexity,
                                box,
                            ])

    print(f"\nTotal evaluation scenarios: {len(all_permutations)}")

    # Check if eval file already exists
    eval_file_name = f"evals/{args.model_folder}.nc"
    if os.path.exists(eval_file_name):
        print(f"Warning: Eval file already exists: {eval_file_name}")
        response = input("Do you want to overwrite it? (y/n): ")
        if response.lower() != 'y':
            print("Evaluation cancelled.")
            exit(0)

    # Create evals directory if it doesn't exist
    os.makedirs("evals", exist_ok=True)

    # Run evaluation in parallel
    print(f"\nRunning evaluation with {args.num_workers} workers...")
    pool = ProcessPool(nodes=args.num_workers)

    results = pool.imap(test_fun, all_permutations)
    results = list(results)

    pool.close()
    pool.join()
    pool.clear()

    # Merge results and save
    print("\nMerging results...")
    ds_total = xr.merge(results)
    ds_total.to_netcdf(eval_file_name)

    print(f"\nEvaluation complete! Results saved to: {eval_file_name}")

    # Print summary statistics
    print("\n=== Evaluation Summary ===")
    print(f"Model: {args.model_folder}")
    print(f"Wind directions: {wdirs}")
    print(f"Wind speeds: {wss}")
    print(f"Turbulence intensities: {TIs}")
    print(f"Deterministic: {args.deterministic}")
    print(f"Number of checkpoints evaluated: {len(model_files_to_eval)}")
    print(f"Total scenarios: {len(all_permutations)}")
