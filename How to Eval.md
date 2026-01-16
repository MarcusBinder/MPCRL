# How to evaluate a trained agent.


In total we want to evaluate 3 types of agents.
- MPC+RL
- MPC
-- MPC with 'oracle' information 
-- MPC with 'realistic' infomation
- Greedy

## Evaluating MPC+RL

After training an RL agent, you can run the `eval_sac_mpc.py` script. 

`python eval_sac_mpc.py --model_folder 'SAC1006'`

The following are with MPC+RL
SAC90:
- 03 OK
- 04 OK
- 05 OK
- 09 OK - bad
- 10 OK - bad 
- 11 OK - bad
- 15 OK
- 16 OK
- 17 OK
- 21 OK - bad
- 22 OK - bad
- 23 OK - bad


The following are ONLY RL
SAC90:
- 00 OK
- 01 OK
- 02 OK
- 06 OK
- 07 OK
- 08 OK
- 12 OK
- 13 OK
- 14 OK
- 18 OK
- 19 OK
- 20 OK

## Evaluating greedy

For this we need the `eval_greedy_baseline.py`

Make sure that the arguments are correct. 

## Evaluating with MPC

For this we need the `eval_mpc_baselines.py`

There are the following 'agents' all located in the `mpc_baseline_agents.py` file:
- oracle
- front_turbine
- simple_estimator

To use call:
`python eval_mpc_baselines --agent_type oracle`