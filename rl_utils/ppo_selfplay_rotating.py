import numpy as np
import time
import random
import math
import os

from itertools import product
from typing import Mapping, Sequence

import torch
import torch.nn as nn
import torch.optim as optim

import firm_world

from rl_utils.ppo_cnn_agent import CNNAgent_Spatial_Strat_CompExp as CNNAgent
import strategies.heuristic_agent as heuristic_agents
import rl_utils.selfplay_utils as selfplay_utils


class PPOSelfPlayRotating:
    def __init__(self,
                 model,
                 FirmWorldVersion = 'TCT',
                 UPDATE_EPOCHS=5, BATCH_SIZE=32,
                 PG_COEF=1, VF_COEF=0.1, ENT_COEF=0.01, KL_COEF=0.0,
                 CLIP_COEF=0.1, CLIP_VLOSS=True, CLIP_VLOSS_COEF=0.8,
                 ENT_DECAY=0.1,
                 LR_ALPHA=0.0015, ANNEAL_LR=False, DYN_ANNEAL_LR=False, LR_ANNEAL_RATE=0.99,
                 GAMMA=0.99, GAE_LAMBDA=0.6,
                 NORM_ADV=False, NORM_RETURN=False,
                 MAX_GRAD_NORM=None, TARGET_KL=None,
                 EPSILON=0.5, EPISOLON_ANNEALING=1,
                 use_cuda: bool = False,
                 model_output_path: str = 'test/models/',
                 print_optim_summary: bool = True, print_optim_details: bool = False,
                 print_gradient_details: bool = False, verbose: bool = False,
                 ):
        torch.manual_seed(0)
        np.random.seed(0)
        random.seed(0)

        self.device = torch.device("cuda" if torch.cuda.is_available() and use_cuda else "cpu")
        if use_cuda and torch.cuda.is_available() is False:
            print(f'Warning: Use Cuda is True, but no Cuda device available')

        print(f'\nInitializing training on device: {self.device}')

        # Store model output path
        self.model_output_path = model_output_path

        # Create folder if not existing
        os.makedirs(self.model_output_path, exist_ok=True)

        # Store btach processing parameters
        self.UPDATE_EPOCHS = UPDATE_EPOCHS
        self.BATCH_SIZE = BATCH_SIZE

        # Store loss coeefficients
        self.PG_COEF = PG_COEF
        self.VF_COEF = VF_COEF
        self.ENT_COEF = ENT_COEF
        self.KL_COEF = KL_COEF

        # Store clipping coefficients
        self.CLIP_COEF = CLIP_COEF
        self.CLIP_VLOSS = CLIP_VLOSS
        self.CLIP_VLOSS_COEF = CLIP_VLOSS_COEF

        # Store entropy coeefficient decay
        self.ENT_DECAY = ENT_DECAY

        # Store info on Learning Rate (LR) annealing
        self.LR_ALPHA = LR_ALPHA
        self.ANNEAL_LR = ANNEAL_LR
        self.DYN_ANNEAL_LR = DYN_ANNEAL_LR
        self.LR_ANNEAL_RATE = LR_ANNEAL_RATE

        # Store GAE parameters
        self.GAMMA = GAMMA
        self.GAE_LAMBDA = GAE_LAMBDA

        # Store info whether mini batches should be normalized (Advantages/ Returns)
        self.NORM_ADV = NORM_ADV
        self.NORM_RETURN = NORM_RETURN

        # Store info on gradient normalization and target KLs
        self.MAX_GRAD_NORM = MAX_GRAD_NORM
        self.TARGET_KL = TARGET_KL

        # Store info on epsilon greedy annealing
        self.EPSILON = EPSILON
        self.EPISOLON_ANNEALING = EPISOLON_ANNEALING

        # Store logging settings
        self.print_optim_summary = print_optim_summary
        self.print_optim_details = print_optim_details
        self.print_gradient_details = print_gradient_details
        self.verbose = verbose

        # Set up classes and functions based on sim version to be used
        self.FirmWorldVersion = FirmWorldVersion
        self.FirmWorldEnv = firm_world.get_simulation_class(self.FirmWorldVersion)
        self.featurizer = selfplay_utils.get_featurizer(self.FirmWorldVersion)
        self.Heuristic_Agent = heuristic_agents.get_heuristic_agent_class(self.FirmWorldVersion)

        # Load generic dimensions from simulation version
        firmworld_dims = selfplay_utils.get_firmworld_dims(sim_version=self.FirmWorldVersion)

        self.num_actions = firmworld_dims['num_actions']
        self.obs_depth = firmworld_dims['obs_depth']
        self.comp_depth = firmworld_dims['comp_depth']
        self.playhist_depth = firmworld_dims['playhist_depth']
        self.context_depth = firmworld_dims['context_depth']
        self.num_modes = firmworld_dims['num_modes']
        self.gen_context_depth = firmworld_dims['gen_context_depth']

        # Set agent from instance or config
        if isinstance(model, CNNAgent):
            self.agent = model
        elif isinstance(model, dict):
            self.agent = CNNAgent.from_dict(model)
        else:
            raise TypeError("Unsupported model type. Please provide a config dict or a model instance")

        self.agent.to(self.device)

        # Create empty lists for all agents and for learning agents
        self.agents = None
        self.learning_agents = None
        self.optimizers = None
        self.ent_coef = None

    def train(self,
              countries, num_seeds, num_firms, num_years, reward_type='PROFIT_RATIO_REWARD',
              start_seed: int = 0,
              data_dict: Mapping[str, int | float | Sequence[float]] = {},
              agents=None,
              learning_agents=None,
              league_agents=None,
              train_parallel_world: int = 1,
              self_play: bool = False,
              self_play_all_learning: bool = False,
              num_rounds: int = 50,
              training_period: int = 50,
              num_episodes: int = 10,
              seed:int = 10,
              run_name: str = None,
              early_stopping: bool = False,
              ES_metric: str = '',
              ES_delta: float = 0.5,
              ES_patience: int = 5,
              ES_smoothing: int = 0
              ):

        start_time = time.time()

        custom_random = random.Random(seed)

        if agents is not None:
            # If agents have been passed use these agents
            self.agents = agents
        elif self.agents is None:
            # If nothing has been passed and no agent list exists yet, use main agent
            self.agents = {'firm_0': self.agent}
        else:
            # Keep original self.agents list
            pass

        # If no agents have been specified for training, use firm_0 only
        if learning_agents is not None:
            # If agents have been passed use these agents
            self.learning_agents = learning_agents
        elif self.learning_agents is None:
            # If nothing has been passed and no list exists yet, use firm_0 only
            self.learning_agents = ['firm_0']
        else:
            # Keep original learning agent list
            pass

        self.optimizers = {}
        self.ent_coef = {}

        if early_stopping:
            self.early_stoppers = {}
            self.stop_signals = {}

        for agent in self.learning_agents:
            # Check if specified learning agents are actually RL agents - otherwise remove
            if self.agents[agent].agent_type != 'RL':
                print(f'ERROR: Agent for {agent} is not an RL agent, but was specified as learning agent - Agent will be removed from learning agents.')
                self.learning_agents.remove(agent)
            else:
                # Initialize Optimizers for learning agents
                self.optimizers[agent] = optim.RMSprop(self.agents[agent].parameters(), lr=self.LR_ALPHA)

                # Entropy Coefficient per agent - for exploration - One for each agent
                self.ent_coef[agent] = self.ENT_COEF

                # Create Early Stopping class
                if early_stopping:
                    self.early_stoppers[agent] = selfplay_utils.EarlyStopping(patience=ES_patience,
                                                                              delta=ES_delta,
                                                                              mode='max',
                                                                              smoothing_window=ES_smoothing)
                    self.stop_signals[agent] = False

        # Create worlds for training
        world_batch, world_configs = selfplay_utils.create_world_batch(countries, num_years, num_firms, num_seeds,
                                                                        start_seed = start_seed,
                                                                       FirmWorldVersion = self.FirmWorldVersion,
                                                                       reward_type=reward_type)

        # Get number of batches based on number of simultaneous worlds to be used for training
        total_combinations = len(world_configs)
        world_batch_cnt = math.ceil(len(world_configs) / train_parallel_world)

        # Create worlds for validation
        validation_batch, validation_configs = selfplay_utils.create_world_batch(countries, num_years, num_firms, num_seeds,
                                                                       start_seed = start_seed + total_combinations,
                                                                       FirmWorldVersion = self.FirmWorldVersion,
                                                                       reward_type=reward_type)

        print('\nStarting training...')
        print(f'Training for{" maximum" if early_stopping else ""} {num_rounds} rounds, each with {training_period} sub-rounds, and with {world_batch_cnt} batch(es) per sub-round')

        exp_smoothed_perf = {agent: 0.0 for agent in self.learning_agents}

        # Get maximum number of agents that are playing in any of the world
        max_agent_count = max(num_firms)

        # Fill up agent list if less agents were provided than are playing
        for index in range(len(self.agents), max_agent_count):
            if self_play:
                # If self-play use main agent
                self.agents["firm_%d" % index] = self.agents['firm_0']
            else:
                # Otherwise use heuristic agents
                self.agents["firm_%d" % index] = self.Heuristic_Agent(device=self.device)


        # Go through rounds of training for each batch
        previous_rewards = {agent: 0 for agent in self.learning_agents}
        for num_round in range(num_rounds):
            # Stop loop if all learning agents are already done
            if early_stopping and all(self.stop_signals[a] for a in self.learning_agents):
                break

            # Go through agents to be trained
            for learning_agent in self.learning_agents:
                # Skip if agent already received stop signals
                if early_stopping and self.stop_signals[learning_agent]:
                    continue

                print("\n-------------------------------------------")
                print(f"Starting Round {num_round + 1}, {learning_agent} ...")

                round_start_time = time.time()
                trajectory_times = 0
                optim_times = 0

                # Store gradient statistics
                gradients = {
                    'total_params': 0,
                    'exploding_params': 0,
                    'vanishing_params': 0,
                    'nan_params': 0,
                }

                entropies = []

                # Shuffle non-learning agents if league-training is on
                if league_agents is not None:
                    print('')
                    for key, policy in self.agents.items():
                        if key not in self.learning_agents:
                            # Replace policy with a random policy from league
                            new_policy = custom_random.choice(list(league_agents.keys()))
                            self.agents[key] = league_agents[new_policy]
                            print(f'Updated {key} with {new_policy}')

                # Iterate through training cycles
                for training_round in range(0, training_period):
                    all_ids = list(range(len(world_batch)))
                    random.shuffle(all_ids)

                    # Iterate through world batches
                    for i in range(0, world_batch_cnt):
                        print(f'\nStarting training round {training_round}, batch {i+1}')

                        if training_round == 3 and (i+1) == 2:
                            pass

                        sel_ids = all_ids[(i * train_parallel_world):min((i + 1) * train_parallel_world,
                                                                                    len(world_configs))]

                        train_batch = [world_batch[idx] for idx in sel_ids]


                        trajectory_start = time.time()

                        # Collect trajectories
                        trajectories = self.collect_trajectories(
                            world_batch=train_batch,
                            learning_agent=learning_agent,
                            num_episodes=num_episodes,
                            self_play_all_learning=self_play_all_learning,
                            fixed_strat_learning=False
                        )

                        trajectory_end = time.time()

                        # Optimize policy based on collected trajectories
                        gradient_stats, mean_entropy = self.optimize_policy(learning_agent, trajectories)

                        optim_end = time.time()

                        # Add gradients to full dict
                        for key, item in gradient_stats.items():
                            gradients[key] += item

                        # Add entropy to full dict
                        entropies.append(mean_entropy)

                        # Store times spent
                        trajectory_times += trajectory_end-trajectory_start
                        optim_times += optim_end-trajectory_end

                round_end_time = time.time()
                round_time = round_end_time - round_start_time
                print(f"Training completed. Trajectories took {trajectory_times:.2f}(s), Optimization took {optim_times:.2f}(s), Total: {round_time:.2f}(s)")

                if True==False:
                    from firm_world import init_time, assign_act_time, calc_profits_time, create_obs_time, create_rewards_time

                    print('')
                    print(f'Initializing Variables: {init_time / 1e9:.4f}')
                    print(f'Assigning Actions: {assign_act_time/ 1e9:.4f}')
                    print(f'Calculating Profits: {calc_profits_time/ 1e9:.4f}')
                    print(f'Creating Observations: {create_obs_time/ 1e9:.4f}')
                    print(f'Creating Rewards & Infos: {create_rewards_time/ 1e9:.4f}')

                if self.print_optim_summary:
                    print('')
                    print(f'Entropy at {np.mean(entropies):.6f}')
                    print(
                        f'Exploding: {gradients['exploding_params'] / gradients['total_params'] * 100:.0f}%, '
                        f'Vanishing: {gradients['vanishing_params'] / gradients['total_params'] * 100:.0f}%, '
                        f'NaN: {gradients['nan_params'] / gradients['total_params'] * 100:.0f}%')

                # Define agents to be evaluated
                if self_play_all_learning:
                    # If self Play test all agents
                    tested_agents = [test_agent for test_agent in self.agents if
                                     self.agents[test_agent].agent_type == 'RL']
                else:
                    tested_agents = [learning_agent]

                # Evaluate Policy
                eval_metrics, _, _ = selfplay_utils.evaluate_envs(world_batch=world_batch,
                                                               agents = self.agents,
                                                               tested_agents = tested_agents,
                                                               device=self.device,
                                                               aggregate_agents = self_play_all_learning,
                                                               print_details=True,
                                                               print_profit_metrics=True,
                                                               print_reward_metrics=True,
                                                               print_sub_scores = False
                                                               )

                # Print evaluation results
                for agent in eval_metrics.keys():
                    if eval_metrics[agent]['game_count'] > 0:
                        print(f'{agent}: Mean Rewards at {eval_metrics[agent]['mean_rewards']}')


                # Validate (OOS) Policy

                # If last round of training, print sub_scores of evaluation too
                if (num_round+1) == num_rounds:
                    print_sub_scores = True
                else:
                    print_sub_scores = False


                print('\n\n')
                print('Validation Performance:')

                validation_metrics, _, _ = selfplay_utils.evaluate_envs(world_batch=validation_batch,
                                                               agents = self.agents,
                                                               tested_agents = tested_agents,
                                                               device=self.device,
                                                               aggregate_agents = self_play_all_learning,
                                                               print_profit_metrics=True,
                                                               print_reward_metrics=True,
                                                               print_sub_scores = print_sub_scores
                                                               )

                # Save current model (config and weights) of learning agent
                file_name = f"model_{learning_agent}_checkpoint_last" + '.pt'
                if run_name is not None:
                    file_name = run_name + "_" + file_name
                torch.save(self.agents[learning_agent].to_dict(), self.model_output_path + "/" + file_name)

                # If early stopping is activated update stopping class
                if early_stopping:
                    # Select metric for learning agent (or all agents in self_play) from validation set
                    if self_play_all_learning:
                        stop_metric = validation_metrics['all_agents'][ES_metric]
                    else:
                        stop_metric = validation_metrics[learning_agent][ES_metric]

                    # Determine model improvement
                    stop, new_best, best_model = self.early_stoppers[learning_agent](stop_metric, self.agents[learning_agent])

                    # Update stop signal for learning agent
                    self.stop_signals[learning_agent] = stop

                    # Store model on disk if new best model
                    if new_best:
                        # Save current model (config and weights) of learning agent
                        file_name = f"model_{learning_agent}_checkpoint_best" + '.pt'
                        if run_name is not None:
                            file_name = run_name + "_" + file_name
                        torch.save(self.agents[learning_agent].to_dict(), self.model_output_path + "/" + file_name)

                    if self.stop_signals[learning_agent]:
                        print(f"Stopping training for {learning_agent}. Restoring model version to best run. ")

                        # Update model snapshots
                        if self_play_all_learning:
                            for agent in self.agents:
                                if self.agents[agent].agent_type == 'RL':
                                    self.agents[agent] = best_model
                        else:
                            self.agents[learning_agent] = best_model


                # Rename metrics identifier to learning agent in case of self play all learning
                if self_play_all_learning:
                    eval_metrics[learning_agent] = eval_metrics.pop('all_agents')

                # Calculate exponentially smoothed performance
                current_perf = eval_metrics[learning_agent]['total_wealth_ratio']
                alpha = 0.4
                if exp_smoothed_perf[learning_agent] == 0:
                    exp_smoothed_perf[learning_agent] = current_perf
                else:
                    exp_smoothed_perf[learning_agent] = alpha * current_perf + (1-alpha) * exp_smoothed_perf[learning_agent]

                # If dynamic LR annealing is active and rewards are unchanged, anneal learning rate for agent
                if self.DYN_ANNEAL_LR:
                    if eval_metrics[learning_agent]['mean_rewards'] == previous_rewards[learning_agent]:
                        self.optimizers[learning_agent].param_groups[0]["lr"] *= self.LR_ANNEAL_RATE
                        print(f'\nUpdated LR for {learning_agent}: {self.optimizers[learning_agent].param_groups[0]["lr"]}')

                # If general LR annealing is active, anneal learning rate for agent
                if self.ANNEAL_LR:
                    self.optimizers[learning_agent].param_groups[0]["lr"] *= self.LR_ANNEAL_RATE
                    print(f'\nUpdated LR for {learning_agent}: {self.optimizers[learning_agent].param_groups[0]["lr"]}')

                # Anneal entropy coefficient if decay rate is set
                if self.ENT_DECAY is not None:
                    self.ent_coef[learning_agent] *= self.ENT_DECAY

                # Anneal epsilon coefficient if annealing rate is set
                if self.EPISOLON_ANNEALING is not None:
                    self.EPSILON *= self.EPISOLON_ANNEALING

                # Store rewards for dynamic learning rate annealing
                previous_rewards[learning_agent] = eval_metrics[learning_agent]['mean_rewards']



                print("-------------------------------------------")

        end_time = time.time()
        print("\nTotal Training Time: %.2f(s)" % (end_time - start_time))

        # Save final models (config and weights) of learning agents
        for learning_agent in self.learning_agents:
            file_name = f"model_{learning_agent}.pt"
            if run_name is not None:
                file_name = run_name + "_" + file_name
            torch.save(self.agents[learning_agent].to_dict(), self.model_output_path + "/" + file_name)

        return exp_smoothed_perf, {agent: self.agents[agent].to_dict() for agent in self.learning_agents}

    def collect_trajectories(self, world_batch, learning_agent, num_episodes,
                             self_play_all_learning: bool = False,
                             fixed_strat_learning=False):

        # Log time for time printing
        world_start_time = time.time()
        timer = [0] * 15
        init_storage = 0
        reset_game = 0
        get_RL_action = 0 # 4 - 3
        get_HR_action = 0
        unbatch_actions = 0
        perform_env_step = 0
        batch_obs = 0
        calc_adv = 0
        concat_all = 0


        # Create storage for batches
        b_obs = []
        b_world_context = []
        b_competitors = []
        b_playhist = []
        b_logprobs = []
        b_actions = []
        b_action_masks = []
        b_action_probas = []
        b_advantages = []
        b_returns = []
        b_values = []

        # If fixed strategy learning is to be used, load up a Heuristic Agent
        if fixed_strat_learning:
            fixed_strat_agent = self.Heuristic_Agent(device=self.device)

        game_lengths = [world.years * world.num_sub_rounds for world in world_batch]
        max_game_length = max(game_lengths)

        num_players = [len(world.possible_agents) for world in world_batch]
        max_num_players = max(num_players)

        num_countries = [world.countries for world in world_batch]
        max_num_countries = max(num_countries)

        action_space = [world.action_space(world.possible_agents[0]).n for world in world_batch]
        max_action_spaces = max(action_space)

        num_modes = len(world_batch[0].entry_modes)

        # Go through each world to train on
        for i, train_env in enumerate(world_batch):
            # Collect x episodes on each world for updating the policy
            for episode in range(0, num_episodes):
                #print(f'Episode: {episode}')
                timer[0] = time.perf_counter()

                num_steps = train_env.years * train_env.num_sub_rounds
                num_comps = len(train_env.possible_agents) -1
                num_countries = train_env.countries
                action_space = train_env.action_space(train_env.possible_agents[0]).n

                # Initialize an empty agent-actions dict
                agent_actions = {agent: None for agent in train_env.possible_agents}

                # ALGO Logic: Storage setup
                obs = {
                    agent: torch.zeros((num_steps, self.obs_depth, max_num_countries)).to(self.device)
                    for agent in train_env.possible_agents}
                world_context = {
                    agent: torch.zeros((num_steps, self.context_depth)).to(self.device)
                    for agent in train_env.possible_agents}
                competitors = {
                    agent: torch.zeros(
                        (num_steps, max_num_players - 1, self.comp_depth, max_num_countries)).to(
                        self.device)
                    for agent in train_env.possible_agents}
                playhist = {
                    agent: torch.zeros(
                        (num_steps, max_num_players - 1, max_game_length*2, self.playhist_depth)).to(
                        self.device)
                    for agent in train_env.possible_agents}
                # Action mask storage usies size of max actions of NN, not of world to allow dynamic world sizes
                action_masks = {
                    agent: torch.zeros((num_steps, max_action_spaces),
                                       dtype=torch.int32).to(self.device)
                    for agent in train_env.possible_agents}
                action_probas = {
                    agent: torch.zeros((num_steps, max_action_spaces),
                                       ).to(self.device)
                    for agent in train_env.possible_agents}
                actions = {agent: torch.zeros(num_steps).to(self.device)
                           for agent in train_env.possible_agents}
                logprobs = {agent: torch.zeros((num_steps,)).to(self.device)
                            for agent in train_env.possible_agents}
                rewards = {agent: torch.zeros((num_steps,)).to(self.device)
                           for agent in train_env.possible_agents}
                dones = {agent: torch.zeros((num_steps,)).to(self.device)
                         for agent in train_env.possible_agents}
                values = {agent: torch.zeros((num_steps,)).to(self.device)
                          for agent in train_env.possible_agents}
                returns = {agent: torch.zeros((num_steps,)).to(self.device)
                           for agent in train_env.possible_agents}
                advantages = {agent: torch.zeros((num_steps,)).to(self.device)
                              for agent in train_env.possible_agents}

                timer[1] = time.perf_counter()

                # Reset Env at the beginning of each episode
                new_obs, _ = train_env.reset()

                timer[2] = time.perf_counter()

                # Extract the most recent observations and action-masks
                next_obs, next_competitors, next_playhist, next_action_mask, next_world_context = self.featurizer.batchify_obs(new_obs, self.device)

                # Init variables for episode loop
                end_step = num_steps - 1

                init_storage += timer[1] - timer[0]
                reset_game += timer[2] - timer[1]

                # The episode loop - Rollout and collect transitions
                for step in range(0, num_steps):
                    #print(f'Step: {step}')
                    if episode == 7 and step == 2:
                        pass
                    # ALGO LOGIC: action logic
                    with ((((torch.no_grad())))):
                        timer[3] = time.perf_counter()
                        fixed_action = None

                        # Get fixed actions if fixed strat learning or epsilon random action should be samples
                        if fixed_strat_learning:
                            fixed_action = fixed_strat_agent.get_action(new_obs[learning_agent]['observation'], new_obs[learning_agent]['context'], new_obs[learning_agent]['competitors'], new_obs[learning_agent]['play_hist'],
                                                                        action_mask=new_obs[learning_agent]['action_mask'])
                            fixed_action = torch.Tensor([fixed_action]).to(torch.int64).to(self.device)
                        if torch.rand(1).item() < self.EPSILON:
                            random_action = np.random.choice(np.where(new_obs[learning_agent]['action_mask'] == 1)[0])
                            fixed_action = torch.Tensor([random_action]).to(torch.int64).to(self.device)

                        # Get the action, log_prob, and value for the learning-agent
                        self.agents[learning_agent].train()

                        agent_actions[learning_agent], logprob, _, value, probas = \
                            self.agents[learning_agent].get_action_and_value(
                                next_obs[learning_agent],
                                next_world_context[learning_agent],
                                next_competitors[learning_agent],
                                next_playhist[learning_agent],
                                action_mask=next_action_mask[learning_agent], action=fixed_action)

                        # Store transitions in the learning-agent's buffer
                        action_mask_padded = selfplay_utils.apply_padding(next_action_mask[learning_agent], max_num_countries, num_modes, padding_value = 0, extra_action=True)

                        adjustment_factor = agent_actions[learning_agent] // num_countries

                        action_padded = (agent_actions[learning_agent]
                                         - (adjustment_factor * num_countries)
                                         + (adjustment_factor * max_num_countries))

                        # Store transitions in the learning-agent's buffer
                        probas_padded = selfplay_utils.apply_padding(probas,
                                                                     max_num_countries, num_modes,
                                                                     padding_value=0,
                                                                     extra_action=True)

                        obs[learning_agent][step,:,:num_countries] = next_obs[learning_agent]
                        world_context[learning_agent][step] = next_world_context[learning_agent]
                        competitors[learning_agent][step, :num_comps, :, :num_countries] = next_competitors[learning_agent]
                        playhist[learning_agent][step,:num_comps,:num_steps*2,:] = next_playhist[learning_agent]
                        action_masks[learning_agent][step, :] = action_mask_padded
                        action_probas[learning_agent][step, :] = probas_padded
                        actions[learning_agent][step] = action_padded
                        logprobs[learning_agent][step] = logprob
                        values[learning_agent][step] = value.flatten()

                        timer[10] = time.perf_counter()

                        # Get the actions for the fixed agents in the environment
                        for agent in train_env.possible_agents:
                            if agent != learning_agent:
                                # Switch inputs depending on agent type
                                if self.agents[agent].agent_type == 'RL':
                                    # Set agent to correct mode, depending on whether it is included in learning
                                    if self_play_all_learning:
                                        self.agents[agent].train()
                                    else:
                                        self.agents[agent].eval()
                                    # Sample actions if self_play_all_learning, otherwise get deterministic action
                                    agent_actions[agent], logprob, _, value, probas = \
                                        self.agents[agent].get_action_and_value(
                                            next_obs[agent],
                                            next_world_context[agent],
                                            next_competitors[agent],
                                            next_playhist[agent],
                                            action_mask=next_action_mask[agent],
                                            inference=(not self_play_all_learning))
                                else:
                                    agent_actions[agent] = self.agents[agent].get_action(
                                        new_obs[agent]['observation'], new_obs[agent]['context'],
                                        new_obs[agent]['competitors'], new_obs[agent]['play_hist'],
                                        action_mask=new_obs[agent]['action_mask'])

                                if self_play_all_learning and self.agents[agent].agent_type == 'RL':
                                    # Store transition for other agents in their buffer
                                    action_mask_padded = selfplay_utils.apply_padding(next_action_mask[agent],
                                                                       max_num_countries, num_modes, padding_value=0,
                                                                       extra_action=True)

                                    # Store transitions in the learning-agent's buffer
                                    probas_padded = selfplay_utils.apply_padding(probas,
                                                                                 max_num_countries, num_modes,
                                                                                 padding_value=0,
                                                                                 extra_action=True)

                                    ori_probas = probas.sum(dim=-1).item()
                                    pad_probas = probas_padded.sum(dim=-1).item()

                                    masked_ori_probas = (next_action_mask[agent] * probas).sum(dim=-1).item()
                                    masked_pad_probas = (action_mask_padded * probas_padded).sum(dim=-1).item()

                                    if abs(masked_pad_probas - 1.0) > 0.0001:
                                        pass


                                    adjustment_factor = agent_actions[agent] // num_countries

                                    action_padded = (agent_actions[agent]
                                              - (adjustment_factor * num_countries )
                                              + (adjustment_factor * max_num_countries))

                                    obs[agent][step,:,:num_countries] = next_obs[agent]
                                    world_context[agent][step] = next_world_context[agent]
                                    competitors[agent][step, :num_comps, :, :num_countries] = next_competitors[agent]
                                    playhist[agent][step,:num_comps,:num_steps*2,:] = next_playhist[agent]
                                    action_masks[agent][step, :] = action_mask_padded
                                    action_probas[agent][step, :] = probas_padded
                                    actions[agent][step] = action_padded
                                    logprobs[agent][step] = logprob
                                    values[agent][step] = value.flatten()

                    timer[4] = time.perf_counter()

                    placeholder = selfplay_utils.unbatchify(agent_actions)

                    timer[5] = time.perf_counter()

                    if episode == 7 and step == 1:
                        pass

                    # Perform one step of the simulation
                    new_obs, reward, terms, truncs, info = train_env.step(placeholder)

                    timer[6] = time.perf_counter()

                    # Define agents that need to be stored - Baseline only learning agent; if self_play and all agents should be used for learning, then all
                    if self_play_all_learning:
                        storable_agents = [env_agent for env_agent in train_env.possible_agents if self.agents[env_agent].agent_type == 'RL']
                    else:
                        storable_agents = [learning_agent]

                    # Check if the episode has terminated or truncated
                    done = any([terms[a] for a in terms]) or any([truncs[a] for a in truncs])

                    # Store the learning-agent's reward in its buffer
                    for agent in storable_agents:
                        rewards[agent][step] = selfplay_utils.batchify(reward, self.device, agent)
                        dones[agent][step] = selfplay_utils.batchify({agent: done}, self.device, agent)

                    # If end of episode (terminated or truncated)
                    if done:
                        # Set end-of-episode step and exit out of the episode loop
                        end_step = step + 1
                        break
                    else:
                        # Bachify observations for the next iteration
                        next_obs, next_competitors, next_playhist, next_action_mask, next_world_context = self.featurizer.batchify_obs(
                            new_obs,
                            self.device)

                    timer[7] = time.perf_counter()

                    get_RL_action += timer[10] - timer[3]
                    get_HR_action += timer[4] - timer[10]
                    unbatch_actions += timer[5] - timer[4]
                    perform_env_step += timer[6] - timer[5]
                    batch_obs += timer[7] - timer[6]


                # bootstrap returns if not done
                with (torch.no_grad()):
                    for agent in storable_agents:
                        lastgaelam = 0
                        for t in reversed(range(end_step)):
                            delta = \
                                rewards[agent][t] \
                                + (self.GAMMA * values[agent][t + 1] *
                                   (1 - dones[agent][t])) \
                                - values[agent][t]

                            advantages[agent][t] = lastgaelam = \
                                delta + (self.GAMMA * self.GAE_LAMBDA * (1 - dones[agent][t]) * lastgaelam)

                        returns[agent] = advantages[agent] + values[agent]

                timer[8] = time.perf_counter()

                # Store relevant tensors in list
                for agent in storable_agents:
                    b_obs.append(obs[agent][:end_step].clone())
                    b_world_context.append(world_context[agent][:end_step].clone())
                    b_competitors.append(competitors[agent][:end_step].clone())
                    b_playhist.append(playhist[agent][:end_step].clone())
                    b_logprobs.append(logprobs[agent][:end_step].clone())
                    b_actions.append(actions[agent][:end_step].clone())
                    b_action_masks.append(action_masks[agent][:end_step].clone())
                    b_action_probas.append(action_probas[agent][:end_step].clone())
                    b_advantages.append(advantages[agent][:end_step].clone())
                    b_returns.append(returns[agent][:end_step].clone())
                    b_values.append(values[agent][:end_step].clone())

                timer[9] = time.perf_counter()

                calc_adv += timer[8] - timer[7]
                concat_all += timer[9] - timer[8]

        trajectories = {}

        # Create single tensor out of each rollout
        trajectories['b_obs'] = torch.cat(b_obs, 0)
        trajectories['b_world_context'] = torch.cat(b_world_context, 0)
        trajectories['b_competitors'] = torch.cat(b_competitors, 0)
        trajectories['b_playhist'] = torch.cat(b_playhist, 0)
        trajectories['b_logprobs'] = torch.cat(b_logprobs, 0)
        trajectories['b_actions'] = torch.cat(b_actions, 0)
        trajectories['b_action_masks'] = torch.cat(b_action_masks, 0)
        trajectories['b_action_probas'] = torch.cat(b_action_probas, 0)
        trajectories['b_advantages'] = torch.cat(b_advantages, 0)
        trajectories['b_returns'] = torch.cat(b_returns, 0)
        trajectories['b_values'] = torch.cat(b_values, 0)

        world_end_time = time.time()
        if self.verbose:
            # Calculate share of rows where no action was taken
            no_action_share = ((trajectories['b_actions']==(trajectories['b_action_masks'].size(1)-1)).sum().item()
                               / trajectories['b_actions'].size(0))

            print(f"\nWorld sim took: %.2f(s)" % (world_end_time - world_start_time))
            print(f"No action samples: {no_action_share * 100: .2f}%")

        if True == False:
            print('')
            print(f'init_storage: {init_storage:4f}')
            print(f'reset_game: {reset_game:4f}')
            print(f'get_RL_action: {get_RL_action:4f}')
            print(f'get_HR_action: {get_HR_action:4f}')
            print(f'unbatch_actions: {unbatch_actions:4f}')
            print(f'perform_env_step: {perform_env_step:4f}')
            print(f'batch_obs: {batch_obs:4f}')
            print(f'calc_adv: {calc_adv:4f}')
            print(f'concat_all: {concat_all:4f}')

        return trajectories

    def optimize_policy(self, learning_agent, trajectories):
        # Log time for time printing
        optim_start_time = time.time()

        # Load batch tensors from trajectory dict
        b_obs = trajectories['b_obs']
        b_world_context = trajectories['b_world_context']
        b_competitors = trajectories['b_competitors']
        b_playhist = trajectories['b_playhist']
        b_logprobs = trajectories['b_logprobs']
        b_actions = trajectories['b_actions']
        b_action_masks = trajectories['b_action_masks']
        b_action_probas = trajectories['b_action_probas']
        b_advantages = trajectories['b_advantages']
        b_returns = trajectories['b_returns']
        b_values = trajectories['b_values']

        # Store gradient statistics
        gradient_stats = {
            'total_params': 0,
            'exploding_params': 0,
            'vanishing_params': 0,
            'nan_params': 0,
        }

        entropies = []

        # Optimizing the policy and value network
        b_inds = np.arange(len(b_obs))
        clip_fracs = []
        v_clip_fracs = []


        # Make sure agent is in correct mode
        self.agents[learning_agent].train()

        for epoch in range(self.UPDATE_EPOCHS):
            np.random.shuffle(b_inds)

            old_approx_kl_list = []
            approx_kl_list = []
            full_kl_list = []
            clip_fracs_mb = []
            v_clip_fracs_mb = []
            entropies_mb = []

            policy_losses = []
            value_losses = []
            entropy_losses = []
            kl_losses = []


            for start in range(0, len(b_obs), self.BATCH_SIZE):
                end = start + self.BATCH_SIZE
                mb_inds = b_inds[start:end]

                _, newlogprob, entropy, newvalue, new_all_probas = \
                    self.agents[learning_agent].get_action_and_value(
                        obs=b_obs[mb_inds], world_params=b_world_context[mb_inds], competitors=b_competitors[mb_inds],
                        play_hist=b_playhist[mb_inds], action=b_actions.long()[mb_inds],
                        action_mask=b_action_masks[mb_inds])

                logratio = newlogprob - b_logprobs[mb_inds]
                ratio = logratio.exp()

                test9 = (b_action_probas[mb_inds] * b_action_masks[mb_inds]).sum(dim=-1)

                full_kl = kl_divergence_full_distribution(b_action_probas[mb_inds], new_all_probas,
                                                          b_action_masks[mb_inds], normalize=False)

                with (torch.no_grad()):
                    # calculate approx_kl http://joschu.net/blog/kl-approx.html
                    old_approx_kl = (-logratio).mean()
                    approx_kl = ((ratio - 1) - logratio).mean()



                    old_approx_kl_list.append(old_approx_kl.item())
                    approx_kl_list.append(approx_kl.item())
                    full_kl_list.append(full_kl.item())

                    clip_frac = [
                        ((ratio - 1.0).abs() > self.CLIP_COEF).float().mean().item()
                    ]

                    v_clip_frac = [
                        ((b_returns[mb_inds]-b_values[mb_inds]).abs() > self.CLIP_VLOSS_COEF).float().mean().item()
                        ]

                    clip_fracs += clip_frac
                    clip_fracs_mb += clip_frac

                    v_clip_fracs += v_clip_frac
                    v_clip_fracs_mb += v_clip_frac

                mb_advantages = b_advantages[mb_inds]

                # Normalize advantage if instructed to do so
                if self.NORM_ADV:
                    mb_advantages = ((mb_advantages - mb_advantages.mean()) /
                                     (mb_advantages.std() + 1e-8))

                # Policy loss
                pg_loss1 = -mb_advantages * (ratio)
                pg_loss2 = -mb_advantages * torch.clamp(
                    (ratio), 1 - self.CLIP_COEF, 1 + self.CLIP_COEF
                )

                pg_loss_mask = b_action_masks[mb_inds].sum(dim=-1).clamp(max=2) - 1
                pg_loss = (torch.max(pg_loss1, pg_loss2) * pg_loss_mask).mean()

                # Value loss
                # Normalize Returns and Values
                newvalue = newvalue.view(-1)
                if self.NORM_RETURN:
                    mb_returns = ((b_returns[mb_inds] - b_returns[mb_inds].mean()) /
                                  (b_returns[mb_inds].std() + 1e-8))

                    mb_values = ((b_values[mb_inds] - b_values[mb_inds].mean()) /
                                 (b_values[mb_inds].std() + 1e-8))

                    mb_new_value = ((newvalue - b_values[mb_inds].mean()) /
                                    (b_values[mb_inds].std() + 1e-8))
                else:
                    mb_returns = b_returns[mb_inds]
                    mb_values = b_values[mb_inds]
                    mb_new_value = newvalue

                if self.CLIP_VLOSS:
                    v_loss_unclipped = (mb_new_value - mb_returns) ** 2
                    v_clipped = mb_values + torch.clamp(
                        mb_new_value - mb_values,
                        -self.CLIP_VLOSS_COEF,
                        self.CLIP_VLOSS_COEF,
                    )
                    v_loss_clipped = (v_clipped - mb_returns) ** 2
                    v_loss_max = torch.max(v_loss_unclipped, v_loss_clipped)
                    v_loss = v_loss_max.mean()
                else:
                    v_loss = ((mb_new_value - mb_returns) ** 2).mean()

                # Calculate entropy loss as mean entropy
                entropy_loss = entropy.mean()

                # Store entropy loss for tracking
                entropies.append(entropy_loss.item())
                entropies_mb.append(entropy_loss.item())

                loss = (pg_loss * self.PG_COEF - (self.ent_coef[learning_agent] * entropy_loss) + (v_loss * self.VF_COEF)) + self.KL_COEF * full_kl # * 0.8

                with torch.no_grad():
                    policy_losses += [(pg_loss * self.PG_COEF / loss).item()]
                    value_losses += [(v_loss * self.VF_COEF / loss).item()]
                    entropy_losses += [(self.ent_coef[learning_agent] * entropy_loss / loss).item()]
                    kl_losses += [(self.KL_COEF * full_kl / loss).item()]

                if self.print_optim_details:
                    print('')
                    print(f'Learning: Agent: {learning_agent}')
                    print(
                        f'Policy Loss %: {pg_loss * self.PG_COEF / loss * 100:.2f}%, Abs Val: {pg_loss:.6f}, Coeff: {self.PG_COEF:.4f}, Weighted Val: {pg_loss * self.PG_COEF:.4f}')
                    print(
                        f'Entropy Loss %: {-self.ent_coef[learning_agent] * entropy_loss / loss * 100:.2f}%, Abs Val: {-entropy_loss:.6f}, Coeff: {self.ent_coef[learning_agent]:.4f}, Weighted Val: {-self.ent_coef[learning_agent] * entropy_loss:.4f}')
                    print(
                        f'Value Loss %: {self.VF_COEF * v_loss / loss * 100:.2f}%, Abs Val: {v_loss:.6f}, Coeff: {self.VF_COEF:.4f}, Weighted Val: {self.VF_COEF * v_loss:.4f}')
                    print(f'Total loss: {loss}')
                    print(f'Mean batch returns: {mb_returns.mean()}')
                    print(f'Mean batch values: {mb_values.mean()}')
                    print(f'Top 10%: {entropy[entropy > 0].quantile(0.1)}')
                    print(f'Top 20%: {entropy[entropy > 0].quantile(0.2)}')
                    print(f'Top 40%: {entropy[entropy > 0].quantile(0.4)}')
                    print(f'Top 50%: {entropy[entropy > 0].quantile(0.5)}')
                    print(f"Old Approx KL: {old_approx_kl.item()}")
                    print(f"Approx KL: {approx_kl.item()}")

                self.optimizers[learning_agent].zero_grad()
                loss.backward()

                # Apply gradient clipping if specified
                if self.MAX_GRAD_NORM is not None:
                    nn.utils.clip_grad_norm_(self.agents[learning_agent].parameters(), self.MAX_GRAD_NORM)

                # Print gradient details if specified
                threshold = self.MAX_GRAD_NORM if self.MAX_GRAD_NORM is not None else 10
                if self.print_gradient_details:
                    print('')
                    print('Beginning of gradient assessment')
                    for name, param in self.agents[learning_agent].named_parameters():
                        if param.grad is not None:
                            grad_norm = param.grad.norm()
                            if grad_norm > threshold:
                                print(f"{name} exploding: {grad_norm}")
                            elif grad_norm < 1e-5:
                                print(f"{name} vanishing: {grad_norm}")
                            elif torch.isnan(grad_norm):
                                print(f"NaN detected in gradients of {name}")
                            elif torch.isinf(grad_norm):
                                print(f"Inf detected in gradients of {name}")
                    print('End of gradient assessment')

                # Collect gradient stats for summary, if specified
                if self.print_optim_summary:
                    for name, param in self.agents[learning_agent].named_parameters():
                        if param.grad is not None:
                            gradient_stats['total_params'] += 1
                            grad_norm = param.grad.norm()
                            if grad_norm > threshold:
                                gradient_stats['exploding_params'] += 1
                            elif grad_norm < 1e-5:
                                gradient_stats['vanishing_params'] += 1
                            elif torch.isnan(grad_norm) or torch.isinf(grad_norm):
                                gradient_stats['nan_params'] += 1

                self.optimizers[learning_agent].step()

            if True == False:
                print("\n")
                print(f"Epoch: {epoch}")
                print(f"Old Approx KL Full: {np.mean(old_approx_kl_list)}")
                print(f"Approx KL Full: {np.mean(approx_kl_list)}")
                print(f"KL Full Dist: {np.mean(full_kl_list)}")
                print(f"Clip Fraction MB: {np.mean(clip_fracs_mb)}")
                print(f"Value Clip Fraction MB: {np.mean(v_clip_fracs_mb)}")
                print(f"Policy Losses: {np.mean(policy_losses)}")
                print(f"Value Losses: {np.mean(value_losses)}")
                print(f"Entropy Losses: {np.mean(entropy_losses)}")
                print(f"KL Losses: {np.mean(kl_losses)}")
                print(f'Entropy: {np.mean(entropies_mb)}')




            if self.TARGET_KL is not None:
                if approx_kl > self.TARGET_KL:
                    break

        mean_entropy = np.mean(entropies)

        y_pred, y_true = b_values.cpu().numpy(), b_returns.cpu().numpy()
        var_y = np.var(y_true)
        explained_var = np.nan if var_y == 0 else 1 - np.var(y_true - y_pred) / var_y

        optim_end_time = time.time()

        if self.verbose:
            print("")
            print(f"Optimization took: %.2f(s)" % (optim_end_time - optim_start_time))
            print("")
            print(f"Clip Fraction: {np.mean(clip_fracs)}")
            print(f"Value Clip Fraction: {np.mean(v_clip_fracs)}")
            print(f"Explained Variance: {explained_var.item()}")
            print(f'Mean Entropy: {mean_entropy}')

        return gradient_stats, mean_entropy

def kl_divergence_full_distribution(old_probs, new_probs, action_mask=None, epsilon=1e-8, normalize=True, use_single_action=False):
    """
    Compute KL(old || new) over full action distributions.
    - old_probs: Tensor of shape [batch_size, num_actions]
    - new_probs: Tensor of same shape
    - action_mask: Optional binary mask of shape [batch_size, num_actions] for valid actions
    - epsilon: Small value to avoid log(0)
    """

    # Clamp to avoid log(0)
    old_clamped = old_probs.clamp(min=epsilon)
    new_clamped = new_probs.clamp(min=epsilon)

    # KL divergence per element: p * (log(p) - log(q))
    kl_per_action = old_probs * (torch.log(old_clamped / new_clamped))

    # If masking is used, zero out contributions from invalid actions
    if action_mask is not None:
        kl_per_action = kl_per_action * action_mask

    # Sum over actions, mean over batch
    kl_div = kl_per_action.sum(dim=-1)

    num_actions = action_mask.sum(dim=-1)

    if normalize:
        kl_div = kl_div / num_actions.clamp(min=1)

    if use_single_action:
        result = kl_div.mean()
    else:
        multi_action_flag = num_actions.clamp(max=2) - 1

        result = (kl_div * multi_action_flag).sum() / multi_action_flag.sum().clamp(min=1)

    return result