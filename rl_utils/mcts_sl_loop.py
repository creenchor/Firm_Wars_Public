import copy
import random
import uuid

import numpy as np

import firm_world
import strategies.heuristic_agent as heuristic_agents

from strategies.MCTS_agent import MCTS_Agent as MCTS_Agent

import rl_utils.selfplay_utils as selfplay_utils
from rl_utils.ppo_cnn_agent import CNNAgent_Spatial_Strat_CompExp as CNNAgent
import torch
import torch.optim as optim

import os
import time

import gc
from itertools import product

from typing import Mapping, Sequence

from utils.slurm_mp import run_tasks


AI_model_paths = {
    'TCT': 'Models/TCT/v1/baseline_model_firm_0.pt',
    'ROT': 'Models/ROT/v1/baseline_model_firm_0.pt',
    'SV': 'test/MCTS_models/supervised_model_3.pt'
}

path = 'test/MCTS_testing'



class MCTS_SL_Loop:
    def __init__(self,
                 model,
                 MCTS_config,
                 FirmWorldVersion='TCT',
                 use_cuda: bool = False,
                 model_output_path: str = 'test/models/',
                 num_processes: int = 1,
                 mp_backend = "mp",
                 gamma = 0.99,
                 batch_size: int = 64,
                 lr_alpha: float = 1e-05,
                 vf_coef: float = 100,
                 max_iterations: int = 100,
                 stratified_split: bool = False,
                 validation_share: float = 0.0,
                 ):

        torch.manual_seed(0)
        np.random.seed(0)
        random.seed(0)

        self.NUM_PROCESSES = num_processes
        self.MP_BACKEND = mp_backend
        self.GAMMA = gamma
        self.BATCH_SIZE = batch_size
        self.LR_ALPHA = lr_alpha
        self.VF_COEF = vf_coef

        self.MAX_ITERATIONS = max_iterations

        self.STRATIFIED_SPLIT = stratified_split
        self.VAL_SHARE = validation_share

        self.output_path = model_output_path

        # Create folders if not existing
        os.makedirs(self.output_path, exist_ok=True)

        self.device = torch.device("cuda" if torch.cuda.is_available() and use_cuda else "cpu")
        if use_cuda and torch.cuda.is_available() is False:
            print(f'Warning: Use Cuda is True, but no Cuda device available')

        print(f'\nInitializing training on device: {self.device}')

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
            self.trained = True
        elif isinstance(model, dict):
            self.agent = CNNAgent.from_dict(model)

            # Check if state dict was passed in model dict, and treat model's pre-train status accordingly
            if 'state_dict' in model.keys():
                self.trained = True
            else:
                self.trained = False
        else:
            raise TypeError("Unsupported model type. Please provide a config dict or a model instance")

        # Move Agent to correct device
        self.agent.to(self.device)

        # Load MCTS config
        self.MCTS_config = MCTS_config

    def train(self,
              countries, num_seeds, num_firms, num_years,
              data_dict: Mapping[str, int | float | Sequence[float]] = {},
              iterations = 3,
              rollout_lag = 0,
              start_index: int = 0
              ):

        # Create batches
        world_batch, world_batch_configs = selfplay_utils.create_world_batch(
            num_countries = countries, num_years = num_years, num_firms=num_firms,
            num_seeds = num_seeds, data_dict=data_dict, FirmWorldVersion=self.FirmWorldVersion
        )

        world_batch_pairs = [{'env': a, 'env_config': b} for a, b in zip(world_batch, world_batch_configs)]

        max_agents = max(num_firms)

        for iteration in range(start_index, iterations):
            print('---------------------------------------')
            print(f'Starting iteration {iteration + 1}...')

            # If SLURM MP is used, shift agent to cpu for ollout collection
            if self.MP_BACKEND == 'dask':
                rollout_device = "cpu"
            else:
                rollout_device = self.device

            # Create full config dict
            temp_config = {}
            temp_config['MCTS'] = {key: value for key, value in self.MCTS_config.items()}
            temp_config['MCTS']['sim_version'] = self.FirmWorldVersion
            temp_config['MCTS']['device'] = rollout_device

            # If NN was trained before, use it as Guidance Agent, otherwise resort to Heuristic
            if self.trained:
                self.agent.to(rollout_device)

                Guidance_Agent = self.agent
                temp_config['MCTS']['Guidance_Agent'] = 'AI'

                temp_config['AI_dict'] = Guidance_Agent.to_dict()
            else:
                Guidance_Agent = self.Heuristic_Agent()
                temp_config['MCTS']['Guidance_Agent'] = 'Heuristic'

            torch.save(temp_config, os.path.join(self.output_path, 'temp_config.pt'))

            # Create Agents
            agents = {}
            agents['firm_0'] = MCTS_Agent(sim_version = self.FirmWorldVersion,
                                          device = rollout_device,
                                          Sim_Agent = self.Heuristic_Agent(),
                                          Guidance_Agent = Guidance_Agent,
                                          **self.MCTS_config)

            for i in range(1, max_agents):
                agents[f'firm_{i}'] = self.Heuristic_Agent()


            start_time = time.time()
            print(f'Starting rollout collection...')

            rollouts = self.collect_trajectories(world_batch_pairs, agents, 'firm_0')
            torch.save(rollouts, self.output_path + f"/rollouts_{iteration}.pt")

            #if iteration > 0:
            #    rollouts = self.collect_trajectories(world_batch_pairs, agents, 'firm_0')
            #    torch.save(rollouts, self.output_path + f"/rollouts_{iteration}.pt")
            #else:
            #    rollouts = torch.load(self.output_path + f"/rollouts_0.pt", map_location=self.device)
            end_time = time.time()
            print(f'Finished Rollout Collection in {end_time - start_time:.2f}(s)')


            # If rollout lag is used include n previous rollouts in the training
            added_rollouts = []
            for i in range(rollout_lag):
                # Only lag so far as previous iterations have been conducted
                if i < iteration:
                    added_rollouts.append(torch.load(self.output_path + f"/rollouts_{iteration - (i+1)}.pt", map_location=self.device))

            for added_rollout in added_rollouts:
                for key in rollouts.keys():
                    rollouts[key] = torch.cat([rollouts[key], added_rollout[key]], dim=0)



            start_time = time.time()
            print(f'Starting model optimization...')
            trained_model = self.perform_optim(rollouts, self.agent)
            self.agent = trained_model
            self.trained = True
            end_time = time.time()
            print(f'Finished model optimization in {end_time - start_time:.2f}(s)')

            torch.save(self.agent.to_dict(), f"{self.output_path}/SL_model_{iteration}.pt")


            print('Performance Eval:')
            agents['firm_0'] = self.agent

            eval_metrics, _, _ = selfplay_utils.evaluate_envs(world_batch=world_batch,
                                                           agents=agents,
                                                           tested_agents=['firm_0'],
                                                           device=self.device,
                                                           print_details = True,
                                                           print_profit_metrics=True,
                                                           print_reward_metrics=True)

            #for env in world_batch:
            #    profits, rewards = selfplay_utils.evaluate(env['env'], agents, 'firm_0', self.device)

            #    print(f"{profits['firm_0-baseline'] / profits['firm_0-benchmark'] * 100:2f}%")

            print('\n')

        return self.agent

    def collect_trajectories(self, world_batch, agents, learning_agent):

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
        game_lengths = [world['env'] .years * world['env'] .num_sub_rounds for world in world_batch]
        max_game_length = max(game_lengths)

        num_players = [len(world['env'] .possible_agents) for world in world_batch]
        max_num_players = max(num_players)

        num_countries = [world['env'] .countries for world in world_batch]
        max_num_countries = max(num_countries)

        action_space = [world['env'] .action_space(world['env'] .possible_agents[0]).n for world in world_batch]
        max_action_spaces = max(action_space)

        num_modes = len(world_batch[0]['env'].entry_modes)

        # Go through each world to train on
        if (self.MP_BACKEND == 'dask') and (self.NUM_PROCESSES > 1):
            rollout_device = 'cpu'
        else:
            rollout_device = self.device


        print_progress = False  if self.NUM_PROCESSES == 1 else True

        # {agent: model for agent, model in agents.items()}
        args = [(train_env['env_config'], learning_agent,
                 max_num_countries, max_num_players, max_game_length, max_action_spaces,
                 self.obs_depth, self.comp_depth, self.playhist_depth, self.context_depth, self.num_modes, self.GAMMA, rollout_device, self.FirmWorldVersion,
                 self.output_path, print_progress
                 ) for train_env in
                world_batch]

        if self.NUM_PROCESSES == 1:
            results = []
            for arg in args:
                process_results = collect_trajectory_world_det(*arg)
                results.append(process_results)
        else:
            if self.MP_BACKEND == 'dask':
                results = run_tasks(collect_trajectory_world_det, args, self.NUM_PROCESSES, 'dask')
            else:
                results = run_tasks(collect_trajectory_world_det, args, self.NUM_PROCESSES, 'mp')


        for result in results:
            obs, world_context, competitors, playhist, logprobs, actions, action_masks, action_probas, returns = result
            # Store relevant tensors in list
            b_obs.append(obs)
            b_world_context.append(world_context)
            b_competitors.append(competitors)
            b_playhist.append(playhist)
            b_logprobs.append(logprobs)
            b_actions.append(actions)
            b_action_masks.append(action_masks)
            b_action_probas.append(action_probas)
            b_returns.append(returns)

        trajectories = {}

        # Create single tensor out of each rollout
        trajectories['b_obs'] = torch.cat(b_obs, 0).to(self.device)
        trajectories['b_world_context'] = torch.cat(b_world_context, 0).to(self.device)
        trajectories['b_competitors'] = torch.cat(b_competitors, 0).to(self.device)
        trajectories['b_playhist'] = torch.cat(b_playhist, 0).to(self.device)
        trajectories['b_logprobs'] = torch.cat(b_logprobs, 0).to(self.device)
        trajectories['b_actions'] = torch.cat(b_actions, 0).to(self.device)
        trajectories['b_action_masks'] = torch.cat(b_action_masks, 0).to(self.device)
        trajectories['b_action_probas'] = torch.cat(b_action_probas, 0).to(self.device)
        # trajectories['b_advantages'] = torch.cat(b_advantages, 0)
        trajectories['b_returns'] = torch.cat(b_returns, 0).to(self.device)
        # trajectories['b_values'] = torch.cat(b_values, 0)

        return trajectories

    def perform_optim(self, trajectories, model):
        # Ensure model and trajectories are on the same device
        model.to(self.device)
        for tensor in trajectories.keys():
            trajectories[tensor] = trajectories[tensor].to(self.device)

        optimizer = optim.Adam(model.parameters(), lr=self.LR_ALPHA, weight_decay=1e-5)

        # Create training/ validation split
        training = {}
        validation = {}

        all_inds = np.arange(len(trajectories['b_obs']))

        if self.VAL_SHARE > 0:
            early_stopper = selfplay_utils.EarlyStopping(10, 0.0001)

            if self.STRATIFIED_SPLIT:
                countries = torch.unique(trajectories['b_world_context'][:, 0]).cpu().tolist()
                players = torch.unique(trajectories['b_world_context'][:, 1]).cpu().tolist()
                years = torch.unique(trajectories['b_world_context'][:, 3]).cpu().tolist()

                train_inds = []
                val_inds = []

                for country, player, year in product(countries, players, years):
                    cond = ((trajectories['b_world_context'][:, 0] == country)
                            & (trajectories['b_world_context'][:, 1] == player)
                            & (trajectories['b_world_context'][:, 3] == year))
                    cond = cond.cpu().detach().numpy()
                    subset = all_inds[cond]


                    split_idx = int((1-self.VAL_SHARE) * len(subset))

                    train_inds.append(subset[:split_idx])
                    val_inds.append(subset[split_idx:])

                train_inds = np.concatenate(train_inds)
                val_inds = np.concatenate(val_inds)
            else:
                np.random.shuffle(all_inds)
                split_idx = int(self.VAL_SHARE * len(all_inds))
                train_inds = all_inds[split_idx:]
                val_inds = all_inds[:split_idx]
        else:
            train_inds = all_inds
            val_inds = []



        for tensor in trajectories.keys():
            training[tensor] = trajectories[tensor][train_inds]
            validation[tensor] = trajectories[tensor][val_inds]

        b_obs = training['b_obs'].to(self.device)
        b_world_context = training['b_world_context'].to(self.device)
        b_competitors = training['b_competitors'].to(self.device)
        b_playhist = training['b_playhist'].to(self.device)
        # b_logprobs = trajectories['b_logprobs'].to(self.device)
        b_actions = training['b_actions'].to(self.device)
        b_action_masks = training['b_action_masks'].to(self.device)
        b_action_probas = training['b_action_probas'].to(self.device)
        # b_advantages = trajectories['b_advantages']
        b_returns = training['b_returns'].to(self.device)
        # b_values = trajectories['b_values']

        max_epochs = self.MAX_ITERATIONS // max((b_obs.shape[0] // self.BATCH_SIZE), 1)

        adjusted_ratio = self.VF_COEF


        for i in range(max_epochs):
            # Decay Learning Rate
            optimizer.param_groups[0]["lr"] *= 1#  0.993

            b_inds = np.arange(len(b_obs))
            np.random.shuffle(b_inds)

            policy_losses = 0
            values_losses = 0
            counter = 0

            model.train()

            for start in range(0, len(b_obs), self.BATCH_SIZE):
                end = start + self.BATCH_SIZE
                mb_inds = b_inds[start:end]


                logits, newlogprob, entropy, newvalue, new_all_probs = \
                    model.get_action_and_value(
                        obs=b_obs[mb_inds], world_params=b_world_context[mb_inds], competitors=b_competitors[mb_inds],
                        play_hist=b_playhist[mb_inds], action=b_actions.long()[mb_inds],
                        action_mask=b_action_masks[mb_inds], return_logits=True)


                policy_loss, value_loss = self.calculate_losses(logits, newvalue, b_action_probas[mb_inds], b_returns[mb_inds])

                # Log training losses
                with torch.no_grad():
                    policy_losses += policy_loss
                    values_losses += value_loss
                    counter += 1

                loss = 1 * policy_loss + adjusted_ratio * value_loss

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            mean_policy_loss = policy_losses / counter
            mean_value_loss = values_losses / counter
            total_loss = (policy_losses + values_losses) / counter

            print(f"\nEpoch {i} completed.")
            print(f'Average Training Policy Loss: {mean_policy_loss:.4f}, Value Loss: {mean_value_loss:.4f}, Total Loss: {total_loss:.4f}')

            #adjusted_ratio = mean_policy_loss / mean_value_loss
            # print(f'New Value Coefficient: {adjusted_ratio:.2f}')

            if self.VAL_SHARE > 0:
                with torch.no_grad():
                    model.eval()

                    logits, newlogprob, entropy, newvalue, new_all_probs = \
                        model.get_action_and_value(
                            obs=validation['b_obs'], world_params=validation['b_world_context'], competitors=validation['b_competitors'],
                            play_hist=validation['b_playhist'], action=validation['b_actions'],
                            action_mask=validation['b_action_masks'], return_logits=True)

                    policy_loss, value_loss = self.calculate_losses(logits, newvalue, validation['b_action_probas'], validation['b_returns'])

                    validation_loss = 1 * policy_loss + adjusted_ratio * value_loss


                    print(f'Validation Policy Loss: {policy_loss:.4f}, Value Loss: {value_loss:.4f}, Total Loss: {validation_loss:.4f}')

                    stop, _, best_model = early_stopper(validation_loss, model)

                    if stop:
                        model = best_model
                        break
        return model


    def calculate_losses(self, new_logits, new_value, action_probas, values):
        # Calculate log probs for new logits
        log_probs = torch.nn.functional.log_softmax(new_logits, dim=-1)
        safe_log_probs = torch.where(log_probs != -float('inf'), log_probs, torch.zeros_like(log_probs))

        # Calculate entropy of the target distribution
        target_log_probs = torch.where(action_probas > 0,
                                       torch.log(action_probas),
                                       torch.zeros_like(action_probas))

        target_entropy = -(action_probas * target_log_probs).sum(dim=-1)
        safe_target_entropy = torch.where(target_entropy != 0, target_entropy,
                                          torch.ones_like(target_entropy))

        # Calculate cross-entropy loss
        cross_entropy_loss = -(action_probas * safe_log_probs).sum(dim=-1)

        # Scale cross-entropy loss by target entropy
        cross_entropy_loss_scaled = cross_entropy_loss / safe_target_entropy

        # Average for policy loss
        policy_loss = cross_entropy_loss_scaled.mean()

        # Calculate value loss
        value_loss = torch.nn.functional.smooth_l1_loss(new_value, values.unsqueeze(-1), beta=0.3)

        return policy_loss, value_loss




def collect_trajectory_world_det(train_env, learning_agent, max_num_countries, max_num_players, max_game_length,
                             max_action_spaces, obs_depth, comp_depth, playhist_depth, context_depth, num_modes, GAMMA, device, firmworld_version, output_path, print_progress):


    FirmWorldEnv = firm_world.get_simulation_class(firmworld_version)
    heuristic_class = heuristic_agents.get_heuristic_agent_class(firmworld_version)

    train_env = FirmWorldEnv(**train_env)

    print(f"Starting World Countries: {train_env.countries}, Years: {train_env.years}, Players: {train_env.num_firms}, Seed: {train_env.seed}.", flush=True)

    config_dict = torch.load(os.path.join(output_path, 'temp_config.pt'))


    if config_dict['MCTS']['Guidance_Agent'] == 'Heuristic':
        config_dict['MCTS']['Guidance_Agent'] = heuristic_class()
    else:
        config_dict['MCTS']['Guidance_Agent'] = CNNAgent.from_dict(config_dict['AI_dict']).to(device)

    agents = {}
    #agents['firm_0'] = heuristic_class()

    agents['firm_0'] = MCTS_Agent(Sim_Agent=heuristic_class(), **config_dict['MCTS'])

    for i in range(1, max_num_players):
        agents[f'firm_{i}'] = heuristic_class()


    num_steps = train_env.years * train_env.num_sub_rounds
    num_comps = len(train_env.possible_agents) - 1
    num_countries = train_env.countries
    action_space = train_env.action_space(train_env.possible_agents[0]).n

    benchmark_agents = {agent: model for agent, model in agents.items()}
    benchmark_agents[learning_agent] = heuristic_agents.get_heuristic_agent_class(firmworld_version)()
    featurizer = selfplay_utils.get_featurizer(firmworld_version)

    agent_lists = [benchmark_agents, agents]

    results = [0, 0]

    for i in range(2):
        agents = agent_lists[i]

        # Initialize an empty agent-actions dict
        agent_actions = {agent: None for agent in train_env.possible_agents}

        # ALGO Logic: Storage setup
        obs = {
            agent: torch.zeros((num_steps, obs_depth, max_num_countries)).to(device)
            for agent in train_env.possible_agents}
        world_context = {
            agent: torch.zeros((num_steps, context_depth)).to(device)
            for agent in train_env.possible_agents}
        competitors = {
            agent: torch.zeros(
                (num_steps, max_num_players - 1, comp_depth, max_num_countries)).to(
                device)
            for agent in train_env.possible_agents}
        playhist = {
            agent: torch.zeros(
                (num_steps, max_num_players - 1, max_game_length * 2, playhist_depth)).to(
                device)
            for agent in train_env.possible_agents}
        # Action mask storage usies size of max actions of NN, not of world to allow dynamic world sizes
        action_masks = {
            agent: torch.zeros((num_steps, max_action_spaces),
                               dtype=torch.int32).to(device)
            for agent in train_env.possible_agents}
        action_probas = {
            agent: torch.zeros((num_steps, max_action_spaces),
                               ).to(device)
            for agent in train_env.possible_agents}
        actions = {agent: torch.zeros(num_steps).to(device)
                   for agent in train_env.possible_agents}
        logprobs = {agent: torch.zeros((num_steps,)).to(device)
                    for agent in train_env.possible_agents}
        rewards = {agent: torch.zeros((num_steps,)).to(device)
                   for agent in train_env.possible_agents}
        dones = {agent: torch.zeros((num_steps,)).to(device)
                 for agent in train_env.possible_agents}
        values = {agent: torch.zeros((num_steps,)).to(device)
                  for agent in train_env.possible_agents}
        returns = {agent: torch.zeros((num_steps,)).to(device)
                   for agent in train_env.possible_agents}
        advantages = {agent: torch.zeros((num_steps,)).to(device)
                      for agent in train_env.possible_agents}

        # Reset Env at the beginning of each episode
        new_obs, infos = train_env.reset()

        # Set up placeholders for round 0
        reward = {a: 0 for a in train_env.possible_agents}
        terms = [False]
        truncs = {'firm_0': False}

        # Extract the most recent observations and action-masks
        next_obs, next_competitors, next_playhist, next_action_mask, next_world_context = featurizer.batchify_obs(
            new_obs, device)

        # Init variables for episode loop
        end_step = num_steps - 1

        # The episode loop - Rollout and collect transitions
        for step in range(0, num_steps):
            if i == 1 and print_progress:
                print(f"Starting Step {step}...", flush=True)

            # ALGO LOGIC: action logic
            with ((((torch.no_grad())))):
                if agents[learning_agent].agent_type == 'MCTS':
                    probas = agents[learning_agent].get_probas(train_env, new_obs, reward, infos, learning_agent,
                                                               [value for value in truncs.values()])

                    fixed_probas = torch.tensor(probas[np.newaxis, :])

                    agent_actions[learning_agent] = np.argmax(probas, axis=-1)
                else:
                    probas = agents[learning_agent].get_action_probas(
                        new_obs[learning_agent]['observation'], new_obs[learning_agent]['context'],
                        new_obs[learning_agent]['competitors'], new_obs[learning_agent]['play_hist'],
                        action_mask=new_obs[learning_agent]['action_mask'])

                    fixed_probas = probas.unsqueeze(0)

                    agent_actions[learning_agent] = np.argmax(fixed_probas, axis=-1)

                pass
                # Store transitions in the learning-agent's buffer
                probas_padded = selfplay_utils.apply_padding(fixed_probas,
                                                             max_num_countries, num_modes, padding_value=0,
                                                             extra_action=True)

                # Store transitions in the learning-agent's buffer
                action_mask_padded = selfplay_utils.apply_padding(next_action_mask[learning_agent],
                                                                  max_num_countries, num_modes, padding_value=0,
                                                                  extra_action=True)

                adjustment_factor = agent_actions[learning_agent] // num_countries

                action_padded = (agent_actions[learning_agent]
                                 - (adjustment_factor * num_countries)
                                 + (adjustment_factor * max_num_countries))

                obs[learning_agent][step, :, :num_countries] = next_obs[learning_agent]
                world_context[learning_agent][step] = next_world_context[learning_agent]
                competitors[learning_agent][step, :num_comps, :, :num_countries] = next_competitors[learning_agent]
                playhist[learning_agent][step, :num_comps, :num_steps * 2, :] = next_playhist[learning_agent]
                action_masks[learning_agent][step, :] = action_mask_padded
                action_probas[learning_agent][step, :] = probas_padded
                actions[learning_agent][step] = action_padded
                # logprobs[learning_agent][step] = logprob
                # values[learning_agent][step] = value.flatten()

                # Get the actions for the fixed agents in the environment
                for agent in train_env.possible_agents:
                    if agent != learning_agent:
                        # Switch inputs depending on agent type
                        if agents[agent].agent_type == 'RL':
                            # Set agent to correct mode, depending on whether it is included in learning
                            agents[agent].eval()
                            # Sample actions if self_play_all_learning, otherwise get deterministic action
                            agent_actions[agent], logprob, _, value, _ = \
                                agents[agent].get_action_and_value(
                                    next_obs[agent],
                                    next_world_context[agent],
                                    next_competitors[agent],
                                    next_playhist[agent],
                                    action_mask=next_action_mask[agent],
                                    inference=True)
                        else:
                            agent_actions[agent] = agents[agent].get_action(
                                new_obs[agent]['observation'], new_obs[agent]['context'],
                                new_obs[agent]['competitors'], new_obs[agent]['play_hist'],
                                action_mask=new_obs[agent]['action_mask'])

            placeholder = selfplay_utils.unbatchify(agent_actions)

            # Perform one step of the simulation
            new_obs, reward, terms, truncs, info = train_env.step(placeholder)

            storable_agents = [learning_agent]

            # Check if the episode has terminated or truncated
            done = any([terms[a] for a in terms]) or any([truncs[a] for a in truncs])

            # Store the learning-agent's reward in its buffer
            for agent in storable_agents:
                rewards[agent][step] = selfplay_utils.batchify(reward, device, agent)
                dones[agent][step] = selfplay_utils.batchify({agent: done}, device, agent)

            # If end of episode (terminated or truncated)
            if done:
                # Set end-of-episode step and exit out of the episode loop
                end_step = step + 1

                results[i] = info[learning_agent]

                if i == 1:
                    print(
                        f'Performance for Seed {train_env.seed}: {results[1] / results[0] * 100:2f}%')
                break

            else:
                # Bachify observations for the next iteration
                next_obs, next_competitors, next_playhist, next_action_mask, next_world_context = featurizer.batchify_obs(
                    new_obs,
                    device)

        # bootstrap returns if not done
        with (torch.no_grad()):
            for agent in storable_agents:
                # 1) Return-to-go from environment rewards (no GAE, just discounted sum)
                #    This copes with sparse rewards naturally.
                rtg = torch.zeros_like(rewards[agent])
                running = torch.zeros((), dtype=rewards[agent].dtype, device=device)
                # If you want to cut at episode end, use (1 - dones) as below; if episodes truly end at T,
                # this is fine. If you have truncations, you can also bootstrap with values[agent][-1].
                for t in reversed(range(end_step)):
                    running = rewards[agent][t] + GAMMA * running * (1 - dones[agent][t])
                    rtg[t] = running
                returns[agent] = rtg

        # Store relevant tensors in list
        if (results[1] > results[0]) or (i == 0):
            for agent in storable_agents:
                b_obs = obs[agent][:end_step].clone().detach().cpu()
                b_world_context = world_context[agent][:end_step].clone().detach().cpu()
                b_competitors = competitors[agent][:end_step].clone().detach().cpu()
                b_playhist = playhist[agent][:end_step].clone().detach().cpu()
                b_logprobs = logprobs[agent][:end_step].clone().detach().cpu()
                b_actions = actions[agent][:end_step].clone().detach().cpu()
                b_action_masks = action_masks[agent][:end_step].clone().detach().cpu()
                b_action_probas = action_probas[agent][:end_step].clone().detach().cpu()
                # b_advantages.append(advantages[agent][:end_step].clone())
                b_returns = returns[agent][:end_step].clone().detach().cpu()
                # b_values.append(values[agent][:end_step].clone())

    # if result_queue is not None:
    #    result_queue.put((b_obs, b_world_context, b_competitors, b_playhist, b_logprobs, b_actions, b_action_masks, b_action_probas, b_returns))

    gc.collect()

    #end_time = time.time()

    #with open(os.path.join(output_path, f"{random_id}.txt"), "a") as f:
    #    f.write(f"\nRun time: {end_time - start_time:.2f}(s)")

    return b_obs, b_world_context, b_competitors, b_playhist, b_logprobs, b_actions, b_action_masks, b_action_probas, b_returns

