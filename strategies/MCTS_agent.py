import math
import random
from copy import deepcopy
import numpy as np

import strategies.heuristic_agent as heuristic_agents
import rl_utils.selfplay_utils as selfplay_utils
from rl_utils.ppo_cnn_agent import CNNAgent_Spatial_Strat_CompExp as CNNAgent_CompExp
import torch
import gc, ctypes

AI_model_paths = {
    'TCT': 'Models/TCT/v1/baseline_model_firm_0.pt',
    'ROT': 'Models/ROT/v1/baseline_model_firm_0.pt'
}


def create_state(env, obs, rewards, infos, player, truncs):
    state = {'env': env,
             'obs': obs,
             'rewards': rewards,
             'infos': infos,
             'player': player,
             'terminal': any(truncs)}

    return state

class Tree_Node:
    def __init__(self, state, root_MCTS=None, parent=None, move=None, Sim_Agent=None, Guidance_Agent=None, device='cpu', random_sampling=True, node_eval='simulation', use_PUCT=False):
        self.state = state         # Game state (user-defined object)

        self.action_mask = self.state['obs'][self.state['player']]['action_mask']
        self.legal_moves = np.where(self.action_mask == 1)[0].tolist()
        self.is_terminal = self.state['terminal']

        self.parent = parent
        self.move = move           # Move that led to this node

        if root_MCTS is not None:
            self.root_MCTS = root_MCTS

        if self.parent is not None:
            #self.Sim_Agent = parent.Sim_Agent
            #self.Guidance_Agent = parent.Guidance_Agent
            #self.device = parent.device
            #self.random_sampling = parent.random_sampling
            #self.node_eval = parent.node_eval
            #self.use_PUCT = parent.use_PUCT

            self.root_MCTS = parent.root_MCTS
            self.depth = parent.depth + 1
        else:
            #self.Sim_Agent = Sim_Agent
            #self.Guidance_Agent = Guidance_Agent
            #self.device = device
            #self.random_sampling = random_sampling
            #self.node_eval = node_eval
            #self.use_PUCT = use_PUCT
            self.depth = 0

        # Only Calculate value and action ordering if required
        if self.root_MCTS.random_sampling==False or self.root_MCTS.node_eval=='RL_Value' or self.root_MCTS.use_PUCT==True:
            if self.root_MCTS.Guidance_Agent.agent_type == 'RL':
                featurizer = selfplay_utils.get_featurizer(self.state['env'].version)
                next_obs, next_competitors, next_playhist, action_mask, context = featurizer.batchify_obs({self.state['player']: self.state['obs'][self.state['player']]}, self.root_MCTS.device)

                with torch.no_grad():
                    _, _, _, value, probas = self.root_MCTS.Guidance_Agent.get_action_and_value(
                        next_obs[self.state['player']], context[self.state['player']], next_competitors[self.state['player']], next_playhist[self.state['player']],
                        action_mask=action_mask[self.state['player']], inference=True)

                self.state_value = value
                self.action_probas = probas[0]
            else:
                self.action_probas = self.root_MCTS.Guidance_Agent.get_action_probas(
                        self.state['obs'][self.state['player']]['observation'], self.state['obs'][self.state['player']]['context'], self.state['obs'][self.state['player']]['competitors'],
                        self.state['obs'][self.state['player']]['play_hist'],
                        action_mask=self.state['obs'][self.state['player']]['action_mask'])

            self.ranked_legal_moves = torch.argsort(self.action_probas, descending=True).tolist()

        self.lazy_result = self.calculate_share(self.state['infos'], self.state['player'])

        self.children = []
        self.visits = 0
        self.rewards = 0

    def is_fully_expanded(self):
        return (len(self.children) == len(self.legal_moves)) or len(self.children) == self.max_children()

    def max_children(self):
        allowed_max = max(1, np.floor(np.power(self.visits, self.root_MCTS.alpha_pw) * self.root_MCTS.c_pw))

        return allowed_max


    def calculate_share(self, infos, player):
        total_wealth = 0
        for agent, wealth in infos.items():
            total_wealth += wealth

        wealth_share = infos[player] / total_wealth

        return wealth_share

    def best_child(self, c_param=1.41):
        depth_scaled_c = c_param / np.power(1+self.depth, self.root_MCTS.beta)

        if self.root_MCTS.use_PUCT:
            return max(
                self.children,
                key=lambda child: (child.rewards / child.visits) + depth_scaled_c * self.action_probas[child.move] *
                                  math.sqrt(self.visits) / (1+ child.visits)
            )
        else:
            return max(
                self.children,
                key=lambda child: (child.rewards / child.visits) + depth_scaled_c * math.sqrt(math.log(self.visits) / child.visits)
            )

    def perform_move(self, move):
        agent_actions = {}
        agent_actions[self.state['player']] = move

        if self.root_MCTS.Sim_Agent.agent_type == 'RL':
            featurizer = selfplay_utils.get_featurizer(self.state['env'].version)
            next_obs, next_competitors, next_playhist, action_mask, context = featurizer.batchify_obs(self.state['obs'], self.root_MCTS.device)

        for a in self.state['env'].possible_agents:
            if a != self.state['player']:
                if self.root_MCTS.Sim_Agent.agent_type == 'RL':
                    with torch.no_grad():
                        agent_actions[a] = self.root_MCTS.Sim_Agent.get_action(
                            next_obs[a], context[a], next_competitors[a], next_playhist[a],
                            action_mask=action_mask[a], inference=True)
                elif self.root_MCTS.Sim_Agent.agent_type == 'static':
                    agent_actions[a] = self.root_MCTS.Sim_Agent.get_action(
                        self.state['obs'][a]['observation'], self.state['obs'][a]['context'], self.state['obs'][a]['competitors'],
                        self.state['obs'][a]['play_hist'],
                        action_mask=self.state['obs'][a]['action_mask'])


        new_env = deepcopy(self.state['env'])

        obs, rewards, terms, truncs, infos = new_env.step(selfplay_utils.unbatchify(agent_actions))

        truncs = [truncs[a] for a in truncs]

        state_dict = create_state(new_env, obs, rewards, infos, self.state['player'], truncs)

        return state_dict



class MCTS_Agent():
    """
    Monte Carlo Tree Search (MCTS) Agent for Firmworld

    Attributes
    ----------
    c_pw : int
        C parameter for progressive widening. Set to 0 to always allow maximum number of children
    alpha_pw : int
        Alpha Parameter for progressive widening. Set to 0 to set to static top-k based on c_pw. Set to 1 for linear growth.
    tau: float
        Temperature scaling for softmax calculation of results. Use tau=0 for raw backpropagation of simulation result

    Methods
    -------
    tbd():
        tbd.
    """
    def __init__(self, sim_version='TCT', device = 'cpu', iterations=1000, c_param=1.41, alpha=0, c_pw = 0, target_c_pw=None, alpha_pw = 0, tau = 0, beta=0.3, random_sampling=False, use_PUCT=False, node_eval='simulation', Sim_Agent=None, Guidance_Agent=None):
        self.agent_type = 'MCTS'

        self.sim_version = sim_version
        self.device = device

        self.iterations = iterations
        self.c_param = c_param
        self.alpha = alpha
        self.random_sampling = random_sampling
        self.use_PUCT = use_PUCT
        self.beta = beta

        self.target_k = target_c_pw
        if c_pw == 0:
            self.c_pw = 10000
            self.target_k = 10000
        else:
            self.c_pw = c_pw



        if self.target_k is not None:
            self.alpha_pw = np.log(self.target_k / self.c_pw) / np.log(self.iterations)
        else:
            self.alpha_pw = alpha_pw

        self.tau = tau

        if Sim_Agent is None:
            self.Sim_Agent = heuristic_agents.get_heuristic_agent_class(self.sim_version)()
        else:
            self.Sim_Agent = Sim_Agent

        if Guidance_Agent is None:
            self.Guidance_Agent = heuristic_agents.get_heuristic_agent_class(self.sim_version)()
        else:
            self.Guidance_Agent = Guidance_Agent

        if node_eval in ['simulation', 'RL_Value', 'node_state']:
            self.node_eval = node_eval
        else:
            self.node_eval = 'simulation'

    def _perform_tree_search(self, root_state):
        root = Tree_Node(root_state, root_MCTS=self)

        if len(root.legal_moves) == 1:
            return root
        else:
            for _ in range(self.iterations):
                #if _ % 50 == 0:
                #    print(f'Step {_}')
                node = root

                adapted_c = self.c_param / (1 + _ * self.alpha)

                # Selection
                while node.children and node.is_fully_expanded():
                    node = node.best_child(adapted_c)

                # Expansion
                if not node.is_terminal:
                    # Calculate maximum allowed children
                    #max_children = max(1, np.floor(np.power(node.visits, self.alpha_pw) * self.c_pw))

                    #if len(node.children) < max_children:
                    if self.random_sampling:
                        untried_moves = [
                            move for move in node.legal_moves
                            if move not in [child.move for child in node.children]
                        ]

                        if untried_moves:
                            move = random.choice(untried_moves)
                    else:
                        untried_moves = [move for move in node.ranked_legal_moves
                                                if move not in [child.move for child in node.children] and move in node.legal_moves]
                        if untried_moves:
                            move = untried_moves[0]

                    if untried_moves:
                        new_state = node.perform_move(move)
                        child_node = Tree_Node(new_state, parent=node, move=move)
                        node.children.append(child_node)
                        node = child_node


                if self.node_eval == 'simulation':
                    sim_env = deepcopy(node.state['env'])
                    terms = [node.is_terminal]
                    truncs = [node.is_terminal]
                    rewards = node.state['rewards']
                    obs = node.state['obs']

                    while not any(terms) and not any(truncs):
                        agent_actions = {}
                        if self.Sim_Agent.agent_type == 'RL':
                            featurizer = selfplay_utils.get_featurizer(self.sim_version)
                            next_obs, next_competitors, next_playhist, action_mask, context = featurizer.batchify_obs(obs,
                                                                                                                  self.device)

                        for agent in sim_env.possible_agents:
                            if self.Sim_Agent.agent_type == 'RL':
                                with torch.no_grad():
                                    agent_actions[agent] = self.Sim_Agent.get_action(
                                        next_obs[agent], context[agent], next_competitors[agent], next_playhist[agent],
                                        action_mask=action_mask[agent], inference=True)
                            elif self.Sim_Agent.agent_type == 'static':
                                agent_actions[agent] = self.Sim_Agent.get_action(
                                    obs[agent]['observation'], obs[agent]['context'], obs[agent]['competitors'],
                                    obs[agent]['play_hist'],
                                    action_mask=obs[agent]['action_mask'])

                        obs, rewards, terms, truncs, infos = sim_env.step(selfplay_utils.unbatchify(agent_actions))
                        terms = [terms[a] for a in terms]
                        truncs = [truncs[a] for a in truncs]

                    result = rewards[node.state['player']]
                elif self.node_eval == 'RL_Value':
                    #featurizer = selfplay_utils.get_featurizer(self.sim_version)
                    #next_obs, next_competitors, next_playhist, action_mask, context = featurizer.batchify_obs({node.state['player']: node.state['obs'][node.state['player']]}, self.device)
                    #action, _, _, value, _ = self.Guidance_Agent.get_action_and_value(
                    #    next_obs[node.state['player']], context[node.state['player']], next_competitors[node.state['player']], next_playhist[node.state['player']],
                    #    action_mask=action_mask[node.state['player']], inference=True)

                    result = node.state_value
                elif self.node_eval == 'node_state':
                    result = node.lazy_result
                else:
                    result = 0
                    print(f'Error: Unknown Node Eval type: {self.node_eval}')

                # Backpropagation
                while node:
                    node.visits += 1
                    node.rewards += result  # result should be 1 (win), 0.5 (draw), or 0 (loss) from the perspective of root player

                    # If Tau is set use softmax across children values instead of raw result propagation
                    if self.tau > 0:
                        result = self._softmax_value(node)

                    node = node.parent

            return root


    def _softmax_value(self, node):
        # If no children yet (leaf), fall back to its current mean value
        if not node.children:
            return node.rewards / node.visits if node.visits > 0 else 0.0

        qs = [ch.rewards / ch.visits for ch in node.children if ch.visits > 0]
        if not qs:
            return 0.0
        m = max(qs)
        w = [math.exp((q - m) / self.tau) for q in qs]
        Z = sum(w)

        return sum(wi * qi for wi, qi in zip(w, qs)) / Z


    def _create_visit_probas(self, node):
        """
        Convert child visit counts into a probability distribution
        over all actions, shaped like node.action_mask.
        """
        # Initialize with zeros
        probs = np.zeros_like(node.action_mask, dtype=np.float32)

        # Fill visit counts for legal actions
        for child in node.children:
            probs[child.move] = child.visits

        # Mask illegal moves (just to be explicit)
        probs *= node.action_mask

        # Normalize to sum to 1 (if any legal moves exist)
        total = probs.sum()
        if total > 0:
            probs /= total

        return probs

    def get_action(self, env, obs, rewards, infos, player, truncs):
        state = create_state(env, obs, rewards, infos, player, truncs)

        final_tree = self._perform_tree_search(state)

        if len(final_tree.legal_moves) == 1:
            action = final_tree.legal_moves[0]
        else:
            action = max(final_tree.children, key=lambda c: c.visits).move

        del final_tree
        gc.collect()
        try:
            ctypes.CDLL("libc.so.6").malloc_trim(0)
        except Exception:
            pass

        return action

    def get_probas(self, env, obs, rewards, infos, player, truncs):
        state = create_state(env, obs, rewards, infos, player, truncs)

        final_tree = self._perform_tree_search(state)

        probas = self._create_visit_probas(final_tree)

        if len(final_tree.legal_moves) == 1:
            probas[final_tree.legal_moves[0]] = 1.0

        del final_tree
        gc.collect()
        try:
            ctypes.CDLL("libc.so.6").malloc_trim(0)
        except Exception:
            pass

        return probas

