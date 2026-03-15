import numpy as np


class RandomAction_Agent():
    def __init__(self):
        self.agent_type = 'static'

    def get_action(self, obs, world_params, competitors, play_hist, action_mask=None, inference=False):
        action = self.random_action_strategy(action_mask)
        return action

    def random_action_strategy(self, action_mask):
        # Choose any valid action from the action with fixed seed to ensure reproducability
        action = np.random.choice(np.where(action_mask == 1)[0])
        return action


class BrandAware_Agent():
    def __init__(self, threshold=0.75):
        self.agent_type = 'static'
        self.threshold = threshold

    def get_action(self, obs, world_params, competitors, play_hist, action_mask=None, inference=False):
        action = self.brand_aware_strategy(world_params, action_mask)
        return action

    def brand_aware_strategy(self, context, action_mask):
        # Choose any valid action from the action with fixed seed to ensure reproducability
        do_nothing = action_mask.shape[0]
        num_countries = context['num_countries']

        # If experience is high do whatever
        if context['exp'] >= self.threshold:
            avail_actions = np.where(action_mask == 1)[0]
            action = np.random.choice(avail_actions)

        # Choose anything but a JV
        else:
            JV_mask = np.ones_like(action_mask)
            JV_mask[num_countries : num_countries*2] = 0
            filtered_actions = action_mask * JV_mask

            avail_actions = np.where(filtered_actions == 1)[0]
            action = np.random.choice(avail_actions)
        return action
