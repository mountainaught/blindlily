import random

from .agent import BaseAgent


class RandomAgent(BaseAgent):
    name = "Random Agent"

    def step(self, obs):
        return random.choice(obs.actions)
