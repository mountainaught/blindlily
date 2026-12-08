import numpy as np


class BaseAgent:
    """Scripted agent driving a ``Player``. Feed it ``env.make_obs(player)``."""

    name = "Prototype Agent"

    def __init__(self, player):
        self.player = player
        self.observed_position = None

    def __repr__(self):
        return self.name

    def __getattr__(self, item):
        return getattr(self.player, item)

    def _step(self, obs):
        self.observed_position = next(p for p in obs.players if p.is_self).position
        action = self.step(obs)
        self.history.append(action)
        return action

    def step(self, obs):
        raise NotImplementedError("You must implement an agent")

    def _closest_food(self, obs, max_food_level=None, start=None):
        y, x = self.observed_position if start is None else start

        field = obs.field
        if max_food_level:
            field = np.where(field > max_food_level, 0, field)

        r, c = np.nonzero(field)
        if r.size == 0:
            return None
        i = ((r - y) ** 2 + (c - x) ** 2).argmin()
        return r[i], c[i]
