import random

import numpy as np

from ..foraging.environment import Action
from .agent import BaseAgent


class HeuristicAgent(BaseAgent):
    """Walks to a target food and loads it. Subclasses pick the target."""

    name = "Heuristic Agent"

    def _target(self, obs):
        raise NotImplementedError("Heuristic agent is implemented by H1-H4")

    @staticmethod
    def _center_of_players(players):
        return np.rint(np.mean([p.position for p in players], axis=0))

    def _move_towards(self, target, allowed):
        y, x = self.observed_position
        r, c = target
        if r < y and Action.NORTH in allowed:
            return Action.NORTH
        if r > y and Action.SOUTH in allowed:
            return Action.SOUTH
        if c > x and Action.EAST in allowed:
            return Action.EAST
        if c < x and Action.WEST in allowed:
            return Action.WEST
        return None

    def step(self, obs):
        target = self._target(obs)
        if target is None:
            return random.choice(obs.actions)

        y, x = self.observed_position
        if abs(target[0] - y) + abs(target[1] - x) == 1:
            return Action.LOAD
        return self._move_towards(target, obs.actions) or random.choice(obs.actions)


class H1(HeuristicAgent):
    """Always goes to the closest food."""

    name = "H1"

    def _target(self, obs):
        return self._closest_food(obs)


class H2(HeuristicAgent):
    """Goes to the visible food closest to the centre of the visible players."""

    name = "H2"

    def _target(self, obs):
        return self._closest_food(obs, None, self._center_of_players(obs.players))


class H3(HeuristicAgent):
    """Goes to the closest food it can load on its own."""

    name = "H3"

    def _target(self, obs):
        return self._closest_food(obs, self.level)


class H4(HeuristicAgent):
    """Goes to the visible food closest to the visible players that they could
    load together."""

    name = "H4"

    def _target(self, obs):
        level_sum = sum(p.level for p in obs.players)
        return self._closest_food(obs, level_sum, self._center_of_players(obs.players))
