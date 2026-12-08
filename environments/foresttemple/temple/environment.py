"""Forest Temple: level-based foraging with coloured floor tiles.

The foraging rules are those of lbforaging: agents (with levels) move around a
grid and LOAD adjacent food when the summed level of the loading agents is at
least the food's level.

On top of that, ``num_colours * tiles_per_colour`` coloured tiles are scattered
over the grid and every agent is secretly assigned one of the colours at reset.
Agents can see tiles and their colours, but never their own colour (nor anyone
else's). Stepping onto a tile of your own colour gives ``tile_reward``; stepping
onto any other colour costs ``tile_penalty``. With ``consume_tiles`` (default)
a tile disappears once someone steps on it.
"""

from collections import Counter, namedtuple
from enum import Enum, IntEnum

import gymnasium as gym
import numpy as np


class Action(IntEnum):
    NONE = 0
    NORTH = 1
    SOUTH = 2
    WEST = 3
    EAST = 4
    LOAD = 5


_MOVES = {
    Action.NORTH: (-1, 0),
    Action.SOUTH: (1, 0),
    Action.WEST: (0, -1),
    Action.EAST: (0, 1),
}


class CellEntity(IntEnum):
    """What can occupy a cell. Tiles additionally carry a ``Colour``."""

    OUT_OF_BOUNDS = 0
    EMPTY = 1
    FOOD = 2
    AGENT = 3
    TILE = 4


class Colour(Enum):
    """Tile / agent colours, chosen to be easy to tell apart (also for most
    colour-blind viewers). Index 0 is reserved for "no tile"."""

    RED = (1, (220, 40, 40))
    BLUE = (2, (30, 100, 230))
    YELLOW = (3, (245, 200, 0))
    GREEN = (4, (30, 160, 60))
    PURPLE = (5, (150, 60, 190))
    ORANGE = (6, (245, 125, 20))
    CYAN = (7, (0, 195, 205))
    PINK = (8, (240, 110, 190))

    def __init__(self, index, rgb):
        self.index = index
        self.rgb = rgb

    @classmethod
    def from_index(cls, index):
        return _COLOURS_BY_INDEX[index]


_COLOURS_BY_INDEX = {c.index: c for c in Colour}
MAX_COLOURS = len(Colour)


class Player:
    def __init__(self):
        self.position = None
        self.level = None
        self.colour = None  # Colour index, 1..num_colours
        self.score = 0.0
        self.reward = 0.0
        self.history = []

    def setup(self, position, level, colour):
        self.position = position
        self.level = level
        self.colour = colour
        self.score = 0.0
        self.reward = 0.0
        self.history = []


def _per_item(value, n, name):
    """Broadcast a scalar to an array of length n, or validate a sequence."""
    arr = np.atleast_1d(np.asarray(value))
    if arr.size == 1:
        return np.full(n, arr.item())
    if arr.size != n:
        raise ValueError(f"{name} must be a scalar or a sequence of length {n}")
    return arr


class ForestTempleEnv(gym.Env):
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 5}

    # Structured observations for the scripted agents in ``foresttemple.agents``.
    Observation = namedtuple(
        "Observation",
        ["field", "tiles", "actions", "players", "game_over", "sight", "current_step"],
    )
    PlayerObservation = namedtuple(
        "PlayerObservation", ["position", "level", "history", "reward", "is_self"]
    )  # reward is only filled in for is_self

    def __init__(
            self,
            players,
            min_player_level,
            max_player_level,
            min_food_level,
            max_food_level,
            field_size,
            max_num_food,
            sight,
            max_episode_steps,
            force_coop,
            normalize_reward=True,
            grid_observation=False,
            observe_agent_levels=True,
            penalty=0.0,
            num_colours=2,
            tiles_per_colour=1,
            tile_reward=0.25,
            tile_penalty=0.25,
            consume_tiles=True,
            render_mode=None,
    ):
        if not 1 <= num_colours <= MAX_COLOURS:
            raise ValueError(f"num_colours must be between 1 and {MAX_COLOURS}")
        if tiles_per_colour < 0:
            raise ValueError("tiles_per_colour must be >= 0")

        self.render_mode = render_mode
        self.n_agents = players
        self.players = [Player() for _ in range(players)]
        self.field = np.zeros(field_size, np.int32)  # food levels
        self.tiles = np.zeros(field_size, np.int8)  # Colour index, 0 = no tile

        self.min_player_level = _per_item(min_player_level, players, "min_player_level")
        self.max_player_level = _per_item(max_player_level, players, "max_player_level")
        if np.any(self.min_player_level > self.max_player_level):
            raise ValueError("min_player_level must be <= max_player_level for every player")

        self.max_num_food = max_num_food
        self.min_food_level = _per_item(min_food_level, max_num_food, "min_food_level")
        self.max_food_level = (
            None if max_food_level is None
            else _per_item(max_food_level, max_num_food, "max_food_level")
        )
        if self.max_food_level is not None and np.any(self.min_food_level > self.max_food_level):
            raise ValueError("min_food_level must be <= max_food_level for every food")

        self.sight = sight
        self.force_coop = force_coop
        self.penalty = penalty
        self._max_episode_steps = max_episode_steps
        self._normalize_reward = normalize_reward
        self._grid_observation = grid_observation
        self._observe_agent_levels = observe_agent_levels

        self.num_colours = num_colours
        self.tiles_per_colour = tiles_per_colour
        self.tile_reward = tile_reward
        self.tile_penalty = tile_penalty
        self.consume_tiles = consume_tiles

        self.current_step = 0
        self._game_over = False
        self._food_spawned = 0.0
        self._valid_actions = None
        self.viewer = None

        # vector observation layout:
        #   [food (y, x, level)] * max_num_food
        #   [agent (y, x[, level])] * players       (self first)
        #   [tile (y, x)] * tiles_per_colour, for each colour in order
        self._player_obs_len = 3 if observe_agent_levels else 2
        self._player_obs_offset = 3 * max_num_food
        self._tile_obs_offset = self._player_obs_offset + self._player_obs_len * players
        # every agent sees itself first, then the others in index order
        self._view_order = [
            [i] + [j for j in range(players) if j != i] for i in range(players)
        ]

        self.action_space = gym.spaces.Tuple([gym.spaces.Discrete(len(Action))] * players)
        self.observation_space = gym.spaces.Tuple([self._get_observation_space()] * players)

    # ------------------------------------------------------------------ spaces

    def _max_food_obs_level(self):
        if self.max_food_level is not None:
            return int(self.max_food_level.max())
        return int(sum(sorted(self.max_player_level)[:3]))

    def _get_observation_space(self):
        max_level = self._max_food_obs_level()
        max_player_level = int(self.max_player_level.max())

        if self._grid_observation:
            side = 1 + 2 * self.sight
            high = np.ones((3 + self.num_colours, side, side), dtype=np.float32)
            high[0] *= max_player_level if self._observe_agent_levels else 1
            high[1] *= max_level
            return gym.spaces.Box(low=np.zeros_like(high), high=high, dtype=np.float32)

        n_tiles = self.num_colours * self.tiles_per_colour
        low = np.full(self._tile_obs_offset + 2 * n_tiles, -1, dtype=np.float32)
        high = np.empty_like(low)
        ymax, xmax = self.rows - 1, self.cols - 1

        high[:self._player_obs_offset] = np.tile([ymax, xmax, max_level], self.max_num_food)
        low[2:self._player_obs_offset:3] = 0

        player_high = [ymax, xmax, max_player_level][:self._player_obs_len]
        high[self._player_obs_offset:self._tile_obs_offset] = np.tile(player_high, self.n_agents)
        if self._observe_agent_levels:
            low[self._player_obs_offset + 2:self._tile_obs_offset:3] = 0

        high[self._tile_obs_offset:] = np.tile([ymax, xmax], n_tiles)

        # template for building observations: "nothing seen" everywhere
        self._obs_template = np.where(low == 0, 0, -1).astype(np.float32)
        return gym.spaces.Box(low=low, high=high, dtype=np.float32)

    # -------------------------------------------------------------- properties

    @property
    def field_size(self):
        return self.field.shape

    @property
    def rows(self):
        return self.field.shape[0]

    @property
    def cols(self):
        return self.field.shape[1]

    @property
    def game_over(self):
        return self._game_over

    @property
    def agent_colours(self):
        """Colour of every agent (hidden from the agents themselves)."""
        return [Colour.from_index(p.colour) for p in self.players]

    # ----------------------------------------------------------------- helpers

    def _window(self, position):
        """Bounds (r0, r1, c0, c1) of the area visible from ``position``."""
        r, c = position
        s = self.sight
        rows, cols = self.field.shape
        return max(r - s, 0), min(r + s + 1, rows), max(c - s, 0), min(c + s + 1, cols)

    def neighborhood(self, row, col, distance=1, ignore_diag=False):
        rows = slice(max(row - distance, 0), min(row + distance + 1, self.rows))
        cols = slice(max(col - distance, 0), min(col + distance + 1, self.cols))
        if not ignore_diag:
            return self.field[rows, cols]
        return self.field[rows, col].sum() + self.field[row, cols].sum()

    def _adjacent_cells(self, row, col):
        """In-bounds orthogonal neighbours, in N, S, W, E order."""
        for dr, dc in _MOVES.values():
            r, c = row + dr, col + dc
            if 0 <= r < self.rows and 0 <= c < self.cols:
                yield r, c

    def adjacent_food_location(self, row, col):
        return next(((r, c) for r, c in self._adjacent_cells(row, col) if self.field[r, c] > 0), None)

    def adjacent_players(self, row, col):
        return [
            p for p in self.players
            if abs(p.position[0] - row) + abs(p.position[1] - col) == 1
        ]

    def _occupied(self):
        occupied = (self.field > 0) | (self.tiles > 0)
        for p in self.players:
            if p.position is not None:
                occupied[p.position] = True
        return occupied

    def _random_free_cells(self, n):
        free = np.flatnonzero(~self._occupied())
        chosen = self.np_random.choice(free, size=min(n, free.size), replace=False)
        return [tuple(int(v) for v in divmod(i, self.cols)) for i in chosen]

    # ---------------------------------------------------------------- spawning

    def spawn_players(self, min_levels, max_levels):
        perm = self.np_random.permutation(self.n_agents)
        for p in self.players:
            p.position = None
        cells = self._random_free_cells(self.n_agents)
        if len(cells) < self.n_agents:
            raise RuntimeError("Field too small to place all agents")
        colours = self.np_random.integers(1, self.num_colours + 1, size=self.n_agents)
        for p, cell, lo, hi, colour in zip(
                self.players, cells, min_levels[perm], max_levels[perm], colours
        ):
            p.setup(cell, int(self.np_random.integers(lo, hi + 1)), int(colour))

    def spawn_food(self, max_num_food, min_levels, max_levels):
        min_levels = max_levels if self.force_coop else min_levels
        perm = self.np_random.permutation(max_num_food)
        min_levels, max_levels = min_levels[perm], max_levels[perm]
        agent_cells = {p.position for p in self.players}

        food_count = 0
        for _ in range(1000):
            if food_count >= max_num_food:
                break
            row = int(self.np_random.integers(1, self.rows - 1))
            col = int(self.np_random.integers(1, self.cols - 1))
            # keep food apart from other food and off agents
            if (
                    (row, col) in agent_cells
                    or self.neighborhood(row, col).sum() > 0
                    or self.neighborhood(row, col, distance=2, ignore_diag=True) > 0
            ):
                continue
            lo, hi = min_levels[food_count], max_levels[food_count]
            self.field[row, col] = lo if lo == hi else self.np_random.integers(lo, hi + 1)
            food_count += 1
        self._food_spawned = float(self.field.sum())

    def spawn_tiles(self):
        colours = np.repeat(np.arange(1, self.num_colours + 1), self.tiles_per_colour)
        for cell, colour in zip(self._random_free_cells(colours.size), colours):
            self.tiles[cell] = colour

    # ------------------------------------------------------------------- rules

    def _gen_valid_moves(self):
        """Moves are valid onto in-bounds cells without food (agents and tiles
        don't block); LOAD is valid next to food."""
        rows, cols = self.field.shape
        food = np.zeros((rows + 2, cols + 2), bool)  # padded: index with (r + 1, c + 1)
        food[1:-1, 1:-1] = self.field > 0
        food = food.tolist()
        self._valid_actions = []
        for p in self.players:
            r, c = p.position
            valid = {Action.NONE}
            for action, (dr, dc) in _MOVES.items():
                nr, nc = r + dr, c + dc
                if 0 <= nr < rows and 0 <= nc < cols and not food[nr + 1][nc + 1]:
                    valid.add(action)
            if food[r][c + 1] or food[r + 2][c + 1] or food[r + 1][c] or food[r + 1][c + 2]:
                valid.add(Action.LOAD)
            self._valid_actions.append(valid)

    def _move_players(self, actions):
        """Move players simultaneously. A move fails if another player targets
        the same cell or if the target cell stays occupied. Returns the players
        that actually moved."""
        pos = [p.position for p in self.players]
        dest = []
        for (r, c), a in zip(pos, actions):
            dr, dc = _MOVES.get(a, (0, 0))
            dest.append((r + dr, c + dc))

        counts = Counter(dest)
        dest = [d if counts[d] == 1 else p for d, p in zip(dest, pos)]
        while True:  # cancel moves into cells whose occupant doesn't leave
            staying = {p for d, p in zip(dest, pos) if d == p}
            blocked = [i for i, (d, p) in enumerate(zip(dest, pos)) if d != p and d in staying]
            if not blocked:
                break
            for i in blocked:
                dest[i] = pos[i]

        moved = []
        for player, d, p in zip(self.players, dest, pos):
            if d != p:
                player.position = d
                moved.append(player)
        return moved

    def _step_on_tiles(self, moved):
        for player in moved:
            colour = self.tiles[player.position]
            if not colour:
                continue
            if colour == player.colour:
                player.reward += self.tile_reward
            else:
                player.reward -= self.tile_penalty
            if self.consume_tiles:
                self.tiles[player.position] = 0

    def _load_food(self, loading):
        while loading:
            player = loading.pop()
            frow, fcol = self.adjacent_food_location(*player.position)
            food = self.field[frow, fcol]

            group = [p for p in self.adjacent_players(frow, fcol) if p in loading or p is player]
            loading.difference_update(group)
            group_level = sum(p.level for p in group)

            if group_level < food:
                for p in group:
                    p.reward -= self.penalty
                continue

            for p in group:
                reward = float(p.level * food)
                if self._normalize_reward:
                    reward /= float(group_level * self._food_spawned)
                p.reward += reward
            self.field[frow, fcol] = 0

    # ------------------------------------------------------------ observations

    def _vector_obs(self, idx):
        r0, r1, c0, c1 = self._window(self.players[idx].position)
        obs = self._obs_template.copy()

        food = self.field[r0:r1, c0:c1]
        fy, fx = np.nonzero(food)
        n = 3 * fy.size
        obs[0:n:3] = fy
        obs[1:n:3] = fx
        obs[2:n:3] = food[fy, fx]

        o = self._player_obs_offset
        for j in self._view_order[idx]:
            p = self.players[j]
            pr, pc = p.position
            if r0 <= pr < r1 and c0 <= pc < c1:
                obs[o] = pr - r0
                obs[o + 1] = pc - c0
                if self._observe_agent_levels:
                    obs[o + 2] = p.level
                o += self._player_obs_len

        tiles = self.tiles[r0:r1, c0:c1]
        seen = [0] * (self.num_colours + 1)
        for ty, tx in zip(*np.nonzero(tiles)):
            colour = tiles[ty, tx]
            slot = (colour - 1) * self.tiles_per_colour + seen[colour]
            seen[colour] += 1
            o = self._tile_obs_offset + 2 * slot
            obs[o] = ty
            obs[o + 1] = tx
        return obs

    def _grid_obs(self):
        """Layers: agent levels, food levels, accessibility, then one binary
        layer per tile colour. Padded so every agent's view is a plain slice."""
        s = self.sight
        layers = np.zeros((3 + self.num_colours, self.rows + 2 * s, self.cols + 2 * s), np.float32)
        inner = (slice(s, s + self.rows), slice(s, s + self.cols))

        layers[1][inner] = self.field
        layers[2][inner] = self.field == 0
        for colour in range(1, self.num_colours + 1):
            layers[2 + colour][inner] = self.tiles == colour
        for p in self.players:
            r, c = p.position[0] + s, p.position[1] + s
            layers[0, r, c] = p.level if self._observe_agent_levels else 1
            layers[2, r, c] = 0

        side = 2 * s + 1
        return tuple(layers[:, r:r + side, c:c + side] for r, c in (p.position for p in self.players))

    def _make_gym_obs(self):
        if self._grid_observation:
            return self._grid_obs()
        return tuple(self._vector_obs(i) for i in range(self.n_agents))

    def make_obs(self, player):
        """Structured observation for ``player`` (used by the scripted agents)."""
        r0, r1, c0, c1 = self._window(player.position)
        return self.Observation(
            actions=sorted(self._valid_actions[self.players.index(player)]),
            players=[
                self.PlayerObservation(
                    position=(a.position[0] - r0, a.position[1] - c0),
                    level=a.level,
                    is_self=a is player,
                    history=a.history,
                    reward=a.reward if a is player else None,
                )
                for a in self.players
                if r0 <= a.position[0] < r1 and c0 <= a.position[1] < c1
            ],
            field=self.field[r0:r1, c0:c1].copy(),
            tiles=self.tiles[r0:r1, c0:c1].copy(),
            game_over=self.game_over,
            sight=self.sight,
            current_step=self.current_step,
        )

    # --------------------------------------------------------------- gym API

    def reset(self, seed=None, options=None):
        super().reset(seed=seed, options=options)

        self.field = np.zeros(self.field_size, np.int32)
        self.tiles = np.zeros(self.field_size, np.int8)
        self.spawn_players(self.min_player_level, self.max_player_level)

        if self.max_food_level is not None:
            max_food = self.max_food_level
        else:
            levels = sorted(p.level for p in self.players)
            max_food = np.full(self.max_num_food, sum(levels[:3]))
        self.spawn_food(self.max_num_food, self.min_food_level, max_food)
        self.spawn_tiles()

        self.current_step = 0
        self._game_over = False
        self._gen_valid_moves()
        return self._make_gym_obs(), {"agent_colours": [c.name for c in self.agent_colours]}

    def step(self, actions):
        self.current_step += 1
        for p in self.players:
            p.reward = 0.0

        actions = [
            Action(a) if Action(a) in valid else Action.NONE
            for a, valid in zip(actions, self._valid_actions)
        ]

        moved = self._move_players(actions)
        self._step_on_tiles(moved)
        self._load_food({p for p, a in zip(self.players, actions) if a == Action.LOAD})

        terminated = not self.field.any()
        truncated = self.current_step >= self._max_episode_steps
        self._game_over = terminated or truncated
        self._gen_valid_moves()

        rewards = []
        for p in self.players:
            p.score += p.reward
            rewards.append(p.reward)

        return self._make_gym_obs(), rewards, terminated, truncated, {}

    def render(self, mode=None):
        mode = mode or self.render_mode or "human"
        if self.viewer is None:
            from .rendering import Viewer

            self.viewer = Viewer((self.rows, self.cols))
        return self.viewer.render(self, return_rgb_array=mode == "rgb_array")

    def close(self):
        if self.viewer is not None:
            self.viewer.close()
            self.viewer = None
