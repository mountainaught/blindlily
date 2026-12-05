"""Registers the Forest Temple environments with gymnasium.

IDs look like ``ForestTemple[-2s]-{size}x{size}-{players}p-{food}f-{colours}c[-coop]-v0``,
e.g. ``ForestTemple-10x10-3p-3f-2c-v0``. ``-2s`` means partial observability
(sight 2). Any constructor argument can be overridden through ``gym.make``,
e.g. ``gym.make("ForestTemple-10x10-3p-3f-2c-v0", tiles_per_colour=2)``.
"""

from itertools import product

from gymnasium.envs.registration import EnvSpec, registry

from .foraging import Action, CellEntity, Colour, ForestTempleEnv  # noqa: F401

_ENTRY_POINT = f"{__name__}.foraging:ForestTempleEnv"

SIZES = range(5, 20)
PLAYERS = range(2, 10)
FOODS = range(1, 10)
COLOURS = range(1, 5)
COOP = (True, False)


def _register(env_id, kwargs):
    # Equivalent to gymnasium.register, minus its per-call scan of the whole
    # registry (quadratic: ~20s for the ~17k ids below). Our ids are unique.
    registry[env_id] = EnvSpec(id=env_id, entry_point=_ENTRY_POINT, kwargs=kwargs)


def _kwargs(size, players, foods, colours, coop, sight, grid_observation):
    return {
        "players": players,
        "min_player_level": 1,
        "max_player_level": 2,
        "field_size": (size, size),
        "min_food_level": 1,
        "max_food_level": None,
        "max_num_food": foods,
        "sight": sight,
        "max_episode_steps": 50,
        "force_coop": coop,
        "grid_observation": grid_observation,
        "num_colours": colours,
    }


for _s, _p, _f, _c, _coop, _partial in product(SIZES, PLAYERS, FOODS, COLOURS, COOP, (True, False)):
    _register(
        f"ForestTemple{'-2s' if _partial else ''}-{_s}x{_s}-{_p}p-{_f}f-{_c}c{'-coop' if _coop else ''}-v0",
        _kwargs(_s, _p, _f, _c, _coop, 2 if _partial else _s, False),
    )


def register_grid_envs():
    """Register grid-observation variants:
    ``ForestTemple-grid[-{sight}s]-{size}x{size}-{players}p-{food}f-{colours}c[-coop]-v0``."""
    for s, p, f, c, coop in product(SIZES, PLAYERS, FOODS, COLOURS, COOP):
        for sight in range(1, s + 1):
            _register(
                f"ForestTemple-grid{'' if sight == s else f'-{sight}s'}-{s}x{s}-{p}p-{f}f-{c}c"
                f"{'-coop' if coop else ''}-v0",
                _kwargs(s, p, f, c, coop, sight, True),
            )
