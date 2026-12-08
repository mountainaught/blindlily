"""Registers the Forest Temple environments with gymnasium.

Always two agents: agent 0 red, agent 1 blue. IDs look like
``ForestTemple[-2s]-{size}x{size}-{food}f[-coop]-v0``, e.g. ``ForestTemple-10x10-2f-v0``.
``-2s`` means partial observability (sight 2). Any constructor argument can be
overridden through ``gym.make``, e.g.
``gym.make("ForestTemple-10x10-2f-v0", tiles_per_colour=2)``.
"""

from itertools import product

from gymnasium import register

from .temple import Action, CellEntity, Colour, ForestTempleEnv  # noqa: F401

_ENTRY_POINT = f"{__name__}.temple:ForestTempleEnv"

SIZES = range(5, 20)
FOODS = range(1, 10)
COOP = (True, False)


def _kwargs(size, foods, coop, sight, grid_observation):
    return {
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
    }


for _s, _f, _coop, _partial in product(SIZES, FOODS, COOP, (True, False)):
    register(
        id=f"ForestTemple{'-2s' if _partial else ''}-{_s}x{_s}-{_f}f{'-coop' if _coop else ''}-v0",
        entry_point=_ENTRY_POINT,
        kwargs=_kwargs(_s, _f, _coop, 2 if _partial else _s, False),
    )


def register_grid_envs():
    """Register grid-observation variants:
    ``ForestTemple-grid[-{sight}s]-{size}x{size}-{food}f[-coop]-v0``."""
    for s, f, coop in product(SIZES, FOODS, COOP):
        for sight in range(1, s + 1):
            register(
                id=f"ForestTemple-grid{'' if sight == s else f'-{sight}s'}-{s}x{s}-{f}f"
                   f"{'-coop' if coop else ''}-v0",
                entry_point=_ENTRY_POINT,
                kwargs=_kwargs(s, f, coop, sight, True),
            )
