"""Outer-Totalistic (B/S) cellular automata rules, GoF patterns, and runner."""

from __future__ import annotations

from typing import Sequence

import numpy as np

from framework_led_matrix.core.led_commands import (
    HEIGHT,
    WIDTH,
    coordinates_to_matrix,
    log,
)
from framework_led_matrix.simulations.engine import OuterTotalisticSim

STARTING_STATES_GOF = {
    "blinker": coordinates_to_matrix([[17, 3], [17, 4], [17, 5]]),
    "toad": coordinates_to_matrix(
        [[17, 3], [17, 4], [17, 5], [18, 2], [18, 3], [18, 4]]
    ),
    "pentadecathlon": coordinates_to_matrix(
        [
            [12, 4],
            [13, 4],
            [14, 2],
            [14, 4],
            [14, 6],
            [15, 4],
            [16, 4],
            [17, 4],
            [18, 4],
            [19, 2],
            [19, 4],
            [19, 6],
            [20, 4],
            [21, 4],
        ]
    ),
    "glider": coordinates_to_matrix([[1, 2], [2, 3], [3, 1], [3, 2], [3, 3]]),
    "lwss": coordinates_to_matrix(
        [
            [17, 3],
            [17, 5],
            [18, 2],
            [19, 2],
            [19, 5],
            [20, 2],
            [20, 3],
            [20, 4],
            [20, 5],
        ]
    ),
    "r_pentomino": coordinates_to_matrix(
        [[17, 4], [17, 5], [18, 3], [18, 4], [19, 4]]
    ),
    "diehard": coordinates_to_matrix(
        [[17, 7], [18, 1], [18, 2], [19, 2], [19, 5], [19, 6], [19, 7]]
    ),
    "acorn": coordinates_to_matrix(
        [[17, 2], [18, 4], [19, 1], [19, 2], [19, 5], [19, 6], [19, 7]]
    ),
    "block": coordinates_to_matrix([[17, 3], [17, 4], [18, 3], [18, 4]]),
    "beehive": coordinates_to_matrix(
        [[17, 3], [17, 4], [18, 2], [18, 5], [19, 3], [19, 4]]
    ),
    "rabbit": coordinates_to_matrix(
        [[17, 3], [17, 4], [18, 2], [18, 5], [19, 5], [20, 5]]
    ),
}

game_of_life_rules = {
    "Original": {"B": [3], "S": [2, 3]},
    "HighLife": {"B": [3, 6], "S": [2, 3]},
    "Day & Night": {"B": [3, 6, 7, 8], "S": [3, 4, 6, 7, 8]},
    "Seeds": {"B": [2], "S": []},
}

NAMED_RULES = {
    "Life": ([3], [2, 3]),
    "HighLife": ([3, 6], [2, 3]),
    "Day & Night": ([3, 6, 7, 8], [3, 4, 6, 7, 8]),
    "Seeds": ([2], []),
    "Maze": ([3], [1, 2, 3, 4, 5]),
}


def run_outer_totalistic_ca(
    initial_state: np.ndarray,
    timesteps: int,
    b_rule: Sequence[int],
    s_rule: Sequence[int],
) -> np.ndarray:
    """Runs a binary Outer-Totalistic (B/S) CA using the vectorized NumPy engine.

    Args:
        initial_state: 2D ``(H, W)`` array to start with.
        timesteps: Number of frames to return (matching ``cellpylib.evolve2d``
            semantics: index ``0`` is ``initial_state``, followed by
            ``timesteps - 1`` evolved generations).
        b_rule: Neighbor counts for birth (e.g. ``[3]``).
        s_rule: Neighbor counts for survival (e.g. ``[2, 3]``).

    Returns:
        3D NumPy array of shape ``(timesteps, H, W)`` and dtype ``int``.
    """
    log(f"Outer-Totalistic CA: Running B{list(b_rule)}/S{list(s_rule)} for {timesteps} steps.")
    arr = np.asarray(initial_state, dtype=int)
    if arr.ndim != 2:
        raise ValueError(f"initial_state must be 2D, got shape {arr.shape}")
    height, width = arr.shape
    if timesteps <= 0:
        return np.empty((0, height, width), dtype=int)

    sim = OuterTotalisticSim(
        height=height,
        width=width,
        b_rule=b_rule,
        s_rule=s_rule,
        initial_state=arr,
    )
    all_generations = np.empty((timesteps, height, width), dtype=int)
    all_generations[0] = sim.grid
    for t in range(1, timesteps):
        all_generations[t] = sim.step()
    return all_generations
