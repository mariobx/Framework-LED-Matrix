#!/usr/bin/env python3
"""HPP (Hardy-Pomeau-Pazzis) Lattice Gas Automaton backed by the NumPy engine."""

from __future__ import annotations

import time
from typing import List, Optional

import numpy as np

from framework_led_matrix.core.led_commands import (
    HEIGHT,
    WIDTH,
    clear_graph,
    draw_matrix_on_board,
    log,
    reset_modules,
)
from framework_led_matrix.simulations.engine import (
    HPP_E,
    HPP_EMPTY,
    HPP_N,
    HPP_NS_COLLIDE,
    HPP_S,
    HPP_W,
    HPP_WE_COLLIDE,
    HPPLatticeGasSim,
)

# --- HPP Particle States (Bitmasks) ---
EMPTY = HPP_EMPTY           # 0b0000 (0)
W_PARTICLE = HPP_W          # 0b0001 (1, West-moving)
E_PARTICLE = HPP_E          # 0b0010 (2, East-moving)
S_PARTICLE = HPP_S          # 0b0100 (4, South-moving)
N_PARTICLE = HPP_N          # 0b1000 (8, North-moving)

# --- HPP Collision States ---
WE_COLLIDE = HPP_WE_COLLIDE  # 3 (West + East)
NS_COLLIDE = HPP_NS_COLLIDE  # 12 (North + South)


def draw_hpp_board(board: List[List[int]], which: str) -> None:
    """Converts the 16-state HPP board to a binary (0/1) matrix and draws it."""
    matrix = [[0 for _ in range(WIDTH)] for _ in range(HEIGHT)]
    for r in range(HEIGHT):
        for c in range(WIDTH):
            matrix[r][c] = 1 if board[r][c] != EMPTY else 0
    draw_matrix_on_board(matrix, which)


def hpp_collide(state: int) -> int:
    """Computes the post-collision state for a single HPP cell."""
    if state == NS_COLLIDE:
        return WE_COLLIDE
    if state == WE_COLLIDE:
        return NS_COLLIDE
    return state


def hpp_lga_rule(neighbourhood: np.ndarray, c_coord: tuple, t: int) -> int:
    """Single-cell HPP propagation+collision rule preserved for backwards compatibility."""
    del c_coord, t
    n_post = hpp_collide(int(neighbourhood[0, 1]))
    s_post = hpp_collide(int(neighbourhood[2, 1]))
    e_post = hpp_collide(int(neighbourhood[1, 2]))
    w_post = hpp_collide(int(neighbourhood[1, 0]))

    from_south = s_post & N_PARTICLE
    from_north = n_post & S_PARTICLE
    from_east = e_post & W_PARTICLE
    from_west = w_post & E_PARTICLE
    return from_north | from_south | from_east | from_west


def create_hpp_board_np(
    density: float = 0.5,
    initial_state: Optional[np.ndarray] = None,
    binary_seed: bool = False,
    preserve_bitmasks: bool = False,
    height: int = HEIGHT,
    width: int = WIDTH,
) -> np.ndarray:
    """Creates a random HPP board or prepares a caller-provided ``initial_state``.

    Does not mutate ``initial_state``. When ``initial_state`` contains only
    binary ``{0, 1}`` values and ``preserve_bitmasks`` is ``False`` (or when
    ``binary_seed=True``), every nonzero cell is assigned a random single
    particle direction from ``[W_PARTICLE, E_PARTICLE, S_PARTICLE, N_PARTICLE]``.
    When ``preserve_bitmasks=True`` or values ``> 1`` are present, exact 4-bit
    bitmasks are preserved.
    """
    if initial_state is not None:
        arr = np.asarray(initial_state)
        if arr.ndim != 2:
            raise ValueError(f"initial_state must be 2D, got shape {arr.shape}")
        h, w = arr.shape
    else:
        h, w = height, width
        log(f"HPP: Creating new NumPy board ({h}x{w}) with particle density {density}")

    sim = HPPLatticeGasSim(
        height=h,
        width=w,
        density=density,
        initial_state=initial_state,
        binary_seed=binary_seed,
        preserve_bitmasks=preserve_bitmasks,
    )
    board = sim.grid.astype(int)
    if initial_state is None:
        log(f"HPP: Seeded board with {sim.particle_count()} random particles.")
    return board


def run_hpp_simulation(
    initial_state: Optional[np.ndarray] = None,
    density: float = 0.5,
    timesteps: int = 500,
    delay_sec: float = 0.1,
    which: str = "both",
) -> None:
    """Runs the HPP Lattice Gas Automaton simulation tick-by-tick on the LED matrix."""
    log(f"HPP: Starting simulation. density={density}, steps={timesteps}")
    initial_board = create_hpp_board_np(density=density, initial_state=initial_state)
    h, w = initial_board.shape
    sim = HPPLatticeGasSim(
        height=h,
        width=w,
        density=density,
        initial_state=initial_board,
        preserve_bitmasks=True,
        stable_max=20,
    )

    try:
        total_frames = max(0, int(timesteps))
        for i in range(total_frames):
            current_board_np = sim.grid if i == 0 else sim.step()
            draw_hpp_board(current_board_np.tolist(), which)
            time.sleep(delay_sec)

            if i % 20 == 0 or i == total_frames - 1:
                log(f"HPP: Step {i}/{timesteps}.")

            if sim.halted:
                log("HPP: State stable for 20 steps. Halting.")
                time.sleep(2)
                break
    except KeyboardInterrupt:
        log("HPP: KeyboardInterrupt received, stopping.")
    finally:
        log("HPP: simulation finished.")
        clear_graph()
        log("HPP: cleared display.")


def run_test_hpp() -> None:
    """Test function to run a sample HPP collision simulation."""
    matrix = [[0 for _ in range(WIDTH)] for _ in range(HEIGHT)]
    matrix[HEIGHT // 2][WIDTH // 2] = N_PARTICLE | S_PARTICLE
    matrix[HEIGHT // 2][(WIDTH // 2) - 1] = E_PARTICLE | W_PARTICLE
    board = create_hpp_board_np(initial_state=np.array(matrix))
    try:
        run_hpp_simulation(
            initial_state=board,
            density=0.3,
            timesteps=200,
            delay_sec=0.05,
            which="both",
        )
    finally:
        reset_modules()


if __name__ == "__main__":
    run_test_hpp()
