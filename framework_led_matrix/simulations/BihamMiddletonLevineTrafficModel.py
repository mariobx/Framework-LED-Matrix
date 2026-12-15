"""Biham-Middleton-Levine (BML) Traffic Model backed by the NumPy simulation engine."""

from __future__ import annotations

import time
from typing import List

import numpy as np

from framework_led_matrix.core.led_commands import (
    HEIGHT,
    WIDTH,
    clear_graph,
    draw_greyscale_on_board,
    log,
)
from framework_led_matrix.simulations.engine import (
    BML_BLUE_DOWN,
    BML_EMPTY,
    BML_RED_RIGHT,
    BMLTrafficSim,
)


def draw_bml_board(board: List[List[int]], which: str) -> None:
    """Converts the 3-state BML board (0, 1, 2) to greyscale (0, 255, 128) and draws it."""
    greyscale_matrix = [[0 for _ in range(WIDTH)] for _ in range(HEIGHT)]
    for r in range(HEIGHT):
        for c in range(WIDTH):
            state = board[r][c]
            if state == BML_RED_RIGHT:
                greyscale_matrix[r][c] = 255  # Bright
            elif state == BML_BLUE_DOWN:
                greyscale_matrix[r][c] = 128  # Grey
    draw_greyscale_on_board(greyscale_matrix, which)


def bml_rule(neighbourhood: np.ndarray, c_coord: tuple, t: int) -> int:
    """Single-cell BML rule preserved for backwards compatibility.

    Args:
        neighbourhood: 2D ``(3, 3)`` Moore neighborhood array.
        c_coord: ``(row, col)`` coordinate (unused).
        t: Current timestep (``t=0`` returns center; odd=Red East, even=Blue South).
    """
    del c_coord
    north = int(neighbourhood[0, 1])
    west = int(neighbourhood[1, 0])
    center = int(neighbourhood[1, 1])
    east = int(neighbourhood[1, 2])
    south = int(neighbourhood[2, 1])

    if t == 0:
        return center

    if t % 2 == 1:
        if center == BML_RED_RIGHT:
            return BML_EMPTY if east == BML_EMPTY else BML_RED_RIGHT
        if center == BML_EMPTY:
            return BML_RED_RIGHT if west == BML_RED_RIGHT else BML_EMPTY
        return BML_BLUE_DOWN

    if center == BML_BLUE_DOWN:
        return BML_EMPTY if south == BML_EMPTY else BML_BLUE_DOWN
    if center == BML_EMPTY:
        return BML_BLUE_DOWN if north == BML_BLUE_DOWN else BML_EMPTY
    return BML_RED_RIGHT


def create_bml_board_np(
    density: float = 0.35,
    height: int = HEIGHT,
    width: int = WIDTH,
) -> np.ndarray:
    """Creates a random BML traffic board as a 2D NumPy integer array."""
    log(f"BML: Creating new NumPy board ({height}x{width}) with density {density}")
    sim = BMLTrafficSim(height=height, width=width, density=density)
    board = sim.grid.astype(int)
    num_red = int(np.sum(board == BML_RED_RIGHT))
    num_blue = int(np.sum(board == BML_BLUE_DOWN))
    log(f"BML: Seeded board with {num_red} red and {num_blue} blue cars.")
    return board


def show_bml_local_animation(
    density: float = 0.35,
    steps: int = 500,
) -> None:
    """Runs the BML simulation and displays it locally in a Matplotlib window."""
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation
    from matplotlib.colors import ListedColormap

    log(f"BML (Local): Starting local animation. density={density}, steps={steps}")
    sim = BMLTrafficSim(height=HEIGHT, width=WIDTH, density=density)

    total_frames = max(1, int(steps))
    all_half_steps = np.empty((total_frames, HEIGHT, WIDTH), dtype=np.uint8)
    all_half_steps[0] = sim.grid
    for i in range(1, total_frames):
        all_half_steps[i] = sim.step()

    log(
        f"BML (Local): Evolution complete. Shape: {all_half_steps.shape}. "
        "Starting animation."
    )

    bml_cmap = ListedColormap(["black", "red", "blue"])
    fig, ax = plt.subplots()
    ax.set_title(f"BML Traffic (Density: {density})")
    img = ax.imshow(all_half_steps[0], cmap=bml_cmap, vmin=0, vmax=2, interpolation="nearest")

    def _update(frame_idx: int):
        img.set_data(all_half_steps[frame_idx])
        return (img,)

    _anim = FuncAnimation(fig, _update, frames=total_frames, interval=50, blit=True)
    plt.show()
    del _anim
    log("BML (Local): Animation window closed.")


def run_bml(
    density: float = 0.35,
    steps: int = 500,
    delay_sec: float = 0.1,
    which: str = "both",
) -> None:
    """Runs the BML Traffic Model simulation tick-by-tick on the LED matrix."""
    log(f"BML: Starting simulation. density={density}, steps={steps}")
    sim = BMLTrafficSim(height=HEIGHT, width=WIDTH, density=density, gridlock_max=20)

    try:
        total_frames = max(0, int(steps))
        for i in range(total_frames):
            current_board_np = sim.grid if i == 0 else sim.step()
            draw_bml_board(current_board_np.tolist(), which)
            time.sleep(delay_sec)

            if i == 0:
                turn_name = "Initial State"
            else:
                turn_name = "Red (Right)" if (i % 2 == 1) else "Blue (Down)"

            if i % 20 == 0 or i == total_frames - 1:
                log(f"BML: Step {i}/{steps} ({turn_name}).")

            if sim.halted:
                log("BML: GRIDLOCK. State stable for 10 full cycles. Halting.")
                time.sleep(2)
                break
    except KeyboardInterrupt:
        log("BML: KeyboardInterrupt received, stopping.")
    finally:
        log("BML: simulation finished.")
        clear_graph()
        log("BML: cleared display.")


if __name__ == "__main__":
    try:
        show_bml_local_animation(density=0.6, steps=5000)
    finally:
        clear_graph()
