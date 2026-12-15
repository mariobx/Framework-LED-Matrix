"""Inner-Totalistic (Wolfram NKS k=2 Moore) cellular automaton helpers and runner."""

from __future__ import annotations

import numpy as np

from framework_led_matrix.core.led_commands import HEIGHT, WIDTH, log
from framework_led_matrix.simulations.engine import InnerTotalisticSim


def create_simple_state(
    k: int = 2,
    val: int = 1,
    height: int = HEIGHT,
    width: int = WIDTH,
) -> np.ndarray:
    """Creates a 2D ``(height, width)`` array of zeros with a single ``val`` at the center."""
    del k  # Kept for backwards-compatible signature
    log(f"Inner-Totalistic Helpers: Creating simple center-seed state (val={val})")
    board = np.zeros((height, width), dtype=int)
    board[height // 2, width // 2] = val
    return board


def run_totalistic_ca(
    initial_state: np.ndarray,
    timesteps: int,
    rule_number: int,
) -> np.ndarray:
    """Runs a k=2 (binary) Moore 9-cell totalistic CA using the vectorized NumPy engine.

    The transition depends on the sum of the 8 Moore neighbors plus the center
    cell (0..9), indexed into the bit representation of ``rule_number`` (matching
    ``cellpylib.totalistic_rule(n, k=2, rule=rule_number)`` bit-for-bit).

    Returns:
        3D NumPy array of shape ``(timesteps, H, W)`` and dtype ``int``.
    """
    log(f"Totalistic CA (k=2): Running (rule={rule_number}) for {timesteps} steps.")
    arr = np.asarray(initial_state, dtype=int)
    if arr.ndim != 2:
        raise ValueError(f"initial_state must be 2D, got shape {arr.shape}")
    height, width = arr.shape
    if timesteps <= 0:
        return np.empty((0, height, width), dtype=int)

    sim = InnerTotalisticSim(
        height=height,
        width=width,
        rule_number=rule_number,
        initial_state=arr,
    )
    all_generations = np.empty((timesteps, height, width), dtype=int)
    all_generations[0] = sim.grid
    for t in range(1, timesteps):
        all_generations[t] = sim.step()
    return all_generations


if __name__ == "__main__":
    log("--- Testing Totalistic CA ---")
    init_state = create_simple_state(k=2, val=1)
    history = run_totalistic_ca(init_state, timesteps=50, rule_number=777)
    log(f"History shape: {history.shape}")
    log("Test complete.")
