"""High-level simulation runtime loops and hardware display orchestration.

Connects the grid-size-agnostic NumPy simulation engines in
``framework_led_matrix.simulations.engine`` to any ``DisplaySurface``
(``LedMatrixSurface``, ``KeyboardSurface``, or ``UnifiedDeckSurface``) while
preserving backwards compatibility for all legacy LED Matrix functions.
"""

from __future__ import annotations

import pathlib
import random
import time
from typing import Any, Optional, Sequence

import numpy as np

from framework_led_matrix.core.led_commands import (
    COMMANDS,
    HEIGHT,
    WIDTH,
    clear_graph,
    coordinates_to_matrix,
    draw_greyscale_on_board,
    draw_matrix_on_board,
    log,
    reset_modules,
    send_command,
    set_led,
    start_animation,
    stop_animation,
)
from framework_led_matrix.core.math_engine import MATH_OPERATIONS, pick_largest_graph
from framework_led_matrix.core.surfaces import (
    DisplaySurface,
    LedMatrixSurface,
    UnifiedDeckSurface,
    create_surface,
)
from framework_led_matrix.simulations.engine import (
    BaseSimulation,
    BMLTrafficSim,
    BriansBrainSim,
    Elementary1DSim,
    FrameStyle,
    GenerationsSim,
    GOF_PATTERNS_RELATIVE,
    HPPLatticeGasSim,
    InnerTotalisticSim,
    OuterTotalisticSim,
    place_pattern_centered,
)
from framework_led_matrix.simulations.outer_totalistic import (
    STARTING_STATES_GOF,
    game_of_life_rules,
)
from framework_led_matrix.utils.text_rendering import draw_text_vertical

# Tracks whether the most recent run_simulation_loop() broke due to KeyboardInterrupt
# so outer orchestrators (e.g. background_runner, multi-graph loops) can exit cleanly.
_last_run_interrupted: bool = False


def _consume_interrupt() -> bool:
    """Return True and clear the flag if the last loop exited via KeyboardInterrupt."""
    global _last_run_interrupted
    was_interrupted = _last_run_interrupted
    _last_run_interrupted = False
    return was_interrupted


def _resolve_surface_and_style(
    *,
    target: str = "ledmatrix",
    which: str = "both",
    style: FrameStyle | None = None,
    bg_source: str = "solid",
    bg_file: str | pathlib.Path | None = None,
    surface: DisplaySurface | None = None,
    greyscale: bool = False,
) -> tuple[DisplaySurface, FrameStyle, bool]:
    """Resolve display surface, FrameStyle, and lifecycle ownership."""
    st = style if style is not None else FrameStyle()
    if surface is not None:
        manage = not bool(getattr(surface, "is_open", False))
        return surface, st, manage

    effective_bg_source = bg_source
    if bg_file is not None and effective_bg_source == "solid":
        effective_bg_source = "file"

    created = create_surface(
        target=target,
        which=which,
        greyscale=greyscale,
        bg_source=effective_bg_source,
        bg_file=bg_file,
        bg_color=st.bg_color,
        bg_brightness=st.bg_brightness,
        fg_brightness=st.fg_brightness,
    )
    return created, st, True


def _fit_binary_state(
    arr: np.ndarray,
    target_h: int,
    target_w: int,
) -> np.ndarray:
    """Adapt a 2D binary array to ``(target_h, target_w)`` without losing curves."""
    data = np.asarray(arr)
    if data.ndim != 2:
        raise ValueError(f"initial_state must be 2D, got shape {data.shape}")
    src_h, src_w = data.shape
    if src_h == target_h and src_w == target_w:
        return (data != 0).astype(np.uint8)

    out = np.zeros((target_h, target_w), dtype=np.uint8)
    if src_h <= target_h and src_w <= target_w:
        top = (target_h - src_h) // 2
        left = (target_w - src_w) // 2
        out[top : top + src_h, left : left + src_w] = (data != 0).astype(np.uint8)
        return out

    nz_rows, nz_cols = np.nonzero(data)
    if len(nz_rows) > 0:
        dst_rows = (nz_rows * target_h) // src_h
        dst_cols = (nz_cols * target_w) // src_w
        out[dst_rows, dst_cols] = 1
    return out


def _fit_bitmask_state(
    arr: np.ndarray,
    target_h: int,
    target_w: int,
) -> np.ndarray:
    """Center-pad or center-crop a 2D bitmask array to ``(target_h, target_w)``."""
    data = np.asarray(arr)
    if data.ndim != 2:
        raise ValueError(f"initial_state must be 2D, got shape {data.shape}")
    src_h, src_w = data.shape
    if src_h == target_h and src_w == target_w:
        return data.copy()

    out = np.zeros((target_h, target_w), dtype=data.dtype)
    copy_h = min(src_h, target_h)
    copy_w = min(src_w, target_w)
    src_top = (src_h - copy_h) // 2
    src_left = (src_w - copy_w) // 2
    dst_top = (target_h - copy_h) // 2
    dst_left = (target_w - copy_w) // 2
    out[dst_top : dst_top + copy_h, dst_left : dst_left + copy_w] = data[
        src_top : src_top + copy_h, src_left : src_left + copy_w
    ]
    return out


def _start_animation_for_which(which: str) -> None:
    if which == "both":
        start_animation()
    else:
        send_command(COMMANDS["animate"], [1], which=which)


def _stop_animation_for_which(which: str) -> None:
    if which == "both":
        stop_animation()
    else:
        send_command(COMMANDS["animate"], [0], which=which)


def _clear_matrix_for_which(which: str) -> None:
    if which == "both":
        clear_graph()
    else:
        draw_matrix_on_board([[0] * WIDTH for _ in range(HEIGHT)], which=which)


# ---------------------------------------------------------------------------
# Generic Tick-Loop Runner
# ---------------------------------------------------------------------------


def run_simulation_loop(
    sim: BaseSimulation,
    surface: DisplaySurface,
    *,
    timesteps: int = 200,
    delay_sec: float = 0.08,
    style: FrameStyle | None = None,
    manage_surface: bool = True,
) -> dict[str, Any]:
    """Run a tick-based simulation against any ``DisplaySurface``.

    Opens ``surface`` via ``with surface:`` when ``manage_surface=True`` and the
    surface is not already open, renders frame 0, then steps up to ``timesteps``
    generations. Breaks cleanly on ``sim.halted`` or ``KeyboardInterrupt`` and
    always restores/resets only the owned surface on exit.
    """
    global _last_run_interrupted
    _last_run_interrupted = False

    st = style if style is not None else FrameStyle()
    total_steps = max(0, int(timesteps))
    sleep_dt = max(0.0, float(delay_sec))
    should_manage = bool(manage_surface) and not bool(getattr(surface, "is_open", False))
    steps_run = 0

    def _execute() -> None:
        nonlocal steps_run
        surface.render(sim.render(style=st))
        if sim.halted:
            log(f"Simulation already halted before stepping (reason={sim.halt_reason}).")
            return
        for _ in range(total_steps):
            if sleep_dt > 0.0:
                time.sleep(sleep_dt)
            sim.step()
            steps_run += 1
            surface.render(sim.render(style=st))
            if sim.halted:
                log(
                    f"Simulation halted at step {steps_run} "
                    f"(reason={sim.halt_reason})."
                )
                break

    try:
        if should_manage:
            with surface:
                _execute()
        else:
            _execute()
    except KeyboardInterrupt:
        _last_run_interrupted = True
        log("Simulation stopped by user (KeyboardInterrupt).")

    return {
        "steps_run": steps_run,
        "halted": sim.halted,
        "halt_reason": sim.halt_reason,
        "target": surface.name,
    }


# ---------------------------------------------------------------------------
# Multi-Target Cellular Automata & Particle Runners
# ---------------------------------------------------------------------------


def run_outer_totalistic_simulation(
    initial_state: Optional[Sequence[Sequence[int]] | np.ndarray] = None,
    b_rule: Optional[Sequence[int]] = None,
    s_rule: Optional[Sequence[int]] = None,
    timesteps: int = 100,
    delay_sec: float = 0.1,
    oscilation_max_steps: int = 20,
    still_board_max_steps: int = 10,
    empty_board_max_steps: int = 5,
    which: str = "both",
    target: str = "ledmatrix",
    style: FrameStyle | None = None,
    bg_source: str = "solid",
    bg_file: str | pathlib.Path | None = None,
    surface: DisplaySurface | None = None,
    pattern_name: str | None = None,
    greyscale: bool = False,
) -> dict[str, Any]:
    """Run an Outer-Totalistic (B/S) CA on LED Matrix, Keyboard, or Unified Deck."""
    resolved_b = [3] if b_rule is None else list(b_rule)
    resolved_s = [2, 3] if s_rule is None else list(s_rule)

    surf, st, manage = _resolve_surface_and_style(
        target=target,
        which=which,
        style=style,
        bg_source=bg_source,
        bg_file=bg_file,
        surface=surface,
        greyscale=greyscale,
    )

    init_grid: np.ndarray | None
    if initial_state is not None:
        init_grid = _fit_binary_state(np.asarray(initial_state), surf.height, surf.width)
    elif pattern_name is not None:
        if pattern_name not in GOF_PATTERNS_RELATIVE:
            raise ValueError(
                f"Unknown Game of Life pattern {pattern_name!r}. "
                f"Available: {sorted(GOF_PATTERNS_RELATIVE)}"
            )
        init_grid = place_pattern_centered(
            GOF_PATTERNS_RELATIVE[pattern_name], surf.height, surf.width
        )
    else:
        init_grid = None

    log(
        f"Running Outer-Totalistic CA: B{resolved_b}/S{resolved_s} "
        f"on target={surf.name} ({surf.height}x{surf.width}) for {timesteps} steps."
    )
    sim = OuterTotalisticSim(
        height=surf.height,
        width=surf.width,
        b_rule=resolved_b,
        s_rule=resolved_s,
        initial_state=init_grid,
        oscil_max=oscilation_max_steps,
        still_max=still_board_max_steps,
        empty_max=empty_board_max_steps,
        trail_decay=st.trail_decay,
    )
    return run_simulation_loop(
        sim,
        surf,
        timesteps=timesteps,
        delay_sec=delay_sec,
        style=st,
        manage_surface=manage,
    )


def game_of_life_totalistic_sim(
    initial_board: Optional[Sequence[Sequence[int]] | np.ndarray] = None,
    generations: int = 200,
    delay_sec: float = 0.1,
    which: str = "both",
    target: str = "ledmatrix",
    style: FrameStyle | None = None,
    bg_source: str = "solid",
    bg_file: str | pathlib.Path | None = None,
    surface: DisplaySurface | None = None,
    pattern_name: str | None = None,
    greyscale: bool = False,
) -> dict[str, Any]:
    """Run Conway's Game of Life (B3/S23) on any display surface."""
    b_rule = game_of_life_rules["Original"]["B"]
    s_rule = game_of_life_rules["Original"]["S"]
    return run_outer_totalistic_simulation(
        initial_state=initial_board,
        b_rule=b_rule,
        s_rule=s_rule,
        timesteps=generations,
        delay_sec=delay_sec,
        which=which,
        target=target,
        style=style,
        bg_source=bg_source,
        bg_file=bg_file,
        surface=surface,
        pattern_name=pattern_name,
        greyscale=greyscale,
    )


def run_inner_totalistic_simulation(
    initial_state: Optional[Sequence[Sequence[int]] | np.ndarray] = None,
    rule_number: int = 777,
    timesteps: int = 200,
    delay_sec: float = 0.1,
    which: str = "both",
    target: str = "ledmatrix",
    style: FrameStyle | None = None,
    bg_source: str = "solid",
    bg_file: str | pathlib.Path | None = None,
    surface: DisplaySurface | None = None,
    greyscale: bool = False,
) -> dict[str, Any]:
    """Run an Inner-Totalistic (Wolfram NKS k=2 Moore) CA on any display surface."""
    surf, st, manage = _resolve_surface_and_style(
        target=target,
        which=which,
        style=style,
        bg_source=bg_source,
        bg_file=bg_file,
        surface=surface,
        greyscale=greyscale,
    )

    init_grid: np.ndarray | None = None
    if initial_state is not None:
        init_grid = _fit_binary_state(np.asarray(initial_state), surf.height, surf.width)

    log(
        f"Running Inner-Totalistic CA: rule={rule_number} "
        f"on target={surf.name} ({surf.height}x{surf.width}) for {timesteps} steps."
    )
    sim = InnerTotalisticSim(
        height=surf.height,
        width=surf.width,
        rule_number=rule_number,
        initial_state=init_grid,
        trail_decay=st.trail_decay,
    )
    return run_simulation_loop(
        sim,
        surf,
        timesteps=timesteps,
        delay_sec=delay_sec,
        style=st,
        manage_surface=manage,
    )


def run_bml_simulation(
    density: float = 0.35,
    timesteps: int = 500,
    delay_sec: float = 0.05,
    which: str = "both",
    target: str = "ledmatrix",
    style: FrameStyle | None = None,
    bg_source: str = "solid",
    bg_file: str | pathlib.Path | None = None,
    surface: DisplaySurface | None = None,
    greyscale: bool = True,
) -> dict[str, Any]:
    """Run Biham-Middleton-Levine traffic simulation on any display surface.

    Defaults to ``greyscale=True`` on ``ledmatrix``/``deck`` so monochrome matrices
    distinguish Red (255) and Blue (128) cars, while RGB keyboards show real Red/Blue cars.
    """
    surf, st, manage = _resolve_surface_and_style(
        target=target,
        which=which,
        style=style,
        bg_source=bg_source,
        bg_file=bg_file,
        surface=surface,
        greyscale=greyscale,
    )

    log(
        f"Running BML Traffic: density={density:.2f} "
        f"on target={surf.name} ({surf.height}x{surf.width}) for {timesteps} steps."
    )
    sim = BMLTrafficSim(
        height=surf.height,
        width=surf.width,
        density=density,
    )

    # Temporarily enable greyscale if caller injected a LedMatrixSurface / UnifiedDeckSurface
    prev_greyscale: bool | None = None
    if isinstance(surf, LedMatrixSurface):
        prev_greyscale = surf.greyscale
        surf.greyscale = bool(greyscale)
    elif isinstance(surf, UnifiedDeckSurface):
        prev_greyscale = surf.greyscale_matrix
        surf.greyscale_matrix = bool(greyscale)

    try:
        return run_simulation_loop(
            sim,
            surf,
            timesteps=timesteps,
            delay_sec=delay_sec,
            style=st,
            manage_surface=manage,
        )
    finally:
        if prev_greyscale is not None:
            if isinstance(surf, LedMatrixSurface):
                surf.greyscale = prev_greyscale
            elif isinstance(surf, UnifiedDeckSurface):
                surf.greyscale_matrix = prev_greyscale


def run_hpp_simulation_surface(
    initial_state: Optional[Sequence[Sequence[int]] | np.ndarray] = None,
    density: float = 0.5,
    timesteps: int = 500,
    delay_sec: float = 0.05,
    which: str = "both",
    target: str = "ledmatrix",
    style: FrameStyle | None = None,
    bg_source: str = "solid",
    bg_file: str | pathlib.Path | None = None,
    surface: DisplaySurface | None = None,
    binary_seed: bool = False,
    preserve_bitmasks: bool = False,
    greyscale: bool = False,
) -> dict[str, Any]:
    """Run HPP Lattice Gas simulation on any display surface."""
    surf, st, manage = _resolve_surface_and_style(
        target=target,
        which=which,
        style=style,
        bg_source=bg_source,
        bg_file=bg_file,
        surface=surface,
        greyscale=greyscale,
    )

    init_grid: np.ndarray | None = None
    if initial_state is not None:
        arr = np.asarray(initial_state)
        if arr.shape == (surf.height, surf.width):
            init_grid = arr
        elif preserve_bitmasks or (not binary_seed and bool(np.any(arr > 1))):
            init_grid = _fit_bitmask_state(arr, surf.height, surf.width)
        else:
            init_grid = _fit_binary_state(arr, surf.height, surf.width)

    log(
        f"Running HPP Lattice Gas: density={density:.2f} "
        f"on target={surf.name} ({surf.height}x{surf.width}) for {timesteps} steps."
    )
    sim = HPPLatticeGasSim(
        height=surf.height,
        width=surf.width,
        density=density,
        initial_state=init_grid,
        binary_seed=binary_seed,
        preserve_bitmasks=preserve_bitmasks,
    )
    return run_simulation_loop(
        sim,
        surf,
        timesteps=timesteps,
        delay_sec=delay_sec,
        style=st,
        manage_surface=manage,
    )


def run_hpp_with_math(
    density: float = 0.3,
    timesteps: int = 500,
    delay_sec: float = 0.1,
    graphs_count: int = 5,
    which: str = "both",
    target: str = "ledmatrix",
    style: FrameStyle | None = None,
    bg_source: str = "solid",
    bg_file: str | pathlib.Path | None = None,
    surface: DisplaySurface | None = None,
    greyscale: bool = False,
) -> list[dict[str, Any]]:
    """Seed HPP Lattice Gas with math function graphs using ``binary_seed=True``."""
    surf, st, manage = _resolve_surface_and_style(
        target=target,
        which=which,
        style=style,
        bg_source=bg_source,
        bg_file=bg_file,
        surface=surface,
        greyscale=greyscale,
    )

    count = min(max(0, int(graphs_count)), len(MATH_OPERATIONS))
    log(
        f"HPP-Math: Running {count} math-seeded HPP simulation(s) "
        f"on target={surf.name} ({surf.height}x{surf.width})."
    )
    results: list[dict[str, Any]] = []
    if count == 0:
        return results

    preview_sec = min(3.0, max(0.0, float(delay_sec) * 30.0)) if delay_sec > 0 else 0.0

    def _run_all() -> None:
        for func in random.sample(MATH_OPERATIONS, count):
            graph = pick_largest_graph(func)
            graph_np = _fit_binary_state(np.asarray(graph), surf.height, surf.width)
            sim = HPPLatticeGasSim(
                height=surf.height,
                width=surf.width,
                density=density,
                initial_state=graph_np,
                binary_seed=True,
            )
            if preview_sec > 0.0:
                surf.render(sim.render(style=st))
                time.sleep(preview_sec)
            res = run_simulation_loop(
                sim,
                surf,
                timesteps=timesteps,
                delay_sec=delay_sec,
                style=st,
                manage_surface=False,
            )
            results.append(res)
            if _last_run_interrupted:
                break

    try:
        if manage:
            with surf:
                _run_all()
        else:
            _run_all()
    except KeyboardInterrupt:
        log("HPP-Math interrupted by user.")

    return results


def run_brians_brain_simulation(
    density: float = 0.25,
    timesteps: int = 300,
    delay_sec: float = 0.08,
    which: str = "both",
    target: str = "ledmatrix",
    style: FrameStyle | None = None,
    bg_source: str = "solid",
    bg_file: str | pathlib.Path | None = None,
    surface: DisplaySurface | None = None,
    greyscale: bool = False,
) -> dict[str, Any]:
    """Run Brian's Brain 3-state CA on any display surface."""
    surf, st, manage = _resolve_surface_and_style(
        target=target,
        which=which,
        style=style,
        bg_source=bg_source,
        bg_file=bg_file,
        surface=surface,
        greyscale=greyscale,
    )
    log(
        f"Running Brian's Brain: density={density:.2f} "
        f"on target={surf.name} ({surf.height}x{surf.width}) for {timesteps} steps."
    )
    sim = BriansBrainSim(
        height=surf.height,
        width=surf.width,
        density=density,
    )
    return run_simulation_loop(
        sim,
        surf,
        timesteps=timesteps,
        delay_sec=delay_sec,
        style=st,
        manage_surface=manage,
    )


def run_generations_simulation(
    s_rule: Sequence[int] = (3, 4, 5),
    b_rule: Sequence[int] = (2,),
    num_states: int = 4,
    density: float = 0.25,
    timesteps: int = 300,
    delay_sec: float = 0.08,
    which: str = "both",
    target: str = "ledmatrix",
    style: FrameStyle | None = None,
    bg_source: str = "solid",
    bg_file: str | pathlib.Path | None = None,
    surface: DisplaySurface | None = None,
    greyscale: bool = False,
) -> dict[str, Any]:
    """Run a multi-state Generations CA (default Star Wars 345/2/4) on any surface."""
    surf, st, manage = _resolve_surface_and_style(
        target=target,
        which=which,
        style=style,
        bg_source=bg_source,
        bg_file=bg_file,
        surface=surface,
        greyscale=greyscale,
    )
    log(
        f"Running Generations CA: S{list(s_rule)}/B{list(b_rule)}/C{num_states} "
        f"on target={surf.name} ({surf.height}x{surf.width}) for {timesteps} steps."
    )
    sim = GenerationsSim(
        height=surf.height,
        width=surf.width,
        s_rule=s_rule,
        b_rule=b_rule,
        num_states=num_states,
        density=density,
    )
    return run_simulation_loop(
        sim,
        surf,
        timesteps=timesteps,
        delay_sec=delay_sec,
        style=st,
        manage_surface=manage,
    )


def run_elementary_1d_simulation(
    rule_number: int = 30,
    seed_mode: str = "center",
    timesteps: int = 300,
    delay_sec: float = 0.08,
    which: str = "both",
    target: str = "ledmatrix",
    style: FrameStyle | None = None,
    bg_source: str = "solid",
    bg_file: str | pathlib.Path | None = None,
    surface: DisplaySurface | None = None,
    greyscale: bool = False,
) -> dict[str, Any]:
    """Run a scrolling Wolfram 1D Elementary CA (rules 0..255) on any surface."""
    surf, st, manage = _resolve_surface_and_style(
        target=target,
        which=which,
        style=style,
        bg_source=bg_source,
        bg_file=bg_file,
        surface=surface,
        greyscale=greyscale,
    )
    log(
        f"Running Elementary 1D CA: rule={rule_number} seed={seed_mode} "
        f"on target={surf.name} ({surf.height}x{surf.width}) for {timesteps} steps."
    )
    sim = Elementary1DSim(
        height=surf.height,
        width=surf.width,
        rule_number=rule_number,
        seed_mode=seed_mode,
    )
    return run_simulation_loop(
        sim,
        surf,
        timesteps=timesteps,
        delay_sec=delay_sec,
        style=st,
        manage_surface=manage,
    )


# ---------------------------------------------------------------------------
# LED Matrix-Specific Legacy Animations & Utilities
# ---------------------------------------------------------------------------


def random_greyscale_animation(
    animate: bool = True,
    duration_seconds: int = 10,
    which: str = "both",
) -> None:
    """Stream random greyscale noise onto the Framework LED Matrix module(s)."""
    log(
        f"random_greyscale_animation: start animate={animate} "
        f"duration_seconds={duration_seconds} which={which}"
    )
    matrix = [[0 for _ in range(WIDTH)] for _ in range(HEIGHT)]
    if animate:
        log("random_greyscale_animation: starting hardware animation")
        _start_animation_for_which(which)
    else:
        log("random_greyscale_animation: ensuring animation stopped")
        _stop_animation_for_which(which)

    timeout_start = time.time()
    frames = 0
    try:
        while time.time() < timeout_start + duration_seconds:
            frames += 1
            for row in range(HEIGHT):
                for col in range(WIDTH):
                    brightness = int(random.triangular(0, 255, 0))
                    set_led(matrix, row, col, brightness)
            draw_greyscale_on_board(matrix, which=which)
            if frames % 20 == 0:
                remaining = max(0.0, timeout_start + duration_seconds - time.time())
                log(
                    f"random_greyscale_animation: frames={frames} "
                    f"time_remaining={remaining:.1f}s"
                )
    except KeyboardInterrupt:
        log("random_greyscale_animation: interrupted by user.")
    finally:
        log(f"random_greyscale_animation: completed frames={frames}")
        _stop_animation_for_which(which)
        _clear_matrix_for_which(which)
        log("random_greyscale_animation: stopped animation and cleared display")


def run_anagrams_game_of_life(
    word_limit: int = 4,
    generations: int = 100,
    delay_sec: float = 0.1,
    which: str = "both",
) -> None:
    """Draw random words and their anagrams on the LED matrix, then evolve via GoL."""
    from nltk.corpus import words

    from framework_led_matrix.utils.anagrams import anagrams, ensure_nltk_words

    log("runtime.py: run_anagrams_game_of_life() entry")
    ensure_nltk_words()
    eligible_words = [word for word in words.words() if len(word) <= 7]
    actual_limit = min(max(0, int(word_limit)), len(eligible_words))
    for word in random.sample(eligible_words, actual_limit):
        ana_lst = anagrams(word)
        ana_lst.add(word)
        for w in list(ana_lst):
            log(f"runtime.py: run_anagrams_game_of_life() rendering word '{w}'")
            matrix = draw_text_vertical(w, which=which)
            time.sleep(2)
            _start_animation_for_which(which)
            time.sleep(3)
            _stop_animation_for_which(which)
            draw_text_vertical(w, which=which)
            game_of_life_totalistic_sim(
                initial_board=matrix,
                generations=generations,
                delay_sec=delay_sec,
                which=which,
            )
            if _last_run_interrupted:
                return


def run_draw_anagram_on_matrix(
    word_limit: int = 3,
    which: str = "both",
) -> None:
    """Draw anagrams for random dictionary words on the LED matrix."""
    from nltk.corpus import words

    from framework_led_matrix.utils.anagrams import (
        draw_anagram_on_matrix,
        ensure_nltk_words,
    )

    log("runtime.py: run_draw_anagram_on_matrix() entry")
    ensure_nltk_words()
    eligible_words = [word for word in words.words() if len(word) <= 7]
    actual_limit = min(max(0, int(word_limit)), len(eligible_words))
    for word in random.sample(eligible_words, actual_limit):
        draw_anagram_on_matrix(word, which=which, animate=True)


def run_math_funs_game_of_life(
    generations: int = 100,
    delay_sec: float = 0.1,
    which: str = "both",
) -> None:
    """Plot math function graphs on the LED matrix, then evolve each via Game of Life."""
    preview_sec = 2.0 if delay_sec > 0 else 0.0
    for func in random.sample(MATH_OPERATIONS, len(MATH_OPERATIONS)):
        graph_matrix = pick_largest_graph(func)
        draw_matrix_on_board(graph_matrix, which=which)
        if preview_sec > 0.0:
            time.sleep(preview_sec)
        game_of_life_totalistic_sim(
            initial_board=graph_matrix,
            generations=generations,
            delay_sec=delay_sec,
            which=which,
        )
        if _last_run_interrupted:
            break


def show_random_graphs(
    num_graphs: int = 5,
    delay_sec: float = 2.0,
    which: str = "both",
) -> None:
    """Display a sequence of random math function graphs on the LED matrix."""
    log(
        f"show_random_graphs: start num_graphs={num_graphs} "
        f"delay_sec={delay_sec} which={which}"
    )
    for i in range(max(0, int(num_graphs))):
        func = random.choice(MATH_OPERATIONS)
        log(
            f"show_random_graphs: graph {i + 1}/{num_graphs}, "
            f"selected function {func.__name__}"
        )
        graph_matrix = pick_largest_graph(func)
        draw_matrix_on_board(graph_matrix, which=which)
        if delay_sec > 0:
            time.sleep(delay_sec)
    log("show_random_graphs: completed all graphs, clearing display")
    _clear_matrix_for_which(which)


__all__ = [
    "STARTING_STATES_GOF",
    "coordinates_to_matrix",
    "run_simulation_loop",
    "run_outer_totalistic_simulation",
    "game_of_life_totalistic_sim",
    "run_inner_totalistic_simulation",
    "run_bml_simulation",
    "run_hpp_simulation_surface",
    "run_hpp_with_math",
    "run_brians_brain_simulation",
    "run_generations_simulation",
    "run_elementary_1d_simulation",
    "random_greyscale_animation",
    "run_anagrams_game_of_life",
    "run_draw_anagram_on_matrix",
    "run_math_funs_game_of_life",
    "show_random_graphs",
]


if __name__ == "__main__":
    try:
        run_math_funs_game_of_life(generations=300, delay_sec=0.001)
    finally:
        reset_modules()
