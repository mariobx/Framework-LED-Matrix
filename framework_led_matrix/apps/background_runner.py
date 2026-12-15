#!/usr/bin/env python3
"""Background Runner (Screensaver) for LED Matrix, ANSI Keyboard, and Unified Deck.

Cycles randomly through target-appropriate scenes and restores/resets ONLY the
hardware display surface it opened.
"""

from __future__ import annotations

import pathlib
import random
import time
from typing import Callable

from framework_led_matrix.apps.runtime import (
    _consume_interrupt,
    game_of_life_totalistic_sim,
    random_greyscale_animation,
    run_bml_simulation,
    run_brians_brain_simulation,
    run_draw_anagram_on_matrix,
    run_elementary_1d_simulation,
    run_generations_simulation,
    run_hpp_simulation_surface,
    run_inner_totalistic_simulation,
    run_math_funs_game_of_life,
    run_outer_totalistic_simulation,
    show_random_graphs,
)
from framework_led_matrix.core.led_commands import log
from framework_led_matrix.core.surfaces import (
    TARGETS,
    DisplaySurface,
    create_surface,
)
from framework_led_matrix.simulations.engine import FrameStyle

SceneFunc = Callable[..., object]

_GENERATIONS_PRESETS: tuple[tuple[str, tuple[int, ...], tuple[int, ...], int], ...] = (
    ("Star Wars", (3, 4, 5), (2,), 4),
    ("Living on the Edge", (3, 4, 5), (3, 7), 4),
    ("Frogs", (1, 2), (3, 4), 3),
    ("Bombers", (3, 4, 5), (2, 4), 5),
)

_ELEMENTARY_RULES: tuple[int, ...] = (30, 54, 60, 73, 90, 105, 110, 126, 150, 182)


# ---------------------------------------------------------------------------
# Multi-Target Scenes (LED Matrix, Keyboard, Unified Deck)
# ---------------------------------------------------------------------------


def scene_game_of_life(
    *,
    target: str = "ledmatrix",
    which: str = "both",
    style: FrameStyle | None = None,
    bg_source: str = "solid",
    bg_file: str | pathlib.Path | None = None,
    surface: DisplaySurface | None = None,
) -> dict:
    steps = random.randint(100, 300)
    pattern = random.choice([None, None, "glider", "r_pentomino", "acorn", "lwss"])
    log(
        f"[BG] Starting Game of Life (pattern={pattern or 'random'}) "
        f"for {steps} steps on {target}..."
    )
    return game_of_life_totalistic_sim(
        initial_board=None,
        generations=steps,
        delay_sec=0.05,
        which=which,
        target=target,
        style=style,
        bg_source=bg_source,
        bg_file=bg_file,
        surface=surface,
        pattern_name=pattern,
    )


def scene_outer_totalistic(
    *,
    target: str = "ledmatrix",
    which: str = "both",
    style: FrameStyle | None = None,
    bg_source: str = "solid",
    bg_file: str | pathlib.Path | None = None,
    surface: DisplaySurface | None = None,
) -> dict:
    b_rule = sorted({random.randint(1, 8) for _ in range(random.randint(1, 3))})
    s_rule = sorted({random.randint(1, 8) for _ in range(random.randint(1, 3))})
    steps = random.randint(100, 200)
    log(
        f"[BG] Starting Outer-Totalistic (B{b_rule}/S{s_rule}) "
        f"for {steps} steps on {target}..."
    )
    return run_outer_totalistic_simulation(
        initial_state=None,
        b_rule=b_rule,
        s_rule=s_rule,
        timesteps=steps,
        delay_sec=0.05,
        which=which,
        target=target,
        style=style,
        bg_source=bg_source,
        bg_file=bg_file,
        surface=surface,
    )


def scene_inner_totalistic(
    *,
    target: str = "ledmatrix",
    which: str = "both",
    style: FrameStyle | None = None,
    bg_source: str = "solid",
    bg_file: str | pathlib.Path | None = None,
    surface: DisplaySurface | None = None,
) -> dict:
    rule = random.randint(100, 1000)
    steps = random.randint(100, 200)
    log(f"[BG] Starting Inner-Totalistic Rule {rule} for {steps} steps on {target}...")
    return run_inner_totalistic_simulation(
        initial_state=None,
        rule_number=rule,
        timesteps=steps,
        delay_sec=0.05,
        which=which,
        target=target,
        style=style,
        bg_source=bg_source,
        bg_file=bg_file,
        surface=surface,
    )


def scene_bml_traffic(
    *,
    target: str = "ledmatrix",
    which: str = "both",
    style: FrameStyle | None = None,
    bg_source: str = "solid",
    bg_file: str | pathlib.Path | None = None,
    surface: DisplaySurface | None = None,
) -> dict:
    density = random.uniform(0.3, 0.45)
    steps = random.randint(400, 800)
    log(f"[BG] Starting BML Traffic (density={density:.2f}) for {steps} steps on {target}...")
    return run_bml_simulation(
        density=density,
        timesteps=steps,
        delay_sec=0.02,
        which=which,
        target=target,
        style=style,
        bg_source=bg_source,
        bg_file=bg_file,
        surface=surface,
    )


def scene_hpp_gas(
    *,
    target: str = "ledmatrix",
    which: str = "both",
    style: FrameStyle | None = None,
    bg_source: str = "solid",
    bg_file: str | pathlib.Path | None = None,
    surface: DisplaySurface | None = None,
) -> dict:
    density = random.uniform(0.4, 0.6)
    steps = random.randint(300, 600)
    log(
        f"[BG] Starting HPP Lattice Gas (density={density:.2f}) "
        f"for {steps} steps on {target}..."
    )
    return run_hpp_simulation_surface(
        initial_state=None,
        density=density,
        timesteps=steps,
        delay_sec=0.03,
        which=which,
        target=target,
        style=style,
        bg_source=bg_source,
        bg_file=bg_file,
        surface=surface,
    )


def scene_brians_brain(
    *,
    target: str = "ledmatrix",
    which: str = "both",
    style: FrameStyle | None = None,
    bg_source: str = "solid",
    bg_file: str | pathlib.Path | None = None,
    surface: DisplaySurface | None = None,
) -> dict:
    density = random.uniform(0.2, 0.35)
    steps = random.randint(150, 300)
    log(
        f"[BG] Starting Brian's Brain (density={density:.2f}) "
        f"for {steps} steps on {target}..."
    )
    return run_brians_brain_simulation(
        density=density,
        timesteps=steps,
        delay_sec=0.06,
        which=which,
        target=target,
        style=style,
        bg_source=bg_source,
        bg_file=bg_file,
        surface=surface,
    )


def scene_generations(
    *,
    target: str = "ledmatrix",
    which: str = "both",
    style: FrameStyle | None = None,
    bg_source: str = "solid",
    bg_file: str | pathlib.Path | None = None,
    surface: DisplaySurface | None = None,
) -> dict:
    preset_name, s_rule, b_rule, num_states = random.choice(_GENERATIONS_PRESETS)
    density = random.uniform(0.2, 0.35)
    steps = random.randint(150, 300)
    log(
        f"[BG] Starting Generations ({preset_name} {s_rule}/{b_rule}/{num_states}) "
        f"for {steps} steps on {target}..."
    )
    return run_generations_simulation(
        s_rule=s_rule,
        b_rule=b_rule,
        num_states=num_states,
        density=density,
        timesteps=steps,
        delay_sec=0.06,
        which=which,
        target=target,
        style=style,
        bg_source=bg_source,
        bg_file=bg_file,
        surface=surface,
    )


def scene_elementary_1d(
    *,
    target: str = "ledmatrix",
    which: str = "both",
    style: FrameStyle | None = None,
    bg_source: str = "solid",
    bg_file: str | pathlib.Path | None = None,
    surface: DisplaySurface | None = None,
) -> dict:
    rule = random.choice(_ELEMENTARY_RULES)
    seed_mode = random.choice(["center", "random"])
    steps = random.randint(150, 300)
    log(
        f"[BG] Starting Elementary 1D CA (Rule {rule}, seed={seed_mode}) "
        f"for {steps} steps on {target}..."
    )
    return run_elementary_1d_simulation(
        rule_number=rule,
        seed_mode=seed_mode,
        timesteps=steps,
        delay_sec=0.06,
        which=which,
        target=target,
        style=style,
        bg_source=bg_source,
        bg_file=bg_file,
        surface=surface,
    )


# ---------------------------------------------------------------------------
# LED Matrix-Only Scenes (Monochrome Vertical Text, Anagrams, Math, Noise)
# ---------------------------------------------------------------------------


def scene_anagrams(
    *,
    target: str = "ledmatrix",
    which: str = "both",
    style: FrameStyle | None = None,
    bg_source: str = "solid",
    bg_file: str | pathlib.Path | None = None,
    surface: DisplaySurface | None = None,
) -> None:
    del target, style, bg_source, bg_file, surface
    word_count = random.randint(2, 4)
    log(f"[BG] Drawing anagrams for {word_count} random words...")
    run_draw_anagram_on_matrix(word_limit=word_count, which=which)


def scene_math_gof(
    *,
    target: str = "ledmatrix",
    which: str = "both",
    style: FrameStyle | None = None,
    bg_source: str = "solid",
    bg_file: str | pathlib.Path | None = None,
    surface: DisplaySurface | None = None,
) -> None:
    del target, style, bg_source, bg_file, surface
    steps = random.randint(50, 150)
    log(f"[BG] Starting Math-GoL for {steps} steps...")
    run_math_funs_game_of_life(generations=steps, delay_sec=0.05, which=which)


def scene_math_graphs(
    *,
    target: str = "ledmatrix",
    which: str = "both",
    style: FrameStyle | None = None,
    bg_source: str = "solid",
    bg_file: str | pathlib.Path | None = None,
    surface: DisplaySurface | None = None,
) -> None:
    del target, style, bg_source, bg_file, surface
    num = random.randint(3, 7)
    log(f"[BG] Showing {num} random math graphs...")
    show_random_graphs(num_graphs=num, delay_sec=3.0, which=which)


def scene_random_noise(
    *,
    target: str = "ledmatrix",
    which: str = "both",
    style: FrameStyle | None = None,
    bg_source: str = "solid",
    bg_file: str | pathlib.Path | None = None,
    surface: DisplaySurface | None = None,
) -> None:
    del target, style, bg_source, bg_file, surface
    duration = random.randint(5, 15)
    log(f"[BG] Showing random noise for {duration} seconds...")
    random_greyscale_animation(animate=True, duration_seconds=duration, which=which)


# ---------------------------------------------------------------------------
# Target-Specific Scene Lists
# ---------------------------------------------------------------------------

_MULTI_TARGET_SCENES: list[SceneFunc] = [
    scene_game_of_life,
    scene_outer_totalistic,
    scene_inner_totalistic,
    scene_bml_traffic,
    scene_hpp_gas,
    scene_brians_brain,
    scene_generations,
    scene_elementary_1d,
]

LEDMATRIX_SCENES: list[SceneFunc] = [
    *_MULTI_TARGET_SCENES,
    scene_anagrams,
    scene_math_gof,
    scene_math_graphs,
    scene_random_noise,
]

KEYBOARD_SCENES: list[SceneFunc] = list(_MULTI_TARGET_SCENES)
DECK_SCENES: list[SceneFunc] = list(_MULTI_TARGET_SCENES)

# Backwards-compatible export
SCENES: list[SceneFunc] = LEDMATRIX_SCENES


def get_scenes_for_target(target: str) -> list[SceneFunc]:
    """Return the scene pool appropriate for ``target``."""
    if target == "ledmatrix":
        return LEDMATRIX_SCENES
    if target == "keyboard":
        return KEYBOARD_SCENES
    if target == "deck":
        return DECK_SCENES
    raise ValueError(f"Unknown display target {target!r}. Choose from {TARGETS}.")


def run_background_mode(
    target: str = "ledmatrix",
    which: str = "both",
    style: FrameStyle | None = None,
    bg_source: str = "solid",
    bg_file: str | pathlib.Path | None = None,
    max_scenes: int | None = None,
    surface: DisplaySurface | None = None,
    pause_sec: float = 1.0,
) -> int:
    """Main loop for background screensaver mode.

    Opens and manages ONLY the requested display target surface (or uses an
    injected ``surface`` without closing it if already open). Never resets LED
    matrices when ``target == 'keyboard'``.

    Returns:
        Number of scenes executed.
    """
    scenes = get_scenes_for_target(target)
    st = style if style is not None else FrameStyle()

    effective_bg_source = bg_source
    if bg_file is not None and effective_bg_source == "solid":
        effective_bg_source = "file"

    if surface is not None:
        active_surface = surface
        manage_surface = not bool(getattr(surface, "is_open", False))
    else:
        active_surface = create_surface(
            target=target,
            which=which,
            bg_source=effective_bg_source,
            bg_file=bg_file,
            bg_color=st.bg_color,
            bg_brightness=st.bg_brightness,
            fg_brightness=st.fg_brightness,
        )
        manage_surface = True

    limit = None if max_scenes is None else max(0, int(max_scenes))
    scenes_run = 0

    log(f"--- Starting Background Runner (target={target}) ---")
    log("Press Ctrl+C to stop.")

    def _run_loop() -> None:
        nonlocal scenes_run
        while limit is None or scenes_run < limit:
            scene = random.choice(scenes)
            try:
                scene(
                    target=target,
                    which=which,
                    style=st,
                    bg_source=effective_bg_source,
                    bg_file=bg_file,
                    surface=active_surface,
                )
                scenes_run += 1
                if _consume_interrupt():
                    raise KeyboardInterrupt
                if limit is None or scenes_run < limit:
                    if pause_sec > 0.0:
                        time.sleep(pause_sec)
                    active_surface.clear()
            except KeyboardInterrupt:
                raise
            except Exception as exc:
                scenes_run += 1
                log(f"[BG] Error in scene {scene.__name__}: {exc}")
                try:
                    active_surface.clear()
                except Exception as clear_exc:
                    log(f"[BG] Error clearing {active_surface.name}: {clear_exc}")
                if limit is None or scenes_run < limit:
                    if pause_sec > 0.0:
                        time.sleep(min(2.0, pause_sec * 2.0))

    try:
        if manage_surface:
            with active_surface:
                _run_loop()
        else:
            _run_loop()
    except KeyboardInterrupt:
        log("\nBackground runner stopped by user.")

    log(f"Background runner finished ({scenes_run} scene(s) on {active_surface.name}).")
    return scenes_run


__all__ = [
    "LEDMATRIX_SCENES",
    "KEYBOARD_SCENES",
    "DECK_SCENES",
    "SCENES",
    "get_scenes_for_target",
    "scene_game_of_life",
    "scene_outer_totalistic",
    "scene_inner_totalistic",
    "scene_bml_traffic",
    "scene_hpp_gas",
    "scene_brians_brain",
    "scene_generations",
    "scene_elementary_1d",
    "scene_anagrams",
    "scene_math_gof",
    "scene_math_graphs",
    "scene_random_noise",
    "run_background_mode",
]


if __name__ == "__main__":
    run_background_mode()
