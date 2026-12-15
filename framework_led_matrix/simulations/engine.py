"""Pure-NumPy tick-based cellular automata simulation engine and RGB compositor.

Provides grid-size-agnostic ``(height, width)`` simulations, vectorized HSV/palette
rendering, independent per-key hardware brightness, and smooth alpha/activity
compositing over arbitrary solid or per-LED base layers.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
import numpy as np

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

PALETTES: tuple[str, ...] = (
    "rainbow",
    "cyber",
    "neon",
    "fire",
    "ocean",
    "matrix",
    "mono",
)

# BML Traffic states
BML_EMPTY: int = 0
BML_RED_RIGHT: int = 1
BML_BLUE_DOWN: int = 2

# HPP Lattice Gas 4-bit particle bitmasks
HPP_EMPTY: int = 0b0000
HPP_W: int = 0b0001
HPP_E: int = 0b0010
HPP_S: int = 0b0100
HPP_N: int = 0b1000
HPP_WE_COLLIDE: int = HPP_W | HPP_E  # 3
HPP_NS_COLLIDE: int = HPP_N | HPP_S  # 12

_HPP_SINGLE_PARTICLES: np.ndarray = np.array(
    [HPP_W, HPP_E, HPP_S, HPP_N], dtype=np.uint8
)

_HPP_COLLIDE_LUT: np.ndarray = np.arange(16, dtype=np.uint8)
_HPP_COLLIDE_LUT[HPP_WE_COLLIDE] = HPP_NS_COLLIDE
_HPP_COLLIDE_LUT[HPP_NS_COLLIDE] = HPP_WE_COLLIDE

_POPCOUNT_4BIT: np.ndarray = np.array(
    [bin(i).count("1") for i in range(16)], dtype=np.uint8
)

# Decay cutoff below which trails snap cleanly to 0.0 (pure base layer)
_DECAY_SNAP_THRESHOLD: float = 0.02

# Relative (dr, dc) coordinates for all named Conway's Game of Life patterns.
GOF_PATTERNS_RELATIVE: dict[str, list[tuple[int, int]]] = {
    "blinker": [(0, -1), (0, 0), (0, 1)],
    "toad": [(0, 0), (0, 1), (0, 2), (1, -1), (1, 0), (1, 1)],
    "pentadecathlon": [
        (-5, 0),
        (-4, 0),
        (-3, -2),
        (-3, 0),
        (-3, 2),
        (-2, 0),
        (-1, 0),
        (0, 0),
        (1, 0),
        (2, -2),
        (2, 0),
        (2, 2),
        (3, 0),
        (4, 0),
    ],
    "glider": [(-1, 0), (0, 1), (1, -1), (1, 0), (1, 1)],
    "lwss": [
        (-1, 0),
        (-1, 2),
        (0, -1),
        (1, -1),
        (1, 2),
        (2, -1),
        (2, 0),
        (2, 1),
        (2, 2),
    ],
    "r_pentomino": [(-1, 0), (-1, 1), (0, -1), (0, 0), (1, 0)],
    "diehard": [(-1, 3), (0, -3), (0, -2), (1, -2), (1, 1), (1, 2), (1, 3)],
    "acorn": [(-1, -2), (0, 0), (1, -3), (1, -2), (1, 1), (1, 2), (1, 3)],
    "block": [(0, 0), (0, 1), (1, 0), (1, 1)],
    "beehive": [(-1, 0), (-1, 1), (0, -1), (0, 2), (1, 0), (1, 1)],
    "rabbit": [(-1, -1), (-1, 0), (0, -2), (0, 1), (1, 1), (2, 1)],
}


# ---------------------------------------------------------------------------
# Color & Pattern Helpers
# ---------------------------------------------------------------------------


def _clamp_rgb(color: tuple[int, int, int]) -> tuple[int, int, int]:
    if len(color) != 3:
        raise ValueError(f"RGB color must be a 3-tuple, got {color!r}")
    return (
        max(0, min(255, int(color[0]))),
        max(0, min(255, int(color[1]))),
        max(0, min(255, int(color[2]))),
    )


def hsv_to_rgb_array(
    h: np.ndarray | float,
    s: np.ndarray | float,
    v: np.ndarray | float,
) -> np.ndarray:
    """Vectorized NumPy HSV to RGB conversion returning ``uint8`` in ``[0, 255]``.

    Args:
        h: Hue in ``[0, 1)`` (wrapped modulo 1.0).
        s: Saturation in ``[0, 1]`` (clamped).
        v: Value in ``[0, 1]`` (clamped).

    Returns:
        ``np.ndarray`` of shape ``(*broadcast_shape, 3)`` and dtype ``np.uint8``.
    """
    h_arr, s_arr, v_arr = np.broadcast_arrays(
        np.asarray(h, dtype=np.float32) % 1.0,
        np.clip(np.asarray(s, dtype=np.float32), 0.0, 1.0),
        np.clip(np.asarray(v, dtype=np.float32), 0.0, 1.0),
    )
    h6 = h_arr * 6.0
    sector = np.floor(h6).astype(np.int32) % 6
    f = h6 - np.floor(h6)

    p = v_arr * (1.0 - s_arr)
    q = v_arr * (1.0 - f * s_arr)
    t = v_arr * (1.0 - (1.0 - f) * s_arr)

    conds = [sector == i for i in range(6)]
    r = np.select(conds, [v_arr, q, p, p, t, v_arr], default=v_arr)
    g = np.select(conds, [t, v_arr, v_arr, q, p, p], default=p)
    b = np.select(conds, [p, p, t, v_arr, v_arr, q], default=p)

    rgb = np.stack((r, g, b), axis=-1)
    return np.clip(np.rint(rgb * 255.0), 0.0, 255.0).astype(np.uint8)


def _interpolate_stops(
    t: np.ndarray,
    stops: Sequence[tuple[int, int, int]],
) -> np.ndarray:
    """Smoothly interpolates ``t`` in ``[0, 1]`` across an ordered list of RGB stops."""
    t_clamped = np.clip(np.asarray(t, dtype=np.float32), 0.0, 1.0)
    n_seg = len(stops) - 1
    scaled = t_clamped * n_seg
    idx = np.minimum(np.floor(scaled).astype(np.int32), n_seg - 1)
    frac = (scaled - idx)[..., None]
    stop_arr = np.asarray(stops, dtype=np.float32)
    c0 = stop_arr[idx]
    c1 = stop_arr[idx + 1]
    rgb = c0 + (c1 - c0) * frac
    return np.clip(np.rint(rgb), 0.0, 255.0).astype(np.uint8)


def place_pattern_centered(
    pattern_coords: Sequence[tuple[int, int]] | Sequence[Sequence[int]],
    height: int,
    width: int,
) -> np.ndarray:
    """Centers relative or absolute pattern coordinates onto a ``(height, width)`` grid.

    Automatically rotates a pattern 90 degrees if it exceeds one dimension on a
    non-square surface (e.g. a vertical pentadecathlon on a ``6x16`` keyboard)
    and fits cleanly after rotation.

    Returns:
        Binary ``np.ndarray`` of shape ``(height, width)`` and dtype ``np.uint8``.
    """
    if height < 1 or width < 1:
        raise ValueError(f"Grid dimensions must be >= 1, got ({height}, {width})")

    grid = np.zeros((height, width), dtype=np.uint8)
    coords = [(int(pt[0]), int(pt[1])) for pt in pattern_coords]
    if not coords:
        return grid

    rows = [r for r, _ in coords]
    cols = [c for _, c in coords]
    min_r, max_r = min(rows), max(rows)
    min_c, max_c = min(cols), max(cols)
    pat_h = max_r - min_r + 1
    pat_w = max_c - min_c + 1

    norm_coords = [(r - min_r, c - min_c) for r, c in coords]

    # Auto-rotate 90 degrees if the pattern overflows one axis but fits transposed.
    if (pat_h > height and pat_w <= height and pat_h <= width) or (
        pat_w > width and pat_h <= width and pat_w <= height
    ):
        norm_coords = [(c, r) for r, c in norm_coords]
        pat_h, pat_w = pat_w, pat_h

    top = (height - pat_h) // 2
    left = (width - pat_w) // 2
    for dr, dc in norm_coords:
        r = top + dr
        c = left + dc
        if 0 <= r < height and 0 <= c < width:
            grid[r, c] = 1
    return grid


def _moore_neighbor_sum(grid: np.ndarray) -> np.ndarray:
    """Vectorized 8-neighbor toroidal Moore sum for binary ``0/1`` grids."""
    g = grid.astype(np.uint8, copy=False)
    north = np.roll(g, 1, axis=0)
    south = np.roll(g, -1, axis=0)
    return (
        north
        + south
        + np.roll(g, 1, axis=1)
        + np.roll(g, -1, axis=1)
        + np.roll(north, 1, axis=1)
        + np.roll(north, -1, axis=1)
        + np.roll(south, 1, axis=1)
        + np.roll(south, -1, axis=1)
    )


def _spatial_coords(height: int, width: int) -> tuple[np.ndarray, np.ndarray]:
    """Returns normalized ``(row_norm, col_norm)`` grids in ``[0, 1]``."""
    r = (
        np.linspace(0.0, 1.0, height, dtype=np.float32)[:, None]
        if height > 1
        else np.zeros((1, 1), dtype=np.float32)
    )
    c = (
        np.linspace(0.0, 1.0, width, dtype=np.float32)[None, :]
        if width > 1
        else np.zeros((1, 1), dtype=np.float32)
    )
    return np.broadcast_arrays(r, c)


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------


@dataclass
class FrameStyle:
    """Visual styling and per-key brightness configuration for simulation rendering."""

    palette: str = "rainbow"
    fg_color: tuple[int, int, int] | None = None
    birth_color: tuple[int, int, int] | None = None
    bg_color: tuple[int, int, int] = (20, 10, 40)
    bg_brightness: int = 55
    fg_brightness: int = 255
    trail_decay: float = 0.65
    rainbow_speed: float = 0.03

    def __post_init__(self) -> None:
        if self.palette not in PALETTES:
            raise ValueError(
                f"Unknown palette {self.palette!r}. Choose from {PALETTES}."
            )
        self.bg_color = _clamp_rgb(self.bg_color)
        if self.fg_color is not None:
            self.fg_color = _clamp_rgb(self.fg_color)
        if self.birth_color is not None:
            self.birth_color = _clamp_rgb(self.birth_color)
        self.bg_brightness = max(0, min(255, int(self.bg_brightness)))
        self.fg_brightness = max(0, min(255, int(self.fg_brightness)))
        self.trail_decay = max(0.0, min(0.95, float(self.trail_decay)))
        self.rainbow_speed = float(self.rainbow_speed)


@dataclass
class RenderedFrame:
    """Multi-channel rendered output for RGB keyboards, LED matrices, and decks."""

    rgb: np.ndarray  # (H, W, 3) uint8 — composited over base color
    brightness: np.ndarray  # (H, W) uint8 — independent per-key hardware brightness
    mono: np.ndarray  # (H, W) uint8 — binary 0/1 for LED Matrix drawbw
    grey: np.ndarray  # (H, W) uint8 — 0..255 for LED Matrix stagecol
    activity: np.ndarray  # (H, W) float32 — 0.0..1.0 blend weight
    fg_rgb: np.ndarray  # (H, W, 3) uint8 — pure CA foreground RGB before base blend


# ---------------------------------------------------------------------------
# Palette Renderer
# ---------------------------------------------------------------------------


def _render_palette_fg(
    height: int,
    width: int,
    age_map: np.ndarray,
    step_count: int,
    style: FrameStyle,
    *,
    live_mask: np.ndarray,
    active_mask: np.ndarray,
) -> np.ndarray:
    """Computes pure un-premultiplied foreground RGB ``(H, W, 3) uint8``."""
    fg = np.zeros((height, width, 3), dtype=np.uint8)

    if style.fg_color is not None:
        fg[active_mask] = np.asarray(style.fg_color, dtype=np.uint8)
    else:
        row_norm, col_norm = _spatial_coords(height, width)
        age_f = np.maximum(age_map.astype(np.float32), 1.0)
        age_norm = np.clip((age_f - 1.0) / 12.0, 0.0, 1.0)
        phase = float(step_count) * style.rainbow_speed

        if style.palette == "rainbow":
            hue = (
                col_norm * 0.65
                + row_norm * 0.35
                + phase
                + np.minimum(age_f - 1.0, 20.0) * 0.015
            ) % 1.0
            sat = np.where(live_mask & (age_map == 1), 0.72, 1.0).astype(np.float32)
            val = np.ones((height, width), dtype=np.float32)
            full_rgb = hsv_to_rgb_array(hue, sat, val)
        elif style.palette == "cyber":
            wave = 0.5 + 0.5 * np.sin(
                2.0 * np.pi * (col_norm * 0.6 + row_norm * 0.4 + phase * 0.7)
            )
            t = np.clip(0.55 * age_norm + 0.45 * wave, 0.0, 1.0)
            full_rgb = _interpolate_stops(
                t,
                [
                    (0, 255, 255),
                    (40, 140, 255),
                    (165, 35, 255),
                    (255, 20, 180),
                ],
            )
        elif style.palette == "neon":
            t = (col_norm * 0.5 + row_norm * 0.5 + phase + age_norm * 0.25) % 1.0
            full_rgb = _interpolate_stops(
                t,
                [
                    (255, 0, 170),
                    (0, 255, 220),
                    (150, 255, 0),
                    (255, 230, 0),
                    (165, 0, 255),
                    (255, 0, 170),
                ],
            )
        elif style.palette == "fire":
            full_rgb = _interpolate_stops(
                age_norm,
                [
                    (255, 255, 185),
                    (255, 195, 25),
                    (255, 85, 0),
                    (195, 15, 0),
                ],
            )
        elif style.palette == "ocean":
            wave = 0.5 + 0.5 * np.sin(
                2.0 * np.pi * (col_norm * 0.5 + row_norm * 0.5 + phase * 0.6)
            )
            t = np.clip(0.6 * age_norm + 0.4 * wave, 0.0, 1.0)
            full_rgb = _interpolate_stops(
                t,
                [
                    (115, 255, 235),
                    (0, 215, 255),
                    (0, 115, 255),
                    (25, 45, 225),
                ],
            )
        elif style.palette == "matrix":
            full_rgb = _interpolate_stops(
                age_norm,
                [
                    (190, 255, 190),
                    (30, 255, 70),
                    (0, 205, 40),
                    (0, 155, 25),
                ],
            )
        else:  # "mono"
            full_rgb = np.full((height, width, 3), 255, dtype=np.uint8)

        fg[active_mask] = full_rgb[active_mask]

    if style.birth_color is not None:
        birth_mask = live_mask & (age_map == 1)
        fg[birth_mask] = np.asarray(style.birth_color, dtype=np.uint8)

    return fg


# ---------------------------------------------------------------------------
# Base Simulation Class
# ---------------------------------------------------------------------------


class BaseSimulation(ABC):
    """Abstract base class for tick-by-tick grid-size-agnostic simulations."""

    def __init__(self, height: int, width: int) -> None:
        if height < 1 or width < 1:
            raise ValueError(f"Grid dimensions must be >= 1, got ({height}, {width})")
        self.height: int = int(height)
        self.width: int = int(width)
        self.step_count: int = 0
        self.halted: bool = False
        self.halt_reason: str | None = None
        self.grid: np.ndarray = np.zeros((self.height, self.width), dtype=np.uint8)

    @abstractmethod
    def step(self) -> np.ndarray:
        """Advances the simulation by one tick and returns a copy of the new grid."""

    @abstractmethod
    def render(
        self,
        style: FrameStyle | None = None,
        base_rgb: np.ndarray | None = None,
        base_brightness: np.ndarray | None = None,
    ) -> RenderedFrame:
        """Renders the current simulation state into a multi-channel ``RenderedFrame``."""

    def _composite_frame(
        self,
        fg_rgb: np.ndarray,
        activity: np.ndarray,
        mono: np.ndarray,
        grey: np.ndarray,
        style: FrameStyle | None = None,
        base_rgb: np.ndarray | None = None,
        base_brightness: np.ndarray | None = None,
    ) -> RenderedFrame:
        st = style if style is not None else FrameStyle()
        act = np.clip(np.asarray(activity, dtype=np.float32), 0.0, 1.0)
        fg_u8 = np.asarray(fg_rgb, dtype=np.uint8)
        mono_u8 = np.asarray(mono, dtype=np.uint8)
        grey_u8 = np.asarray(grey, dtype=np.uint8)

        if base_rgb is None:
            base_rgb_f = np.broadcast_to(
                np.asarray(st.bg_color, dtype=np.float32),
                (self.height, self.width, 3),
            )
        else:
            arr_rgb = np.asarray(base_rgb, dtype=np.float32)
            if arr_rgb.shape != (self.height, self.width, 3):
                raise ValueError(
                    f"base_rgb shape must be {(self.height, self.width, 3)}, "
                    f"got {arr_rgb.shape}"
                )
            base_rgb_f = arr_rgb

        if base_brightness is None:
            base_bri_f = np.full(
                (self.height, self.width), float(st.bg_brightness), dtype=np.float32
            )
        else:
            arr_bri = np.asarray(base_brightness, dtype=np.float32)
            if arr_bri.shape != (self.height, self.width):
                raise ValueError(
                    f"base_brightness shape must be {(self.height, self.width)}, "
                    f"got {arr_bri.shape}"
                )
            base_bri_f = arr_bri

        act_3d = act[..., None]
        comp_rgb = fg_u8.astype(np.float32) * act_3d + base_rgb_f * (1.0 - act_3d)
        rgb_u8 = np.clip(np.rint(comp_rgb), 0.0, 255.0).astype(np.uint8)

        comp_bri = float(st.fg_brightness) * act + base_bri_f * (1.0 - act)
        bri_u8 = np.clip(np.rint(comp_bri), 0.0, 255.0).astype(np.uint8)

        return RenderedFrame(
            rgb=rgb_u8,
            brightness=bri_u8,
            mono=mono_u8,
            grey=grey_u8,
            activity=act,
            fg_rgb=fg_u8,
        )


# ---------------------------------------------------------------------------
# Shared Binary Totalistic Base (Outer & Inner Totalistic CAs)
# ---------------------------------------------------------------------------


class _BinaryTotalisticBase(BaseSimulation):
    """Shared age, decay trail, halt detection, and rendering for binary 2D CAs."""

    def __init__(
        self,
        height: int,
        width: int,
        initial_state: np.ndarray | Sequence[Sequence[int]] | None = None,
        density: float = 0.35,
        oscil_max: int = 20,
        still_max: int = 10,
        empty_max: int = 5,
        trail_decay: float = 0.65,
        seed: int | None = None,
    ) -> None:
        super().__init__(height, width)
        self.oscil_max = int(oscil_max)
        self.still_max = int(still_max)
        self.empty_max = int(empty_max)
        self.trail_decay = max(0.0, min(0.95, float(trail_decay)))
        self._rng = np.random.default_rng(seed)

        if initial_state is not None:
            arr = np.asarray(initial_state)
            if arr.shape != (self.height, self.width):
                raise ValueError(
                    f"initial_state shape must be {(self.height, self.width)}, "
                    f"got {arr.shape}"
                )
            self.grid = (arr != 0).astype(np.uint8)
        else:
            p = max(0.0, min(1.0, float(density)))
            self.grid = (self._rng.random((self.height, self.width)) < p).astype(
                np.uint8
            )

        self.age: np.ndarray = self.grid.astype(np.int32)
        self.last_age: np.ndarray = self.age.copy()
        self.decay: np.ndarray = self.grid.astype(np.float32)
        # 0 when alive, positive count of ticks since death, -1 if never alive.
        self._dead_ticks: np.ndarray = np.where(self.grid == 1, 0, -1).astype(np.int32)

        self._prev_grid: np.ndarray | None = None
        self._prev_prev_grid: np.ndarray | None = None
        self._empty_count: int = 0
        self._still_count: int = 0
        self._oscil_count: int = 0

    @abstractmethod
    def _compute_next_grid(self) -> np.ndarray:
        """Computes the next binary ``(H, W) uint8`` state."""

    def step(self) -> np.ndarray:
        next_grid = self._compute_next_grid()
        prev_grid = self.grid
        prev_prev_grid = self._prev_grid

        self._prev_prev_grid = prev_prev_grid
        self._prev_grid = prev_grid
        self.grid = next_grid
        self.step_count += 1

        next_alive = next_grid == 1
        self.age = np.where(next_alive, self.age + 1, 0).astype(np.int32)
        self.last_age = np.where(next_alive, self.age, self.last_age).astype(np.int32)

        decayed = self.decay * self.trail_decay
        decayed = np.where(decayed < _DECAY_SNAP_THRESHOLD, 0.0, decayed)
        self.decay = np.where(next_alive, 1.0, decayed).astype(np.float32)

        self._dead_ticks = np.where(
            next_alive,
            0,
            np.where(self._dead_ticks >= 0, self._dead_ticks + 1, -1),
        ).astype(np.int32)

        # Correct mutually-exclusive halt detection
        is_empty = not np.any(next_grid)
        if is_empty:
            self._empty_count += 1
        else:
            self._empty_count = 0

        is_still = (not is_empty) and np.array_equal(next_grid, prev_grid)
        if is_still:
            self._still_count += 1
        else:
            self._still_count = 0

        is_oscil = (
            (not is_empty)
            and (not is_still)
            and prev_prev_grid is not None
            and np.array_equal(next_grid, prev_prev_grid)
        )
        if is_oscil:
            self._oscil_count += 1
        else:
            self._oscil_count = 0

        if not self.halted:
            if self.empty_max > 0 and self._empty_count >= self.empty_max:
                self.halted = True
                self.halt_reason = "empty"
            elif self.still_max > 0 and self._still_count >= self.still_max:
                self.halted = True
                self.halt_reason = "still_life"
            elif self.oscil_max > 0 and self._oscil_count >= self.oscil_max:
                self.halted = True
                self.halt_reason = "oscillation"

        return self.grid.copy()

    def _compute_activity(self, style: FrameStyle) -> np.ndarray:
        if abs(style.trail_decay - self.trail_decay) < 1e-6:
            return self.decay.copy()
        if style.trail_decay <= 0.0:
            return (self.grid == 1).astype(np.float32)
        alive = self.grid == 1
        has_trail = (~alive) & (self._dead_ticks > 0)
        act = np.zeros((self.height, self.width), dtype=np.float32)
        act[alive] = 1.0
        if np.any(has_trail):
            vals = np.power(
                np.float32(style.trail_decay),
                self._dead_ticks[has_trail].astype(np.float32),
            )
            vals = np.where(vals < _DECAY_SNAP_THRESHOLD, 0.0, vals)
            act[has_trail] = vals
        return act

    def render(
        self,
        style: FrameStyle | None = None,
        base_rgb: np.ndarray | None = None,
        base_brightness: np.ndarray | None = None,
    ) -> RenderedFrame:
        st = style if style is not None else FrameStyle()
        activity = self._compute_activity(st)
        live_mask = self.grid == 1
        active_mask = activity > 0.0
        color_age = np.where(live_mask, self.age, self.last_age)

        fg_rgb = _render_palette_fg(
            self.height,
            self.width,
            color_age,
            self.step_count,
            st,
            live_mask=live_mask,
            active_mask=active_mask,
        )
        mono = self.grid.copy()
        grey = np.clip(np.rint(activity * 255.0), 0.0, 255.0).astype(np.uint8)
        return self._composite_frame(
            fg_rgb=fg_rgb,
            activity=activity,
            mono=mono,
            grey=grey,
            style=st,
            base_rgb=base_rgb,
            base_brightness=base_brightness,
        )


# ---------------------------------------------------------------------------
# 1. OuterTotalisticSim (Conway's Game of Life & B/S Rules)
# ---------------------------------------------------------------------------


class OuterTotalisticSim(_BinaryTotalisticBase):
    """Vectorized 2D Outer-Totalistic (B/S) cellular automaton with toroidal wrap."""

    def __init__(
        self,
        height: int,
        width: int,
        b_rule: Iterable[int] = (3,),
        s_rule: Iterable[int] = (2, 3),
        initial_state: np.ndarray | Sequence[Sequence[int]] | None = None,
        density: float = 0.35,
        oscil_max: int = 20,
        still_max: int = 10,
        empty_max: int = 5,
        trail_decay: float = 0.65,
        seed: int | None = None,
    ) -> None:
        super().__init__(
            height=height,
            width=width,
            initial_state=initial_state,
            density=density,
            oscil_max=oscil_max,
            still_max=still_max,
            empty_max=empty_max,
            trail_decay=trail_decay,
            seed=seed,
        )
        self.b_rule: tuple[int, ...] = tuple(int(x) for x in b_rule)
        self.s_rule: tuple[int, ...] = tuple(int(x) for x in s_rule)
        self._b_lut = np.zeros(9, dtype=bool)
        self._s_lut = np.zeros(9, dtype=bool)
        for n in self.b_rule:
            if 0 <= n <= 8:
                self._b_lut[n] = True
        for n in self.s_rule:
            if 0 <= n <= 8:
                self._s_lut[n] = True

    def _compute_next_grid(self) -> np.ndarray:
        neighbors = _moore_neighbor_sum(self.grid)
        alive = self.grid == 1
        return np.where(alive, self._s_lut[neighbors], self._b_lut[neighbors]).astype(
            np.uint8
        )


# ---------------------------------------------------------------------------
# 2. InnerTotalisticSim (Wolfram NKS k=2 Moore 9-cell Totalistic CA)
# ---------------------------------------------------------------------------


class InnerTotalisticSim(_BinaryTotalisticBase):
    """Exact Wolfram NKS k=2 Moore 9-cell totalistic cellular automaton."""

    def __init__(
        self,
        height: int,
        width: int,
        rule_number: int = 777,
        initial_state: np.ndarray | Sequence[Sequence[int]] | None = None,
        density: float = 0.35,
        oscil_max: int = 20,
        still_max: int = 10,
        empty_max: int = 5,
        trail_decay: float = 0.65,
        seed: int | None = None,
    ) -> None:
        rule_int = int(rule_number)
        if rule_int < 0:
            raise ValueError(f"rule_number must be non-negative, got {rule_number!r}")
        super().__init__(
            height=height,
            width=width,
            initial_state=initial_state,
            density=density,
            oscil_max=oscil_max,
            still_max=still_max,
            empty_max=empty_max,
            trail_decay=trail_decay,
            seed=seed,
        )
        self.rule_number: int = rule_int
        self._rule_lut: np.ndarray = np.array(
            [(rule_int >> total) & 1 for total in range(10)], dtype=np.uint8
        )

    def _compute_next_grid(self) -> np.ndarray:
        total = _moore_neighbor_sum(self.grid) + self.grid
        return self._rule_lut[total]


# ---------------------------------------------------------------------------
# 3. BMLTrafficSim (Biham-Middleton-Levine Traffic Model)
# ---------------------------------------------------------------------------


class BMLTrafficSim(BaseSimulation):
    """Vectorized Biham-Middleton-Levine (BML) 2D traffic model with toroidal wrap."""

    def __init__(
        self,
        height: int,
        width: int,
        density: float = 0.35,
        initial_state: np.ndarray | Sequence[Sequence[int]] | None = None,
        gridlock_max: int = 20,
        seed: int | None = None,
    ) -> None:
        super().__init__(height, width)
        self.gridlock_max = int(gridlock_max)
        self._rng = np.random.default_rng(seed)

        if initial_state is not None:
            arr = np.asarray(initial_state)
            if arr.shape != (self.height, self.width):
                raise ValueError(
                    f"initial_state shape must be {(self.height, self.width)}, "
                    f"got {arr.shape}"
                )
            if not np.all((arr == BML_EMPTY) | (arr == BML_RED_RIGHT) | (arr == BML_BLUE_DOWN)):
                raise ValueError("BML initial_state values must be in {0, 1, 2}")
            self.grid = arr.astype(np.uint8, copy=True)
        else:
            d = max(0.0, min(1.0, float(density)))
            total_cells = self.height * self.width
            num_cars = int(total_cells * d)
            num_red = num_cars // 2
            num_blue = num_cars - num_red

            flat = np.zeros(total_cells, dtype=np.uint8)
            if num_cars > 0:
                chosen = self._rng.choice(total_cells, size=num_cars, replace=False)
                flat[chosen[:num_red]] = BML_RED_RIGHT
                flat[chosen[num_red : num_red + num_blue]] = BML_BLUE_DOWN
            self.grid = flat.reshape(self.height, self.width)

        self._prev_grid: np.ndarray | None = None
        self._prev_prev_grid: np.ndarray | None = None
        self._gridlock_count: int = 0

    def step(self) -> np.ndarray:
        next_step = self.step_count + 1
        next_grid = self.grid.copy()

        if next_step % 2 == 1:
            # Odd half-steps: Red cars move East if East cell is empty.
            east = np.roll(self.grid, -1, axis=1)
            west = np.roll(self.grid, 1, axis=1)
            moving_out = (self.grid == BML_RED_RIGHT) & (east == BML_EMPTY)
            moving_in = (self.grid == BML_EMPTY) & (west == BML_RED_RIGHT)
            next_grid[moving_out] = BML_EMPTY
            next_grid[moving_in] = BML_RED_RIGHT
        else:
            # Even half-steps: Blue cars move South if South cell is empty.
            south = np.roll(self.grid, -1, axis=0)
            north = np.roll(self.grid, 1, axis=0)
            moving_out = (self.grid == BML_BLUE_DOWN) & (south == BML_EMPTY)
            moving_in = (self.grid == BML_EMPTY) & (north == BML_BLUE_DOWN)
            next_grid[moving_out] = BML_EMPTY
            next_grid[moving_in] = BML_BLUE_DOWN

        prev_prev = self._prev_grid
        self._prev_prev_grid = prev_prev
        self._prev_grid = self.grid
        self.grid = next_grid
        self.step_count = next_step

        if prev_prev is not None and np.array_equal(self.grid, prev_prev):
            self._gridlock_count += 1
        else:
            self._gridlock_count = 0

        if not self.halted and self.gridlock_max > 0 and self._gridlock_count >= self.gridlock_max:
            self.halted = True
            self.halt_reason = "gridlock"

        return self.grid.copy()

    def render(
        self,
        style: FrameStyle | None = None,
        base_rgb: np.ndarray | None = None,
        base_brightness: np.ndarray | None = None,
    ) -> RenderedFrame:
        st = style if style is not None else FrameStyle()
        red_mask = self.grid == BML_RED_RIGHT
        blue_mask = self.grid == BML_BLUE_DOWN
        occupied = red_mask | blue_mask

        fg_rgb = np.zeros((self.height, self.width, 3), dtype=np.uint8)
        if st.palette == "mono":
            fg_rgb[red_mask] = (255, 255, 255)
            fg_rgb[blue_mask] = (140, 140, 140)
        else:
            fg_rgb[red_mask] = (255, 40, 40)
            fg_rgb[blue_mask] = (40, 120, 255)

        activity = occupied.astype(np.float32)
        mono = occupied.astype(np.uint8)
        grey = np.zeros((self.height, self.width), dtype=np.uint8)
        grey[red_mask] = 255
        grey[blue_mask] = 128

        return self._composite_frame(
            fg_rgb=fg_rgb,
            activity=activity,
            mono=mono,
            grey=grey,
            style=st,
            base_rgb=base_rgb,
            base_brightness=base_brightness,
        )


# ---------------------------------------------------------------------------
# 4. HPPLatticeGasSim (Hardy-Pomeau-Pazzis Lattice Gas Automaton)
# ---------------------------------------------------------------------------


class HPPLatticeGasSim(BaseSimulation):
    """Vectorized 4-bit HPP Lattice Gas Automaton with exact particle conservation."""

    def __init__(
        self,
        height: int,
        width: int,
        density: float = 0.5,
        initial_state: np.ndarray | Sequence[Sequence[int]] | None = None,
        binary_seed: bool = False,
        preserve_bitmasks: bool = False,
        stable_max: int = 20,
        seed: int | None = None,
    ) -> None:
        if binary_seed and preserve_bitmasks:
            raise ValueError(
                "Cannot set both binary_seed=True and preserve_bitmasks=True"
            )
        super().__init__(height, width)
        self.stable_max = int(stable_max)
        self._rng = np.random.default_rng(seed)

        if initial_state is not None:
            arr = np.array(initial_state, dtype=np.int32, copy=True)
            if arr.shape != (self.height, self.width):
                raise ValueError(
                    f"initial_state shape must be {(self.height, self.width)}, "
                    f"got {arr.shape}"
                )
            is_binary = bool(np.all((arr == 0) | (arr == 1)))
            if binary_seed or (not preserve_bitmasks and is_binary):
                board = np.zeros((self.height, self.width), dtype=np.uint8)
                nz_mask = arr != 0
                n_nz = int(nz_mask.sum())
                if n_nz > 0:
                    board[nz_mask] = self._rng.choice(
                        _HPP_SINGLE_PARTICLES, size=n_nz
                    )
                self.grid = board
            else:
                if np.any((arr < 0) | (arr > 15)):
                    raise ValueError(
                        "HPP bitmask initial_state values must be in 0..15"
                    )
                self.grid = arr.astype(np.uint8, copy=True)
        else:
            d = max(0.0, min(1.0, float(density)))
            total_cells = self.height * self.width
            num_particles = int(total_cells * d)
            flat = np.zeros(total_cells, dtype=np.uint8)
            if num_particles > 0:
                chosen = self._rng.choice(
                    total_cells, size=num_particles, replace=False
                )
                flat[chosen] = self._rng.choice(
                    _HPP_SINGLE_PARTICLES, size=num_particles
                )
            self.grid = flat.reshape(self.height, self.width)

        self._stable_count: int = 0

    def particle_count(self) -> int:
        """Returns the exact total number of particles currently on the lattice."""
        return int(_POPCOUNT_4BIT[self.grid & 0x0F].sum())

    def step(self) -> np.ndarray:
        post = _HPP_COLLIDE_LUT[self.grid & 0x0F]
        from_south = np.roll(post, -1, axis=0) & HPP_N
        from_north = np.roll(post, 1, axis=0) & HPP_S
        from_east = np.roll(post, -1, axis=1) & HPP_W
        from_west = np.roll(post, 1, axis=1) & HPP_E
        next_grid = (from_north | from_south | from_east | from_west).astype(np.uint8)

        if np.array_equal(next_grid, self.grid):
            self._stable_count += 1
        else:
            self._stable_count = 0

        self.grid = next_grid
        self.step_count += 1

        if not self.halted and self.stable_max > 0 and self._stable_count >= self.stable_max:
            self.halted = True
            self.halt_reason = "stable"

        return self.grid.copy()

    def render(
        self,
        style: FrameStyle | None = None,
        base_rgb: np.ndarray | None = None,
        base_brightness: np.ndarray | None = None,
    ) -> RenderedFrame:
        st = style if style is not None else FrameStyle()
        counts = _POPCOUNT_4BIT[self.grid & 0x0F]
        occupied = counts >= 1
        single = counts == 1
        multi = counts >= 2
        collision = (self.grid == HPP_WE_COLLIDE) | (self.grid == HPP_NS_COLLIDE) | (counts >= 3)

        fg_rgb = np.zeros((self.height, self.width, 3), dtype=np.uint8)
        if st.palette == "mono":
            fg_rgb[single] = (180, 180, 180)
            fg_rgb[multi] = (235, 235, 235)
            fg_rgb[collision] = (255, 255, 255)
        elif st.fg_color is not None:
            fg_rgb[single] = np.asarray(st.fg_color, dtype=np.uint8)
            fg_rgb[multi] = (255, 65, 225)
            fg_rgb[collision] = (255, 235, 255)
        else:
            if st.palette in ("cyber", "ocean"):
                fg_rgb[single] = (0, 225, 255)
                fg_rgb[multi] = (255, 45, 215)
                fg_rgb[collision] = (255, 240, 255)
            elif st.palette == "fire":
                fg_rgb[single] = (255, 110, 15)
                fg_rgb[multi] = (255, 210, 40)
                fg_rgb[collision] = (255, 255, 230)
            elif st.palette == "matrix":
                fg_rgb[single] = (20, 230, 75)
                fg_rgb[multi] = (140, 255, 140)
                fg_rgb[collision] = (240, 255, 245)
            else:
                # "rainbow" / "neon": vivid cyan-palette for single particles,
                # bright magenta / white burst for multi-particle & head-on collisions.
                single_palette = _render_palette_fg(
                    self.height,
                    self.width,
                    np.ones((self.height, self.width), dtype=np.int32),
                    self.step_count,
                    st,
                    live_mask=single,
                    active_mask=single,
                )
                fg_rgb[single] = single_palette[single]
                fg_rgb[multi] = (255, 50, 220)
                fg_rgb[collision] = (255, 240, 255)

        activity = occupied.astype(np.float32)
        mono = occupied.astype(np.uint8)
        grey = np.zeros((self.height, self.width), dtype=np.uint8)
        grey[single] = 160
        grey[multi] = 220
        grey[collision] = 255

        return self._composite_frame(
            fg_rgb=fg_rgb,
            activity=activity,
            mono=mono,
            grey=grey,
            style=st,
            base_rgb=base_rgb,
            base_brightness=base_brightness,
        )


# ---------------------------------------------------------------------------
# 5. BriansBrainSim (3-State Firing / Dying / Off Cellular Automaton)
# ---------------------------------------------------------------------------


class BriansBrainSim(BaseSimulation):
    """Brian's Brain 3-state cellular automaton (0=Off, 1=On, 2=Dying)."""

    def __init__(
        self,
        height: int,
        width: int,
        density: float = 0.25,
        initial_state: np.ndarray | Sequence[Sequence[int]] | None = None,
        empty_max: int = 5,
        seed: int | None = None,
    ) -> None:
        super().__init__(height, width)
        self.empty_max = int(empty_max)
        self._rng = np.random.default_rng(seed)

        if initial_state is not None:
            arr = np.asarray(initial_state)
            if arr.shape != (self.height, self.width):
                raise ValueError(
                    f"initial_state shape must be {(self.height, self.width)}, "
                    f"got {arr.shape}"
                )
            if not np.all((arr == 0) | (arr == 1) | (arr == 2)):
                raise ValueError("Brian's Brain initial_state values must be in {0, 1, 2}")
            self.grid = arr.astype(np.uint8, copy=True)
        else:
            p = max(0.0, min(1.0, float(density)))
            self.grid = (self._rng.random((self.height, self.width)) < p).astype(
                np.uint8
            )

        self._empty_count: int = 0

    def step(self) -> np.ndarray:
        on_neighbors = _moore_neighbor_sum((self.grid == 1).astype(np.uint8))
        next_grid = np.zeros((self.height, self.width), dtype=np.uint8)
        next_grid[(self.grid == 0) & (on_neighbors == 2)] = 1
        next_grid[self.grid == 1] = 2

        self.grid = next_grid
        self.step_count += 1

        if not np.any(self.grid):
            self._empty_count += 1
        else:
            self._empty_count = 0

        if not self.halted and self.empty_max > 0 and self._empty_count >= self.empty_max:
            self.halted = True
            self.halt_reason = "empty"

        return self.grid.copy()

    def render(
        self,
        style: FrameStyle | None = None,
        base_rgb: np.ndarray | None = None,
        base_brightness: np.ndarray | None = None,
    ) -> RenderedFrame:
        st = style if style is not None else FrameStyle()
        on_mask = self.grid == 1
        dying_mask = self.grid == 2

        fg_rgb = np.zeros((self.height, self.width, 3), dtype=np.uint8)

        # Firing cells: bright palette / white-cyan (or explicit fg_color)
        if st.fg_color is not None:
            fg_rgb[on_mask] = np.asarray(st.fg_color, dtype=np.uint8)
        elif st.palette == "mono":
            fg_rgb[on_mask] = (255, 255, 255)
        elif st.palette in ("cyber", "ocean"):
            fg_rgb[on_mask] = (175, 255, 255)
        else:
            on_palette = _render_palette_fg(
                self.height,
                self.width,
                np.ones((self.height, self.width), dtype=np.int32),
                self.step_count,
                st,
                live_mask=on_mask,
                active_mask=on_mask,
            )
            fg_rgb[on_mask] = on_palette[on_mask]

        # Dying cells: warm contrasting ember / magenta
        if st.palette == "mono":
            fg_rgb[dying_mask] = (150, 150, 150)
        elif st.palette == "fire":
            fg_rgb[dying_mask] = (210, 30, 0)
        elif st.palette == "ocean":
            fg_rgb[dying_mask] = (130, 45, 255)
        elif st.palette == "matrix":
            fg_rgb[dying_mask] = (0, 150, 35)
        else:
            fg_rgb[dying_mask] = (255, 50, 145)

        activity = np.zeros((self.height, self.width), dtype=np.float32)
        activity[on_mask] = 1.0
        activity[dying_mask] = 0.55

        mono = on_mask.astype(np.uint8)
        grey = np.zeros((self.height, self.width), dtype=np.uint8)
        grey[on_mask] = 255
        grey[dying_mask] = 140

        return self._composite_frame(
            fg_rgb=fg_rgb,
            activity=activity,
            mono=mono,
            grey=grey,
            style=st,
            base_rgb=base_rgb,
            base_brightness=base_brightness,
        )


# ---------------------------------------------------------------------------
# 6. GenerationsSim (General Multi-State Generations CA, default Star Wars)
# ---------------------------------------------------------------------------


class GenerationsSim(BaseSimulation):
    """General Generations cellular automaton (S/B/C, default Star Wars 345/2/4)."""

    def __init__(
        self,
        height: int,
        width: int,
        s_rule: Iterable[int] = (3, 4, 5),
        b_rule: Iterable[int] = (2,),
        num_states: int = 4,
        density: float = 0.25,
        initial_state: np.ndarray | Sequence[Sequence[int]] | None = None,
        empty_max: int = 5,
        seed: int | None = None,
    ) -> None:
        if int(num_states) < 3:
            raise ValueError(f"num_states must be >= 3, got {num_states!r}")
        super().__init__(height, width)
        self.s_rule: tuple[int, ...] = tuple(int(x) for x in s_rule)
        self.b_rule: tuple[int, ...] = tuple(int(x) for x in b_rule)
        self.num_states: int = int(num_states)
        self.empty_max: int = int(empty_max)
        self._rng = np.random.default_rng(seed)

        self._s_lut = np.zeros(9, dtype=bool)
        self._b_lut = np.zeros(9, dtype=bool)
        for n in self.s_rule:
            if 0 <= n <= 8:
                self._s_lut[n] = True
        for n in self.b_rule:
            if 0 <= n <= 8:
                self._b_lut[n] = True

        if initial_state is not None:
            arr = np.asarray(initial_state)
            if arr.shape != (self.height, self.width):
                raise ValueError(
                    f"initial_state shape must be {(self.height, self.width)}, "
                    f"got {arr.shape}"
                )
            if np.any((arr < 0) | (arr >= self.num_states)):
                raise ValueError(
                    f"Generations initial_state values must be in 0..{self.num_states - 1}"
                )
            self.grid = arr.astype(np.uint8, copy=True)
        else:
            p = max(0.0, min(1.0, float(density)))
            self.grid = (self._rng.random((self.height, self.width)) < p).astype(
                np.uint8
            )

        self._empty_count: int = 0

    def step(self) -> np.ndarray:
        alive_neighbors = _moore_neighbor_sum((self.grid == 1).astype(np.uint8))
        next_grid = np.zeros((self.height, self.width), dtype=np.uint8)

        dead_mask = self.grid == 0
        alive_mask = self.grid == 1
        decay_mask = self.grid >= 2

        next_grid[dead_mask & self._b_lut[alive_neighbors]] = 1
        next_grid[alive_mask & self._s_lut[alive_neighbors]] = 1
        next_grid[alive_mask & ~self._s_lut[alive_neighbors]] = 2
        next_grid[decay_mask] = (self.grid[decay_mask] + 1) % self.num_states

        self.grid = next_grid
        self.step_count += 1

        if not np.any(self.grid):
            self._empty_count += 1
        else:
            self._empty_count = 0

        if not self.halted and self.empty_max > 0 and self._empty_count >= self.empty_max:
            self.halted = True
            self.halt_reason = "empty"

        return self.grid.copy()

    def render(
        self,
        style: FrameStyle | None = None,
        base_rgb: np.ndarray | None = None,
        base_brightness: np.ndarray | None = None,
    ) -> RenderedFrame:
        st = style if style is not None else FrameStyle()
        active_mask = self.grid > 0
        alive_mask = self.grid == 1

        activity = np.zeros((self.height, self.width), dtype=np.float32)
        if np.any(active_mask):
            activity[active_mask] = (
                (self.num_states - self.grid[active_mask]).astype(np.float32)
                / float(self.num_states - 1)
            )

        # Normalized stage progress across active states: 0.0 (alive) -> 1.0 (final ember)
        stage_frac = np.where(
            active_mask,
            (self.grid.astype(np.float32) - 1.0) / float(max(1, self.num_states - 2)),
            0.0,
        )

        fg_rgb = np.zeros((self.height, self.width, 3), dtype=np.uint8)
        if st.fg_color is not None:
            fg_rgb[active_mask] = np.asarray(st.fg_color, dtype=np.uint8)
        elif st.palette == "mono":
            fg_rgb[active_mask] = (255, 255, 255)
        elif st.palette == "rainbow":
            row_norm, col_norm = _spatial_coords(self.height, self.width)
            hue = (
                col_norm * 0.5
                + row_norm * 0.25
                + float(self.step_count) * st.rainbow_speed
                + stage_frac * 0.35
            ) % 1.0
            sat = np.where(alive_mask, 0.75, 1.0).astype(np.float32)
            full_rgb = hsv_to_rgb_array(hue, sat, np.ones_like(hue))
            fg_rgb[active_mask] = full_rgb[active_mask]
        elif st.palette == "cyber":
            full_rgb = _interpolate_stops(
                stage_frac,
                [(140, 255, 255), (0, 210, 255), (155, 45, 255), (255, 25, 145)],
            )
            fg_rgb[active_mask] = full_rgb[active_mask]
        elif st.palette == "neon":
            full_rgb = _interpolate_stops(
                stage_frac,
                [(90, 255, 230), (255, 225, 0), (255, 25, 175), (135, 0, 255)],
            )
            fg_rgb[active_mask] = full_rgb[active_mask]
        elif st.palette == "fire":
            full_rgb = _interpolate_stops(
                stage_frac,
                [(255, 255, 195), (255, 185, 20), (255, 75, 0), (195, 15, 20)],
            )
            fg_rgb[active_mask] = full_rgb[active_mask]
        elif st.palette == "ocean":
            full_rgb = _interpolate_stops(
                stage_frac,
                [(165, 255, 245), (0, 215, 255), (0, 110, 255), (25, 35, 205)],
            )
            fg_rgb[active_mask] = full_rgb[active_mask]
        else:  # "matrix"
            full_rgb = _interpolate_stops(
                stage_frac,
                [(200, 255, 200), (35, 255, 75), (0, 195, 40), (0, 130, 25)],
            )
            fg_rgb[active_mask] = full_rgb[active_mask]

        if st.birth_color is not None:
            fg_rgb[alive_mask] = np.asarray(st.birth_color, dtype=np.uint8)

        mono = alive_mask.astype(np.uint8)
        grey = np.clip(np.rint(activity * 255.0), 0.0, 255.0).astype(np.uint8)

        return self._composite_frame(
            fg_rgb=fg_rgb,
            activity=activity,
            mono=mono,
            grey=grey,
            style=st,
            base_rgb=base_rgb,
            base_brightness=base_brightness,
        )


# ---------------------------------------------------------------------------
# 7. Elementary1DSim (Wolfram 1D Elementary CA, Scrolling History)
# ---------------------------------------------------------------------------


class Elementary1DSim(BaseSimulation):
    """Exact Wolfram 1D Elementary CA (rules 0..255) scrolling upward across ``(H, W)``."""

    def __init__(
        self,
        height: int,
        width: int,
        rule_number: int = 30,
        initial_row: np.ndarray | Sequence[int] | None = None,
        seed_mode: str = "center",
        seed: int | None = None,
    ) -> None:
        rule_int = int(rule_number)
        if not (0 <= rule_int <= 255):
            raise ValueError(f"rule_number must be in 0..255, got {rule_number!r}")
        super().__init__(height, width)
        self.rule_number: int = rule_int
        self.seed_mode: str = seed_mode
        self._rng = np.random.default_rng(seed)

        if initial_row is not None:
            row_arr = np.asarray(initial_row)
            if row_arr.ndim != 1 or row_arr.shape[0] != self.width:
                raise ValueError(
                    f"initial_row must be 1D of length {self.width}, got shape {row_arr.shape}"
                )
            row = (row_arr != 0).astype(np.uint8)
        else:
            row = np.zeros(self.width, dtype=np.uint8)
            if seed_mode == "center":
                row[self.width // 2] = 1
            elif seed_mode == "left":
                row[0] = 1
            elif seed_mode == "right":
                row[self.width - 1] = 1
            elif seed_mode == "random":
                row = self._rng.integers(0, 2, size=self.width, dtype=np.uint8)
            else:
                raise ValueError(
                    f"Unknown seed_mode {seed_mode!r}. "
                    "Choose from ('center', 'random', 'left', 'right')."
                )

        self.grid = np.zeros((self.height, self.width), dtype=np.uint8)
        self.grid[-1] = row
        self._row_age: np.ndarray = np.zeros(self.height, dtype=np.int32)
        self._row_age[-1] = 1

    def step(self) -> np.ndarray:
        cur = self.grid[-1]
        left = np.roll(cur, 1)
        right = np.roll(cur, -1)
        pattern = (left << 2) | (cur << 1) | right
        next_row = ((self.rule_number >> pattern) & 1).astype(np.uint8)

        if self.height > 1:
            self.grid[:-1] = self.grid[1:]
            self._row_age[:-1] = np.where(
                self._row_age[1:] > 0, self._row_age[1:] + 1, 0
            )
        self.grid[-1] = next_row
        self._row_age[-1] = 1
        self.step_count += 1

        return self.grid.copy()

    def render(
        self,
        style: FrameStyle | None = None,
        base_rgb: np.ndarray | None = None,
        base_brightness: np.ndarray | None = None,
    ) -> RenderedFrame:
        st = style if style is not None else FrameStyle()
        live_mask = self.grid == 1
        age_map = np.where(live_mask, self._row_age[:, None], 0).astype(np.int32)

        fg_rgb = _render_palette_fg(
            self.height,
            self.width,
            age_map,
            self.step_count,
            st,
            live_mask=live_mask,
            active_mask=live_mask,
        )
        activity = live_mask.astype(np.float32)
        mono = self.grid.copy()
        grey = (self.grid * 255).astype(np.uint8)

        return self._composite_frame(
            fg_rgb=fg_rgb,
            activity=activity,
            mono=mono,
            grey=grey,
            style=st,
            base_rgb=base_rgb,
            base_brightness=base_brightness,
        )


__all__ = [
    "PALETTES",
    "BML_EMPTY",
    "BML_RED_RIGHT",
    "BML_BLUE_DOWN",
    "HPP_EMPTY",
    "HPP_W",
    "HPP_E",
    "HPP_S",
    "HPP_N",
    "HPP_WE_COLLIDE",
    "HPP_NS_COLLIDE",
    "GOF_PATTERNS_RELATIVE",
    "FrameStyle",
    "RenderedFrame",
    "BaseSimulation",
    "OuterTotalisticSim",
    "InnerTotalisticSim",
    "BMLTrafficSim",
    "HPPLatticeGasSim",
    "BriansBrainSim",
    "GenerationsSim",
    "Elementary1DSim",
    "hsv_to_rgb_array",
    "place_pattern_centered",
]
