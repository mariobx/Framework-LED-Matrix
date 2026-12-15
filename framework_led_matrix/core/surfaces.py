"""Pluggable display surfaces and Unified 3-Module Input Deck layer.

Provides a uniform ``DisplaySurface`` abstraction across:
- ``LedMatrixSurface``: Left, right, or both 34x9 Framework LED Matrix modules.
- ``KeyboardSurface``: Framework Laptop 16 ANSI RGB Keyboard (6x16 logical grid
  projected onto physical QMK LED coordinates) with solid, live OpenRGB
  (``bg_source="current"``), or JSON snapshot (``bg_source="file"``) base layers
  and v0.3.3 hardware per-key brightness (plus v0.3.2 software fallback).
- ``UnifiedDeckSurface``: Seamless 34x34 3-module canvas spanning Left LED Matrix
  (cols 0..8), ANSI RGB Keyboard (cols 9..24, 6 vertical row bands covering rows
  0..33 with max-activity projection), and Right LED Matrix (cols 25..33).

Hardware safety invariants:
- Strictly delegates LED matrix I/O to ``led_commands`` (VID:PID 32AC:0020;
  bootloader command 0x02 forbidden) and keyboard I/O to ``keyboard_hid``
  (VID:PID 32AC:0012).
- Never writes EEPROM (``save=False`` everywhere); all live animation frames are
  RAM-only.
- Each surface strictly restores/resets only the device(s) it owns on ``close()``.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
import logging
import pathlib
from typing import Sequence, TypeVar

import numpy as np

from framework_led_matrix.core import keyboard_hid, led_commands
from framework_led_matrix.core.keyboard_hid import (
    FW16Keyboard,
    KeyboardState,
    LedInfo,
)
from framework_led_matrix.core.led_commands import HEIGHT, WIDTH
from framework_led_matrix.simulations.engine import RenderedFrame

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

TARGETS: tuple[str, ...] = ("ledmatrix", "keyboard", "deck")
BG_SOURCES: tuple[str, ...] = ("solid", "current", "file")
_VALID_WHICH: tuple[str, ...] = ("left", "right", "both")

KEYBOARD_GRID_ROWS: int = 6
KEYBOARD_GRID_COLS: int = 16

DECK_HEIGHT: int = HEIGHT  # 34
DECK_WIDTH: int = WIDTH + KEYBOARD_GRID_COLS + WIDTH  # 9 + 16 + 9 = 34

_DECK_KB_COL_START: int = WIDTH  # 9
_DECK_RIGHT_COL_START: int = WIDTH + KEYBOARD_GRID_COLS  # 25

_T = TypeVar("_T")
_SurfaceT = TypeVar("_SurfaceT", bound="DisplaySurface")


# ---------------------------------------------------------------------------
# Internal Helpers
# ---------------------------------------------------------------------------


def _clamp_u8(value: int, name: str = "value") -> int:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be an integer in 0..255, not bool")
    return max(0, min(255, int(value)))


def _clamp_rgb(color: Sequence[int]) -> tuple[int, int, int]:
    if len(color) != 3:
        raise ValueError(f"RGB color must be a 3-tuple, got {color!r}")
    return (
        _clamp_u8(color[0], "bg_color[0]"),
        _clamp_u8(color[1], "bg_color[1]"),
        _clamp_u8(color[2], "bg_color[2]"),
    )


def _fit_led_list(items: Sequence[_T], target_len: int, fill: _T) -> list[_T]:
    if len(items) >= target_len:
        return list(items[:target_len])
    return list(items) + [fill] * (target_len - len(items))


def _fit_2d_array(arr: np.ndarray, target_h: int, target_w: int) -> np.ndarray:
    """Validate and nearest-neighbor fit a 2D array to ``(target_h, target_w)``."""
    data = np.asarray(arr)
    if data.ndim != 2:
        raise ValueError(f"Expected a 2D array, got shape {data.shape}")
    src_h, src_w = data.shape
    if src_h < 1 or src_w < 1:
        raise ValueError(f"Array dimensions must be >= 1, got shape {data.shape}")
    if src_h == target_h and src_w == target_w:
        return data
    row_idx = (np.arange(target_h, dtype=np.intp) * src_h) // target_h
    col_idx = (np.arange(target_w, dtype=np.intp) * src_w) // target_w
    return data[np.ix_(row_idx, col_idx)]


def _fit_rgb_array(arr: np.ndarray, target_h: int, target_w: int) -> np.ndarray:
    """Validate and nearest-neighbor fit an RGB array to ``(target_h, target_w, 3)``."""
    data = np.asarray(arr)
    if data.ndim != 3 or data.shape[2] != 3:
        raise ValueError(f"Expected an (H, W, 3) RGB array, got shape {data.shape}")
    src_h, src_w, _ = data.shape
    if src_h < 1 or src_w < 1:
        raise ValueError(f"RGB array dimensions must be >= 1, got shape {data.shape}")
    if src_h == target_h and src_w == target_w:
        return data
    row_idx = (np.arange(target_h, dtype=np.intp) * src_h) // target_h
    col_idx = (np.arange(target_w, dtype=np.intp) * src_w) // target_w
    return data[row_idx[:, None], col_idx[None, :]]


def _stop_animation_for_which(which: str) -> None:
    """Stop built-in LED matrix animation strictly for ``which``."""
    if which == "both":
        led_commands.stop_animation()
    else:
        led_commands.send_command(
            led_commands.COMMANDS["animate"], [0], which=which
        )


def _compute_led_to_cell(
    leds: Sequence[LedInfo],
    grid_rows: int,
    grid_cols: int,
) -> list[tuple[int, int]]:
    """Map physical LED ``(x, y)`` coordinates onto ``(0..grid_rows-1, 0..grid_cols-1)``."""
    if not leds:
        return []
    max_x = max(led.x for led in leds)
    max_y = max(led.y for led in leds)
    row_span = max(0, grid_rows - 1)
    col_span = max(0, grid_cols - 1)

    mapping: list[tuple[int, int]] = []
    for led in leds:
        nx = max(0.0, min(1.0, led.x / max_x)) if max_x > 0 else 0.0
        ny = max(0.0, min(1.0, led.y / max_y)) if max_y > 0 else 0.0
        r = min(row_span, max(0, int(round(ny * row_span))))
        c = min(col_span, max(0, int(round(nx * col_span))))
        mapping.append((r, c))
    return mapping


def _compute_led_to_deck_region(
    leds: Sequence[LedInfo],
    deck_height: int = DECK_HEIGHT,
    kb_rows: int = KEYBOARD_GRID_ROWS,
    kb_cols: int = KEYBOARD_GRID_COLS,
    kb_col_start: int = _DECK_KB_COL_START,
) -> list[tuple[int, int, int]]:
    """Map each physical LED onto a deck vertical band ``(r0, r1, col)``.

    Partitions ``0..deck_height`` across ``kb_rows`` contiguous non-overlapping
    bands so every row of the 34-row deck maps cleanly onto the adjacent physical
    keyboard row with zero gaps.
    """
    if not leds:
        return []
    max_x = max(led.x for led in leds)
    max_y = max(led.y for led in leds)
    row_span = max(0, kb_rows - 1)
    col_span = max(0, kb_cols - 1)

    regions: list[tuple[int, int, int]] = []
    for led in leds:
        nx = max(0.0, min(1.0, led.x / max_x)) if max_x > 0 else 0.0
        ny = max(0.0, min(1.0, led.y / max_y)) if max_y > 0 else 0.0
        kb_row = min(row_span, max(0, int(round(ny * row_span))))
        r0 = (kb_row * deck_height) // kb_rows
        r1 = max(r0 + 1, ((kb_row + 1) * deck_height) // kb_rows)
        r1 = min(deck_height, r1)
        c = kb_col_start + min(col_span, max(0, int(round(nx * col_span))))
        regions.append((r0, r1, c))
    return regions


def _composite_led(
    base_rgb: tuple[int, int, int],
    base_bri: int,
    fg_r: int,
    fg_g: int,
    fg_b: int,
    fg_bri: int,
    activity: float,
) -> tuple[tuple[int, int, int], int]:
    """Composite pure foreground RGB & target brightness over a per-LED base layer."""
    if activity <= 0.0:
        return base_rgb, base_bri
    if activity >= 1.0:
        return (fg_r, fg_g, fg_b), fg_bri
    inv = 1.0 - activity
    out_rgb = (
        max(0, min(255, int(round(base_rgb[0] * inv + fg_r * activity)))),
        max(0, min(255, int(round(base_rgb[1] * inv + fg_g * activity)))),
        max(0, min(255, int(round(base_rgb[2] * inv + fg_b * activity)))),
    )
    out_bri = max(0, min(255, int(round(base_bri * inv + fg_bri * activity))))
    return out_rgb, out_bri


# ---------------------------------------------------------------------------
# Base DisplaySurface
# ---------------------------------------------------------------------------


class DisplaySurface(ABC):
    """Abstract context-managed hardware display surface."""

    name: str
    height: int
    width: int
    supports_rgb: bool
    supports_per_key_brightness: bool

    def __init__(
        self,
        *,
        name: str,
        height: int,
        width: int,
        supports_rgb: bool,
        supports_per_key_brightness: bool = False,
    ) -> None:
        if height < 1 or width < 1:
            raise ValueError(
                f"Surface dimensions must be >= 1, got ({height}, {width})"
            )
        self.name = name
        self.height = int(height)
        self.width = int(width)
        self.supports_rgb = bool(supports_rgb)
        self.supports_per_key_brightness = bool(supports_per_key_brightness)
        self._is_open: bool = False

    @property
    def is_open(self) -> bool:
        """Whether this surface has been opened and not yet closed."""
        return self._is_open

    @abstractmethod
    def open(self: _SurfaceT) -> _SurfaceT:
        """Open hardware handle(s) and capture initial state (idempotent)."""

    @abstractmethod
    def close(self) -> None:
        """Restore/reset owned hardware device(s) and release handles (idempotent)."""

    def __enter__(self: _SurfaceT) -> _SurfaceT:
        return self.open()

    def __exit__(self, exc_type: object, exc_val: object, exc_tb: object) -> None:
        self.close()

    @abstractmethod
    def render(self, frame: RenderedFrame) -> None:
        """Render a multi-channel ``RenderedFrame`` onto the hardware surface."""

    @abstractmethod
    def clear(self) -> None:
        """Blank the owned display surface without touching other devices."""


# ---------------------------------------------------------------------------
# 1. LedMatrixSurface
# ---------------------------------------------------------------------------


class LedMatrixSurface(DisplaySurface):
    """Display surface targeting Left, Right, or Both 34x9 Framework LED Matrices."""

    def __init__(
        self,
        which: str = "both",
        greyscale: bool = False,
    ) -> None:
        if which not in _VALID_WHICH:
            raise ValueError(
                f"Invalid LED matrix selector {which!r}. Expected one of {_VALID_WHICH}."
            )
        super().__init__(
            name="ledmatrix",
            height=HEIGHT,
            width=WIDTH,
            supports_rgb=False,
            supports_per_key_brightness=False,
        )
        self.which: str = which
        self.greyscale: bool = bool(greyscale)

    def open(self) -> LedMatrixSurface:
        if self._is_open:
            return self
        _stop_animation_for_which(self.which)
        self._is_open = True
        return self

    def render(self, frame: RenderedFrame) -> None:
        if self.greyscale:
            grid = _fit_2d_array(frame.grey, self.height, self.width)
            led_commands.draw_greyscale_on_board(grid.tolist(), which=self.which)
        else:
            grid = _fit_2d_array(frame.mono, self.height, self.width)
            led_commands.draw_matrix_on_board(grid.tolist(), which=self.which)

    def clear(self) -> None:
        blank = [[0] * WIDTH for _ in range(HEIGHT)]
        led_commands.draw_matrix_on_board(blank, which=self.which)

    def close(self) -> None:
        if not self._is_open:
            return
        self._is_open = False
        try:
            self.clear()
        except Exception as exc:
            logger.warning("LedMatrixSurface: error clearing %s: %s", self.which, exc)
        try:
            _stop_animation_for_which(self.which)
        except Exception as exc:
            logger.warning(
                "LedMatrixSurface: error stopping animation on %s: %s",
                self.which,
                exc,
            )
        try:
            led_commands.close_modules()
        except Exception as exc:
            logger.warning("LedMatrixSurface: error closing serial modules: %s", exc)


# ---------------------------------------------------------------------------
# 2. KeyboardSurface
# ---------------------------------------------------------------------------


class KeyboardSurface(DisplaySurface):
    """Display surface for the Framework Laptop 16 ANSI RGB Keyboard."""

    def __init__(
        self,
        kb: FW16Keyboard | None = None,
        dev: str | None = None,
        grid_rows: int = KEYBOARD_GRID_ROWS,
        grid_cols: int = KEYBOARD_GRID_COLS,
        bg_source: str = "solid",
        bg_file: str | pathlib.Path | None = None,
        bg_color: tuple[int, int, int] = (20, 10, 40),
        bg_brightness: int = 55,
        fg_brightness: int = 255,
        restore_on_close: bool = True,
    ) -> None:
        if bg_source not in BG_SOURCES:
            raise ValueError(
                f"Invalid bg_source {bg_source!r}. Expected one of {BG_SOURCES}."
            )
        if bg_source == "file" and bg_file is None:
            raise ValueError("bg_file must be provided when bg_source='file'")

        super().__init__(
            name="keyboard",
            height=int(grid_rows),
            width=int(grid_cols),
            supports_rgb=True,
            supports_per_key_brightness=False,
        )
        self._kb: FW16Keyboard | None = kb
        self._owns_kb: bool = False
        self.dev: str | None = dev
        self.bg_source: str = bg_source
        self.bg_file: pathlib.Path | None = (
            pathlib.Path(bg_file) if bg_file is not None else None
        )
        self.bg_color: tuple[int, int, int] = _clamp_rgb(bg_color)
        self.bg_brightness: int = _clamp_u8(bg_brightness, "bg_brightness")
        self.fg_brightness: int = _clamp_u8(fg_brightness, "fg_brightness")
        self.restore_on_close: bool = bool(restore_on_close)

        self._saved_state: KeyboardState | None = None
        self._leds_info: list[LedInfo] = []
        self.led_to_cell: list[tuple[int, int]] = []
        self._base_led_colors: list[tuple[int, int, int]] = []
        self._base_led_brightness: list[int] = []

    def _build_base_layer(
        self,
        led_count: int,
        saved_state: KeyboardState,
        snapshot: dict[str, object] | None = None,
    ) -> tuple[list[tuple[int, int, int]], list[int]]:
        if self.bg_source == "current":
            colors = _fit_led_list(saved_state.direct_colors, led_count, (0, 0, 0))
            if saved_state.per_key_brightness is not None:
                brightness = _fit_led_list(
                    [int(b) for b in saved_state.per_key_brightness],
                    led_count,
                    255,
                )
            else:
                brightness = [255] * led_count
            return colors, brightness

        if self.bg_source == "file":
            assert snapshot is not None
            raw_colors = snapshot["colors"]
            assert isinstance(raw_colors, list)
            parsed_colors = [
                (int(c[0]), int(c[1]), int(c[2])) for c in raw_colors
            ]
            colors = _fit_led_list(parsed_colors, led_count, (0, 0, 0))
            raw_pkb = snapshot["per_key_brightness"]
            if raw_pkb is not None:
                assert isinstance(raw_pkb, list)
                brightness = _fit_led_list([int(b) for b in raw_pkb], led_count, 255)
            else:
                brightness = [255] * led_count
            return colors, brightness

        # bg_source == "solid"
        return [self.bg_color] * led_count, [self.bg_brightness] * led_count

    def open(self) -> KeyboardSurface:
        if self._is_open:
            return self

        snapshot: dict[str, object] | None = None
        if self.bg_source == "file":
            assert self.bg_file is not None
            snapshot = keyboard_hid.load_snapshot(self.bg_file)

        created_kb = False
        if self._kb is None:
            self._kb = keyboard_hid.FW16Keyboard(dev=self.dev)
            self._owns_kb = True
            created_kb = True
        else:
            self._owns_kb = False

        entered_direct = False
        try:
            self.supports_per_key_brightness = bool(self._kb.supports_ext_brightness)
            self._saved_state = self._kb.capture_state()
            self._leds_info = self._kb.get_leds_info()
            led_count = len(self._leds_info)

            self.led_to_cell = _compute_led_to_cell(
                self._leds_info, self.height, self.width
            )
            (
                self._base_led_colors,
                self._base_led_brightness,
            ) = self._build_base_layer(led_count, self._saved_state, snapshot=snapshot)

            self._kb.set_direct_mode()
            entered_direct = True
            if self.supports_per_key_brightness:
                self._kb.set_per_key_brightness(self._base_led_brightness)

            self._is_open = True
            return self
        except Exception:
            if (
                entered_direct
                and self.restore_on_close
                and self._saved_state is not None
                and self._kb is not None
            ):
                try:
                    self._kb.restore_state(self._saved_state)
                except Exception as restore_exc:
                    logger.warning(
                        "KeyboardSurface: failed to restore state after open error: %s",
                        restore_exc,
                    )
            if created_kb and self._kb is not None:
                try:
                    self._kb.close()
                finally:
                    self._kb = None
                    self._owns_kb = False
            self._saved_state = None
            self._leds_info = []
            self.led_to_cell = []
            self._base_led_colors = []
            self._base_led_brightness = []
            raise

    def _send_composited(
        self,
        colors: list[tuple[int, int, int]],
        brightness: list[int],
    ) -> None:
        assert self._kb is not None
        if self.supports_per_key_brightness:
            self._kb.set_frame(colors)
            self._kb.set_per_key_brightness(brightness)
        else:
            scaled: list[tuple[int, int, int]] = []
            for (r, g, b), bri in zip(colors, brightness):
                if bri >= 255:
                    scaled.append((r, g, b))
                elif bri <= 0:
                    scaled.append((0, 0, 0))
                else:
                    scale = bri / 255.0
                    scaled.append(
                        (
                            max(0, min(255, int(round(r * scale)))),
                            max(0, min(255, int(round(g * scale)))),
                            max(0, min(255, int(round(b * scale)))),
                        )
                    )
            self._kb.set_frame(scaled)

    def render(self, frame: RenderedFrame) -> None:
        if not self._is_open or self._kb is None:
            raise RuntimeError(
                "KeyboardSurface is not open; call open() or use a 'with' block before render()."
            )
        fg_arr = _fit_rgb_array(frame.fg_rgb, self.height, self.width)
        act_arr = np.clip(
            _fit_2d_array(frame.activity, self.height, self.width).astype(
                np.float32, copy=False
            ),
            0.0,
            1.0,
        )

        out_colors: list[tuple[int, int, int]] = []
        out_brightness: list[int] = []
        fg_bri = self.fg_brightness

        for i, (r, c) in enumerate(self.led_to_cell):
            a = float(act_arr[r, c])
            rgb, bri = _composite_led(
                base_rgb=self._base_led_colors[i],
                base_bri=self._base_led_brightness[i],
                fg_r=int(fg_arr[r, c, 0]),
                fg_g=int(fg_arr[r, c, 1]),
                fg_b=int(fg_arr[r, c, 2]),
                fg_bri=fg_bri,
                activity=a,
            )
            out_colors.append(rgb)
            out_brightness.append(bri)

        self._send_composited(out_colors, out_brightness)

    def clear(self) -> None:
        if not self._is_open or self._kb is None:
            raise RuntimeError(
                "KeyboardSurface is not open; call open() or use a 'with' block before clear()."
            )
        led_count = len(self._base_led_colors) or self._kb.led_count
        self._kb.set_frame([(0, 0, 0)] * led_count)
        if self.supports_per_key_brightness:
            self._kb.fill_per_key_brightness(255)

    def close(self) -> None:
        if not self._is_open:
            return
        kb = self._kb
        saved = self._saved_state
        owns_kb = self._owns_kb
        try:
            if kb is not None and self.restore_on_close and saved is not None:
                kb.restore_state(saved)
        finally:
            self._is_open = False
            self._saved_state = None
            if kb is not None and owns_kb:
                try:
                    kb.close()
                finally:
                    self._kb = None
                    self._owns_kb = False


# ---------------------------------------------------------------------------
# 3. UnifiedDeckSurface (Left Matrix + RGB Keyboard + Right Matrix = 34x34)
# ---------------------------------------------------------------------------


class UnifiedDeckSurface(DisplaySurface):
    """Unified 34x34 3-module input deck surface (Left Matrix + Keyboard + Right Matrix)."""

    def __init__(
        self,
        kb: FW16Keyboard | None = None,
        dev: str | None = None,
        greyscale_matrix: bool = False,
        bg_source: str = "solid",
        bg_file: str | pathlib.Path | None = None,
        bg_color: tuple[int, int, int] = (20, 10, 40),
        bg_brightness: int = 55,
        fg_brightness: int = 255,
        restore_on_close: bool = True,
    ) -> None:
        super().__init__(
            name="deck",
            height=DECK_HEIGHT,
            width=DECK_WIDTH,
            supports_rgb=True,
            supports_per_key_brightness=False,
        )
        self.greyscale_matrix: bool = bool(greyscale_matrix)
        self._matrix_surface = LedMatrixSurface(
            which="both",
            greyscale=self.greyscale_matrix,
        )
        self._keyboard_surface = KeyboardSurface(
            kb=kb,
            dev=dev,
            grid_rows=KEYBOARD_GRID_ROWS,
            grid_cols=KEYBOARD_GRID_COLS,
            bg_source=bg_source,
            bg_file=bg_file,
            bg_color=bg_color,
            bg_brightness=bg_brightness,
            fg_brightness=fg_brightness,
            restore_on_close=restore_on_close,
        )
        self.bg_source: str = self._keyboard_surface.bg_source
        self.bg_file: pathlib.Path | None = self._keyboard_surface.bg_file
        self.bg_color: tuple[int, int, int] = self._keyboard_surface.bg_color
        self.bg_brightness: int = self._keyboard_surface.bg_brightness
        self.fg_brightness: int = self._keyboard_surface.fg_brightness
        self.restore_on_close: bool = self._keyboard_surface.restore_on_close
        self.led_to_deck_region: list[tuple[int, int, int]] = []

    def open(self) -> UnifiedDeckSurface:
        if self._is_open:
            return self

        self._matrix_surface.open()
        try:
            self._keyboard_surface.open()
        except Exception:
            try:
                self._matrix_surface.close()
            except Exception as cleanup_exc:
                logger.warning(
                    "UnifiedDeckSurface: failed to clean up matrices after keyboard open error: %s",
                    cleanup_exc,
                )
            raise

        self.supports_per_key_brightness = (
            self._keyboard_surface.supports_per_key_brightness
        )
        self.led_to_deck_region = _compute_led_to_deck_region(
            self._keyboard_surface._leds_info,
            deck_height=DECK_HEIGHT,
            kb_rows=KEYBOARD_GRID_ROWS,
            kb_cols=KEYBOARD_GRID_COLS,
            kb_col_start=_DECK_KB_COL_START,
        )
        self._is_open = True
        return self

    def render(self, frame: RenderedFrame) -> None:
        if not self._is_open:
            raise RuntimeError(
                "UnifiedDeckSurface is not open; call open() or use a 'with' block before render()."
            )

        # 1. Left & Right LED Matrices (cols 0..8 and cols 25..33, exact 1:1)
        if self.greyscale_matrix:
            mat_arr = _fit_2d_array(frame.grey, DECK_HEIGHT, DECK_WIDTH)
            led_commands.draw_greyscale_on_board(
                mat_arr[:, 0:WIDTH].tolist(), which="left"
            )
            right_payload = mat_arr[:, _DECK_RIGHT_COL_START:DECK_WIDTH].tolist()
        else:
            mat_arr = _fit_2d_array(frame.mono, DECK_HEIGHT, DECK_WIDTH)
            led_commands.draw_matrix_on_board(
                mat_arr[:, 0:WIDTH].tolist(), which="left"
            )
            right_payload = mat_arr[:, _DECK_RIGHT_COL_START:DECK_WIDTH].tolist()

        # 2. Keyboard center span (cols 9..24, max-activity per vertical row band)
        fg_arr = _fit_rgb_array(frame.fg_rgb, DECK_HEIGHT, DECK_WIDTH)
        act_arr = np.clip(
            _fit_2d_array(frame.activity, DECK_HEIGHT, DECK_WIDTH).astype(
                np.float32, copy=False
            ),
            0.0,
            1.0,
        )

        base_colors = self._keyboard_surface._base_led_colors
        base_bri = self._keyboard_surface._base_led_brightness
        fg_bri = self.fg_brightness

        out_colors: list[tuple[int, int, int]] = []
        out_brightness: list[int] = []

        for i, (r0, r1, c) in enumerate(self.led_to_deck_region):
            best_r = r0
            best_a = float(act_arr[r0, c])
            for r in range(r0 + 1, r1):
                val = float(act_arr[r, c])
                if val > best_a:
                    best_a = val
                    best_r = r

            rgb, bri = _composite_led(
                base_rgb=base_colors[i],
                base_bri=base_bri[i],
                fg_r=int(fg_arr[best_r, c, 0]),
                fg_g=int(fg_arr[best_r, c, 1]),
                fg_b=int(fg_arr[best_r, c, 2]),
                fg_bri=fg_bri,
                activity=best_a,
            )
            out_colors.append(rgb)
            out_brightness.append(bri)

        self._keyboard_surface._send_composited(out_colors, out_brightness)

        # 3. Right LED Matrix (cols 25..33)
        if self.greyscale_matrix:
            led_commands.draw_greyscale_on_board(right_payload, which="right")
        else:
            led_commands.draw_matrix_on_board(right_payload, which="right")

    def clear(self) -> None:
        if not self._is_open:
            raise RuntimeError(
                "UnifiedDeckSurface is not open; call open() or use a 'with' block before clear()."
            )
        kb_err: Exception | None = None
        try:
            self._keyboard_surface.clear()
        except Exception as exc:
            kb_err = exc
        self._matrix_surface.clear()
        if kb_err is not None:
            raise kb_err

    def close(self) -> None:
        if not self._is_open:
            return
        self._is_open = False
        try:
            self._keyboard_surface.close()
        except Exception as exc:
            logger.warning(
                "UnifiedDeckSurface: error closing keyboard surface: %s", exc
            )
        try:
            self._matrix_surface.close()
        except Exception as exc:
            logger.warning(
                "UnifiedDeckSurface: error closing LED matrix surface: %s", exc
            )


# ---------------------------------------------------------------------------
# Factory Function
# ---------------------------------------------------------------------------


def create_surface(
    target: str = "ledmatrix",
    *,
    which: str = "both",
    greyscale: bool = False,
    kb: FW16Keyboard | None = None,
    dev: str | None = None,
    bg_source: str = "solid",
    bg_file: str | pathlib.Path | None = None,
    bg_color: tuple[int, int, int] = (20, 10, 40),
    bg_brightness: int = 55,
    fg_brightness: int = 255,
    restore_on_close: bool = True,
) -> DisplaySurface:
    """Instantiate a ``DisplaySurface`` for ``target`` in ``('ledmatrix', 'keyboard', 'deck')``."""
    if target not in TARGETS:
        raise ValueError(
            f"Unknown display target {target!r}. Choose from {TARGETS}."
        )
    if target == "ledmatrix":
        return LedMatrixSurface(which=which, greyscale=greyscale)
    if target == "keyboard":
        return KeyboardSurface(
            kb=kb,
            dev=dev,
            bg_source=bg_source,
            bg_file=bg_file,
            bg_color=bg_color,
            bg_brightness=bg_brightness,
            fg_brightness=fg_brightness,
            restore_on_close=restore_on_close,
        )
    return UnifiedDeckSurface(
        kb=kb,
        dev=dev,
        greyscale_matrix=greyscale,
        bg_source=bg_source,
        bg_file=bg_file,
        bg_color=bg_color,
        bg_brightness=bg_brightness,
        fg_brightness=fg_brightness,
        restore_on_close=restore_on_close,
    )


__all__ = [
    "TARGETS",
    "BG_SOURCES",
    "KEYBOARD_GRID_ROWS",
    "KEYBOARD_GRID_COLS",
    "DECK_HEIGHT",
    "DECK_WIDTH",
    "DisplaySurface",
    "LedMatrixSurface",
    "KeyboardSurface",
    "UnifiedDeckSurface",
    "create_surface",
]
