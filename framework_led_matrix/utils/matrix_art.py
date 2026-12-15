"""Creative rendering utilities for the Framework 16 34x9 LED Matrix modules.

Provides:
- 15 crisp 9-column-wide preset pixel icons (:data:`PRESET_ICONS`)
- Binary and greyscale ASCII pixel art parsing and drawing
- Vertical, center-expanding, and greyscale-gradient progress/level bars
- Horizontal and 90-degree vertical scrolling marquee text frame generation and playback
"""

from __future__ import annotations

import math
import threading
import time
from typing import Any, Sequence

from PIL import Image, ImageDraw

from framework_led_matrix.core.led_commands import (
    HEIGHT,
    WIDTH,
    draw_greyscale_on_board,
    draw_matrix_on_board,
    log,
)
from framework_led_matrix.utils.text_rendering import (
    _is_resizable_font,
    _load_font,
    _measure_text,
)

VALID_TARGETS = frozenset({"left", "right", "both"})
_OFF_CHARS = frozenset({".", " ", "_", "0", "\t"})
_ON_CHARS = frozenset({"#", "*", "@", "X", "x", "O", "o", "+"})
_GREY_MULTI_DIGITS = frozenset({"1", "2", "3", "4", "5", "6", "7", "8"})
_ALL_GREY_DIGITS = frozenset({"1", "2", "3", "4", "5", "6", "7", "8", "9"})

# 15 hand-crafted 9-column-wide pixel icons designed to render crisply on a 34x9 LED matrix.
PRESET_ICONS: dict[str, list[str]] = {
    "heart": [
        "..##.##..",
        ".#######.",
        "#########",
        "#########",
        ".#######.",
        "..#####..",
        "...###...",
        "....#....",
    ],
    "skull": [
        "..#####..",
        ".#######.",
        "##..#..##",
        "##..#..##",
        "###.#.###",
        ".#######.",
        "..#####..",
        "..#.#.#..",
    ],
    "smile": [
        "..#####..",
        ".#.....#.",
        "#.#...#.#",
        "#.#...#.#",
        "#.......#",
        "#.#...#.#",
        "#..###..#",
        ".#.....#.",
        "..#####..",
    ],
    "sad": [
        "..#####..",
        ".#.....#.",
        "#.#...#.#",
        "#.#...#.#",
        "#.......#",
        "#..###..#",
        "#.#...#.#",
        ".#.....#.",
        "..#####..",
    ],
    "arrow_up": [
        "....#....",
        "...###...",
        "..#####..",
        ".#######.",
        "#########",
        "...###...",
        "...###...",
        "...###...",
        "...###...",
        "...###...",
        "...###...",
    ],
    "arrow_down": [
        "...###...",
        "...###...",
        "...###...",
        "...###...",
        "...###...",
        "...###...",
        "#########",
        ".#######.",
        "..#####..",
        "...###...",
        "....#....",
    ],
    "arrow_left": [
        "....#....",
        "...##....",
        "..###....",
        ".########",
        "#########",
        ".########",
        "..###....",
        "...##....",
        "....#....",
    ],
    "arrow_right": [
        "....#....",
        "....##...",
        "....###..",
        "########.",
        "#########",
        "########.",
        "....###..",
        "....##...",
        "....#....",
    ],
    "bolt": [
        ".....###.",
        "....###..",
        "...###...",
        "..###....",
        ".#######.",
        ".#######.",
        "....###..",
        "...###...",
        "..###....",
        ".##......",
        ".#.......",
    ],
    "check": [
        "........#",
        ".......##",
        "......##.",
        "#....##..",
        "##..##...",
        ".####....",
        "..##.....",
    ],
    "cross": [
        "##.....##",
        "###...###",
        ".###.###.",
        "..#####..",
        "...###...",
        "..#####..",
        ".###.###.",
        "###...###",
        "##.....##",
    ],
    "music": [
        "...######",
        "...######",
        "...#....#",
        "...#....#",
        "...#....#",
        ".###..###",
        "####.####",
        "####.####",
        ".##...##.",
    ],
    "coffee": [
        "..#..#...",
        ".#..#....",
        "..#..#...",
        ".........",
        "#######..",
        "#.....###",
        "#.....#.#",
        "#.....###",
        "#.....#..",
        ".#####...",
        "#########",
    ],
    "star": [
        "....#....",
        "...###...",
        "#########",
        ".#######.",
        "..#####..",
        ".###.###.",
        "###...###",
        "#.......#",
    ],
    "framework": [
        "...###...",
        ".#..#..#.",
        "..#####..",
        "###...###",
        "###...###",
        "###...###",
        "..#####..",
        ".#..#..#.",
        "...###...",
    ],
}


def _validate_dimensions(height: int, width: int) -> tuple[int, int]:
    if isinstance(height, bool) or not isinstance(height, int) or height < 1:
        raise ValueError(f"height must be a positive integer, got {height!r}")
    if isinstance(width, bool) or not isinstance(width, int) or width < 1:
        raise ValueError(f"width must be a positive integer, got {width!r}")
    return height, width


def _validate_which(which: str) -> str:
    if not isinstance(which, str) or which not in VALID_TARGETS:
        raise ValueError(
            f"Invalid 'which' target {which!r}; expected 'left', 'right', or 'both'."
        )
    return which


def _zero_matrix(height: int, width: int) -> list[list[int]]:
    return [[0] * width for _ in range(height)]


def parse_ascii_art(
    art: str | list[str],
    height: int = HEIGHT,
    width: int = WIDTH,
    center: bool = True,
) -> tuple[list[list[int]], list[list[int]], bool]:
    """Parse ASCII pixel art (or a preset icon name) into binary and greyscale matrices.

    Symbol mapping:
    - ``.``, space, ``_``, ``0`` -> ``0`` (off)
    - ``#``, ``*``, ``@``, ``X``, ``x``, ``O``, ``o``, ``+`` -> ``255`` (on)
    - ``'1'..'9'`` -> linearly scaled brightness ``int(round(int(ch) * 255 / 9))``

    ``is_greyscale`` is set to ``True`` only when multi-level digits ``'1'..'8'``
    appear in the rendered art so binary drawings use the fast ``drawbw`` path.

    Args:
        art: Multiline ASCII string, list of row strings, or a preset name in
            :data:`PRESET_ICONS`.
        height: Target matrix height in rows (default ``34``).
        width: Target matrix width in columns (default ``9``).
        center: Center art vertically and horizontally within ``(height, width)``
            when ``True``; top-left align when ``False``. Oversized art is clipped safely.

    Returns:
        ``(mono_matrix, grey_matrix, is_greyscale)`` where ``mono_matrix`` has
        values in ``{0, 1}`` and ``grey_matrix`` has values in ``0..255``.
    """
    height, width = _validate_dimensions(height, width)

    rows: list[str]
    if isinstance(art, str):
        if "\n" not in art and "\r" not in art:
            preset_key = art.strip().lower().replace("-", "_")
            if preset_key in PRESET_ICONS:
                rows = list(PRESET_ICONS[preset_key])
            else:
                rows = [art] if art else []
        else:
            rows = art.splitlines()
            if center and rows:
                while rows and rows[0] == "":
                    rows.pop(0)
                while rows and rows[-1] == "":
                    rows.pop()
    elif isinstance(art, Sequence):
        rows = []
        for idx, line in enumerate(art):
            if not isinstance(line, str):
                raise ValueError(
                    f"ASCII art row at index {idx} must be a string, got {type(line).__name__}"
                )
            rows.append(line)
    else:
        raise ValueError(
            f"art must be a string or list of strings, got {type(art).__name__}"
        )

    mono = _zero_matrix(height, width)
    grey = _zero_matrix(height, width)
    if not rows:
        return mono, grey, False

    art_h = len(rows)
    art_w = max((len(line) for line in rows), default=0)
    if art_w == 0:
        return mono, grey, False

    row_offset = (height - art_h) // 2 if center else 0
    col_offset = (width - art_w) // 2 if center else 0

    is_greyscale = False
    for r, line in enumerate(rows):
        dest_r = r + row_offset
        if not (0 <= dest_r < height):
            continue
        for c, ch in enumerate(line):
            dest_c = c + col_offset
            if not (0 <= dest_c < width):
                continue

            if ch in _OFF_CHARS:
                val = 0
            elif ch in _ALL_GREY_DIGITS:
                val = int(round(int(ch) * 255 / 9))
                if ch in _GREY_MULTI_DIGITS:
                    is_greyscale = True
            elif ch in _ON_CHARS:
                val = 255
            elif ch.isspace():
                val = 0
            else:
                val = 255

            grey[dest_r][dest_c] = val
            mono[dest_r][dest_c] = 1 if val > 0 else 0

    return mono, grey, is_greyscale


def draw_ascii_art(
    art: str | list[str],
    which: str = "both",
    center: bool = True,
) -> dict[str, Any]:
    """Parse and draw ASCII pixel art or a preset icon onto the LED matrix.

    Uses :func:`draw_greyscale_on_board` when multi-level greyscale digits
    ``'1'..'8'`` are present, otherwise uses fast binary :func:`draw_matrix_on_board`.
    """
    which = _validate_which(which)
    mono, grey, is_greyscale = parse_ascii_art(art, height=HEIGHT, width=WIDTH, center=center)

    if is_greyscale:
        log(f"draw_ascii_art: drawing greyscale matrix to {which}")
        draw_greyscale_on_board(grey, which=which)
    else:
        log(f"draw_ascii_art: drawing binary matrix to {which}")
        draw_matrix_on_board(mono, which=which)

    lit_pixels = sum(1 for row in mono for px in row if px)
    return {
        "width": WIDTH,
        "height": HEIGHT,
        "lit_pixels": lit_pixels,
        "greyscale": is_greyscale,
        "which": which,
    }


def _clamp_percent(percent: float) -> float:
    if isinstance(percent, bool) or not isinstance(percent, (int, float)):
        raise ValueError(f"percent must be a number, got {type(percent).__name__}")
    value = float(percent)
    if math.isnan(value):
        raise ValueError("percent cannot be NaN")
    return max(0.0, min(100.0, value))


def render_progress_bar(
    percent: float,
    style: str = "vertical",
    height: int = HEIGHT,
    width: int = WIDTH,
) -> list[list[int]]:
    """Render a progress/level bar matrix for ``percent`` (clamped to ``0.0..100.0``).

    Styles:
    - ``"vertical"``: bottom-up solid 0/1 fill across ``height`` rows.
    - ``"center"``: symmetric 0/1 expansion outward from the middle row.
    - ``"meter"``: bottom-up greyscale gradient (``0..255``) fading brightest at the tip.
    """
    height, width = _validate_dimensions(height, width)
    clamped = _clamp_percent(percent)

    if not isinstance(style, str):
        raise ValueError(f"style must be a string, got {type(style).__name__}")
    style_norm = style.strip().lower()
    if style_norm not in ("vertical", "center", "meter"):
        raise ValueError(
            f"Unknown progress bar style {style!r}. Expected 'vertical', 'center', or 'meter'."
        )

    matrix = _zero_matrix(height, width)
    if clamped <= 0.0:
        return matrix

    filled_rows = min(height, max(1, int(round((clamped / 100.0) * height))))

    if style_norm == "vertical":
        start_row = height - filled_rows
        for r in range(start_row, height):
            for c in range(width):
                matrix[r][c] = 1
        return matrix

    if style_norm == "center":
        start_row = (height - filled_rows) // 2
        end_row = start_row + filled_rows
        for r in range(start_row, end_row):
            for c in range(width):
                matrix[r][c] = 1
        return matrix

    # style_norm == "meter": greyscale gradient fading brightest (255) at the top tip.
    base_level = 40
    for pos in range(filled_rows):
        row_idx = height - 1 - pos
        if filled_rows == 1:
            brightness = 255
        else:
            frac = pos / (filled_rows - 1)
            brightness = int(round(base_level + frac * (255 - base_level)))
            brightness = max(0, min(255, brightness))
        for c in range(width):
            matrix[row_idx][c] = brightness

    return matrix


def draw_progress_bar(
    percent: float,
    style: str = "vertical",
    which: str = "both",
) -> dict[str, Any]:
    """Render and draw a progress/level bar onto the LED matrix."""
    which = _validate_which(which)
    clamped = _clamp_percent(percent)
    matrix = render_progress_bar(clamped, style=style, height=HEIGHT, width=WIDTH)
    style_norm = style.strip().lower()
    is_greyscale = style_norm == "meter"

    if is_greyscale:
        log(f"draw_progress_bar: drawing meter ({clamped:.1f}%) to {which}")
        draw_greyscale_on_board(matrix, which=which)
    else:
        log(f"draw_progress_bar: drawing {style_norm} bar ({clamped:.1f}%) to {which}")
        draw_matrix_on_board(matrix, which=which)

    lit_pixels = sum(1 for row in matrix for px in row if px > 0)
    return {
        "percent": clamped,
        "style": style_norm,
        "width": WIDTH,
        "height": HEIGHT,
        "lit_pixels": lit_pixels,
        "greyscale": is_greyscale,
        "which": which,
    }


def generate_scroll_frames(
    text: str,
    direction: str = "horizontal",
    font_size: int | None = None,
    step: int = 1,
    padding: int = 4,
    height: int = HEIGHT,
    width: int = WIDTH,
) -> list[list[list[int]]]:
    """Generate monochrome 0/1 scroll animation frames for ``text``.

    Args:
        text: Text string to scroll. Empty or whitespace-only text returns a single
            all-zero frame.
        direction: ``"horizontal"`` (right-to-left marquee centered vertically) or
            ``"vertical"`` (90-degree rotated text matching ``draw_text_vertical``,
            scrolling smoothly from bottom to top).
        font_size: Optional pixel font size (defaults to ``10``, shrinking automatically
            if needed to fit the perpendicular axis).
        step: Scroll stride in pixels per frame (must be ``>= 1``).
        padding: Trailing blank pixel gap after text exits (must be ``>= 0``).
        height: Matrix height in rows (default ``34``).
        width: Matrix width in columns (default ``9``).

    Returns:
        List of ``height x width`` 0/1 frames.
    """
    height, width = _validate_dimensions(height, width)

    if not isinstance(direction, str):
        raise ValueError(f"direction must be a string, got {type(direction).__name__}")
    direction_norm = direction.strip().lower()
    if direction_norm not in ("horizontal", "vertical"):
        raise ValueError(
            f"Invalid scroll direction {direction!r}. Expected 'horizontal' or 'vertical'."
        )

    if isinstance(step, bool) or not isinstance(step, int) or step < 1:
        raise ValueError(f"step must be an integer >= 1, got {step!r}")
    if isinstance(padding, bool) or not isinstance(padding, int) or padding < 0:
        raise ValueError(f"padding must be an integer >= 0, got {padding!r}")

    if not isinstance(text, str):
        raise ValueError(f"text must be a string, got {type(text).__name__}")
    if not text or not text.strip():
        return [_zero_matrix(height, width)]

    if font_size is not None and (isinstance(font_size, bool) or not isinstance(font_size, int)):
        raise ValueError(f"font_size must be an integer or None, got {font_size!r}")
    size = max(1, font_size) if font_size is not None else 10

    font = _load_font(size)
    x0, y0, text_w, text_h = _measure_text(font, text)

    max_perp = height if direction_norm == "horizontal" else width
    while text_h > max_perp and size > 1 and _is_resizable_font(font):
        size -= 1
        font = _load_font(size)
        x0, y0, text_w, text_h = _measure_text(font, text)

    if text_w <= 0 or text_h <= 0:
        return [_zero_matrix(height, width)]

    temp_image = Image.new("1", (text_w, text_h), 0)
    draw = ImageDraw.Draw(temp_image)
    draw.text((-x0, -y0), text, font=font, fill=1)

    pixels = [
        [1 if temp_image.getpixel((x, y)) else 0 for x in range(text_w)]
        for y in range(text_h)
    ]

    frames: list[list[list[int]]] = []

    if direction_norm == "horizontal":
        y_offset = (height - text_h) // 2
        for x_offset in range(-width, text_w + padding + 1, step):
            frame = _zero_matrix(height, width)
            for src_y in range(text_h):
                dest_r = src_y + y_offset
                if not (0 <= dest_r < height):
                    continue
                src_row = pixels[src_y]
                dest_row = frame[dest_r]
                for dest_c in range(width):
                    src_x = dest_c + x_offset
                    if 0 <= src_x < text_w and src_row[src_x]:
                        dest_row[dest_c] = 1
            frames.append(frame)
        return frames

    # direction_norm == "vertical":
    # Match text_rendering.get_matrix_from_text_vertical orientation:
    # matrix_row = (text_w - 1 - x) + row_offset, matrix_col = col_offset + y
    col_offset = (width - text_h) // 2
    rotated = [
        [pixels[y][text_w - 1 - r] for y in range(text_h)]
        for r in range(text_w)
    ]
    for row_offset in range(height, -(text_w + padding) - 1, -step):
        frame = _zero_matrix(height, width)
        for src_r in range(text_w):
            dest_r = src_r + row_offset
            if not (0 <= dest_r < height):
                continue
            src_row = rotated[src_r]
            dest_row = frame[dest_r]
            for src_c in range(text_h):
                dest_c = src_c + col_offset
                if 0 <= dest_c < width and src_row[src_c]:
                    dest_row[dest_c] = 1
        frames.append(frame)

    return frames


def scroll_text_on_matrix(
    text: str,
    direction: str = "horizontal",
    speed_sec: float = 0.05,
    loops: int | None = 1,
    which: str = "both",
    font_size: int | None = None,
    step: int = 1,
    stop_event: threading.Event | None = None,
) -> int:
    """Stream scrolling marquee text frames to the LED matrix.

    Checks ``stop_event`` before every frame and sleeps via
    ``stop_event.wait(speed_sec)`` so cancellation is instantaneous.

    Args:
        text: Text string to scroll.
        direction: ``"horizontal"`` or ``"vertical"``.
        speed_sec: Delay in seconds between frames (``>= 0``).
        loops: Number of complete scroll passes (``>= 0``), or ``None`` to loop
            indefinitely until ``stop_event`` is set.
        which: Target matrix module (``"left"``, ``"right"``, or ``"both"``).
        font_size: Optional pixel font size.
        step: Scroll stride in pixels per frame (``>= 1``).
        stop_event: Optional :class:`threading.Event` for cooperative cancellation.

    Returns:
        Total number of frames rendered to the matrix.
    """
    which = _validate_which(which)

    if isinstance(speed_sec, bool) or not isinstance(speed_sec, (int, float)) or speed_sec < 0:
        raise ValueError(f"speed_sec must be a non-negative number, got {speed_sec!r}")
    if math.isnan(float(speed_sec)):
        raise ValueError("speed_sec cannot be NaN")

    if loops is not None and (isinstance(loops, bool) or not isinstance(loops, int) or loops < 0):
        raise ValueError(f"loops must be a non-negative integer or None, got {loops!r}")

    frames = generate_scroll_frames(
        text=text,
        direction=direction,
        font_size=font_size,
        step=step,
        height=HEIGHT,
        width=WIDTH,
    )

    rendered = 0
    loop_idx = 0
    while loops is None or loop_idx < loops:
        for frame in frames:
            if stop_event is not None and stop_event.is_set():
                return rendered
            draw_matrix_on_board(frame, which=which)
            rendered += 1
            if speed_sec > 0:
                if stop_event is not None:
                    if stop_event.wait(float(speed_sec)):
                        return rendered
                else:
                    time.sleep(float(speed_sec))
        loop_idx += 1

    return rendered


__all__ = [
    "PRESET_ICONS",
    "parse_ascii_art",
    "draw_ascii_art",
    "render_progress_bar",
    "draw_progress_bar",
    "generate_scroll_frames",
    "scroll_text_on_matrix",
]
