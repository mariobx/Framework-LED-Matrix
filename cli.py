#!/usr/bin/env python3
"""Master Command-Line Interface (CLI) for Framework Laptop 16 LED Matrix & ANSI RGB Keyboard."""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys
import time
from typing import Any, List, Optional

import numpy as np

helper = """
Master Command-Line Interface (CLI) for Framework Laptop 16 LED Matrix,
ANSI RGB Keyboard, and Unified 3-Module Input Deck.

USAGE:
    frameworkled [OPTIONS] COMMAND [SUBCOMMAND] [ARGS]
    python3 cli.py [OPTIONS] COMMAND [SUBCOMMAND] [ARGS]

--- SIGNATURE EXAMPLES ---

[1] Keyboard & Unified Deck Simulations:
    # White-background + rainbow Game of Life on the ANSI RGB keyboard
    frameworkled sim gof --target keyboard --bg-color white --bg-brightness 55 --palette rainbow

    # Overlay Game of Life on top of your live OpenRGB / Direct keyboard layout
    frameworkled sim gof --target keyboard --bg-source current

    # Seamless 3-module Unified Deck (Left Matrix + Keyboard + Right Matrix)
    frameworkled sim gof --target deck --board glider

    # RGB-native cellular automata (Brian's Brain, Star Wars Generations, Wolfram 1D)
    frameworkled sim brians-brain --target keyboard --palette cyber
    frameworkled sim generations --target deck --palette fire
    frameworkled sim elementary 30 --target keyboard --palette rainbow

[2] kb (alias: keyboard): Framework 16 ANSI RGB Keyboard (32ac:0012)
    frameworkled kb info --json
    frameworkled kb leds --json
    frameworkled kb mode cycle_left_right --speed 128
    frameworkled kb brightness 180
    frameworkled kb key-brightness all 90
    frameworkled kb set-key SPACE amber --brightness 255
    frameworkled kb set-keys '{"WASD": "cyan", "ARROWS": "magenta", "ESC": "red"}' --json
    frameworkled kb mood cyberpunk
    frameworkled kb mood --list
    frameworkled kb fill white --brightness 60 --hold 3 --restore
    frameworkled kb snapshot layout.json
    frameworkled kb apply layout.json
    frameworkled kb demo --duration 3.0
    frameworkled kb flash firmware.uf2 --dry-run --json

[3] led: Framework 16 LED Matrix Modules (32ac:0020)
    frameworkled led version [--json]
    frameworkled led ports [--json]
    frameworkled led brightness 180 [--which left|right|both]
    frameworkled led art heart [--which left|right|both] [--hold 5]
    frameworkled led art --list [--json]
    frameworkled led bar 75 --style meter [--which both] [--hold 5]
    frameworkled led clear | fill --hold 3 | start-anim | stop-anim | reset

[4] background (alias: bg): Multi-Target Screensaver
    frameworkled background
    frameworkled background --target keyboard --bg-color white --bg-brightness 55
    frameworkled background --target deck --max-scenes 5

[5] text / anagram / math: LED Matrix Text, Banners, Anagrams, & Function Plots
    frameworkled text vertical "HELLO" --hold 5
    frameworkled text scroll "FRAMEWORK 16" --direction horizontal --loops 2
    frameworkled anagram draw post
    frameworkled math plot sin

[6] mcp: Zero-Dependency Stdio MCP Server for AI Agents
    frameworkled mcp
"""

try:
    # LED Matrix Core Commands
    from framework_led_matrix.core.led_commands import (
        HEIGHT,
        WIDTH,
        clear_graph,
        coordinates_to_matrix,
        draw_matrix_on_board,
        fill_graph,
        get_firmware_version,
        get_firmware_version_dict,
        list_ports_data,
        log,
        output_ports,
        reset_modules,
        set_brightness,
        start_animation,
        stop_animation,
    )

    # ANSI RGB Keyboard Core & Safe BYO-UF2 Flasher
    from framework_led_matrix.core.keyboard_flasher import (
        FlashSafetyError,
        PreflightReport,
        UF2ValidationReport,
        flash_keyboard_uf2,
    )
    from framework_led_matrix.core.keyboard_hid import (
        FW16Keyboard,
        load_snapshot,
        parse_color,
        resolve_mode_id,
        save_snapshot,
    )
    from framework_led_matrix.core.keyboard_keymap import (
        ANSI_LED_COUNT,
        led_index_to_key_name,
        resolve_key_selector,
    )

    # Display Surfaces
    from framework_led_matrix.core.surfaces import BG_SOURCES, TARGETS

    # Text Rendering, Pixel Art, & Anagrams
    from framework_led_matrix.utils.anagrams import draw_anagram_on_matrix
    from framework_led_matrix.utils.matrix_art import (
        PRESET_ICONS,
        draw_ascii_art,
        draw_progress_bar,
        scroll_text_on_matrix,
    )
    from framework_led_matrix.utils.text_rendering import (
        draw_text_horizontal,
        draw_text_vertical,
    )

    # AI Toolset & Zero-Dependency MCP Server
    from framework_led_matrix.ai_tools import (
        KEYBOARD_MOOD_PRESETS,
        DeckToolController,
    )
    from framework_led_matrix.mcp_server import run_mcp_server

    # Math Functions
    from framework_led_matrix.core.math_engine import (
        MATH_OPERATIONS,
        REGULAR_OPERATIONS,
        pick_largest_graph,
        plot_function,
    )

    # Simulation Models & Engine
    from framework_led_matrix.simulations.BihamMiddletonLevineTrafficModel import (
        run_bml,
        show_bml_local_animation,
    )
    from framework_led_matrix.simulations.HardyPomeauPazzis import (
        create_hpp_board_np,
        run_hpp_simulation,
    )
    from framework_led_matrix.simulations.engine import (
        PALETTES,
        FrameStyle,
        hsv_to_rgb_array,
    )
    from framework_led_matrix.simulations.outer_totalistic import (
        STARTING_STATES_GOF,
        game_of_life_rules,
    )

    # Runtime Simulation Functions
    from framework_led_matrix.apps.runtime import (
        game_of_life_totalistic_sim,
        random_greyscale_animation,
        run_anagrams_game_of_life,
        run_bml_simulation,
        run_brians_brain_simulation,
        run_draw_anagram_on_matrix,
        run_elementary_1d_simulation,
        run_generations_simulation,
        run_hpp_simulation_surface,
        run_hpp_with_math,
        run_inner_totalistic_simulation,
        run_math_funs_game_of_life,
        run_outer_totalistic_simulation,
        show_random_graphs,
    )

    # Background Runner
    from framework_led_matrix.apps.background_runner import run_background_mode

except ImportError as e:
    print(f"Error: Failed to import a necessary module: {e}", file=sys.stderr)
    print(
        "Please ensure the package is installed or run cli.py from the repository root.",
        file=sys.stderr,
    )
    sys.exit(1)
except Exception as e:
    print(f"An unexpected error occurred during import: {e}", file=sys.stderr)
    sys.exit(1)


# --- Type-Parsing Helper Functions ---


def parse_int_list(list_str: str) -> List[int]:
    """Parse a comma-separated list of ints (e.g., '3,6,7') into a list."""
    if not list_str or not list_str.strip():
        return []
    try:
        return [int(x.strip()) for x in list_str.split(",")]
    except Exception as e:
        raise argparse.ArgumentTypeError(
            f"Invalid integer list format: '{list_str}'. "
            f"Must be comma-separated (e.g., '3,6,7'). Error: {e}"
        )


def parse_u8(value: str) -> int:
    """Parse an integer byte strictly within 0..255."""
    try:
        num = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            f"Expected integer in 0..255, got {value!r}"
        ) from exc
    if not (0 <= num <= 255):
        raise argparse.ArgumentTypeError(
            f"Value {num} out of range (must be 0..255)."
        )
    return num


def parse_trail_decay(value: str) -> float:
    """Parse trail decay float strictly within 0.0..0.95."""
    try:
        num = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            f"Expected float in 0.0..0.95, got {value!r}"
        ) from exc
    if not (0.0 <= num <= 0.95):
        raise argparse.ArgumentTypeError(
            f"trail-decay {num} out of range (must be 0.0..0.95)."
        )
    return num


def parse_color_arg(value: str) -> tuple[int, int, int]:
    """Argparse type wrapper around ``keyboard_hid.parse_color``."""
    try:
        return parse_color(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def parse_hsv(value: str) -> tuple[int, int, int]:
    """Parse an 'H,S,V' string with each channel in 0..255."""
    parts = [p.strip() for p in value.split(",")]
    if len(parts) != 3:
        raise argparse.ArgumentTypeError(
            f"Invalid HSV {value!r}. Expected 'H,S,V' with each value in 0..255."
        )
    try:
        h, s, v = (int(parts[0]), int(parts[1]), int(parts[2]))
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            f"Invalid HSV {value!r}. Channels must be integers in 0..255."
        ) from exc
    if not all(0 <= c <= 255 for c in (h, s, v)):
        raise argparse.ArgumentTypeError(
            f"HSV channels out of range: ({h}, {s}, {v}) (must be 0..255)."
        )
    return (h, s, v)


def _add_target_style_args(parser: argparse.ArgumentParser) -> None:
    """Attach optional multi-target display and RGB styling flags to a subparser."""
    group = parser.add_argument_group("display target & styling (optional)")
    group.add_argument(
        "--target",
        type=str,
        default="ledmatrix",
        choices=list(TARGETS),
        help="Display surface target: ledmatrix (34x9), keyboard (6x16), or deck (34x34) (default: ledmatrix).",
    )
    group.add_argument(
        "--palette",
        type=str,
        default="rainbow",
        choices=list(PALETTES),
        help="RGB color palette for keyboard/deck rendering (default: rainbow).",
    )
    group.add_argument(
        "--fg-color",
        type=parse_color_arg,
        default=None,
        help="Optional override color for active cells (e.g., cyan, #FF00AA, 255,0,128).",
    )
    group.add_argument(
        "--birth-color",
        type=parse_color_arg,
        default=None,
        help="Optional highlight color for newly born cells.",
    )
    group.add_argument(
        "--bg-color",
        type=parse_color_arg,
        default="#140A28",
        help="Solid base background color for keyboard/deck (default: #140A28; e.g., white, warm, amber, off).",
    )
    group.add_argument(
        "--bg-brightness",
        type=parse_u8,
        default=55,
        help="Background per-key brightness 0..255 (default: 55).",
    )
    group.add_argument(
        "--fg-brightness",
        type=parse_u8,
        default=255,
        help="Active foreground per-key brightness 0..255 (default: 255).",
    )
    group.add_argument(
        "--trail-decay",
        type=parse_trail_decay,
        default=0.65,
        help="Afterglow trail decay factor 0.0..0.95 (default: 0.65).",
    )
    group.add_argument(
        "--rainbow-speed",
        type=float,
        default=0.03,
        help="Hue shift per frame for animated palettes (default: 0.03).",
    )
    group.add_argument(
        "--bg-source",
        type=str,
        default="solid",
        choices=list(BG_SOURCES),
        help="Keyboard base layer source: solid, current (live OpenRGB snapshot), or file (default: solid).",
    )
    group.add_argument(
        "--bg-file",
        type=str,
        default=None,
        help="JSON snapshot path for base layer (automatically implies --bg-source file).",
    )
    group.add_argument(
        "--which",
        type=str,
        default="both",
        choices=["left", "right", "both"],
        help="Which LED matrix module to draw on when --target ledmatrix (default: both).",
    )


def _build_style_and_bg(args: argparse.Namespace) -> tuple[FrameStyle, str, str | None]:
    """Construct a FrameStyle and resolve effective (bg_source, bg_file) from parsed args."""
    bg_source = args.bg_source
    bg_file = args.bg_file
    if bg_file is not None and bg_source == "solid":
        bg_source = "file"
    style = FrameStyle(
        palette=args.palette,
        fg_color=args.fg_color,
        birth_color=args.birth_color,
        bg_color=args.bg_color,
        bg_brightness=args.bg_brightness,
        fg_brightness=args.fg_brightness,
        trail_decay=args.trail_decay,
        rainbow_speed=args.rainbow_speed,
    )
    return style, bg_source, bg_file


def _parse_rgb_json_value(raw: Any) -> tuple[int, int, int]:
    """Parse a JSON color value (string or 3-element [r, g, b] list)."""
    if isinstance(raw, str):
        return parse_color(raw)
    if isinstance(raw, (list, tuple)) and len(raw) == 3:
        channels: list[int] = []
        for ch in raw:
            if isinstance(ch, bool) or not isinstance(ch, int) or not (0 <= ch <= 255):
                raise ValueError(f"RGB channels must be ints in 0..255, got {raw!r}")
            channels.append(ch)
        return (channels[0], channels[1], channels[2])
    raise ValueError(
        f"Invalid color value {raw!r}. Expected color string or [r, g, b] list."
    )


def _resolve_art_input(pattern: str) -> str:
    """Resolve a ``led art`` pattern argument (preset, ``@file``, or inline ASCII with ``\\n``)."""
    if pattern.startswith("@"):
        art_path = pathlib.Path(pattern[1:])
        if not pattern[1:].strip():
            raise ValueError("Missing file path after '@' in art pattern.")
        return art_path.read_text(encoding="utf-8")
    if "\\n" in pattern:
        return pattern.replace("\\r\\n", "\n").replace("\\n", "\n")
    return pattern


def _parse_set_keys_spec(
    spec: str,
    led_count: int | None = None,
) -> tuple[dict[int, tuple[int, int, int]], dict[int, int]]:
    """Parse and validate a ``kb set-keys`` JSON string or ``@file.json`` payload.

    Accepts numeric LED indices (``"0"``, ``0``), key names (``"W"``, ``"SPACE"``,
    ``"ESC"``), zones (``"WASD"``, ``"ARROWS"``, ``"F-ROW"``), ranges (``"F1-F12"``,
    ``"0-16"``), and comma-separated combinations via :func:`resolve_key_selector`.
    """
    if spec.startswith("@"):
        file_path = pathlib.Path(spec[1:])
        raw_text = file_path.read_text(encoding="utf-8")
    else:
        raw_text = spec

    try:
        data = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON specification: {exc}") from exc

    color_updates: dict[int, tuple[int, int, int]] = {}
    brightness_updates: dict[int, int] = {}
    eff_led_count = led_count if led_count is not None else ANSI_LED_COUNT

    def _resolve_selector(raw_sel: Any) -> list[int]:
        if isinstance(raw_sel, bool):
            raise ValueError(f"Key selector cannot be bool: {raw_sel!r}")
        if not isinstance(raw_sel, (int, str)):
            raise ValueError(f"Invalid key selector: {raw_sel!r}")
        return resolve_key_selector(raw_sel, led_count=eff_led_count)

    def _validate_bri(raw_bri: Any) -> int:
        if isinstance(raw_bri, bool) or not isinstance(raw_bri, int) or not (0 <= raw_bri <= 255):
            raise ValueError(
                f"Brightness must be an integer in 0..255, got {raw_bri!r}"
            )
        return raw_bri

    def _apply_entry(indices: list[int], entry: Any, label: str) -> None:
        if isinstance(entry, dict):
            rgb_val: tuple[int, int, int] | None = None
            bri_val: int | None = None
            if "color" in entry and entry["color"] is not None:
                rgb_val = _parse_rgb_json_value(entry["color"])
            elif all(k in entry for k in ("r", "g", "b")):
                rgb_val = _parse_rgb_json_value([entry["r"], entry["g"], entry["b"]])
            if "brightness" in entry and entry["brightness"] is not None:
                bri_val = _validate_bri(entry["brightness"])
            if rgb_val is None and bri_val is None:
                raise ValueError(
                    f"Entry for {label} must specify 'color' (or r/g/b) and/or 'brightness'."
                )
            for idx in indices:
                if rgb_val is not None:
                    color_updates[idx] = rgb_val
                if bri_val is not None:
                    brightness_updates[idx] = bri_val
        else:
            rgb_val = _parse_rgb_json_value(entry)
            for idx in indices:
                color_updates[idx] = rgb_val

    if isinstance(data, dict):
        for raw_key, entry in data.items():
            indices = _resolve_selector(raw_key)
            _apply_entry(indices, entry, f"selector {raw_key!r}")
    elif isinstance(data, list):
        for pos, item in enumerate(data):
            if not isinstance(item, dict):
                raise ValueError(
                    f"List entry {pos} must be a JSON object containing 'index' or 'key'."
                )
            has_index = "index" in item and item["index"] is not None
            has_key = "key" in item and item["key"] is not None
            if has_index and has_key:
                raise ValueError(
                    f"List entry {pos} cannot specify both 'index' and 'key'."
                )
            if not has_index and not has_key:
                raise ValueError(
                    f"List entry {pos} must be a JSON object containing 'index' or 'key'."
                )
            raw_sel = item["key"] if has_key else item["index"]
            indices = _resolve_selector(raw_sel)
            _apply_entry(indices, item, f"list entry {pos} ({raw_sel!r})")
    else:
        raise ValueError(
            "set-keys spec must be a JSON object ({'WASD': 'cyan', '0': '#ff0000'}) "
            "or a JSON list ([{'key': 'SPACE', 'color': 'amber', 'brightness': 180}])."
        )

    return color_updates, brightness_updates


# --- CLI Definition ---


def build_cli() -> argparse.ArgumentParser:
    """Build the entire argparse CLI structure."""
    parser = argparse.ArgumentParser(
        description=(
            "Master CLI for Framework Laptop 16 LED Matrix modules, "
            "ANSI RGB Keyboard, and Unified 3-Module Input Deck."
        ),
        formatter_class=argparse.RawTextHelpFormatter,
        epilog="Run a command with -h for more specific help (e.g., frameworkled sim gof -h)",
    )

    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Enable detailed verbose logging for all commands.",
    )
    parser.add_argument(
        "--test",
        action="store_true",
        help="Run the built-in interactive hardware/software test suite.",
    )

    subparsers = parser.add_subparsers(
        dest="command", required=False, help="Main command category"
    )

    # --- 0. Background Sub-parser ---
    bg_parser = subparsers.add_parser(
        "background",
        aliases=["bg"],
        help="Run the background runner (screensaver mode).",
        epilog="Example: frameworkled background --target keyboard --bg-color white --bg-brightness 55",
    )
    bg_parser.add_argument(
        "--max-scenes",
        type=int,
        default=None,
        help="Stop after running this many scenes (default: run indefinitely).",
    )
    _add_target_style_args(bg_parser)

    # --- 1. LED Sub-parser ---
    led_parser = subparsers.add_parser(
        "led",
        help="Basic LED matrix hardware commands (32ac:0020).",
        epilog="Example: frameworkled led clear",
    )
    led_subparsers = led_parser.add_subparsers(
        dest="led_command", required=True, help="Specific LED command"
    )

    led_version = led_subparsers.add_parser(
        "version",
        help="Get firmware version from LED matrix modules.",
        epilog="Example: frameworkled led version --json",
    )
    led_version.add_argument(
        "--json",
        action="store_true",
        dest="json_output",
        help="Emit machine-readable JSON output.",
    )

    led_subparsers.add_parser(
        "clear",
        help="Clear both LED matrix displays (all LEDs OFF).",
        epilog="Example: frameworkled led clear",
    )

    led_fill = led_subparsers.add_parser(
        "fill",
        help="Fill both LED matrix displays (all LEDs ON).",
        epilog="Example: frameworkled led fill --hold 2",
    )
    led_fill.add_argument(
        "--hold",
        type=float,
        default=0,
        help="Seconds to hold the filled screen (default: 0).",
    )

    led_brightness = led_subparsers.add_parser(
        "brightness",
        help="Set LED matrix global brightness (0..255).",
        epilog="Example: frameworkled led brightness 180 --which both",
    )
    led_brightness.add_argument(
        "level",
        type=parse_u8,
        help="Brightness level (0..255).",
    )
    led_brightness.add_argument(
        "--which",
        type=str,
        default="both",
        choices=["left", "right", "both"],
        help="Which module to adjust (default: both).",
    )

    led_subparsers.add_parser(
        "start-anim",
        help="Start built-in LED matrix hardware animation.",
        epilog="Example: frameworkled led start-anim",
    )
    led_subparsers.add_parser(
        "stop-anim",
        help="Stop built-in LED matrix hardware animation.",
        epilog="Example: frameworkled led stop-anim",
    )
    led_subparsers.add_parser(
        "reset",
        help="Clear LED matrix displays and stop animation.",
        epilog="Example: frameworkled led reset",
    )

    led_ports = led_subparsers.add_parser(
        "ports",
        help="Show available serial ports (for debugging).",
        epilog="Example: frameworkled led ports --json",
    )
    led_ports.add_argument(
        "--json",
        action="store_true",
        dest="json_output",
        help="Emit machine-readable JSON output.",
    )

    led_art = led_subparsers.add_parser(
        "art",
        help="Draw a preset pixel icon, inline ASCII/0-9 greyscale art, or @file.txt on the LED matrix.",
        epilog=(
            "Examples:\n"
            "    frameworkled led art --list\n"
            "    frameworkled led art heart --which left --hold 5\n"
            "    frameworkled led art '..##..\\n.####.' --no-center\n"
            "    frameworkled led art @my_art.txt --json"
        ),
    )
    led_art.add_argument(
        "pattern",
        nargs="?",
        default=None,
        type=str,
        help="Preset icon name (e.g. heart, skull, coffee, framework), inline ASCII/0-9 art (supports \\n), or @path/to/art.txt.",
    )
    led_art.add_argument(
        "--which",
        type=str,
        default="both",
        choices=["left", "right", "both"],
        help="Which LED matrix module to draw on (default: both).",
    )
    led_art.add_argument(
        "--no-center",
        action="store_false",
        dest="center",
        default=True,
        help="Top-left align art instead of centering on the 34x9 matrix.",
    )
    led_art.add_argument(
        "--hold",
        type=float,
        default=0.0,
        help="Seconds to hold before clearing (default: 0 keeps art displayed unless cleared).",
    )
    led_art.add_argument(
        "--persist",
        action="store_true",
        help="Keep art displayed on exit even when --hold > 0.",
    )
    led_art.add_argument(
        "--list",
        action="store_true",
        dest="list_icons",
        help="List all built-in preset icon names without touching hardware.",
    )
    led_art.add_argument(
        "--json",
        action="store_true",
        dest="json_output",
        help="Emit machine-readable JSON output.",
    )

    led_bar = led_subparsers.add_parser(
        "bar",
        help="Draw a progress or level bar (0..100%%) on the LED matrix.",
        epilog="Example: frameworkled led bar 75 --style meter --which left",
    )
    led_bar.add_argument(
        "percent",
        type=float,
        help="Fill percentage (0..100).",
    )
    led_bar.add_argument(
        "--style",
        type=str,
        default="vertical",
        choices=["vertical", "center", "meter"],
        help="Bar rendering style: vertical (bottom-up), center (symmetric), or meter (greyscale gradient) (default: vertical).",
    )
    led_bar.add_argument(
        "--which",
        type=str,
        default="both",
        choices=["left", "right", "both"],
        help="Which LED matrix module to draw on (default: both).",
    )
    led_bar.add_argument(
        "--hold",
        type=float,
        default=0.0,
        help="Seconds to hold before clearing (default: 0 keeps bar displayed unless cleared).",
    )
    led_bar.add_argument(
        "--persist",
        action="store_true",
        help="Keep bar displayed on exit even when --hold > 0.",
    )
    led_bar.add_argument(
        "--json",
        action="store_true",
        dest="json_output",
        help="Emit machine-readable JSON output.",
    )

    # --- 2. Keyboard Sub-parser (kb / keyboard) ---
    kb_parser = subparsers.add_parser(
        "kb",
        aliases=["keyboard"],
        help="Control the Framework 16 ANSI RGB Keyboard (32ac:0012, OpenRGB v14 + v0.3.3).",
        epilog="Example: frameworkled kb info --json",
    )
    kb_subparsers = kb_parser.add_subparsers(
        dest="kb_command", required=True, help="Specific keyboard command"
    )

    kb_info = kb_subparsers.add_parser(
        "info",
        help="Show keyboard protocol version, QMK version, LED count, active mode, and extensions.",
    )
    kb_info.add_argument(
        "--json", action="store_true", dest="json_output", help="Emit JSON output."
    )

    kb_leds = kb_subparsers.add_parser(
        "leds",
        help="List all keyboard LEDs with key names, coordinates, flags, RGB, per-key brightness, and keycode.",
    )
    kb_leds.add_argument(
        "--json", action="store_true", dest="json_output", help="Emit JSON output."
    )

    kb_mode = kb_subparsers.add_parser(
        "mode",
        help="Set QMK RGB Matrix mode by numeric ID (0..42) or name (RAM-only unless --save).",
    )
    kb_mode.add_argument(
        "mode",
        type=str,
        help="Mode ID (0..42) or name (e.g., static, breathing, cycle_left_right, direct).",
    )
    kb_mode.add_argument(
        "--speed",
        type=parse_u8,
        default=128,
        help="Effect speed 0..255 (default: 128).",
    )
    kb_mode.add_argument(
        "--hsv",
        type=parse_hsv,
        default=None,
        help="Optional H,S,V values (0..255 each, e.g., 128,255,200); preserves current HSV if omitted.",
    )
    kb_mode.add_argument(
        "--save",
        action="store_true",
        help="Persist mode to EEPROM (default: RAM-only save=0).",
    )
    kb_mode.add_argument(
        "--json", action="store_true", dest="json_output", help="Emit JSON output."
    )

    kb_bri = kb_subparsers.add_parser(
        "brightness",
        help="Set universal hardware brightness (0..255) across all 42 modes (v0.3.3+ 0xF0).",
    )
    kb_bri.add_argument("level", type=parse_u8, help="Universal brightness (0..255).")
    kb_bri.add_argument(
        "--save",
        action="store_true",
        help="Persist brightness to EEPROM (default: RAM-only save=0).",
    )
    kb_bri.add_argument(
        "--json", action="store_true", dest="json_output", help="Emit JSON output."
    )

    kb_key_bri = kb_subparsers.add_parser(
        "key-brightness",
        help="Set per-key hardware brightness (0..255) for an LED index, key/zone, or 'all' (v0.3.3+).",
    )
    kb_key_bri.add_argument(
        "led",
        type=str,
        help="LED index (0..96), key/zone selector (e.g. SPACE, WASD, F-ROW), or 'all'.",
    )
    kb_key_bri.add_argument(
        "level",
        type=parse_u8,
        help="Per-key brightness (0..255).",
    )
    kb_key_bri.add_argument(
        "--json", action="store_true", dest="json_output", help="Emit JSON output."
    )

    kb_set_key = kb_subparsers.add_parser(
        "set-key",
        help="Enter Direct mode (RAM-only) and paint a key, LED index, or zone (with optional brightness).",
        epilog=(
            "Examples:\n"
            "    frameworkled kb set-key 0 cyan --brightness 255\n"
            "    frameworkled kb set-key SPACE amber\n"
            "    frameworkled kb set-key WASD cyan --brightness 240"
        ),
    )
    kb_set_key.add_argument(
        "led",
        type=str,
        help="LED index (0..96), key name (W, SPACE, ESC, KEY_1), zone (WASD, ARROWS, F-ROW), range, or combo.",
    )
    kb_set_key.add_argument(
        "color",
        type=parse_color_arg,
        help="Color (named, #RRGGBB, #RGB, or R,G,B).",
    )
    kb_set_key.add_argument(
        "--brightness",
        type=parse_u8,
        default=None,
        help="Optional per-key hardware brightness (0..255).",
    )
    kb_set_key.add_argument(
        "--json", action="store_true", dest="json_output", help="Emit JSON output."
    )

    kb_set_keys = kb_subparsers.add_parser(
        "set-keys",
        help="Batch-update keys/zones from a JSON string or @path.json (RAM-only Direct mode).",
        epilog=(
            "Examples:\n"
            "    frameworkled kb set-keys '{\"WASD\": \"cyan\", \"SPACE\": \"amber\", \"ESC\": \"red\"}'\n"
            "    frameworkled kb set-keys '[{\"key\": \"SPACE\", \"color\": \"amber\", \"brightness\": 180}]'\n"
            "    frameworkled kb set-keys '{\"0\": \"#ff0000\", \"1\": [0, 255, 0]}'"
        ),
    )
    kb_set_keys.add_argument(
        "spec",
        type=str,
        help=(
            "JSON string or @file.json mapping indices or key/zone names to colors "
            "({'WASD': 'cyan', '0': '#ff0000'}) or list "
            "([{'key': 'SPACE', 'color': 'amber', 'brightness': 180}])."
        ),
    )
    kb_set_keys.add_argument(
        "--json", action="store_true", dest="json_output", help="Emit JSON output."
    )

    kb_mood = kb_subparsers.add_parser(
        "mood",
        help=(
            "Apply a built-in RAM-only keyboard mood preset "
            f"({', '.join(KEYBOARD_MOOD_PRESETS.keys())}) or list presets."
        ),
        epilog="Examples:\n    frameworkled kb mood --list\n    frameworkled kb mood cyberpunk",
    )
    kb_mood.add_argument(
        "preset",
        nargs="?",
        default=None,
        type=str,
        help=f"Mood preset name ({', '.join(KEYBOARD_MOOD_PRESETS.keys())}).",
    )
    kb_mood.add_argument(
        "--brightness",
        type=parse_u8,
        default=None,
        help="Optional base per-key brightness override (0..255).",
    )
    kb_mood.add_argument(
        "--list",
        action="store_true",
        dest="list_presets",
        help="List all built-in keyboard mood preset names without touching hardware.",
    )
    kb_mood.add_argument(
        "--json", action="store_true", dest="json_output", help="Emit JSON output."
    )

    kb_fill = kb_subparsers.add_parser(
        "fill",
        help="Fill all keyboard keys with a color in RAM-only Direct mode.",
    )
    kb_fill.add_argument(
        "color",
        type=parse_color_arg,
        help="Color (named, #RRGGBB, #RGB, or R,G,B).",
    )
    kb_fill.add_argument(
        "--brightness",
        type=parse_u8,
        default=None,
        help="Optional per-key brightness (0..255) applied to all keys.",
    )
    kb_fill.add_argument(
        "--hold",
        type=float,
        default=0.0,
        help="Seconds to hold the filled color (default: 0).",
    )
    kb_fill.add_argument(
        "--restore",
        action="store_true",
        help="Restore previous keyboard mode/colors after holding.",
    )
    kb_fill.add_argument(
        "--json", action="store_true", dest="json_output", help="Emit JSON output."
    )

    kb_clear = kb_subparsers.add_parser(
        "clear",
        help="Turn all keyboard LEDs black in Direct mode (RAM-only).",
    )
    kb_clear.add_argument(
        "--json", action="store_true", dest="json_output", help="Emit JSON output."
    )

    kb_snap = kb_subparsers.add_parser(
        "snapshot",
        help="Capture live OpenRGB/Direct colors + brightness to a JSON file.",
    )
    kb_snap.add_argument("out_path", type=str, help="Destination JSON file path.")
    kb_snap.add_argument(
        "--json", action="store_true", dest="json_output", help="Emit JSON output."
    )

    kb_apply = kb_subparsers.add_parser(
        "apply",
        help="Apply a saved JSON snapshot onto the keyboard in RAM-only Direct mode.",
    )
    kb_apply.add_argument("in_path", type=str, help="Input JSON snapshot path.")
    kb_apply.add_argument(
        "--json", action="store_true", dest="json_output", help="Emit JSON output."
    )

    kb_demo = kb_subparsers.add_parser(
        "demo",
        help="Run a live per-key brightness wave + universal pulse demo (restores state on exit).",
    )
    kb_demo.add_argument(
        "--duration",
        type=float,
        default=3.0,
        help="Demo duration in seconds (default: 3.0).",
    )

    kb_boot = kb_subparsers.add_parser(
        "bootloader",
        help="Jump the ANSI keyboard (32ac:0012) into RP2040 BOOTSEL mode (requires --confirm).",
    )
    kb_boot.add_argument(
        "--confirm",
        action="store_true",
        help="Required safety flag confirming intentional RP2040 bootloader jump.",
    )

    kb_flash = kb_subparsers.add_parser(
        "flash",
        help="Safely validate and flash a user-supplied RP2040 .uf2 to the ANSI keyboard (32ac:0012).",
    )
    kb_flash.add_argument("uf2_path", type=str, help="Path to local RP2040 .uf2 firmware image.")
    kb_flash.add_argument(
        "--dry-run",
        action="store_true",
        help="Verify every UF2 block and run USB preflight checks without flashing.",
    )
    kb_flash.add_argument(
        "--yes",
        action="store_true",
        help="Skip interactive confirmation prompt (still enforces all UF2 & USB safety guards).",
    )
    kb_flash.add_argument(
        "--from-bootloader",
        action="store_true",
        help="Flash an already-attached single RPI-RP2 bootloader volume without software trigger.",
    )
    kb_flash.add_argument(
        "--timeout",
        type=float,
        default=10.0,
        help="Seconds to wait for RPI-RP2 / ANSI USB re-enumeration (default: 10.0).",
    )
    kb_flash.add_argument(
        "--json", action="store_true", dest="json_output", help="Emit JSON output."
    )

    # --- 3. Text Sub-parser ---
    text_parser = subparsers.add_parser(
        "text",
        help="Render text on the LED matrix.",
        epilog='Example: frameworkled text vertical "HELLO" --hold 3',
    )
    text_subparsers = text_parser.add_subparsers(
        dest="text_command", required=True, help="Specific text command"
    )

    text_vert = text_subparsers.add_parser(
        "vertical",
        help="Draw text vertically.",
        epilog='Example: frameworkled text vertical "MY TEXT" --font-size 10 --hold 3',
    )
    text_vert.add_argument("text", type=str, help="The text string to render.")
    text_vert.add_argument(
        "--font-size",
        type=int,
        default=None,
        help="Force a specific font size (default: auto).",
    )
    text_vert.add_argument(
        "--which",
        type=str,
        default="both",
        choices=["left", "right", "both"],
        help="Which module to draw on.",
    )
    text_vert.add_argument(
        "--row-offset",
        type=int,
        default=0,
        help="Row offset from the top (default: 0).",
    )
    text_vert.add_argument(
        "--hold",
        type=float,
        default=0,
        help="Seconds to hold the text on screen after drawing (default: 0).",
    )
    text_vert.add_argument(
        "--persist",
        action="store_true",
        help="Keep text displayed on exit instead of resetting LED matrices.",
    )

    text_horiz = text_subparsers.add_parser(
        "horizontal",
        help="Draw text horizontally.",
        epilog='Example: frameworkled text horizontal "SCROLL" --x-offset 5 --hold 3',
    )
    text_horiz.add_argument("text", type=str, help="The text string to render.")
    text_horiz.add_argument(
        "--font-size",
        type=int,
        default=None,
        help="Force a specific font size (default: auto).",
    )
    text_horiz.add_argument(
        "--which",
        type=str,
        default="both",
        choices=["left", "right", "both"],
        help="Which module to draw on.",
    )
    text_horiz.add_argument(
        "--x-offset",
        type=int,
        default=0,
        help="Horizontal scroll offset (default: 0).",
    )
    text_horiz.add_argument(
        "--y-offset",
        type=int,
        default=0,
        help="Vertical position offset (default: centered).",
    )
    text_horiz.add_argument(
        "--hold",
        type=float,
        default=0,
        help="Seconds to hold the text on screen after drawing (default: 0).",
    )
    text_horiz.add_argument(
        "--persist",
        action="store_true",
        help="Keep text displayed on exit instead of resetting LED matrices.",
    )

    text_scroll = text_subparsers.add_parser(
        "scroll",
        help="Stream a scrolling text marquee across the LED matrix.",
        epilog='Example: frameworkled text scroll "FRAMEWORK 16" --direction horizontal --speed 0.05 --loops 2',
    )
    text_scroll.add_argument("text", type=str, help="The text string to scroll.")
    text_scroll.add_argument(
        "--direction",
        type=str,
        default="horizontal",
        choices=["horizontal", "vertical"],
        help="Scroll direction: horizontal (right-to-left) or vertical (90-degree bottom-to-top) (default: horizontal).",
    )
    text_scroll.add_argument(
        "--speed",
        type=float,
        default=0.05,
        help="Delay in seconds between scroll frames (default: 0.05).",
    )
    text_scroll.add_argument(
        "--loops",
        type=int,
        default=1,
        help="Number of scroll passes (default: 1; use 0 to loop continuously until Ctrl+C).",
    )
    text_scroll.add_argument(
        "--which",
        type=str,
        default="both",
        choices=["left", "right", "both"],
        help="Which LED matrix module to draw on (default: both).",
    )
    text_scroll.add_argument(
        "--font-size",
        type=int,
        default=None,
        help="Force a specific pixel font size (default: auto).",
    )
    text_scroll.add_argument(
        "--step",
        type=int,
        default=1,
        help="Scroll stride in pixels per frame (default: 1).",
    )
    text_scroll.add_argument(
        "--json",
        action="store_true",
        dest="json_output",
        help="Emit machine-readable JSON output on completion.",
    )

    # --- 4. Anagram Sub-parser ---
    anagram_parser = subparsers.add_parser(
        "anagram",
        help="Run anagram-related functions on the LED matrix.",
        epilog="Example: frameworkled anagram draw post",
    )
    anagram_subparsers = anagram_parser.add_subparsers(
        dest="anagram_command", required=True, help="Specific anagram command"
    )

    ana_draw = anagram_subparsers.add_parser(
        "draw",
        help="Find and draw anagrams for a word.",
        epilog="Example: frameworkled anagram draw listen",
    )
    ana_draw.add_argument("word", type=str, help="The word to find anagrams for.")
    ana_draw.add_argument(
        "--which",
        type=str,
        default="both",
        choices=["left", "right", "both"],
        help="Which module to draw on.",
    )
    ana_draw.add_argument(
        "--no-animate",
        action="store_false",
        dest="animate",
        help="Disable animation between words.",
    )

    # --- 5. Simulation Sub-parser ---
    sim_parser = subparsers.add_parser(
        "sim",
        help="Run cellular automata and particle simulations.",
        epilog="Example: frameworkled sim gof --target keyboard --bg-color white --bg-brightness 55",
    )
    sim_subparsers = sim_parser.add_subparsers(
        dest="sim_command", required=True, help="Specific simulation to run"
    )

    # 'sim bml'
    sim_bml = sim_subparsers.add_parser(
        "bml",
        help="Run BML traffic simulation (greyscale on matrices, Red/Blue on keyboard).",
        epilog="Example: frameworkled sim bml --target keyboard --density 0.35 --steps 500",
    )
    sim_bml.add_argument("--density", type=float, default=0.35, help="Car density (0.0 to 1.0).")
    sim_bml.add_argument("--steps", type=int, default=500, help="Total half-steps to simulate.")
    sim_bml.add_argument("--delay", type=float, default=0.05, help="Delay in seconds between frames.")
    _add_target_style_args(sim_bml)

    # 'sim bml-local'
    sim_bml_local = sim_subparsers.add_parser(
        "bml-local",
        help="Run BML sim locally in a Matplotlib window.",
        epilog="Example: frameworkled sim bml-local --density 0.35 --steps 500",
    )
    sim_bml_local.add_argument("--density", type=float, default=0.35, help="Car density (0.0 to 1.0).")
    sim_bml_local.add_argument("--steps", type=int, default=500, help="Total half-steps to simulate.")

    # 'sim hpp'
    sim_hpp = sim_subparsers.add_parser(
        "hpp",
        help="Run HPP Lattice Gas particle collision simulation.",
        epilog="Example: frameworkled sim hpp --target deck --density 0.5 --steps 500",
    )
    sim_hpp.add_argument("--density", type=float, default=0.5, help="Particle density (0.0 to 1.0).")
    sim_hpp.add_argument("--steps", type=int, default=500, help="Simulation steps.")
    sim_hpp.add_argument("--delay", type=float, default=0.05, help="Delay in seconds between frames.")
    _add_target_style_args(sim_hpp)

    # 'sim hpp-math'
    sim_hpp_math = sim_subparsers.add_parser(
        "hpp-math",
        help="Run HPP sim seeded with math function graphs.",
        epilog="Example: frameworkled sim hpp-math --graphs 3 --steps 200",
    )
    sim_hpp_math.add_argument("--density", type=float, default=0.3, help="Particle density (0.0 to 1.0).")
    sim_hpp_math.add_argument("--steps", type=int, default=500, help="Simulation steps per graph.")
    sim_hpp_math.add_argument("--delay", type=float, default=0.05, help="Delay in seconds between frames.")
    sim_hpp_math.add_argument("--graphs", type=int, default=5, help="Number of math graphs to run.")
    _add_target_style_args(sim_hpp_math)

    # 'sim outer'
    sim_outer = sim_subparsers.add_parser(
        "outer",
        help="Run a generic Outer-Totalistic (B/S) CA.",
        epilog='Example (HighLife): frameworkled sim outer --b-rule "3,6" --s-rule "2,3"',
    )
    sim_outer.add_argument(
        "--b-rule",
        type=parse_int_list,
        default=[3],
        help="Birth rule, comma-separated (e.g., '3,6').",
    )
    sim_outer.add_argument(
        "--s-rule",
        type=parse_int_list,
        default=[2, 3],
        help="Survival rule, comma-separated (e.g., '2,3').",
    )
    sim_outer.add_argument("--steps", type=int, default=200, help="Simulation steps.")
    sim_outer.add_argument("--delay", type=float, default=0.1, help="Delay in seconds between frames.")
    sim_outer.add_argument("--oscil-max", type=int, default=20, help="Steps to detect oscillation.")
    sim_outer.add_argument("--still-max", type=int, default=10, help="Steps to detect still life.")
    sim_outer.add_argument("--empty-max", type=int, default=5, help="Steps to detect empty board.")
    _add_target_style_args(sim_outer)

    # 'sim gof'
    sim_gof = sim_subparsers.add_parser(
        "gof",
        help="Run Conway's Game of Life (B3/S23).",
        epilog="Example: frameworkled sim gof --target keyboard --bg-color white --bg-brightness 55 --palette rainbow",
    )
    sim_gof.add_argument(
        "--board",
        type=str,
        default="random",
        choices=["random"] + list(STARTING_STATES_GOF.keys()),
        help="Initial board state (default: random).",
    )
    sim_gof.add_argument("--steps", type=int, default=200, help="Simulation steps.")
    sim_gof.add_argument("--delay", type=float, default=0.1, help="Delay in seconds between frames.")
    _add_target_style_args(sim_gof)

    # 'sim inner'
    sim_inner = sim_subparsers.add_parser(
        "inner",
        help="Run an Inner-Totalistic (NKS) CA.",
        epilog="Example: frameworkled sim inner 777 --steps 100",
    )
    sim_inner.add_argument(
        "rule",
        type=int,
        help="The NKS-style rule number (e.g., 777).",
    )
    sim_inner.add_argument("--steps", type=int, default=200, help="Simulation steps.")
    sim_inner.add_argument("--delay", type=float, default=0.1, help="Delay in seconds between frames.")
    _add_target_style_args(sim_inner)

    # 'sim brians-brain'
    sim_bb = sim_subparsers.add_parser(
        "brians-brain",
        help="Run Brian's Brain 3-state CA (On / Dying / Off).",
        epilog="Example: frameworkled sim brians-brain --target keyboard --palette cyber",
    )
    sim_bb.add_argument("--density", type=float, default=0.25, help="Initial firing cell density (default: 0.25).")
    sim_bb.add_argument("--steps", type=int, default=300, help="Simulation steps (default: 300).")
    sim_bb.add_argument("--delay", type=float, default=0.08, help="Delay in seconds between frames (default: 0.08).")
    _add_target_style_args(sim_bb)

    # 'sim generations'
    sim_gen = sim_subparsers.add_parser(
        "generations",
        help="Run a multi-state Generations CA (default Star Wars 345/2/4).",
        epilog='Example: frameworkled sim generations --s-rule "3,4,5" --b-rule "2" --states 4 --target keyboard',
    )
    sim_gen.add_argument(
        "--s-rule",
        type=parse_int_list,
        default=[3, 4, 5],
        help="Survival neighbor counts, comma-separated (default: '3,4,5').",
    )
    sim_gen.add_argument(
        "--b-rule",
        type=parse_int_list,
        default=[2],
        help="Birth neighbor counts, comma-separated (default: '2').",
    )
    sim_gen.add_argument(
        "--states",
        type=int,
        default=4,
        help="Total number of states >= 3 (default: 4).",
    )
    sim_gen.add_argument("--density", type=float, default=0.25, help="Initial alive density (default: 0.25).")
    sim_gen.add_argument("--steps", type=int, default=300, help="Simulation steps (default: 300).")
    sim_gen.add_argument("--delay", type=float, default=0.08, help="Delay in seconds between frames (default: 0.08).")
    _add_target_style_args(sim_gen)

    # 'sim elementary'
    sim_elem = sim_subparsers.add_parser(
        "elementary",
        help="Run a scrolling Wolfram 1D Elementary CA (rules 0..255).",
        epilog="Example: frameworkled sim elementary 30 --target keyboard --palette rainbow",
    )
    sim_elem.add_argument(
        "rule",
        type=parse_u8,
        help="Wolfram 1D rule number (0..255, e.g. 30, 90, 110).",
    )
    sim_elem.add_argument(
        "--seed",
        type=str,
        default="center",
        choices=["center", "random", "left", "right"],
        help="Initial row seed mode (default: center).",
    )
    sim_elem.add_argument("--steps", type=int, default=300, help="Simulation steps (default: 300).")
    sim_elem.add_argument("--delay", type=float, default=0.08, help="Delay in seconds between frames (default: 0.08).")
    _add_target_style_args(sim_elem)

    # 'sim random-grey'
    sim_grey = sim_subparsers.add_parser(
        "random-grey",
        help="Display random greyscale noise on LED matrix.",
        epilog="Example: frameworkled sim random-grey --duration 15",
    )
    sim_grey.add_argument("--duration", type=int, default=10, help="Duration in seconds.")
    sim_grey.add_argument(
        "--no-animate",
        action="store_false",
        dest="animate",
        help="Disable hardware animation (for pure noise).",
    )

    # 'sim anagram-gof'
    sim_ana_gof = sim_subparsers.add_parser(
        "anagram-gof",
        help="Draw anagrams on LED matrix, then run GoL on them.",
        epilog="Example: frameworkled sim anagram-gof --words 3 --steps 50",
    )
    sim_ana_gof.add_argument("--words", type=int, default=4, help="Number of random words to use.")
    sim_ana_gof.add_argument("--steps", type=int, default=100, help="GoL steps per anagram.")
    sim_ana_gof.add_argument("--delay", type=float, default=0.1, help="Delay in seconds between GoL frames.")
    sim_ana_gof.add_argument(
        "--which",
        type=str,
        default="both",
        choices=["left", "right", "both"],
        help="Which module to draw on.",
    )

    # 'sim anagram-draw'
    sim_ana_draw = sim_subparsers.add_parser(
        "anagram-draw",
        help="Find and draw anagrams for random words on LED matrix.",
        epilog="Example: frameworkled sim anagram-draw --words 2",
    )
    sim_ana_draw.add_argument("--words", type=int, default=3, help="Number of random words to use.")
    sim_ana_draw.add_argument(
        "--which",
        type=str,
        default="both",
        choices=["left", "right", "both"],
        help="Which module to draw on.",
    )

    # 'sim math-gof'
    sim_math_gof = sim_subparsers.add_parser(
        "math-gof",
        help="Draw math graphs on LED matrix, then run GoL on them.",
        epilog="Example: frameworkled sim math-gof --steps 50",
    )
    sim_math_gof.add_argument("--steps", type=int, default=100, help="GoL steps per graph.")
    sim_math_gof.add_argument("--delay", type=float, default=0.1, help="Delay in seconds between GoL frames.")

    # 'sim math-graphs'
    sim_math_graphs = sim_subparsers.add_parser(
        "math-graphs",
        help="Show a sequence of random math graphs on LED matrix.",
        epilog="Example: frameworkled sim math-graphs --num 5 --delay 3 --hold 5",
    )
    sim_math_graphs.add_argument("--num", type=int, default=5, help="Number of graphs to show.")
    sim_math_graphs.add_argument("--delay", type=float, default=2.0, help="Delay in seconds between graphs.")
    sim_math_graphs.add_argument(
        "--which",
        type=str,
        default="both",
        choices=["left", "right", "both"],
        help="Which module to draw on.",
    )
    sim_math_graphs.add_argument(
        "--hold",
        type=float,
        default=0,
        help="Seconds to hold the final graph on screen (default: 0).",
    )

    # --- 6. Math Sub-parser ---
    math_parser = subparsers.add_parser(
        "math",
        help="Run local math visualization tools.",
        epilog="Example: frameworkled math plot sin",
    )
    math_subparsers = math_parser.add_subparsers(
        dest="math_command", required=True, help="Specific math command"
    )

    math_plot = math_subparsers.add_parser(
        "plot",
        help="Plot a predefined function locally and on the LED matrix.",
        epilog="Examples:\n    frameworkled math plot sin\n    frameworkled math plot tanh",
    )
    func_names = list(REGULAR_OPERATIONS.keys())
    choices_help = f"Picks from this predefined list: {', '.join(func_names)}"
    math_plot.add_argument(
        "function_string",
        type=str,
        choices=func_names + [""],
        help=choices_help,
    )
    math_plot.add_argument(
        "--points",
        type=int,
        default=500,
        help="Number of points to plot. Determines resolution (default: 500).",
    )

    # --- 7. MCP Server Sub-parser ---
    subparsers.add_parser(
        "mcp",
        help="Run the zero-dependency JSON-RPC 2.0 MCP server over stdio for AI agents.",
        epilog="Example: frameworkled mcp",
    )

    return parser


# --- Keyboard Command Handlers ---


def _run_kb_demo(duration: float) -> None:
    """Run a live RAM-only per-key brightness wave + universal brightness pulse demo."""
    dur = max(0.0, float(duration))
    with FW16Keyboard() as kb:
        saved = kb.capture_state()
        try:
            kb.set_direct_mode()
            leds = kb.get_leds_info()
            led_count = len(leds)
            max_x = max((led.x for led in leds), default=1) or 1
            max_y = max((led.y for led in leds), default=1) or 1
            xs = np.array([led.x / max_x for led in leds], dtype=np.float32)
            ys = np.array([led.y / max_y for led in leds], dtype=np.float32)

            start = time.monotonic()
            while True:
                elapsed = time.monotonic() - start
                if elapsed >= dur:
                    break
                phase = elapsed * 0.45
                hues = (xs * 0.75 + ys * 0.25 + phase) % 1.0
                rgb_arr = hsv_to_rgb_array(
                    hues,
                    np.ones(led_count, dtype=np.float32),
                    np.ones(led_count, dtype=np.float32),
                )
                wave = 0.5 + 0.5 * np.sin(2.0 * math.pi * (xs * 1.25 - elapsed * 1.2))
                per_key_bri = [int(round(45 + 210 * float(w))) for w in wave]

                if kb.supports_ext_brightness:
                    colors = [
                        (int(rgb_arr[i, 0]), int(rgb_arr[i, 1]), int(rgb_arr[i, 2]))
                        for i in range(led_count)
                    ]
                    kb.set_frame(colors)
                    kb.set_per_key_brightness(per_key_bri)
                    # Gentle universal brightness pulse (strictly RAM-only save=False)
                    uni = int(round(170 + 85 * (0.5 + 0.5 * math.sin(elapsed * 2.5))))
                    kb.set_universal_brightness(uni, save=False)
                else:
                    colors = []
                    for i in range(led_count):
                        scale = per_key_bri[i] / 255.0
                        colors.append(
                            (
                                int(round(int(rgb_arr[i, 0]) * scale)),
                                int(round(int(rgb_arr[i, 1]) * scale)),
                                int(round(int(rgb_arr[i, 2]) * scale)),
                            )
                        )
                    kb.set_frame(colors)

                time.sleep(0.033)
        except KeyboardInterrupt:
            log("Keyboard demo interrupted by user.")
        finally:
            kb.restore_state(saved)


def _dispatch_kb_command(args: argparse.Namespace) -> None:
    """Dispatch all ``kb`` / ``keyboard`` subcommands without touching LED matrices."""
    json_mode = bool(getattr(args, "json_output", False))
    sub = args.kb_command

    if sub == "bootloader":
        if not args.confirm:
            print(
                "Refusing to enter RP2040 bootloader without --confirm flag.\n"
                "Pass 'frameworkled kb bootloader --confirm' to intentionally jump "
                "the Framework 16 ANSI RGB Keyboard (32ac:0012) into BOOTSEL mode.",
                file=sys.stderr,
            )
            sys.exit(2)
        with FW16Keyboard() as kb:
            kb.jump_bootloader(confirm_magic=True)
        print("Bootloader jump command sent (RP2040 should enumerate as RPI-RP2).")
        return

    if sub == "flash":
        out_stream = sys.stderr if json_mode else sys.stdout

        def _confirm_flash(
            uf2_report: UF2ValidationReport,
            preflight: PreflightReport,
        ) -> bool:
            print("\n=== Framework 16 ANSI Keyboard UF2 Flash Confirmation ===", file=out_stream)
            print(f"  UF2 File:      {uf2_report.path}", file=out_stream)
            print(
                f"  Size / Blocks: {uf2_report.size_bytes} bytes "
                f"({uf2_report.num_blocks} blocks, {uf2_report.payload_bytes} payload bytes)",
                file=out_stream,
            )
            print(
                f"  Flash Range:   0x{uf2_report.min_addr:08x} .. 0x{uf2_report.max_addr:08x} "
                f"(Family: 0x{uf2_report.family_id:08x} RP2040)",
                file=out_stream,
            )
            print(f"  SHA-256:       {uf2_report.sha256}", file=out_stream)
            print(
                f"  ANSI Present:  {preflight.ansi_keyboard_present} "
                f"(paths: {', '.join(preflight.available_bootloader_paths) or 'none'})",
                file=out_stream,
            )
            for warn in uf2_report.warnings + preflight.warnings:
                print(f"  WARNING: {warn}", file=out_stream)
            print(
                "\n  SAFETY WARNINGS:\n"
                "  - Target is STRICTLY Framework Laptop 16 ANSI RGB Keyboard (32ac:0012).\n"
                "    NEVER flash ISO/JIS/Numpad/Macropad or white-backlight keyboards.\n"
                "  - Laptop BIOS 04.02+ (04.05 recommended) and firmware rebased on v0.3.1+\n"
                "    (sleep_l lid-closed wakeup fix) are required.",
                file=out_stream,
            )
            try:
                answer = input("Type 'y' or 'FLASH' to proceed [y/N]: ")
            except (EOFError, KeyboardInterrupt):
                return False
            return answer.strip().lower() in {"y", "yes", "flash"}

        confirm_cb = None if (args.yes or args.dry_run) else _confirm_flash
        try:
            result = flash_keyboard_uf2(
                args.uf2_path,
                dry_run=args.dry_run,
                from_bootloader=args.from_bootloader,
                confirm_callback=confirm_cb,
                wait_timeout=args.timeout,
            )
        except FlashSafetyError as exc:
            if json_mode:
                print(
                    json.dumps(
                        {"error": str(exc), "flashed": False, "aborted": False},
                        indent=2,
                    )
                )
            else:
                print(f"Flash safety error: {exc}", file=sys.stderr)
            sys.exit(1)

        if json_mode:
            print(json.dumps(result, indent=2))
        elif result.get("dry_run"):
            uf2_info = result["uf2"]
            pf_info = result["preflight"]
            print("Dry-run PASSED (no bootloader trigger or write performed).")
            print(f"  UF2:       {uf2_info['path']} ({uf2_info['num_blocks']} blocks)")
            print(f"  SHA-256:   {uf2_info['sha256']}")
            print(f"  Range:     {uf2_info['min_addr_hex']} .. {uf2_info['max_addr_hex']}")
            print(
                f"  BootPaths: {', '.join(pf_info['available_bootloader_paths']) or 'none'}"
            )
            for warn in uf2_info.get("warnings", []) + pf_info.get("warnings", []):
                print(f"  WARNING:   {warn}")
        elif result.get("aborted"):
            print("Flash aborted by user before bootloader entry.")
        else:
            print("Flash completed successfully.")
            print(f"  Method:       {result.get('bootloader_method')}")
            print(f"  Block Device: {result.get('block_device')}")
            print(f"  SHA-256:      {result['uf2']['sha256']}")
            print(f"  Re-enumerated ANSI 32ac:0012: {result.get('reenumerated')}")
        return

    if sub == "demo":
        _run_kb_demo(args.duration)
        return

    if sub == "apply":
        snap = load_snapshot(args.in_path)
        with FW16Keyboard() as kb:
            kb.set_direct_mode()
            colors = [(int(c[0]), int(c[1]), int(c[2])) for c in snap["colors"]]
            kb.set_frame(colors)
            if snap["per_key_brightness"] is not None and kb.supports_ext_brightness:
                kb.set_per_key_brightness(snap["per_key_brightness"])
            if kb.supports_ext_brightness:
                kb.set_universal_brightness(snap["universal_brightness"], save=False)
            payload = {
                "applied": True,
                "path": args.in_path,
                "led_count": len(colors),
                "universal_brightness": snap["universal_brightness"],
                "applied_per_key_brightness": (
                    snap["per_key_brightness"] is not None and kb.supports_ext_brightness
                ),
            }
        if json_mode:
            print(json.dumps(payload, indent=2))
        else:
            print(f"Applied snapshot {args.in_path} ({payload['led_count']} LEDs, RAM-only Direct mode).")
        return

    if sub == "info":
        with FW16Keyboard() as kb:
            info = kb.get_info_dict()
        if json_mode:
            print(json.dumps(info, indent=2))
        else:
            print(f"Device:                  {info['device']}")
            print(f"Protocol Version:        v{info['protocol_version']}")
            print(f"QMK Version:             {info['qmk_version']}")
            print(f"LED Count / Matrix Size: {info['led_count']} / {info['matrix_size']}")
            print(f"Mode:                    {info['mode']} ({info['mode_name']})")
            print(f"Speed:                   {info['speed']}")
            print(f"HSV:                     {info['hsv']}")
            print(f"Ext Brightness (v0.3.3): {info['supports_ext_brightness']}")
        return

    if sub == "leds":
        with FW16Keyboard() as kb:
            leds = kb.get_leds_info()
            pkb = kb.get_per_key_brightness() if kb.supports_ext_brightness else None
        records = [
            {
                "index": led.index,
                "key_name": led_index_to_key_name(led.index, led.keycode),
                "x": led.x,
                "y": led.y,
                "flags": led.flags,
                "r": led.r,
                "g": led.g,
                "b": led.b,
                "brightness": pkb[led.index] if pkb is not None else None,
                "keycode": led.keycode,
            }
            for led in leds
        ]
        if json_mode:
            print(json.dumps(records, indent=2))
        else:
            print(
                f"{'IDX':>3} {'KEY':<10} {'X':>3} {'Y':>3} {'FLG':>3} "
                f"{'R':>3} {'G':>3} {'B':>3} {'BRI':>4} {'KC':>4}"
            )
            for rec in records:
                bri_str = f"{rec['brightness']:>4}" if rec["brightness"] is not None else "   -"
                print(
                    f"{rec['index']:>3} {rec['key_name']:<10} {rec['x']:>3} {rec['y']:>3} "
                    f"{rec['flags']:>3} {rec['r']:>3} {rec['g']:>3} {rec['b']:>3} "
                    f"{bri_str} {rec['keycode']:>4}"
                )
        return

    if sub == "mode":
        mode_id = resolve_mode_id(args.mode)
        with FW16Keyboard() as kb:
            if args.hsv is not None:
                h, s, v = args.hsv
            else:
                _, _, h, s, v = kb.get_mode_info()
            kb.set_mode(mode_id, speed=args.speed, h=h, s=s, v=v, save=args.save)
            payload = {
                "mode": mode_id,
                "speed": args.speed,
                "hsv": [h, s, v],
                "saved": bool(args.save),
            }
        if json_mode:
            print(json.dumps(payload, indent=2))
        else:
            persistence = "saved to EEPROM" if args.save else "RAM-only"
            print(
                f"Set keyboard mode={mode_id} speed={args.speed} hsv=({h},{s},{v}) ({persistence})."
            )
        return

    if sub == "brightness":
        with FW16Keyboard() as kb:
            applied = kb.set_universal_brightness(args.level, save=args.save)
        payload = {"brightness": applied, "saved": bool(args.save)}
        if json_mode:
            print(json.dumps(payload, indent=2))
        else:
            persistence = "saved to EEPROM" if args.save else "RAM-only"
            print(f"Set universal keyboard brightness to {applied}/255 ({persistence}).")
        return

    if sub == "key-brightness":
        raw_selector = args.led
        with FW16Keyboard() as kb:
            if raw_selector.strip().lower() == "all":
                kb.fill_per_key_brightness(args.level)
                payload: dict[str, Any] = {"led": "all", "brightness": args.level}
            else:
                indices = resolve_key_selector(raw_selector, led_count=kb.led_count)
                kb.set_per_key_brightness({idx: args.level for idx in indices})
                is_single_numeric = raw_selector.strip().isdigit() and len(indices) == 1
                if is_single_numeric:
                    payload = {"led": indices[0], "brightness": args.level}
                else:
                    payload = {
                        "led": raw_selector,
                        "indices": indices,
                        "brightness": args.level,
                    }
        if json_mode:
            print(json.dumps(payload, indent=2))
        else:
            print(f"Set per-key brightness for {payload['led']} to {args.level}/255.")
        return

    if sub == "set-key":
        r, g, b = args.color
        raw_selector = args.led
        with FW16Keyboard() as kb:
            indices = resolve_key_selector(raw_selector, led_count=kb.led_count)
            kb.set_direct_mode()
            if len(indices) == 1:
                idx = indices[0]
                kb.set_single_led(idx, r, g, b)
                if args.brightness is not None:
                    kb.set_per_key_brightness({idx: args.brightness})
            else:
                current = [(led.r, led.g, led.b) for led in kb.get_leds_info()]
                for idx in indices:
                    current[idx] = (r, g, b)
                kb.set_frame(current)
                if args.brightness is not None:
                    kb.set_per_key_brightness({idx: args.brightness for idx in indices})

        is_single_numeric = raw_selector.strip().isdigit() and len(indices) == 1
        if is_single_numeric:
            # Preserve exact legacy JSON schema for single numeric LED index calls.
            payload = {
                "index": indices[0],
                "color": [r, g, b],
                "brightness": args.brightness,
            }
        else:
            payload = {
                "selector": raw_selector,
                "indices": indices,
                "color": [r, g, b],
                "brightness": args.brightness,
            }
            if len(indices) == 1:
                payload["index"] = indices[0]
        if json_mode:
            print(json.dumps(payload, indent=2))
        else:
            bri_suffix = f" brightness={args.brightness}" if args.brightness is not None else ""
            if is_single_numeric:
                print(
                    f"Set LED {indices[0]} to RGB({r}, {g}, {b}){bri_suffix} (RAM-only Direct mode)."
                )
            else:
                print(
                    f"Set {raw_selector!r} ({len(indices)} LED(s): {indices}) to "
                    f"RGB({r}, {g}, {b}){bri_suffix} (RAM-only Direct mode)."
                )
        return

    if sub == "set-keys":
        color_updates, brightness_updates = _parse_set_keys_spec(args.spec)
        with FW16Keyboard() as kb:
            if kb.led_count != ANSI_LED_COUNT:
                color_updates, brightness_updates = _parse_set_keys_spec(
                    args.spec, led_count=kb.led_count
                )
            for idx in set(color_updates) | set(brightness_updates):
                if not (0 <= idx < kb.led_count):
                    raise ValueError(
                        f"LED index {idx} out of range (expected 0..{kb.led_count - 1})."
                    )
            kb.set_direct_mode()
            if color_updates:
                current = [(led.r, led.g, led.b) for led in kb.get_leds_info()]
                for idx, rgb in color_updates.items():
                    current[idx] = rgb
                kb.set_frame(current)
            if brightness_updates:
                kb.set_per_key_brightness(brightness_updates)
            touched = sorted(set(color_updates) | set(brightness_updates))
            payload = {
                "updated": len(touched),
                "color_updates": len(color_updates),
                "brightness_updates": len(brightness_updates),
                "indices": touched,
            }
        if json_mode:
            print(json.dumps(payload, indent=2))
        else:
            print(
                f"Updated {payload['updated']} key(s) "
                f"(colors={payload['color_updates']}, brightness={payload['brightness_updates']}, RAM-only)."
            )
        return

    if sub == "mood":
        if args.list_presets:
            names = list(KEYBOARD_MOOD_PRESETS.keys())
            if json_mode:
                print(json.dumps(names, indent=2))
            else:
                print(f"Available keyboard mood presets ({len(names)}):")
                for name in names:
                    desc = KEYBOARD_MOOD_PRESETS[name].get("description", "")
                    print(f"  {name:<12} - {desc}")
            return

        if not args.preset:
            raise ValueError(
                "Provide a mood preset name "
                f"({', '.join(KEYBOARD_MOOD_PRESETS.keys())}) or pass --list."
            )

        # RAM-only (save=False) Direct mode paint via DeckToolController.
        # Do not call controller.close() so the painted mood stays active.
        controller = DeckToolController(kb_factory=lambda: FW16Keyboard())
        result = controller.keyboard_paint(
            preset=args.preset,
            base_brightness=args.brightness,
        )
        if json_mode:
            print(json.dumps(result, indent=2))
        else:
            print(
                f"Applied keyboard mood {result['preset']!r} "
                f"({result['updated_leds']} LEDs, {result['brightness_mode']}, RAM-only Direct mode)."
            )
        return

    if sub == "fill":
        r, g, b = args.color
        with FW16Keyboard() as kb:
            saved = kb.capture_state() if args.restore else None
            try:
                kb.set_direct_mode()
                kb.set_frame([(r, g, b)] * kb.led_count)
                if args.brightness is not None:
                    kb.fill_per_key_brightness(args.brightness)
                if args.hold > 0:
                    try:
                        time.sleep(args.hold)
                    except KeyboardInterrupt:
                        log("kb fill hold interrupted by user.")
            finally:
                if saved is not None:
                    kb.restore_state(saved)
            payload = {
                "color": [r, g, b],
                "brightness": args.brightness,
                "led_count": kb.led_count,
                "held": args.hold,
                "restored": bool(args.restore),
            }
        if json_mode:
            print(json.dumps(payload, indent=2))
        else:
            print(
                f"Filled {payload['led_count']} LEDs with RGB({r}, {g}, {b})"
                + (f" brightness={args.brightness}" if args.brightness is not None else "")
                + (" (restored previous state)." if args.restore else " (RAM-only Direct mode).")
            )
        return

    if sub == "clear":
        with FW16Keyboard() as kb:
            kb.set_direct_mode()
            kb.set_frame([(0, 0, 0)] * kb.led_count)
            payload = {"cleared": True, "led_count": kb.led_count}
        if json_mode:
            print(json.dumps(payload, indent=2))
        else:
            print(f"Cleared {payload['led_count']} keyboard LEDs (RAM-only Direct mode).")
        return

    if sub == "snapshot":
        with FW16Keyboard() as kb:
            snap = save_snapshot(kb, args.out_path)
        payload = {
            "path": args.out_path,
            "led_count": snap["led_count"],
            "universal_brightness": snap["universal_brightness"],
            "has_per_key_brightness": snap["per_key_brightness"] is not None,
        }
        if json_mode:
            print(json.dumps(payload, indent=2))
        else:
            print(f"Saved keyboard snapshot ({snap['led_count']} LEDs) to {args.out_path}.")
        return


# --- Main Execution ---


def main(argv: Optional[List[str]] = None) -> None:
    """Parse arguments and dispatch commands with strict per-device cleanup isolation."""
    parser = build_cli()

    if argv is None:
        if len(sys.argv) == 1:
            print(helper)
            return
        args = parser.parse_args()
    else:
        if len(argv) == 0:
            print(helper)
            return
        args = parser.parse_args(argv)

    if args.test:
        run_tests()
        return

    if not args.command:
        parser.print_help()
        return

    log.verbose = args.verbose

    if args.command == "mcp":
        # MCP owns stdout exclusively for JSON-RPC 2.0 and cleans up its own
        # DeckToolController on EOF. Never print "Done." or call reset_modules().
        run_mcp_server()
        return

    json_mode = bool(getattr(args, "json_output", False))

    # Only legacy LED-matrix-touching commands that do NOT manage their own
    # DisplaySurface context trigger reset_modules() in finally:.
    # kb/*, background/bg, and multi-target sim/* NEVER call reset_modules() here.
    touched_legacy_led_matrix = False
    completed_cleanly = False

    try:
        # --- 0. Background Command Dispatch ---
        if args.command in ("background", "bg"):
            style, bg_source, bg_file = _build_style_and_bg(args)
            run_background_mode(
                target=args.target,
                which=args.which,
                style=style,
                bg_source=bg_source,
                bg_file=bg_file,
                max_scenes=args.max_scenes,
            )

        # --- 1. LED Command Dispatch ---
        elif args.command == "led":
            if args.led_command == "version":
                if json_mode:
                    print(json.dumps(get_firmware_version_dict(), indent=2))
                else:
                    get_firmware_version()
            elif args.led_command == "ports":
                if json_mode:
                    print(json.dumps(list_ports_data(), indent=2))
                else:
                    output_ports()
            elif args.led_command == "brightness":
                set_brightness(args.level, which=args.which)
            elif args.led_command == "reset":
                reset_modules()
            elif args.led_command == "clear":
                touched_legacy_led_matrix = True
                clear_graph()
            elif args.led_command == "fill":
                touched_legacy_led_matrix = True
                fill_graph()
                if args.hold > 0:
                    log(f"Holding fill for {args.hold} seconds...")
                    time.sleep(args.hold)
            elif args.led_command == "start-anim":
                touched_legacy_led_matrix = True
                start_animation()
            elif args.led_command == "stop-anim":
                touched_legacy_led_matrix = True
                stop_animation()
            elif args.led_command == "art":
                if args.list_icons:
                    icons = sorted(PRESET_ICONS.keys())
                    if json_mode:
                        print(json.dumps(icons, indent=2))
                    else:
                        print(f"Available LED matrix preset icons ({len(icons)}):")
                        for name in icons:
                            rows = PRESET_ICONS[name]
                            h = len(rows)
                            w = max((len(row) for row in rows), default=0)
                            print(f"  {name:<14} ({h}x{w})")
                else:
                    if args.pattern is None:
                        raise ValueError(
                            "Provide a preset icon name, inline ASCII art, @file path, or pass --list."
                        )
                    if args.hold < 0:
                        raise ValueError(f"--hold must be >= 0, got {args.hold}")
                    art_input = _resolve_art_input(args.pattern)
                    result = draw_ascii_art(
                        art_input,
                        which=args.which,
                        center=args.center,
                    )
                    if args.hold > 0:
                        if not args.persist:
                            touched_legacy_led_matrix = True
                        log(f"Holding ASCII art for {args.hold} seconds...")
                        time.sleep(args.hold)
                    if json_mode:
                        print(json.dumps(result, indent=2))
                    else:
                        mode_label = "greyscale" if result["greyscale"] else "binary"
                        print(
                            f"Drew ASCII art on {result['which']} LED matrix "
                            f"({result['lit_pixels']} lit pixels, {mode_label})."
                        )
            elif args.led_command == "bar":
                if args.hold < 0:
                    raise ValueError(f"--hold must be >= 0, got {args.hold}")
                result = draw_progress_bar(
                    args.percent,
                    style=args.style,
                    which=args.which,
                )
                if args.hold > 0:
                    if not args.persist:
                        touched_legacy_led_matrix = True
                    log(f"Holding progress bar for {args.hold} seconds...")
                    time.sleep(args.hold)
                if json_mode:
                    print(json.dumps(result, indent=2))
                else:
                    print(
                        f"Drew {result['style']} bar at {result['percent']:.1f}% "
                        f"on {result['which']} LED matrix ({result['lit_pixels']} lit pixels)."
                    )

        # --- 2. Keyboard Command Dispatch ---
        elif args.command in ("kb", "keyboard"):
            _dispatch_kb_command(args)

        # --- 3. Text Command Dispatch ---
        elif args.command == "text":
            if args.text_command == "vertical":
                touched_legacy_led_matrix = not args.persist
                draw_text_vertical(args.text, args.font_size, args.which, args.row_offset)
                if args.hold > 0:
                    log(f"Holding text for {args.hold} seconds...")
                    time.sleep(args.hold)
            elif args.text_command == "horizontal":
                touched_legacy_led_matrix = not args.persist
                draw_text_horizontal(
                    args.text, args.font_size, args.which, args.x_offset, args.y_offset
                )
                if args.hold > 0:
                    log(f"Holding text for {args.hold} seconds...")
                    time.sleep(args.hold)
            elif args.text_command == "scroll":
                if args.loops < 0:
                    raise ValueError(f"--loops must be >= 0, got {args.loops}")
                touched_legacy_led_matrix = True
                eff_loops = None if args.loops == 0 else args.loops
                frames_rendered = scroll_text_on_matrix(
                    args.text,
                    direction=args.direction,
                    speed_sec=args.speed,
                    loops=eff_loops,
                    which=args.which,
                    font_size=args.font_size,
                    step=args.step,
                )
                if json_mode:
                    print(
                        json.dumps(
                            {
                                "text": args.text,
                                "direction": args.direction,
                                "which": args.which,
                                "loops": args.loops,
                                "frames_rendered": frames_rendered,
                            },
                            indent=2,
                        )
                    )
                else:
                    print(
                        f"Scrolled {args.text!r} ({args.direction}) on {args.which} "
                        f"LED matrix ({frames_rendered} frame(s))."
                    )

        # --- 4. Anagram Command Dispatch ---
        elif args.command == "anagram":
            touched_legacy_led_matrix = True
            if args.anagram_command == "draw":
                draw_anagram_on_matrix(args.word, args.which, args.animate)

        # --- 5. Simulation Command Dispatch ---
        elif args.command == "sim":
            sim_cmd = args.sim_command
            if sim_cmd == "bml":
                style, bg_source, bg_file = _build_style_and_bg(args)
                run_bml_simulation(
                    density=args.density,
                    timesteps=args.steps,
                    delay_sec=args.delay,
                    which=args.which,
                    target=args.target,
                    style=style,
                    bg_source=bg_source,
                    bg_file=bg_file,
                )
            elif sim_cmd == "bml-local":
                print(
                    f"Starting local BML simulation (density={args.density}, steps={args.steps})..."
                )
                print("Close the Matplotlib window to exit.")
                show_bml_local_animation(args.density, args.steps)
            elif sim_cmd == "hpp":
                style, bg_source, bg_file = _build_style_and_bg(args)
                run_hpp_simulation_surface(
                    initial_state=None,
                    density=args.density,
                    timesteps=args.steps,
                    delay_sec=args.delay,
                    which=args.which,
                    target=args.target,
                    style=style,
                    bg_source=bg_source,
                    bg_file=bg_file,
                )
            elif sim_cmd == "hpp-math":
                style, bg_source, bg_file = _build_style_and_bg(args)
                run_hpp_with_math(
                    density=args.density,
                    timesteps=args.steps,
                    delay_sec=args.delay,
                    graphs_count=args.graphs,
                    which=args.which,
                    target=args.target,
                    style=style,
                    bg_source=bg_source,
                    bg_file=bg_file,
                )
            elif sim_cmd == "outer":
                style, bg_source, bg_file = _build_style_and_bg(args)
                run_outer_totalistic_simulation(
                    initial_state=None,
                    b_rule=args.b_rule,
                    s_rule=args.s_rule,
                    timesteps=args.steps,
                    delay_sec=args.delay,
                    oscilation_max_steps=args.oscil_max,
                    still_board_max_steps=args.still_max,
                    empty_board_max_steps=args.empty_max,
                    which=args.which,
                    target=args.target,
                    style=style,
                    bg_source=bg_source,
                    bg_file=bg_file,
                )
            elif sim_cmd == "gof":
                style, bg_source, bg_file = _build_style_and_bg(args)
                pattern_name = None if args.board == "random" else args.board
                game_of_life_totalistic_sim(
                    initial_board=None,
                    generations=args.steps,
                    delay_sec=args.delay,
                    which=args.which,
                    target=args.target,
                    style=style,
                    bg_source=bg_source,
                    bg_file=bg_file,
                    pattern_name=pattern_name,
                )
            elif sim_cmd == "inner":
                style, bg_source, bg_file = _build_style_and_bg(args)
                run_inner_totalistic_simulation(
                    initial_state=None,
                    rule_number=args.rule,
                    timesteps=args.steps,
                    delay_sec=args.delay,
                    which=args.which,
                    target=args.target,
                    style=style,
                    bg_source=bg_source,
                    bg_file=bg_file,
                )
            elif sim_cmd == "brians-brain":
                style, bg_source, bg_file = _build_style_and_bg(args)
                run_brians_brain_simulation(
                    density=args.density,
                    timesteps=args.steps,
                    delay_sec=args.delay,
                    which=args.which,
                    target=args.target,
                    style=style,
                    bg_source=bg_source,
                    bg_file=bg_file,
                )
            elif sim_cmd == "generations":
                style, bg_source, bg_file = _build_style_and_bg(args)
                run_generations_simulation(
                    s_rule=args.s_rule,
                    b_rule=args.b_rule,
                    num_states=args.states,
                    density=args.density,
                    timesteps=args.steps,
                    delay_sec=args.delay,
                    which=args.which,
                    target=args.target,
                    style=style,
                    bg_source=bg_source,
                    bg_file=bg_file,
                )
            elif sim_cmd == "elementary":
                style, bg_source, bg_file = _build_style_and_bg(args)
                run_elementary_1d_simulation(
                    rule_number=args.rule,
                    seed_mode=args.seed,
                    timesteps=args.steps,
                    delay_sec=args.delay,
                    which=args.which,
                    target=args.target,
                    style=style,
                    bg_source=bg_source,
                    bg_file=bg_file,
                )
            elif sim_cmd == "random-grey":
                touched_legacy_led_matrix = True
                random_greyscale_animation(args.animate, args.duration)
            elif sim_cmd == "anagram-gof":
                touched_legacy_led_matrix = True
                run_anagrams_game_of_life(args.words, args.steps, args.delay, args.which)
            elif sim_cmd == "anagram-draw":
                touched_legacy_led_matrix = True
                run_draw_anagram_on_matrix(args.words, args.which)
            elif sim_cmd == "math-gof":
                touched_legacy_led_matrix = True
                run_math_funs_game_of_life(args.steps, args.delay)
            elif sim_cmd == "math-graphs":
                touched_legacy_led_matrix = True
                show_random_graphs(args.num, args.delay, args.which)
                if args.hold > 0:
                    time.sleep(args.hold)

        # --- 6. Math Command Dispatch ---
        elif args.command == "math":
            if args.math_command == "plot":
                op = args.function_string.strip()
                if op in REGULAR_OPERATIONS:
                    func = REGULAR_OPERATIONS[op]
                    log(f"Plotting predefined function: '{op}'")
                else:
                    print(
                        f"Error: '{op}' not found in REGULAR_OPERATIONS.",
                        file=sys.stderr,
                    )
                    print(
                        "Available functions are:",
                        list(REGULAR_OPERATIONS.keys()),
                        file=sys.stderr,
                    )
                    return

                touched_legacy_led_matrix = True
                log("Generating graph for matrix...")
                graph_matrix = pick_largest_graph(func)
                draw_matrix_on_board(graph_matrix, which="both")

                log("Generating local plot window...")
                plot_function(
                    func, -40, 40, args.points, f"Plot of {op}", label=op
                )

        completed_cleanly = True

    except KeyboardInterrupt:
        if not json_mode:
            print("\nCaught KeyboardInterrupt. Exiting cleanly.")
        completed_cleanly = True
    except (ValueError, RuntimeError, FileNotFoundError, OSError) as exc:
        if json_mode:
            print(json.dumps({"error": str(exc)}, indent=2))
        else:
            print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)
    except Exception as exc:
        if json_mode:
            print(json.dumps({"error": str(exc)}, indent=2))
        else:
            print(f"\nAn unhandled error occurred: {exc}", file=sys.stderr)
            import traceback

            traceback.print_exc(file=sys.stderr)
        sys.exit(1)
    finally:
        if touched_legacy_led_matrix:
            log("Cleaning up... resetting LED matrix modules.")
            reset_modules()

    if completed_cleanly and not json_mode:
        print("Done.")


# --- Built-in Test Suite ---


def run_tests() -> None:
    """Run a built-in test suite by simulating command-line arguments."""
    print("--- STARTING BUILT-IN TEST SUITE ---")

    try:
        math_test_func = list(REGULAR_OPERATIONS.keys())[0]
    except (NameError, IndexError):
        math_test_func = "sin"

    test_commands = [
        ["led", "version"],
        ["-v", "text", "vertical", "TEST", "--hold", "1.5"],
        ["sim", "gof", "--board", "blinker", "--steps", "25", "--delay", "0.05"],
        ["sim", "outer", "--b-rule", "3,6", "--s-rule", "2,3", "--steps", "25", "--delay", "0.05"],
        ["sim", "inner", "777", "--steps", "25", "--delay", "0.05"],
        ["sim", "bml-local", "--steps", "50"],
        ["math", "plot", math_test_func],
    ]

    try:
        for i, cmd in enumerate(test_commands):
            print(f"\n--- TEST {i + 1}/{len(test_commands)}: frameworkled {' '.join(cmd)} ---")
            try:
                main(cmd)
            except SystemExit:
                print(f"Test {i + 1} completed with SystemExit.")
            except Exception as e:
                print(f"--- TEST {i + 1} FAILED: {e} ---")

            if cmd[0] == "sim" and "local" not in cmd[1]:
                print("Pausing 2 seconds for visual check...")
                time.sleep(2)

    except Exception as e:
        print(f"\n--- TEST SUITE ABORTED: {e} ---")
    finally:
        print("\n--- TEST SUITE FINISHED ---")
        reset_modules()
        print("Modules reset.")


if __name__ == "__main__":
    if len(sys.argv) == 2 and sys.argv[1] == "--test":
        run_tests()
    else:
        main()
