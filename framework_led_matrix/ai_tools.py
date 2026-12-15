"""Unified AI toolset and stateful hardware controller for Framework Laptop 16.

Exposes 7 coarse, safe, multi-framework tool definitions (compatible with MCP,
OpenAI function calling, Ollama ``/api/chat`` tools, and Gemini tool calling)
backed by a thread-safe :class:`DeckToolController` managing:

- Both 34x9 Framework LED Matrix modules (USB ``32AC:0020`` via ``led_commands``)
- Framework Laptop 16 ANSI RGB Keyboard (USB ``32AC:0012`` via ``keyboard_hid``)
- Unified 34x34 3-Module Input Deck (``surfaces`` + pure-NumPy ``engine``)

Non-negotiable hardware safety invariants:
- Strictly RAM-only lighting and animation control; flashing and firmware-update
  operations are completely excluded from the AI/MCP tool surface.
- Hardcodes ``save=False`` on every keyboard mode and brightness write (100% RAM-only,
  zero RP2040 EEPROM/flash wear).
- Captures the user's pre-session keyboard state on first touch and cleanly restores it
  on ``restore=True``, ``stop_animation``, or :meth:`DeckToolController.close`.
"""

from __future__ import annotations

import ast
import atexit
import colorsys
import copy
import dataclasses
import math
import operator
import pathlib
import random
import threading
import time
from typing import Any, Callable, Sequence

import numpy as np

from framework_led_matrix.core import keyboard_hid, led_commands, surfaces
from framework_led_matrix.core.keyboard_hid import (
    FW16Keyboard,
    KeyboardState,
    MODE_DIRECT,
    MODE_OFF,
    NAMED_COLORS,
    OPENRGB_MODE_NAMES,
    parse_color,
    resolve_mode_id,
)
from framework_led_matrix.core.keyboard_keymap import (
    KEY_ZONES,
    describe_keyboard_layout,
    resolve_key_selector,
)
from framework_led_matrix.core.led_commands import HEIGHT, WIDTH
from framework_led_matrix.core.surfaces import BG_SOURCES, DisplaySurface, TARGETS
from framework_led_matrix.simulations.engine import (
    BMLTrafficSim,
    BaseSimulation,
    BriansBrainSim,
    Elementary1DSim,
    FrameStyle,
    GOF_PATTERNS_RELATIVE,
    GenerationsSim,
    HPPLatticeGasSim,
    InnerTotalisticSim,
    OuterTotalisticSim,
    PALETTES,
    place_pattern_centered,
)
from framework_led_matrix.utils.matrix_art import (
    PRESET_ICONS,
    generate_scroll_frames,
    parse_ascii_art,
    render_progress_bar,
)
from framework_led_matrix.utils.text_rendering import (
    get_matrix_from_text_horizontal,
    get_matrix_from_text_vertical,
)

# ---------------------------------------------------------------------------
# Constants & Presets
# ---------------------------------------------------------------------------

SIM_NAMES: tuple[str, ...] = (
    "gof",
    "outer",
    "inner",
    "bml",
    "hpp",
    "brians_brain",
    "generations",
    "elementary",
)

MATRIX_ACTIONS: tuple[str, ...] = ("text", "scroll", "art", "bar", "math", "clear")
VALID_WHICH: tuple[str, ...] = ("both", "left", "right")
BAR_STYLES: tuple[str, ...] = ("vertical", "center", "meter")

# Built-in keyboard mood presets. Every preset paints in RAM-only Direct mode.
KEYBOARD_MOOD_PRESETS: dict[str, dict[str, Any]] = {
    "cyberpunk": {
        "description": "Deep night base with neon cyan/magenta/purple highlights.",
        "base_color": "night",
        "base_brightness": 80,
        "keys": {
            "F-ROW": {"color": "purple", "brightness": 220},
            "WASD": {"color": "cyan", "brightness": 255},
            "ARROWS": {"color": "magenta", "brightness": 255},
            "SPACE": {"color": "magenta", "brightness": 255},
            "ESC": {"color": "red", "brightness": 255},
            "ENTER": {"color": "cyan", "brightness": 255},
        },
    },
    "cozy": {
        "description": "Warm candlelit typing glow with amber/orange accents.",
        "base_color": "warm",
        "base_brightness": 90,
        "keys": {
            "SPACE": {"color": "amber", "brightness": 220},
            "ENTER": {"color": "amber", "brightness": 220},
            "ESC": {"color": "orange", "brightness": 230},
        },
    },
    "vaporwave": {
        "description": "Horizontal row gradient from pink through purple/indigo/blue to cyan.",
        "base_color": "night",
        "base_brightness": 220,
        "keys": {
            "ROW0": {"color": "pink", "brightness": 220},
            "ROW1": {"color": "magenta", "brightness": 220},
            "ROW2": {"color": "purple", "brightness": 220},
            "ROW3": {"color": "indigo", "brightness": 220},
            "ROW4": {"color": "blue", "brightness": 220},
            "ROW5": {"color": "cyan", "brightness": 220},
        },
    },
    "gaming": {
        "description": "Low-glare night base with emerald WASD, amber modifiers, and cyan navigation.",
        "base_color": "night",
        "base_brightness": 45,
        "keys": {
            "NUMBERS": {"color": "blue", "brightness": 200},
            "WASD": {"color": "emerald", "brightness": 255},
            "SPACE": {"color": "cyan", "brightness": 255},
            "LSHIFT": {"color": "amber", "brightness": 240},
            "LCTRL": {"color": "amber", "brightness": 240},
            "ESC": {"color": "red", "brightness": 255},
            "ARROWS": {"color": "cyan", "brightness": 240},
        },
    },
    "coding": {
        "description": "Cool-white typing base with indigo modifiers and Vim/IDE highlights.",
        "base_color": "cool-white",
        "base_brightness": 55,
        "keys": {
            "MODIFIERS": {"color": "indigo", "brightness": 190},
            "HJKL": {"color": "cyan", "brightness": 240},
            "ESC": {"color": "red", "brightness": 255},
            "ENTER": {"color": "emerald", "brightness": 255},
            "BACKSPACE": {"color": "orange", "brightness": 240},
            "TAB": {"color": "purple", "brightness": 230},
        },
    },
    "nightlight": {
        "description": "Clean dim white typing backlight for dark rooms.",
        "base_color": "white",
        "base_brightness": 45,
        "keys": {},
    },
    "rainbow": {
        "description": "Smooth left-to-right HSV rainbow across all 97 LEDs by physical x coordinate.",
        "special": "rainbow_x",
        "base_brightness": 255,
        "keys": {},
    },
    "matrix": {
        "description": "Digital rain phosphor aesthetic with dim green base and bright emerald alphas.",
        "base_color": (0, 40, 12),
        "base_brightness": 50,
        "keys": {
            "ALPHA": {"color": "emerald", "brightness": 180},
            "SPACE": {"color": "green", "brightness": 220},
        },
    },
}


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class UnknownToolError(ValueError):
    """Raised when a caller requests a tool name not present in TOOL_SPECS."""


# ---------------------------------------------------------------------------
# Validation & Parsing Helpers
# ---------------------------------------------------------------------------


def _validate_bool(value: Any, name: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{name!r} must be a boolean, got {type(value).__name__}")
    return value


def _validate_u8(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name!r} must be an integer in 0..255, got {value!r}")
    if not (0 <= value <= 255):
        raise ValueError(f"{name!r} must be in 0..255, got {value}")
    return value


def _validate_non_negative_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name!r} must be an integer >= 0, got {value!r}")
    return value


def _validate_positive_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name!r} must be an integer >= 1, got {value!r}")
    return value


def _validate_float_range(
    value: Any,
    name: str,
    lo: float | None = None,
    hi: float | None = None,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name!r} must be a number, got {type(value).__name__}")
    fval = float(value)
    if not math.isfinite(fval):
        raise ValueError(f"{name!r} must be a finite number, got {value!r}")
    if lo is not None and fval < lo:
        raise ValueError(f"{name!r} must be >= {lo}, got {fval}")
    if hi is not None and fval > hi:
        raise ValueError(f"{name!r} must be <= {hi}, got {fval}")
    return fval


def _validate_which(which: Any) -> str:
    if not isinstance(which, str) or which not in VALID_WHICH:
        raise ValueError(
            f"Invalid 'which' value {which!r}. Expected one of {VALID_WHICH}."
        )
    return which


def _parse_rgb(color: str | Sequence[int]) -> tuple[int, int, int]:
    """Parse a color string (via ``keyboard_hid.parse_color``) or 3-int RGB sequence."""
    if isinstance(color, str):
        return parse_color(color)
    if isinstance(color, (list, tuple)) and len(color) == 3:
        r = _validate_u8(color[0], "color[0]")
        g = _validate_u8(color[1], "color[1]")
        b = _validate_u8(color[2], "color[2]")
        return (r, g, b)
    raise ValueError(
        f"Invalid color {color!r}. Expected a named color, '#RRGGBB', 'R,G,B', or [R, G, B]."
    )


def _scale_rgb(rgb: tuple[int, int, int], brightness: int) -> tuple[int, int, int]:
    """Software brightness scaling fallback for v0.3.2 firmware."""
    if brightness >= 255:
        return rgb
    if brightness <= 0:
        return (0, 0, 0)
    scale = brightness / 255.0
    return (
        max(0, min(255, int(round(rgb[0] * scale)))),
        max(0, min(255, int(round(rgb[1] * scale)))),
        max(0, min(255, int(round(rgb[2] * scale)))),
    )


def _rgb_to_qmk_hsv(rgb: tuple[int, int, int]) -> tuple[int, int, int]:
    """Convert 0..255 RGB tuple into 0..255 QMK HSV tuple."""
    h, s, v = colorsys.rgb_to_hsv(rgb[0] / 255.0, rgb[1] / 255.0, rgb[2] / 255.0)
    return (
        max(0, min(255, int(round(h * 255.0)))),
        max(0, min(255, int(round(s * 255.0)))),
        max(0, min(255, int(round(v * 255.0)))),
    )


def _parse_key_paint_entry(
    selector: str,
    spec: Any,
) -> tuple[tuple[int, int, int] | None, int | None]:
    """Parse a single entry of ``keyboard_paint(..., keys={...})``."""
    if isinstance(spec, (str, list, tuple)):
        return _parse_rgb(spec), 255
    if isinstance(spec, dict):
        allowed_keys = {"color", "brightness"}
        extra = set(spec.keys()) - allowed_keys
        if extra:
            raise ValueError(
                f"Unexpected field(s) {sorted(extra)} in key entry for {selector!r}; "
                "allowed keys are 'color' and 'brightness'."
            )
        rgb: tuple[int, int, int] | None = None
        bri: int | None = None
        if "color" in spec and spec["color"] is not None:
            rgb = _parse_rgb(spec["color"])
        if "brightness" in spec and spec["brightness"] is not None:
            bri = _validate_u8(spec["brightness"], f"keys[{selector!r}].brightness")
        if rgb is None and bri is None:
            raise ValueError(
                f"Key entry for {selector!r} must specify 'color', 'brightness', or both."
            )
        if rgb is not None and bri is None:
            bri = 255
        return rgb, bri
    raise ValueError(
        f"Invalid paint spec for {selector!r}: expected color string, [r,g,b], or "
        f"{{'color': ..., 'brightness': ...}} dict, got {type(spec).__name__}."
    )


def _validate_rule_list(values: Any, name: str) -> tuple[int, ...]:
    if not isinstance(values, (list, tuple)):
        raise ValueError(f"{name!r} must be a list of integers in 0..8, got {type(values).__name__}")
    out: list[int] = []
    for item in values:
        if isinstance(item, bool) or not isinstance(item, int) or not (0 <= item <= 8):
            raise ValueError(f"All entries in {name!r} must be integers in 0..8, got {item!r}")
        out.append(item)
    return tuple(out)


def _count_lit_pixels(matrix: Sequence[Sequence[int]]) -> int:
    return sum(1 for row in matrix for px in row if px > 0)


# ---------------------------------------------------------------------------
# Safe AST Math Expression Evaluator (no eval/exec)
# ---------------------------------------------------------------------------

_SAFE_BINOPS: dict[type[ast.operator], Callable[[float, float], float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: lambda a, b: a / (b if abs(b) >= 1e-6 else (1e-6 if b >= 0 else -1e-6)),
    ast.FloorDiv: lambda a, b: a // (b if abs(b) >= 1e-6 else (1e-6 if b >= 0 else -1e-6)),
    ast.Mod: lambda a, b: a % (b if abs(b) >= 1e-6 else 1e-6),
    ast.Pow: lambda a, b: a ** max(-100.0, min(100.0, b)),
}

_SAFE_UNARYOPS: dict[type[ast.unaryop], Callable[[float], float]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

_SAFE_CONSTANTS: dict[str, float] = {
    "pi": math.pi,
    "e": math.e,
    "tau": math.tau,
}


def _compile_safe_math_expression(expr: str) -> Callable[[float], float]:
    """Compile a simple 1-variable math expression ``f(x)`` safely using ``ast``."""
    cleaned = expr.strip()
    if not cleaned:
        raise ValueError("Math expression cannot be empty.")
    if len(cleaned) > 120:
        raise ValueError("Math expression exceeds maximum length of 120 characters.")

    try:
        tree = ast.parse(cleaned, mode="eval")
    except SyntaxError as exc:
        raise ValueError(f"Invalid math expression {expr!r}: {exc.msg}") from exc

    safe_funcs: dict[str, Callable[[float], float]] = {
        "sin": lambda v: float(np.sin(v)),
        "cos": lambda v: float(np.cos(v)),
        "tan": lambda v: float(np.tan(v)),
        "sinh": lambda v: float(np.sinh(np.clip(v, -50.0, 50.0))),
        "cosh": lambda v: float(np.cosh(np.clip(v, -50.0, 50.0))),
        "tanh": lambda v: float(np.tanh(v)),
        "exp": lambda v: float(np.exp(np.clip(v, -50.0, 50.0))),
        "log": lambda v: float(np.log(abs(v) + 1e-6)),
        "sqrt": lambda v: float(np.sqrt(abs(v))),
        "abs": lambda v: abs(float(v)),
        "sinc": lambda v: float(np.sinc(v)),
        "arcsin": lambda v: float(np.arcsin(np.clip(v, -1.0, 1.0))),
        "arccos": lambda v: float(np.arccos(np.clip(v, -1.0, 1.0))),
        "arctan": lambda v: float(np.arctan(v)),
        "arcsinh": lambda v: float(np.arcsinh(v)),
        "arccosh": lambda v: float(np.arccosh(max(1.0, float(v)))),
        "arctanh": lambda v: float(np.arctanh(np.clip(v, -0.999999, 0.999999))),
        "floor": lambda v: float(math.floor(v)),
        "ceil": lambda v: float(math.ceil(v)),
        "round": lambda v: float(round(v)),
    }

    def _validate_node(node: ast.AST, depth: int = 0) -> None:
        if depth > 20:
            raise ValueError("Math expression nesting depth exceeds safety limit.")
        if isinstance(node, ast.Expression):
            _validate_node(node.body, depth + 1)
        elif isinstance(node, ast.Constant):
            if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
                raise ValueError(f"Unsupported constant {node.value!r} in math expression.")
        elif isinstance(node, ast.Name):
            if node.id != "x" and node.id not in _SAFE_CONSTANTS:
                raise ValueError(
                    f"Unknown identifier {node.id!r} in math expression. "
                    "Use variable 'x', constants (pi, e, tau), or standard math functions."
                )
        elif isinstance(node, ast.BinOp):
            if type(node.op) not in _SAFE_BINOPS:
                raise ValueError(f"Unsupported binary operator in math expression.")
            _validate_node(node.left, depth + 1)
            _validate_node(node.right, depth + 1)
        elif isinstance(node, ast.UnaryOp):
            if type(node.op) not in _SAFE_UNARYOPS:
                raise ValueError(f"Unsupported unary operator in math expression.")
            _validate_node(node.operand, depth + 1)
        elif isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.func.id not in safe_funcs:
                fname = getattr(node.func, "id", type(node.func).__name__)
                raise ValueError(
                    f"Unsupported function call {fname!r}. Allowed: {sorted(safe_funcs)}."
                )
            if node.keywords or len(node.args) != 1:
                raise ValueError(
                    f"Function {node.func.id!r} expects exactly 1 positional argument."
                )
            _validate_node(node.args[0], depth + 1)
        else:
            raise ValueError(
                f"Disallowed syntax ({type(node).__name__}) in math expression {expr!r}."
            )

    _validate_node(tree)

    def _eval_node(node: ast.AST, x_val: float) -> float:
        if isinstance(node, ast.Expression):
            return _eval_node(node.body, x_val)
        if isinstance(node, ast.Constant):
            return float(node.value)  # type: ignore[arg-type]
        if isinstance(node, ast.Name):
            if node.id == "x":
                return x_val
            return _SAFE_CONSTANTS[node.id]
        if isinstance(node, ast.BinOp):
            left = _eval_node(node.left, x_val)
            right = _eval_node(node.right, x_val)
            return float(_SAFE_BINOPS[type(node.op)](left, right))
        if isinstance(node, ast.UnaryOp):
            val = _eval_node(node.operand, x_val)
            return float(_SAFE_UNARYOPS[type(node.op)](val))
        if isinstance(node, ast.Call):
            assert isinstance(node.func, ast.Name)
            arg = _eval_node(node.args[0], x_val)
            return safe_funcs[node.func.id](arg)
        raise ValueError(f"Unexpected AST node: {type(node).__name__}")

    def _fn(x: float) -> float:
        return _eval_node(tree, float(x))

    return _fn


# ---------------------------------------------------------------------------
# Tool Registry (7 Coarse Tools — MCP, OpenAI, Ollama, Gemini Compatible)
# ---------------------------------------------------------------------------

TOOL_SPECS: list[dict[str, Any]] = [
    {
        "name": "deck_status",
        "description": (
            "Inspect the Framework Laptop 16 LED Matrices, ANSI RGB Keyboard, any running "
            "background animation/scroll job, and the catalog of available simulations, "
            "palettes, mood presets, icons, and key zones. Set include_layout=true to "
            "retrieve the full 97-LED ANSI key map."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "include_layout": {
                    "type": "boolean",
                    "description": "Include the complete 97-LED ANSI keyboard key-to-LED layout map.",
                    "default": False,
                },
                "check_hardware": {
                    "type": "boolean",
                    "description": "Probe live LED Matrix serial modules and ANSI keyboard HID status.",
                    "default": True,
                },
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "matrix_display",
        "description": (
            "Draw static text, scrolling marquee text, pixel art/icons, progress bars, "
            "math function plots, or clear the 34x9 Framework LED Matrix module(s). "
            "Stops any running LED-matrix/deck background job first so frames never collide."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": list(MATRIX_ACTIONS),
                    "description": "Display operation to perform on the LED matrix.",
                },
                "text": {
                    "type": "string",
                    "description": "Text string for action='text' or action='scroll'.",
                },
                "orientation": {
                    "type": "string",
                    "enum": ["vertical", "horizontal"],
                    "description": "Static text orientation for action='text' (default: 'vertical').",
                    "default": "vertical",
                },
                "direction": {
                    "type": "string",
                    "enum": ["horizontal", "vertical"],
                    "description": "Scroll direction for action='scroll' (default: 'horizontal').",
                    "default": "horizontal",
                },
                "art": {
                    "type": "string",
                    "description": (
                        "Preset icon name (e.g. 'heart', 'skull', 'coffee', 'framework', 'star', "
                        "'bolt', 'smile', 'music') OR custom multiline ASCII/0-9 greyscale pixel art "
                        "for action='art'."
                    ),
                },
                "percent": {
                    "type": "number",
                    "minimum": 0,
                    "maximum": 100,
                    "description": "Fill percentage (0..100) for action='bar'.",
                },
                "bar_style": {
                    "type": "string",
                    "enum": list(BAR_STYLES),
                    "description": "Progress bar rendering style for action='bar' (default: 'vertical').",
                    "default": "vertical",
                },
                "math_func": {
                    "type": "string",
                    "description": (
                        "Math function name ('sin', 'cos', 'tan', 'sinc', 'exp', 'log', 'sqrt'), "
                        "'random', index, or simple f(x) expression (e.g. 'x**2', 'cos(2*x)') "
                        "for action='math'."
                    ),
                },
                "which": {
                    "type": "string",
                    "enum": list(VALID_WHICH),
                    "description": "Target LED matrix module: 'both', 'left', or 'right' (default: 'both').",
                    "default": "both",
                },
                "font_size": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 34,
                    "description": "Optional pixel font size for 'text' or 'scroll'.",
                },
                "speed_sec": {
                    "type": "number",
                    "minimum": 0,
                    "maximum": 5,
                    "description": "Frame delay in seconds for action='scroll' (default: 0.06).",
                    "default": 0.06,
                },
                "loops": {
                    "type": "integer",
                    "minimum": 0,
                    "description": "Number of scroll passes for action='scroll' (0 = loop until stopped, default: 2).",
                    "default": 2,
                },
                "blocking": {
                    "type": "boolean",
                    "description": "If false (default), action='scroll' runs in a background worker thread.",
                    "default": False,
                },
            },
            "required": ["action"],
            "additionalProperties": False,
        },
    },
    {
        "name": "keyboard_paint",
        "description": (
            "Paint the Framework Laptop 16 ANSI RGB Keyboard using a mood preset "
            "(cyberpunk, cozy, vaporwave, gaming, coding, nightlight, rainbow, matrix), "
            "a solid base color/brightness, per-key/zone highlights (e.g. WASD, SPACE, "
            "ARROWS, ESC, F-ROW, ROW0..ROW5), a built-in QMK effect mode (RAM-only), "
            "or restore=true to revert to the user's pre-session keyboard lighting."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "preset": {
                    "type": "string",
                    "enum": list(KEYBOARD_MOOD_PRESETS.keys()),
                    "description": "Built-in keyboard mood preset name.",
                },
                "base_color": {
                    "type": "string",
                    "description": "Base keyboard color (named color like 'night'/'warm'/'white', '#RRGGBB', or 'R,G,B').",
                },
                "base_brightness": {
                    "type": "integer",
                    "minimum": 0,
                    "maximum": 255,
                    "description": "Base per-key brightness (0..255).",
                },
                "keys": {
                    "type": "object",
                    "description": (
                        "Mapping from key/zone selector (e.g. 'WASD', 'SPACE', 'ESC', 'ARROWS', "
                        "'F-ROW', 'F1-F4', 'ROW0', 'W,A,S,D') to a color string or "
                        "{'color': str, 'brightness': 0..255} object."
                    ),
                },
                "mode": {
                    "type": "string",
                    "description": (
                        "Optional built-in QMK RGB Matrix mode name or numeric ID string "
                        "(e.g. 'digital_rain', 'cycle_pinwheel', 'breathing', 'typing_heatmap'). "
                        "Always applied RAM-only (save=False)."
                    ),
                },
                "speed": {
                    "type": "integer",
                    "minimum": 0,
                    "maximum": 255,
                    "description": "Animation speed (0..255) when setting a built-in QMK mode (default: 128).",
                    "default": 128,
                },
                "restore": {
                    "type": "boolean",
                    "description": "Restore the keyboard lighting state captured before this session touched it.",
                    "default": False,
                },
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "set_brightness",
        "description": (
            "Set brightness (0..255) for the ANSI RGB Keyboard (RAM-only, save=False) "
            "and/or the Framework LED Matrix module(s). Provide at least one of 'keyboard' or 'ledmatrix'."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "keyboard": {
                    "type": "integer",
                    "minimum": 0,
                    "maximum": 255,
                    "description": "Keyboard universal brightness (0..255, RAM-only).",
                },
                "ledmatrix": {
                    "type": "integer",
                    "minimum": 0,
                    "maximum": 255,
                    "description": "LED Matrix global brightness (0..255).",
                },
                "which": {
                    "type": "string",
                    "enum": list(VALID_WHICH),
                    "description": "Which LED matrix module to adjust: 'both', 'left', or 'right' (default: 'both').",
                    "default": "both",
                },
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "start_animation",
        "description": (
            "Start a live cellular-automaton animation in a non-blocking background worker "
            "on the RGB keyboard (6x16), LED matrix (34x9), or full 3-module unified input deck (34x34). "
            "Opens hardware synchronously so errors report immediately, and automatically reseeds "
            "when steps=0 (continuous mode)."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "sim": {
                    "type": "string",
                    "enum": list(SIM_NAMES),
                    "description": "Cellular automaton simulation to run (default: 'gof').",
                    "default": "gof",
                },
                "target": {
                    "type": "string",
                    "enum": list(TARGETS),
                    "description": "Display surface target: 'keyboard', 'ledmatrix', or 'deck' (default: 'keyboard').",
                    "default": "keyboard",
                },
                "which": {
                    "type": "string",
                    "enum": list(VALID_WHICH),
                    "description": "LED matrix selector when target='ledmatrix' (default: 'both').",
                    "default": "both",
                },
                "palette": {
                    "type": "string",
                    "enum": list(PALETTES),
                    "description": "Color palette for RGB surfaces (default: 'rainbow').",
                    "default": "rainbow",
                },
                "bg_color": {
                    "type": "string",
                    "description": "Solid base background color for keyboard/deck (default: '#140A28').",
                    "default": "#140A28",
                },
                "bg_brightness": {
                    "type": "integer",
                    "minimum": 0,
                    "maximum": 255,
                    "description": "Base background per-key brightness 0..255 (default: 55).",
                    "default": 55,
                },
                "fg_color": {
                    "type": "string",
                    "description": "Optional fixed foreground color overriding the palette.",
                },
                "birth_color": {
                    "type": "string",
                    "description": "Optional highlight color for newly born cells.",
                },
                "fg_brightness": {
                    "type": "integer",
                    "minimum": 0,
                    "maximum": 255,
                    "description": "Active cell per-key brightness 0..255 (default: 255).",
                    "default": 255,
                },
                "trail_decay": {
                    "type": "number",
                    "minimum": 0.0,
                    "maximum": 0.95,
                    "description": "Afterglow trail decay factor 0.0..0.95 (default: 0.65).",
                    "default": 0.65,
                },
                "bg_source": {
                    "type": "string",
                    "enum": list(BG_SOURCES),
                    "description": "Keyboard base layer source: 'solid', 'current', or 'file' (default: 'solid').",
                    "default": "solid",
                },
                "bg_file": {
                    "type": "string",
                    "description": "Path to JSON keyboard snapshot when bg_source='file'.",
                },
                "board": {
                    "type": "string",
                    "description": (
                        "Starting pattern for sim='gof': 'random' or a named pattern "
                        "(e.g. 'glider', 'blinker', 'lwss', 'r_pentomino', 'acorn', 'pentadecathlon')."
                    ),
                    "default": "random",
                },
                "b_rule": {
                    "type": "array",
                    "items": {"type": "integer", "minimum": 0, "maximum": 8},
                    "description": "Birth neighbor counts (0..8) for 'outer' or 'generations'.",
                },
                "s_rule": {
                    "type": "array",
                    "items": {"type": "integer", "minimum": 0, "maximum": 8},
                    "description": "Survival neighbor counts (0..8) for 'outer' or 'generations'.",
                },
                "rule": {
                    "type": "integer",
                    "minimum": 0,
                    "description": "Numeric rule ID (default 777 for 'inner', default 30 for 'elementary' 0..255).",
                },
                "states": {
                    "type": "integer",
                    "minimum": 3,
                    "maximum": 32,
                    "description": "Total state count for sim='generations' (default: 4).",
                    "default": 4,
                },
                "density": {
                    "type": "number",
                    "minimum": 0.0,
                    "maximum": 1.0,
                    "description": "Optional initial random fill density (0.0..1.0).",
                },
                "delay_sec": {
                    "type": "number",
                    "minimum": 0.0,
                    "maximum": 10.0,
                    "description": "Delay between animation ticks in seconds (default: 0.08).",
                    "default": 0.08,
                },
                "steps": {
                    "type": "integer",
                    "minimum": 0,
                    "description": "Total frames to render (0 = run continuously until stop_animation, default: 0).",
                    "default": 0,
                },
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "stop_animation",
        "description": (
            "Stop any running background animation or scrolling text job, cleanly join the worker, "
            "optionally restore the saved keyboard lighting state (RAM-only), and clear the LED matrix "
            "if it was used during this session."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "restore_keyboard": {
                    "type": "boolean",
                    "description": "Restore the user's original keyboard lighting state (default: true).",
                    "default": True,
                },
                "clear_matrix": {
                    "type": "boolean",
                    "description": "Clear LED matrix module(s) if touched by this session (default: true).",
                    "default": True,
                },
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "keyboard_snapshot",
        "description": (
            "Save the current ANSI RGB Keyboard colors and per-key brightness to a JSON file, "
            "or load and apply a saved JSON snapshot in RAM-only Direct mode (save=False)."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ["save", "apply"],
                    "description": "'save' captures keyboard state to JSON; 'apply' loads and paints it.",
                },
                "path": {
                    "type": "string",
                    "description": "Filesystem path for the JSON snapshot file.",
                },
            },
            "required": ["action", "path"],
            "additionalProperties": False,
        },
    },
]

_TOOL_NAME_SET: frozenset[str] = frozenset(spec["name"] for spec in TOOL_SPECS)


# ---------------------------------------------------------------------------
# Background Job Tracking
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class _ActiveJob:
    job_id: int
    kind: str  # "animation" | "matrix_scroll"
    target: str  # "ledmatrix" | "keyboard" | "deck"
    details: dict[str, Any]
    started_at: float
    stop_event: threading.Event
    thread: threading.Thread
    surface: DisplaySurface | None = None
    frames_rendered: int = 0
    reseed_count: int = 0
    error: str | None = None

    def summary(self) -> dict[str, Any]:
        return {
            "job_id": self.job_id,
            "kind": self.kind,
            "target": self.target,
            "details": dict(self.details),
            "elapsed_sec": round(max(0.0, time.monotonic() - self.started_at), 3),
            "frames_rendered": self.frames_rendered,
            "reseed_count": self.reseed_count,
            "error": self.error,
        }


# ---------------------------------------------------------------------------
# Stateful, Thread-Safe DeckToolController
# ---------------------------------------------------------------------------


class DeckToolController:
    """Thread-safe controller executing AI/MCP tools across LED Matrices and ANSI Keyboard.

    Supports full dependency injection for hardware-free unit testing:
    - ``kb_factory``: zero-arg callable returning an :class:`FW16Keyboard`-compatible object.
    - ``surface_factory``: callable matching :func:`surfaces.create_surface`.
    - ``led_backend``: module/object matching :mod:`framework_led_matrix.core.led_commands`.
    """

    def __init__(
        self,
        kb_factory: Callable[[], FW16Keyboard] | None = None,
        surface_factory: Callable[..., DisplaySurface] | None = None,
        led_backend: Any | None = None,
    ) -> None:
        self._kb_factory: Callable[[], FW16Keyboard] = (
            kb_factory if kb_factory is not None else lambda: keyboard_hid.FW16Keyboard()
        )
        self._surface_factory: Callable[..., DisplaySurface] = (
            surface_factory if surface_factory is not None else surfaces.create_surface
        )
        self._led_backend: Any = led_backend if led_backend is not None else led_commands

        self._lock = threading.RLock()
        self._active_job: _ActiveJob | None = None
        self._job_counter: int = 0
        self._saved_kb_state: KeyboardState | None = None
        self._matrix_touched: bool = False
        self._closed: bool = False

    # --- Internal Lifecycle Helpers ---

    def _get_live_job(self) -> _ActiveJob | None:
        with self._lock:
            job = self._active_job
            if job is not None and not job.thread.is_alive():
                self._active_job = None
                return None
            return job

    def _stop_active_job(
        self,
        *,
        only_targets: tuple[str, ...] | None = None,
        restore_surface_keyboard: bool | None = None,
        timeout: float = 3.0,
    ) -> dict[str, Any] | None:
        with self._lock:
            job = self._active_job
            if job is None:
                return None
            if not job.thread.is_alive():
                self._active_job = None
                return None
            if only_targets is not None and job.target not in only_targets:
                return None

            if restore_surface_keyboard is not None and job.surface is not None:
                if hasattr(job.surface, "restore_on_close"):
                    job.surface.restore_on_close = restore_surface_keyboard
                kb_surf = getattr(job.surface, "_keyboard_surface", None)
                if kb_surf is not None and hasattr(kb_surf, "restore_on_close"):
                    kb_surf.restore_on_close = restore_surface_keyboard

            job.stop_event.set()

        job.thread.join(timeout=max(0.1, float(timeout)))

        with self._lock:
            summary = job.summary()
            if self._active_job is job and not job.thread.is_alive():
                self._active_job = None
            return summary

    def _open_keyboard(self) -> FW16Keyboard:
        return self._kb_factory()

    @staticmethod
    def _close_keyboard_safely(kb: Any) -> None:
        close_fn = getattr(kb, "close", None)
        if callable(close_fn):
            close_fn()

    def _capture_kb_state_if_needed(self, kb: FW16Keyboard) -> None:
        with self._lock:
            already_saved = self._saved_kb_state is not None
        if not already_saved:
            captured = kb.capture_state()
            with self._lock:
                if self._saved_kb_state is None:
                    self._saved_kb_state = captured

    def _restore_saved_kb_state(self) -> bool:
        with self._lock:
            saved = self._saved_kb_state
        if saved is None:
            return False
        kb = self._open_keyboard()
        try:
            kb.restore_state(saved)
        finally:
            self._close_keyboard_safely(kb)
        with self._lock:
            if self._saved_kb_state is saved:
                self._saved_kb_state = None
        return True

    def _next_job_id(self) -> int:
        with self._lock:
            self._job_counter += 1
            return self._job_counter

    # --- Tool 1: deck_status ---

    def deck_status(
        self,
        include_layout: bool = False,
        check_hardware: bool = True,
    ) -> dict[str, Any]:
        """Return active job info, hardware status, and available options catalog."""
        include_layout = _validate_bool(include_layout, "include_layout")
        check_hardware = _validate_bool(check_hardware, "check_hardware")

        live_job = self._get_live_job()
        active_job_info = live_job.summary() if live_job is not None else None

        # 1. LED Matrix status
        led_status: dict[str, Any]
        if not check_hardware:
            led_status = {"checked": False}
        else:
            try:
                paths = dict(self._led_backend.get_module_paths())
                connected = bool(paths.get("left") or paths.get("right"))
                if connected:
                    versions: dict[str, Any] | None = None
                    if hasattr(self._led_backend, "get_firmware_version_dict"):
                        try:
                            vinfo = self._led_backend.get_firmware_version_dict()
                            versions = {
                                "left": vinfo.get("left"),
                                "right": vinfo.get("right"),
                            }
                        except Exception:
                            versions = None
                    led_status = {
                        "connected": True,
                        "paths": paths,
                        "width": WIDTH,
                        "height": HEIGHT,
                    }
                    if versions is not None:
                        led_status["versions"] = versions
                else:
                    led_status = {
                        "connected": False,
                        "paths": {"left": None, "right": None},
                        "error": "No Framework LED Matrix (32AC:0020) modules detected.",
                    }
            except Exception as exc:
                led_status = {"connected": False, "error": str(exc)}

        # 2. ANSI Keyboard status
        kb_status: dict[str, Any]
        with self._lock:
            has_saved = self._saved_kb_state is not None

        if not check_hardware:
            kb_status = {"checked": False, "has_saved_state": has_saved}
        elif live_job is not None and live_job.target in ("keyboard", "deck"):
            kb_status = {
                "connected": True,
                "busy": True,
                "active_job": live_job.kind,
                "has_saved_state": has_saved,
            }
        else:
            kb: Any = None
            try:
                kb = self._open_keyboard()
                info = dict(kb.get_info_dict())
                if "hsv" in info and isinstance(info["hsv"], tuple):
                    info["hsv"] = list(info["hsv"])
                kb_status = {
                    "connected": True,
                    **info,
                    "has_saved_state": has_saved,
                }
            except Exception as exc:
                kb_status = {
                    "connected": False,
                    "error": str(exc),
                    "has_saved_state": has_saved,
                }
            finally:
                if kb is not None:
                    self._close_keyboard_safely(kb)

        result: dict[str, Any] = {
            "active_job": active_job_info,
            "led_matrix": led_status,
            "keyboard": kb_status,
            "available": {
                "sims": list(SIM_NAMES),
                "palettes": list(PALETTES),
                "moods": list(KEYBOARD_MOOD_PRESETS.keys()),
                "icons": sorted(PRESET_ICONS.keys()),
                "zones": sorted(KEY_ZONES.keys()),
                "colors": sorted(NAMED_COLORS.keys()),
                "gof_boards": ["random"] + sorted(GOF_PATTERNS_RELATIVE.keys()),
            },
        }
        if include_layout:
            result["keyboard_layout"] = describe_keyboard_layout()
        return result

    # --- Tool 2: matrix_display ---

    def matrix_display(
        self,
        action: str,
        text: str | None = None,
        orientation: str = "vertical",
        direction: str = "horizontal",
        art: str | None = None,
        percent: float | None = None,
        bar_style: str = "vertical",
        math_func: str | None = None,
        which: str = "both",
        font_size: int | None = None,
        speed_sec: float = 0.06,
        loops: int = 2,
        blocking: bool = False,
    ) -> dict[str, Any]:
        """Render text, scrolling marquee, ASCII art/icons, progress bars, math plots, or clear."""
        if not isinstance(action, str):
            raise ValueError(f"'action' must be a string, got {type(action).__name__}")
        action_norm = action.strip().lower()
        if action_norm not in MATRIX_ACTIONS:
            raise ValueError(
                f"Unknown matrix_display action {action!r}. Expected one of {MATRIX_ACTIONS}."
            )
        which = _validate_which(which)

        if font_size is not None:
            font_size = _validate_positive_int(font_size, "font_size")

        # Validate action-specific arguments before touching hardware or stopping jobs.
        if action_norm == "text":
            if not isinstance(text, str) or not text:
                raise ValueError("'text' must be a non-empty string for action='text'.")
            if not isinstance(orientation, str) or orientation.strip().lower() not in (
                "vertical",
                "horizontal",
            ):
                raise ValueError(
                    f"Invalid orientation {orientation!r}. Expected 'vertical' or 'horizontal'."
                )
            orient_norm = orientation.strip().lower()

            self._stop_active_job(only_targets=("ledmatrix", "deck"))
            if orient_norm == "vertical":
                matrix = get_matrix_from_text_vertical(text, font_size=font_size)
            else:
                matrix = get_matrix_from_text_horizontal(text, font_size=font_size)
            self._led_backend.draw_matrix_on_board(matrix, which=which)
            with self._lock:
                self._matrix_touched = True
            return {
                "ok": True,
                "action": "text",
                "text": text,
                "orientation": orient_norm,
                "which": which,
                "lit_pixels": _count_lit_pixels(matrix),
            }

        if action_norm == "clear":
            self._stop_active_job(only_targets=("ledmatrix", "deck"))
            blank = [[0] * WIDTH for _ in range(HEIGHT)]
            self._led_backend.draw_matrix_on_board(blank, which=which)
            with self._lock:
                self._matrix_touched = True
            return {
                "ok": True,
                "action": "clear",
                "which": which,
            }

        if action_norm == "art":
            if art is None or (isinstance(art, str) and not art.strip()):
                raise ValueError(
                    "'art' must be a preset icon name or multiline ASCII string for action='art'."
                )
            mono, grey, is_greyscale = parse_ascii_art(
                art, height=HEIGHT, width=WIDTH, center=True
            )
            preset_name: str | None = None
            if isinstance(art, str) and "\n" not in art and "\r" not in art:
                candidate = art.strip().lower().replace("-", "_")
                if candidate in PRESET_ICONS:
                    preset_name = candidate

            self._stop_active_job(only_targets=("ledmatrix", "deck"))
            if is_greyscale:
                self._led_backend.draw_greyscale_on_board(grey, which=which)
            else:
                self._led_backend.draw_matrix_on_board(mono, which=which)
            with self._lock:
                self._matrix_touched = True
            return {
                "ok": True,
                "action": "art",
                "preset": preset_name,
                "which": which,
                "greyscale": is_greyscale,
                "lit_pixels": _count_lit_pixels(mono),
            }

        if action_norm == "bar":
            if percent is None:
                raise ValueError("'percent' (0..100) is required for action='bar'.")
            pct_val = _validate_float_range(percent, "percent")
            clamped_pct = max(0.0, min(100.0, pct_val))
            if not isinstance(bar_style, str) or bar_style.strip().lower() not in BAR_STYLES:
                raise ValueError(
                    f"Invalid bar_style {bar_style!r}. Expected one of {BAR_STYLES}."
                )
            style_norm = bar_style.strip().lower()
            matrix = render_progress_bar(
                clamped_pct, style=style_norm, height=HEIGHT, width=WIDTH
            )
            is_greyscale = style_norm == "meter"

            self._stop_active_job(only_targets=("ledmatrix", "deck"))
            if is_greyscale:
                self._led_backend.draw_greyscale_on_board(matrix, which=which)
            else:
                self._led_backend.draw_matrix_on_board(matrix, which=which)
            with self._lock:
                self._matrix_touched = True
            return {
                "ok": True,
                "action": "bar",
                "percent": clamped_pct,
                "bar_style": style_norm,
                "which": which,
                "greyscale": is_greyscale,
                "lit_pixels": _count_lit_pixels(matrix),
            }

        if action_norm == "math":
            if not isinstance(math_func, str) or not math_func.strip():
                raise ValueError("'math_func' is required for action='math'.")
            label, fn = self._resolve_math_function(math_func)
            # Lazily import math_engine to avoid matplotlib startup overhead on import.
            from framework_led_matrix.core import math_engine

            matrix = math_engine.pick_largest_graph(fn)
            self._stop_active_job(only_targets=("ledmatrix", "deck"))
            self._led_backend.draw_matrix_on_board(matrix, which=which)
            with self._lock:
                self._matrix_touched = True
            return {
                "ok": True,
                "action": "math",
                "math_func": label,
                "which": which,
                "lit_pixels": _count_lit_pixels(matrix),
            }

        # action_norm == "scroll"
        if not isinstance(text, str) or not text.strip():
            raise ValueError("'text' must be a non-empty string for action='scroll'.")
        if not isinstance(direction, str) or direction.strip().lower() not in (
            "horizontal",
            "vertical",
        ):
            raise ValueError(
                f"Invalid direction {direction!r}. Expected 'horizontal' or 'vertical'."
            )
        dir_norm = direction.strip().lower()
        speed_val = _validate_float_range(speed_sec, "speed_sec", lo=0.0)
        loops_val = _validate_non_negative_int(loops, "loops")
        blocking_val = _validate_bool(blocking, "blocking")

        if blocking_val and loops_val == 0:
            raise ValueError("loops=0 (infinite scroll) cannot be combined with blocking=True.")

        frames = generate_scroll_frames(
            text=text,
            direction=dir_norm,
            font_size=font_size,
            height=HEIGHT,
            width=WIDTH,
        )

        if blocking_val:
            self._stop_active_job(only_targets=("ledmatrix", "deck"))
            rendered = 0
            for _ in range(loops_val):
                for frame in frames:
                    self._led_backend.draw_matrix_on_board(frame, which=which)
                    rendered += 1
                    if speed_val > 0:
                        time.sleep(speed_val)
            with self._lock:
                self._matrix_touched = True
            return {
                "ok": True,
                "action": "scroll",
                "text": text,
                "direction": dir_norm,
                "which": which,
                "blocking": True,
                "loops": loops_val,
                "frame_count": len(frames),
                "frames_rendered": rendered,
            }

        # Non-blocking background scroll: stop any existing background job so only 1 runs.
        self._stop_active_job()

        # Render frame 0 synchronously so hardware issues fail immediately.
        self._led_backend.draw_matrix_on_board(frames[0], which=which)
        with self._lock:
            self._matrix_touched = True

        stop_event = threading.Event()
        job_id = self._next_job_id()
        details = {
            "text": text,
            "direction": dir_norm,
            "which": which,
            "loops": loops_val,
            "speed_sec": speed_val,
            "frame_count": len(frames),
        }

        def _scroll_worker(job_ref: _ActiveJob) -> None:
            try:
                loop_idx = 0
                start_frame_idx = 1  # frame 0 already drawn synchronously
                while not stop_event.is_set():
                    if loops_val > 0 and loop_idx >= loops_val:
                        break
                    for frame in frames[start_frame_idx:]:
                        if speed_val > 0 and stop_event.wait(speed_val):
                            return
                        if stop_event.is_set():
                            return
                        self._led_backend.draw_matrix_on_board(frame, which=which)
                        job_ref.frames_rendered += 1
                    start_frame_idx = 0
                    loop_idx += 1
            except Exception as exc:
                job_ref.error = str(exc)
            finally:
                with self._lock:
                    if self._active_job is job_ref:
                        self._active_job = None

        holder: list[_ActiveJob] = []

        def _entry() -> None:
            _scroll_worker(holder[0])

        worker = threading.Thread(
            target=_entry,
            name=f"fw16-matrix-scroll-{job_id}",
            daemon=True,
        )
        job = _ActiveJob(
            job_id=job_id,
            kind="matrix_scroll",
            target="ledmatrix",
            details=details,
            started_at=time.monotonic(),
            stop_event=stop_event,
            thread=worker,
            surface=None,
            frames_rendered=1,
        )
        holder.append(job)

        with self._lock:
            self._active_job = job
        worker.start()

        return {
            "ok": True,
            "action": "scroll",
            "running": True,
            "job_id": job_id,
            "text": text,
            "direction": dir_norm,
            "which": which,
            "loops": loops_val,
            "speed_sec": speed_val,
            "frame_count": len(frames),
            "frames_rendered": 1,
        }

    @staticmethod
    def _resolve_math_function(math_func: str) -> tuple[str, Callable[[float], float]]:
        from framework_led_matrix.core import math_engine

        raw = math_func.strip()
        low = raw.lower()
        if low == "random":
            idx = random.randrange(len(math_engine.MATH_OPERATIONS))
            return f"random[{idx}]", math_engine.MATH_OPERATIONS[idx]
        if low in math_engine.REGULAR_OPERATIONS:
            return low, math_engine.REGULAR_OPERATIONS[low]
        if raw.isdigit():
            idx = int(raw)
            if 0 <= idx < len(math_engine.MATH_OPERATIONS):
                return f"math_op[{idx}]", math_engine.MATH_OPERATIONS[idx]
            raise ValueError(
                f"Math function index {idx} out of range (0..{len(math_engine.MATH_OPERATIONS) - 1})."
            )
        return raw, _compile_safe_math_expression(raw)

    # --- Tool 3: keyboard_paint ---

    def keyboard_paint(
        self,
        preset: str | None = None,
        base_color: str | None = None,
        base_brightness: int | None = None,
        keys: dict[str, Any] | None = None,
        mode: str | int | None = None,
        speed: int = 128,
        restore: bool = False,
    ) -> dict[str, Any]:
        """Paint the ANSI RGB Keyboard with presets, base colors, key/zone highlights, or QMK modes."""
        restore = _validate_bool(restore, "restore")

        if restore:
            self._stop_active_job(
                only_targets=("keyboard", "deck"),
                restore_surface_keyboard=True,
            )
            restored = self._restore_saved_kb_state()
            return {
                "ok": True,
                "restored": restored,
                "save": False,
                "message": (
                    "Restored pre-session keyboard lighting state (RAM-only)."
                    if restored
                    else "No previously captured keyboard state to restore."
                ),
            }

        preset_key: str | None = None
        if preset is not None:
            if not isinstance(preset, str):
                raise ValueError(f"'preset' must be a string, got {type(preset).__name__}")
            preset_key = preset.strip().lower()
            if preset_key not in KEYBOARD_MOOD_PRESETS:
                raise ValueError(
                    f"Unknown keyboard preset {preset!r}. "
                    f"Available presets: {sorted(KEYBOARD_MOOD_PRESETS)}."
                )

        base_rgb: tuple[int, int, int] | None = None
        if base_color is not None:
            base_rgb = _parse_rgb(base_color)

        base_bri: int | None = None
        if base_brightness is not None:
            base_bri = _validate_u8(base_brightness, "base_brightness")

        speed_val = _validate_u8(speed, "speed")

        mode_id: int | None = None
        if mode is not None:
            mode_id = resolve_mode_id(mode)

        parsed_keys: list[tuple[str, tuple[int, int, int] | None, int | None]] = []
        if keys is not None:
            if not isinstance(keys, dict):
                raise ValueError(f"'keys' must be a dict mapping selectors to colors, got {type(keys).__name__}")
            for sel, spec in keys.items():
                if not isinstance(sel, str):
                    raise ValueError(f"Key selector must be a string, got {type(sel).__name__}")
                k_rgb, k_bri = _parse_key_paint_entry(sel, spec)
                parsed_keys.append((sel, k_rgb, k_bri))

        if (
            preset_key is None
            and base_rgb is None
            and base_bri is None
            and not parsed_keys
            and mode_id is None
        ):
            raise ValueError(
                "keyboard_paint requires at least one of: 'preset', 'base_color', "
                "'base_brightness', 'keys', 'mode', or restore=True."
            )

        if mode_id is not None and mode_id != MODE_DIRECT and (
            preset_key is not None or parsed_keys
        ):
            raise ValueError(
                "Cannot combine a non-Direct QMK effect 'mode' with 'preset' or per-key 'keys'."
            )

        # Stop any running keyboard or unified deck animation first.
        self._stop_active_job(only_targets=("keyboard", "deck"))

        kb = self._open_keyboard()
        try:
            self._capture_kb_state_if_needed(kb)

            # Built-in QMK effect mode path (strictly RAM-only: save=False!)
            if mode_id is not None and mode_id != MODE_DIRECT:
                _, _, cur_h, cur_s, cur_v = kb.get_mode_info()
                if base_rgb is not None:
                    h, s, v_rgb = _rgb_to_qmk_hsv(base_rgb)
                    v = base_bri if base_bri is not None else v_rgb
                else:
                    h, s = cur_h, cur_s
                    v = base_bri if base_bri is not None else (cur_v if cur_v > 0 else 255)

                kb.set_mode(mode_id, speed=speed_val, h=h, s=s, v=v, save=False)
                if base_bri is not None and kb.supports_ext_brightness:
                    kb.set_universal_brightness(v, save=False)

                mode_name = OPENRGB_MODE_NAMES.get(
                    mode_id, "off" if mode_id == MODE_OFF else f"mode_{mode_id}"
                )
                return {
                    "ok": True,
                    "mode": mode_id,
                    "mode_name": mode_name,
                    "speed": speed_val,
                    "hsv": [h, s, v],
                    "save": False,
                }

            # Direct-mode per-key painting path
            led_count = kb.led_count
            touched_indices: set[int] = set()
            applied_selectors: list[str] = []

            if preset_key is not None:
                p_spec = KEYBOARD_MOOD_PRESETS[preset_key]
                if p_spec.get("special") == "rainbow_x":
                    leds_info = kb.get_leds_info()
                    colors = self._compute_rainbow_x_colors(leds_info, led_count)
                    eff_bri = (
                        base_bri
                        if base_bri is not None
                        else int(p_spec.get("base_brightness", 255))
                    )
                    brightness = [eff_bri] * led_count
                    touched_indices.update(range(led_count))
                else:
                    eff_base_rgb = (
                        base_rgb
                        if base_rgb is not None
                        else _parse_rgb(p_spec["base_color"])
                    )
                    eff_base_bri = (
                        base_bri
                        if base_bri is not None
                        else int(p_spec["base_brightness"])
                    )
                    colors = [eff_base_rgb] * led_count
                    brightness = [eff_base_bri] * led_count
                    touched_indices.update(range(led_count))

                    for p_sel, p_entry in p_spec.get("keys", {}).items():
                        p_rgb, p_bri = _parse_key_paint_entry(p_sel, p_entry)
                        for idx in resolve_key_selector(p_sel, led_count=led_count):
                            if p_rgb is not None:
                                colors[idx] = p_rgb
                            if p_bri is not None:
                                brightness[idx] = p_bri
                            touched_indices.add(idx)
                        applied_selectors.append(p_sel)
            else:
                if base_rgb is not None:
                    colors = [base_rgb] * led_count
                    eff_bri = base_bri if base_bri is not None else 255
                    brightness = [eff_bri] * led_count
                    touched_indices.update(range(led_count))
                else:
                    leds_info = kb.get_leds_info()
                    colors = [(led.r, led.g, led.b) for led in leds_info[:led_count]]
                    if len(colors) < led_count:
                        colors.extend([(0, 0, 0)] * (led_count - len(colors)))
                    if base_bri is not None:
                        brightness = [base_bri] * led_count
                        touched_indices.update(range(led_count))
                    elif kb.supports_ext_brightness:
                        cur_pkb = kb.get_per_key_brightness()
                        brightness = list(cur_pkb[:led_count])
                        if len(brightness) < led_count:
                            brightness.extend([255] * (led_count - len(brightness)))
                    else:
                        brightness = [255] * led_count

            # Apply caller's explicit key/zone overrides on top.
            for sel, k_rgb, k_bri in parsed_keys:
                indices = resolve_key_selector(sel, led_count=led_count)
                for idx in indices:
                    if k_rgb is not None:
                        colors[idx] = k_rgb
                    if k_bri is not None:
                        brightness[idx] = k_bri
                    touched_indices.add(idx)
                applied_selectors.append(sel)

            kb.set_direct_mode()
            if kb.supports_ext_brightness:
                kb.set_frame(colors)
                kb.set_per_key_brightness(brightness)
                brightness_mode = "hardware_per_key"
            else:
                scaled = [_scale_rgb(rgb, bri) for rgb, bri in zip(colors, brightness)]
                kb.set_frame(scaled)
                brightness_mode = "software_rgb_scale"

            return {
                "ok": True,
                "preset": preset_key,
                "mode": MODE_DIRECT,
                "mode_name": "direct",
                "led_count": led_count,
                "updated_leds": len(touched_indices),
                "selectors_applied": applied_selectors,
                "brightness_mode": brightness_mode,
                "save": False,
            }
        finally:
            self._close_keyboard_safely(kb)

    @staticmethod
    def _compute_rainbow_x_colors(
        leds_info: Sequence[Any],
        led_count: int,
    ) -> list[tuple[int, int, int]]:
        """Compute a smooth left-to-right HSV rainbow from physical LED ``x`` coordinates."""
        if not leds_info:
            return [
                tuple(
                    int(round(c * 255.0))
                    for c in colorsys.hsv_to_rgb((i / max(1, led_count)) * 0.9, 1.0, 1.0)
                )
                for i in range(led_count)
            ]  # type: ignore[misc]

        xs = [int(getattr(led, "x", i)) for i, led in enumerate(leds_info[:led_count])]
        min_x = min(xs)
        max_x = max(xs)
        span_x = max_x - min_x

        colors: list[tuple[int, int, int]] = []
        for idx in range(led_count):
            if idx < len(xs) and span_x > 0:
                frac = (xs[idx] - min_x) / float(span_x)
            else:
                frac = idx / float(max(1, led_count - 1))
            hue = (frac * 0.9) % 1.0
            r, g, b = colorsys.hsv_to_rgb(hue, 1.0, 1.0)
            colors.append(
                (
                    max(0, min(255, int(round(r * 255.0)))),
                    max(0, min(255, int(round(g * 255.0)))),
                    max(0, min(255, int(round(b * 255.0)))),
                )
            )
        return colors

    # --- Tool 4: set_brightness ---

    def set_brightness(
        self,
        keyboard: int | None = None,
        ledmatrix: int | None = None,
        which: str = "both",
    ) -> dict[str, Any]:
        """Set brightness for keyboard (RAM-only save=False) and/or LED matrix modules."""
        if keyboard is None and ledmatrix is None:
            raise ValueError(
                "set_brightness requires at least one of 'keyboard' or 'ledmatrix' (0..255)."
            )
        which = _validate_which(which)

        kb_val = _validate_u8(keyboard, "keyboard") if keyboard is not None else None
        lm_val = _validate_u8(ledmatrix, "ledmatrix") if ledmatrix is not None else None

        result: dict[str, Any] = {"ok": True, "save": False}

        if kb_val is not None:
            live_job = self._get_live_job()
            if live_job is not None and live_job.target in ("keyboard", "deck"):
                raise RuntimeError(
                    "Keyboard animation is currently running; call stop_animation "
                    "before changing universal keyboard brightness."
                )
            kb = self._open_keyboard()
            try:
                self._capture_kb_state_if_needed(kb)
                if kb.supports_ext_brightness:
                    applied = kb.set_universal_brightness(kb_val, save=False)
                    method = "universal_0xF0"
                else:
                    mode, speed, h, s, _ = kb.get_mode_info()
                    kb.set_mode(mode, speed=speed, h=h, s=s, v=kb_val, save=False)
                    applied = kb_val
                    method = "mode_hsv_v"
                result["keyboard"] = {
                    "brightness": applied,
                    "method": method,
                    "save": False,
                }
            finally:
                self._close_keyboard_safely(kb)

        if lm_val is not None:
            self._led_backend.set_brightness(lm_val, which=which)
            with self._lock:
                self._matrix_touched = True
            result["ledmatrix"] = {
                "brightness": lm_val,
                "which": which,
            }

        return result

    # --- Tool 5: start_animation ---

    def start_animation(
        self,
        sim: str = "gof",
        target: str = "keyboard",
        which: str = "both",
        palette: str = "rainbow",
        bg_color: str = "#140A28",
        bg_brightness: int = 55,
        fg_color: str | None = None,
        birth_color: str | None = None,
        fg_brightness: int = 255,
        trail_decay: float = 0.65,
        bg_source: str = "solid",
        bg_file: str | None = None,
        board: str = "random",
        b_rule: list[int] | None = None,
        s_rule: list[int] | None = None,
        rule: int | None = None,
        states: int = 4,
        density: float | None = None,
        delay_sec: float = 0.08,
        steps: int = 0,
    ) -> dict[str, Any]:
        """Start a cellular automaton animation on keyboard, LED matrix, or unified deck."""
        if not isinstance(sim, str):
            raise ValueError(f"'sim' must be a string, got {type(sim).__name__}")
        sim_name = sim.strip().lower().replace("-", "_")
        if sim_name not in SIM_NAMES:
            raise ValueError(
                f"Unknown simulation {sim!r}. Expected one of {SIM_NAMES}."
            )

        if not isinstance(target, str) or target not in TARGETS:
            raise ValueError(
                f"Unknown target {target!r}. Expected one of {TARGETS}."
            )
        which = _validate_which(which)

        if not isinstance(palette, str) or palette not in PALETTES:
            raise ValueError(
                f"Unknown palette {palette!r}. Expected one of {PALETTES}."
            )

        bg_rgb = _parse_rgb(bg_color)
        bg_bri = _validate_u8(bg_brightness, "bg_brightness")
        fg_rgb = _parse_rgb(fg_color) if fg_color is not None else None
        birth_rgb = _parse_rgb(birth_color) if birth_color is not None else None
        fg_bri = _validate_u8(fg_brightness, "fg_brightness")
        decay_val = _validate_float_range(trail_decay, "trail_decay", lo=0.0, hi=0.95)

        if not isinstance(bg_source, str) or bg_source not in BG_SOURCES:
            raise ValueError(
                f"Unknown bg_source {bg_source!r}. Expected one of {BG_SOURCES}."
            )
        eff_bg_source = "file" if (bg_file is not None and bg_source == "solid") else bg_source
        if eff_bg_source == "file" and not bg_file:
            raise ValueError("'bg_file' is required when bg_source='file'.")

        if not isinstance(board, str) or not board.strip():
            raise ValueError("'board' must be a non-empty string.")
        board_key = board.strip().lower().replace("-", "_")
        if sim_name == "gof" and board_key != "random" and board_key not in GOF_PATTERNS_RELATIVE:
            raise ValueError(
                f"Unknown GoF board {board!r}. Use 'random' or one of "
                f"{sorted(GOF_PATTERNS_RELATIVE)}."
            )

        parsed_b_rule = _validate_rule_list(b_rule, "b_rule") if b_rule is not None else None
        parsed_s_rule = _validate_rule_list(s_rule, "s_rule") if s_rule is not None else None

        rule_val: int | None = None
        if rule is not None:
            rule_val = _validate_non_negative_int(rule, "rule")
            if sim_name == "elementary" and rule_val > 255:
                raise ValueError(f"Elementary 1D rule must be in 0..255, got {rule_val}.")

        states_val = _validate_positive_int(states, "states")
        if sim_name == "generations" and states_val < 3:
            raise ValueError(f"'states' for generations must be >= 3, got {states_val}.")

        density_val = (
            _validate_float_range(density, "density", lo=0.0, hi=1.0)
            if density is not None
            else None
        )
        delay_val = _validate_float_range(delay_sec, "delay_sec", lo=0.0)
        steps_val = _validate_non_negative_int(steps, "steps")

        style = FrameStyle(
            palette=palette,
            fg_color=fg_rgb,
            birth_color=birth_rgb,
            bg_color=bg_rgb,
            bg_brightness=bg_bri,
            fg_brightness=fg_bri,
            trail_decay=decay_val,
        )

        # Cleanly stop any previous background job before opening hardware.
        self._stop_active_job()

        # Open surface synchronously so hardware connection errors fail immediately!
        surface = self._surface_factory(
            target=target,
            which=which,
            bg_source=eff_bg_source,
            bg_file=bg_file,
            bg_color=bg_rgb,
            bg_brightness=bg_bri,
            fg_brightness=fg_bri,
            restore_on_close=True,
        )
        surface.open()

        def _make_sim(*, reseed: bool = False) -> BaseSimulation:
            return self._build_simulation(
                sim_name=sim_name,
                height=surface.height,
                width=surface.width,
                board_key="random" if reseed else board_key,
                b_rule=parsed_b_rule,
                s_rule=parsed_s_rule,
                rule=rule_val,
                states=states_val,
                density=density_val,
                trail_decay=decay_val,
                reseed=reseed,
            )

        try:
            sim_obj = _make_sim(reseed=False)
            surface.render(sim_obj.render(style))
        except Exception:
            try:
                surface.close()
            finally:
                pass
            raise

        if target in ("ledmatrix", "deck"):
            with self._lock:
                self._matrix_touched = True

        # Single-frame animation finishes synchronously and closes cleanly.
        if steps_val == 1:
            surface.close()
            return {
                "ok": True,
                "running": False,
                "sim": sim_name,
                "target": target,
                "width": surface.width,
                "height": surface.height,
                "palette": palette,
                "steps": 1,
                "delay_sec": delay_val,
                "frames_rendered": 1,
            }

        stop_event = threading.Event()
        job_id = self._next_job_id()
        details = {
            "sim": sim_name,
            "target": target,
            "which": which,
            "palette": palette,
            "board": board_key if sim_name == "gof" else None,
            "steps": steps_val,
            "delay_sec": delay_val,
            "width": surface.width,
            "height": surface.height,
        }

        def _anim_worker(job_ref: _ActiveJob) -> None:
            current_sim = sim_obj
            try:
                while not stop_event.is_set():
                    if steps_val > 0 and job_ref.frames_rendered >= steps_val:
                        break
                    if delay_val > 0 and stop_event.wait(delay_val):
                        break
                    if stop_event.is_set():
                        break

                    current_sim.step()
                    if current_sim.halted:
                        if steps_val == 0:
                            current_sim = _make_sim(reseed=True)
                            job_ref.reseed_count += 1
                        else:
                            surface.render(current_sim.render(style))
                            job_ref.frames_rendered += 1
                            break

                    surface.render(current_sim.render(style))
                    job_ref.frames_rendered += 1
            except Exception as exc:
                job_ref.error = str(exc)
            finally:
                try:
                    surface.close()
                except Exception as close_exc:
                    if job_ref.error is None:
                        job_ref.error = f"surface close error: {close_exc}"
                with self._lock:
                    if self._active_job is job_ref:
                        self._active_job = None

        holder: list[_ActiveJob] = []

        def _entry() -> None:
            _anim_worker(holder[0])

        worker = threading.Thread(
            target=_entry,
            name=f"fw16-anim-{sim_name}-{job_id}",
            daemon=True,
        )
        job = _ActiveJob(
            job_id=job_id,
            kind="animation",
            target=target,
            details=details,
            started_at=time.monotonic(),
            stop_event=stop_event,
            thread=worker,
            surface=surface,
            frames_rendered=1,
        )
        holder.append(job)

        with self._lock:
            self._active_job = job
        worker.start()

        return {
            "ok": True,
            "running": True,
            "job_id": job_id,
            "sim": sim_name,
            "target": target,
            "width": surface.width,
            "height": surface.height,
            "palette": palette,
            "steps": steps_val,
            "delay_sec": delay_val,
            "frames_rendered": 1,
        }

    @staticmethod
    def _build_simulation(
        *,
        sim_name: str,
        height: int,
        width: int,
        board_key: str,
        b_rule: tuple[int, ...] | None,
        s_rule: tuple[int, ...] | None,
        rule: int | None,
        states: int,
        density: float | None,
        trail_decay: float,
        reseed: bool = False,
    ) -> BaseSimulation:
        if sim_name == "gof":
            if board_key == "random":
                return OuterTotalisticSim(
                    height=height,
                    width=width,
                    b_rule=(3,),
                    s_rule=(2, 3),
                    density=0.35 if density is None else density,
                    trail_decay=trail_decay,
                )
            initial = place_pattern_centered(GOF_PATTERNS_RELATIVE[board_key], height, width)
            return OuterTotalisticSim(
                height=height,
                width=width,
                b_rule=(3,),
                s_rule=(2, 3),
                initial_state=initial,
                trail_decay=trail_decay,
            )

        if sim_name == "outer":
            return OuterTotalisticSim(
                height=height,
                width=width,
                b_rule=(3,) if b_rule is None else b_rule,
                s_rule=(2, 3) if s_rule is None else s_rule,
                density=0.35 if density is None else density,
                trail_decay=trail_decay,
            )

        if sim_name == "inner":
            return InnerTotalisticSim(
                height=height,
                width=width,
                rule_number=777 if rule is None else rule,
                density=0.35 if density is None else density,
                trail_decay=trail_decay,
            )

        if sim_name == "bml":
            return BMLTrafficSim(
                height=height,
                width=width,
                density=0.35 if density is None else density,
            )

        if sim_name == "hpp":
            return HPPLatticeGasSim(
                height=height,
                width=width,
                density=0.5 if density is None else density,
            )

        if sim_name == "brians_brain":
            return BriansBrainSim(
                height=height,
                width=width,
                density=0.25 if density is None else density,
            )

        if sim_name == "generations":
            return GenerationsSim(
                height=height,
                width=width,
                s_rule=(3, 4, 5) if s_rule is None else s_rule,
                b_rule=(2,) if b_rule is None else b_rule,
                num_states=states,
                density=0.25 if density is None else density,
            )

        if sim_name == "elementary":
            return Elementary1DSim(
                height=height,
                width=width,
                rule_number=30 if rule is None else rule,
                seed_mode="random" if reseed else "center",
            )

        raise ValueError(f"Unsupported simulation {sim_name!r}")

    # --- Tool 6: stop_animation ---

    def stop_animation(
        self,
        restore_keyboard: bool = True,
        clear_matrix: bool = True,
    ) -> dict[str, Any]:
        """Stop active background job, optionally restore keyboard state and clear LED matrix."""
        restore_keyboard = _validate_bool(restore_keyboard, "restore_keyboard")
        clear_matrix = _validate_bool(clear_matrix, "clear_matrix")

        stopped_job = self._stop_active_job(restore_surface_keyboard=restore_keyboard)

        keyboard_restored = bool(
            stopped_job is not None
            and stopped_job.get("target") in ("keyboard", "deck")
            and restore_keyboard
        )
        if restore_keyboard:
            if self._restore_saved_kb_state():
                keyboard_restored = True

        matrix_cleared = False
        if clear_matrix:
            was_anim_on_matrix = bool(
                stopped_job is not None
                and stopped_job.get("kind") == "animation"
                and stopped_job.get("target") in ("ledmatrix", "deck")
            )
            with self._lock:
                touched = self._matrix_touched
            if was_anim_on_matrix:
                # LedMatrixSurface.close() / UnifiedDeckSurface.close() already cleared the matrix.
                matrix_cleared = True
                with self._lock:
                    self._matrix_touched = False
            elif touched:
                blank = [[0] * WIDTH for _ in range(HEIGHT)]
                self._led_backend.draw_matrix_on_board(blank, which="both")
                matrix_cleared = True
                with self._lock:
                    self._matrix_touched = False

        return {
            "ok": True,
            "stopped": stopped_job is not None,
            "stopped_job": stopped_job,
            "keyboard_restored": keyboard_restored,
            "matrix_cleared": matrix_cleared,
        }

    # --- Tool 7: keyboard_snapshot ---

    def keyboard_snapshot(self, action: str, path: str) -> dict[str, Any]:
        """Save current keyboard colors/brightness to JSON or apply a saved snapshot (RAM-only)."""
        if not isinstance(action, str):
            raise ValueError(f"'action' must be 'save' or 'apply', got {type(action).__name__}")
        action_norm = action.strip().lower()
        if action_norm not in ("save", "apply"):
            raise ValueError(f"Invalid snapshot action {action!r}. Expected 'save' or 'apply'.")
        if not isinstance(path, str) or not path.strip():
            raise ValueError("'path' must be a non-empty file path string.")

        resolved_path = pathlib.Path(path)

        if action_norm == "save":
            live_job = self._get_live_job()
            if live_job is not None and live_job.target in ("keyboard", "deck"):
                raise RuntimeError(
                    "Stop the running keyboard animation before saving a snapshot."
                )
            kb = self._open_keyboard()
            try:
                snap = keyboard_hid.save_snapshot(kb, resolved_path)
            finally:
                self._close_keyboard_safely(kb)
            return {
                "ok": True,
                "action": "save",
                "path": str(resolved_path),
                "led_count": snap["led_count"],
                "universal_brightness": snap["universal_brightness"],
                "has_per_key_brightness": snap["per_key_brightness"] is not None,
            }

        # action_norm == "apply": validate JSON before stopping jobs or touching hardware.
        snap = keyboard_hid.load_snapshot(resolved_path)
        self._stop_active_job(only_targets=("keyboard", "deck"))

        kb = self._open_keyboard()
        try:
            self._capture_kb_state_if_needed(kb)
            colors = [(int(c[0]), int(c[1]), int(c[2])) for c in snap["colors"]]
            pkb = snap["per_key_brightness"]
            uni_bri = int(snap["universal_brightness"])

            kb.set_direct_mode()
            if kb.supports_ext_brightness:
                kb.set_frame(colors)
                if pkb is not None:
                    kb.set_per_key_brightness(pkb)
                else:
                    kb.fill_per_key_brightness(255)
                kb.set_universal_brightness(uni_bri, save=False)
                brightness_mode = "hardware_per_key"
            else:
                if pkb is not None:
                    scaled = [_scale_rgb(rgb, bri) for rgb, bri in zip(colors, pkb)]
                    kb.set_frame(scaled)
                else:
                    kb.set_frame(colors)
                mode, speed, h, s, _ = kb.get_mode_info()
                kb.set_mode(mode, speed=speed, h=h, s=s, v=uni_bri, save=False)
                brightness_mode = "software_rgb_scale"

            return {
                "ok": True,
                "action": "apply",
                "path": str(resolved_path),
                "led_count": snap["led_count"],
                "universal_brightness": uni_bri,
                "brightness_mode": brightness_mode,
                "save": False,
            }
        finally:
            self._close_keyboard_safely(kb)

    # --- Unified Tool Dispatch ---

    def call_tool(
        self,
        name: str,
        arguments: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Validate and dispatch a named AI/MCP tool call to the matching controller method."""
        if not isinstance(name, str) or name not in _TOOL_NAME_SET:
            raise UnknownToolError(
                f"Unknown tool {name!r}. Available tools: {get_tool_names()}."
            )
        if arguments is None:
            args: dict[str, Any] = {}
        elif isinstance(arguments, dict):
            args = dict(arguments)
        else:
            raise ValueError(
                f"Tool arguments must be a JSON object/dict, got {type(arguments).__name__}."
            )

        spec = _TOOL_SPEC_BY_NAME[name]
        allowed_params = set(spec["inputSchema"].get("properties", {}).keys())
        unexpected = sorted(set(args.keys()) - allowed_params)
        if unexpected:
            raise ValueError(
                f"Unexpected argument(s) for tool {name!r}: {unexpected}. "
                f"Allowed: {sorted(allowed_params)}."
            )
        missing = [
            req
            for req in spec["inputSchema"].get("required", [])
            if req not in args or args[req] is None
        ]
        if missing:
            raise ValueError(f"Missing required argument(s) for tool {name!r}: {missing}.")

        dispatch: dict[str, Callable[..., dict[str, Any]]] = {
            "deck_status": self.deck_status,
            "matrix_display": self.matrix_display,
            "keyboard_paint": self.keyboard_paint,
            "set_brightness": self.set_brightness,
            "start_animation": self.start_animation,
            "stop_animation": self.stop_animation,
            "keyboard_snapshot": self.keyboard_snapshot,
        }
        return dispatch[name](**args)

    # --- Safe Shutdown ---

    def close(self) -> None:
        """Stop active workers and restore keyboard state if touched. Safe if nothing was opened."""
        with self._lock:
            if self._closed:
                return
            self._closed = True

        try:
            self._stop_active_job(restore_surface_keyboard=True)
        except Exception:
            pass

        # Restore saved keyboard state ONLY if we previously captured one.
        try:
            self._restore_saved_kb_state()
        except Exception:
            pass

        # Close cached LED serial handles ONLY if this session actually touched the matrix.
        with self._lock:
            touched = self._matrix_touched
            self._matrix_touched = False
        if touched:
            close_mods = getattr(self._led_backend, "close_modules", None)
            if callable(close_mods):
                try:
                    close_mods()
                except Exception:
                    pass

    def __enter__(self) -> DeckToolController:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()


_TOOL_SPEC_BY_NAME: dict[str, dict[str, Any]] = {
    spec["name"]: spec for spec in TOOL_SPECS
}

_DEFAULT_CONTROLLER_LOCK = threading.Lock()
_DEFAULT_CONTROLLER: DeckToolController | None = None


def _get_default_controller() -> DeckToolController:
    global _DEFAULT_CONTROLLER
    with _DEFAULT_CONTROLLER_LOCK:
        if _DEFAULT_CONTROLLER is None:
            _DEFAULT_CONTROLLER = DeckToolController()
            atexit.register(_DEFAULT_CONTROLLER.close)
        return _DEFAULT_CONTROLLER


# ---------------------------------------------------------------------------
# Multi-Framework Schema Export & Dispatch Helpers
# ---------------------------------------------------------------------------


def get_mcp_tools() -> list[dict[str, Any]]:
    """Return tool definitions in Model Context Protocol (MCP) format."""
    return copy.deepcopy(TOOL_SPECS)


def get_openai_tools() -> list[dict[str, Any]]:
    """Return tool definitions in OpenAI / Ollama ``/api/chat`` function-calling format."""
    return [
        {
            "type": "function",
            "function": {
                "name": spec["name"],
                "description": spec["description"],
                "parameters": copy.deepcopy(spec["inputSchema"]),
            },
        }
        for spec in TOOL_SPECS
    ]


def get_tool_names() -> list[str]:
    """Return the ordered list of all exposed AI/MCP tool names."""
    return [spec["name"] for spec in TOOL_SPECS]


def call_tool(
    name: str,
    arguments: dict[str, Any] | None = None,
    controller: DeckToolController | None = None,
) -> dict[str, Any]:
    """Execute a tool by name using ``controller`` (or the shared default controller)."""
    ctrl = controller if controller is not None else _get_default_controller()
    return ctrl.call_tool(name, arguments)


__all__ = [
    "SIM_NAMES",
    "MATRIX_ACTIONS",
    "VALID_WHICH",
    "BAR_STYLES",
    "KEYBOARD_MOOD_PRESETS",
    "TOOL_SPECS",
    "UnknownToolError",
    "DeckToolController",
    "get_mcp_tools",
    "get_openai_tools",
    "get_tool_names",
    "call_tool",
]
