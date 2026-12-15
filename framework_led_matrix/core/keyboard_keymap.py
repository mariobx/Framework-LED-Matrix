"""Framework Laptop 16 ANSI RGB Keyboard 97-LED key-name and zone mapping.

Pure Python standard-library module grounded in the live 97-LED Framework 16
ANSI RGB keyboard hardware layout (LED indices ``0..96``). Groups multi-LED
wide keys (such as ``ESC``, ``F11``, ``F12``, ``BACKSPACE``, ``TAB``, ``CAPS``,
``ENTER``, ``LSHIFT``, ``RSHIFT``, ``LCTRL``, and ``SPACE``) so callers can
address keys by canonical name, alias, range, comma-separated combo, zone, or
raw numeric LED index.
"""

from __future__ import annotations

import re
from typing import Any

ANSI_LED_COUNT = 97

# Exact 97-LED physical mapping for Framework Laptop 16 ANSI RGB Keyboard.
# Ordered row-by-row (Row 0..Row 5) covering every LED index 0..96 without gaps.
ANSI_KEY_TO_LEDS: dict[str, tuple[int, ...]] = {
    # Row 0 (y=0): LEDs 0..16
    "ESC": (0, 1),
    "F1": (2,),
    "F2": (3,),
    "F3": (4,),
    "F4": (5,),
    "F5": (6,),
    "F6": (7,),
    "F7": (8,),
    "F8": (9,),
    "F9": (10,),
    "F10": (11,),
    "F11": (12, 13),
    "F12": (14, 15),
    "DEL": (16,),
    # Row 1 (y=10): LEDs 17..31
    "GRAVE": (17,),
    "1": (18,),
    "2": (19,),
    "3": (20,),
    "4": (21,),
    "5": (22,),
    "6": (23,),
    "7": (24,),
    "8": (25,),
    "9": (26,),
    "0": (27,),
    "MINUS": (28,),
    "EQUAL": (29,),
    "BACKSPACE": (30, 31),
    # Row 2 (y=22): LEDs 32..46
    "TAB": (32, 33),
    "Q": (34,),
    "W": (35,),
    "E": (36,),
    "R": (37,),
    "T": (38,),
    "Y": (39,),
    "U": (40,),
    "I": (41,),
    "O": (42,),
    "P": (43,),
    "LBRACKET": (44,),
    "RBRACKET": (45,),
    "BACKSLASH": (46,),
    # Row 3 (y=34): LEDs 47..62
    "CAPS": (47, 48, 49),
    "A": (50,),
    "S": (51,),
    "D": (52,),
    "F": (53,),
    "G": (54,),
    "H": (55,),
    "J": (56,),
    "K": (57,),
    "L": (58,),
    "SEMICOLON": (59,),
    "QUOTE": (60,),
    "ENTER": (61, 62),
    # Row 4 (y=47): LEDs 63..79
    "LSHIFT": (63, 64, 65),
    "Z": (66,),
    "X": (67,),
    "C": (68,),
    "V": (69,),
    "B": (70,),
    "N": (71,),
    "M": (72,),
    "COMMA": (73,),
    "DOT": (74,),
    "SLASH": (75,),
    "RSHIFT": (76, 77, 78, 79),
    # Row 5 (y=58/64): LEDs 80..96
    "UP": (80,),
    "LCTRL": (81, 82),
    "FN": (83,),
    "SUPER": (84,),
    "LALT": (85,),
    "SPACE": (86, 87, 88, 89, 90, 91),
    "RALT": (92,),
    "RCTRL": (93,),
    "LEFT": (94,),
    "DOWN": (95,),
    "RIGHT": (96,),
}

# Reverse lookup from LED index (0..96) to canonical key name.
ANSI_LED_TO_KEY: dict[int, str] = {}
for _key_name, _led_indices in ANSI_KEY_TO_LEDS.items():
    for _led_idx in _led_indices:
        if _led_idx in ANSI_LED_TO_KEY:
            raise AssertionError(f"Duplicate LED index {_led_idx} in ANSI_KEY_TO_LEDS")
        ANSI_LED_TO_KEY[_led_idx] = _key_name

if len(ANSI_LED_TO_KEY) != ANSI_LED_COUNT or set(ANSI_LED_TO_KEY) != set(range(ANSI_LED_COUNT)):
    raise AssertionError("ANSI_KEY_TO_LEDS must cover every LED index 0..96 exactly once")

# Alias name -> tuple of one or more canonical key names in ANSI_KEY_TO_LEDS.
KEY_ALIASES: dict[str, tuple[str, ...]] = {
    # Row 0 aliases
    "ESCAPE": ("ESC",),
    "MUTE": ("F1",),
    "VOLD": ("F2",),
    "VOL_DOWN": ("F2",),
    "VOLDOWN": ("F2",),
    "VOLU": ("F3",),
    "VOL_UP": ("F3",),
    "VOLUP": ("F3",),
    "MPRV": ("F4",),
    "MEDIA_PREV": ("F4",),
    "MPLY": ("F5",),
    "MEDIA_PLAY": ("F5",),
    "PLAY_PAUSE": ("F5",),
    "MNXT": ("F6",),
    "MEDIA_NEXT": ("F6",),
    "BRID": ("F7",),
    "BRIGHT_DOWN": ("F7",),
    "BRIU": ("F8",),
    "BRIGHT_UP": ("F8",),
    "SCRN": ("F9",),
    "DISPLAY": ("F9",),
    "AIRP": ("F10",),
    "AIRPLANE": ("F10",),
    "PSCR": ("F11",),
    "PRTSC": ("F11",),
    "PRINTSCREEN": ("F11",),
    "PRINT_SCREEN": ("F11",),
    "MSEL": ("F12",),
    "DELETE": ("DEL",),
    # Row 1 aliases
    "`": ("GRAVE",),
    "~": ("GRAVE",),
    "TILDE": ("GRAVE",),
    "BACKTICK": ("GRAVE",),
    "GRV": ("GRAVE",),
    "-": ("MINUS",),
    "MINS": ("MINUS",),
    "DASH": ("MINUS",),
    "HYPHEN": ("MINUS",),
    "=": ("EQUAL",),
    "EQUALS": ("EQUAL",),
    "PLUS": ("EQUAL",),
    "EQL": ("EQUAL",),
    "BSPC": ("BACKSPACE",),
    "BKSP": ("BACKSPACE",),
    # Row 2 aliases
    "[": ("LBRACKET",),
    "LBRC": ("LBRACKET",),
    "LEFT_BRACKET": ("LBRACKET",),
    "]": ("RBRACKET",),
    "RBRC": ("RBRACKET",),
    "RIGHT_BRACKET": ("RBRACKET",),
    "\\": ("BACKSLASH",),
    "BSLS": ("BACKSLASH",),
    "PIPE": ("BACKSLASH",),
    # Row 3 aliases
    "CAPSLOCK": ("CAPS",),
    "CAPS_LOCK": ("CAPS",),
    "CLCK": ("CAPS",),
    ";": ("SEMICOLON",),
    "SCLN": ("SEMICOLON",),
    "COLON": ("SEMICOLON",),
    "'": ("QUOTE",),
    "APOSTROPHE": ("QUOTE",),
    "QUOT": ("QUOTE",),
    "RETURN": ("ENTER",),
    "ENT": ("ENTER",),
    "RET": ("ENTER",),
    # Row 4 aliases
    "LSFT": ("LSHIFT",),
    "LEFT_SHIFT": ("LSHIFT",),
    "L_SHIFT": ("LSHIFT",),
    ",": ("COMMA",),
    "COMM": ("COMMA",),
    ".": ("DOT",),
    "PERIOD": ("DOT",),
    "/": ("SLASH",),
    "SLSH": ("SLASH",),
    "FSLASH": ("SLASH",),
    "FORWARD_SLASH": ("SLASH",),
    "RSFT": ("RSHIFT",),
    "RIGHT_SHIFT": ("RSHIFT",),
    "R_SHIFT": ("RSHIFT",),
    # Row 5 aliases
    "UP_ARROW": ("UP",),
    "ARROW_UP": ("UP",),
    "LCTL": ("LCTRL",),
    "LEFT_CTRL": ("LCTRL",),
    "L_CTRL": ("LCTRL",),
    "LEFT_CONTROL": ("LCTRL",),
    "LCONTROL": ("LCTRL",),
    "LGUI": ("SUPER",),
    "GUI": ("SUPER",),
    "META": ("SUPER",),
    "WIN": ("SUPER",),
    "WINDOWS": ("SUPER",),
    "CMD": ("SUPER",),
    "COMMAND": ("SUPER",),
    "FRAMEWORK": ("SUPER",),
    "LEFT_ALT": ("LALT",),
    "L_ALT": ("LALT",),
    "SPACEBAR": ("SPACE",),
    "SPC": ("SPACE",),
    " ": ("SPACE",),
    "RIGHT_ALT": ("RALT",),
    "R_ALT": ("RALT",),
    "ALTGR": ("RALT",),
    "RCTL": ("RCTRL",),
    "RIGHT_CTRL": ("RCTRL",),
    "R_CTRL": ("RCTRL",),
    "RIGHT_CONTROL": ("RCTRL",),
    "RCONTROL": ("RCTRL",),
    "LEFT_ARROW": ("LEFT",),
    "ARROW_LEFT": ("LEFT",),
    "DOWN_ARROW": ("DOWN",),
    "ARROW_DOWN": ("DOWN",),
    "RGHT": ("RIGHT",),
    "RIGHT_ARROW": ("RIGHT",),
    "ARROW_RIGHT": ("RIGHT",),
    # Multi-key shorthand aliases
    "SHIFT": ("LSHIFT", "RSHIFT"),
    "CTRL": ("LCTRL", "RCTRL"),
    "CONTROL": ("LCTRL", "RCTRL"),
    "ALT": ("LALT", "RALT"),
}

# Explicit aliases for number-row keys so callers can distinguish key "1" (LED 18)
# from raw LED index "1" without breaking backwards compatibility.
for _digit in "0123456789":
    KEY_ALIASES[f"KEY_{_digit}"] = (_digit,)
    KEY_ALIASES[f"KEY{_digit}"] = (_digit,)
    KEY_ALIASES[f"NUM_{_digit}"] = (_digit,)
    KEY_ALIASES[f"NUM{_digit}"] = (_digit,)
    KEY_ALIASES[f"DIGIT_{_digit}"] = (_digit,)
    KEY_ALIASES[f"DIGIT{_digit}"] = (_digit,)

_ROW0_KEYS = [
    "ESC", "F1", "F2", "F3", "F4", "F5", "F6",
    "F7", "F8", "F9", "F10", "F11", "F12", "DEL",
]
_ROW1_KEYS = [
    "GRAVE", "1", "2", "3", "4", "5", "6", "7",
    "8", "9", "0", "MINUS", "EQUAL", "BACKSPACE",
]
_ROW2_KEYS = [
    "TAB", "Q", "W", "E", "R", "T", "Y", "U",
    "I", "O", "P", "LBRACKET", "RBRACKET", "BACKSLASH",
]
_ROW3_KEYS = [
    "CAPS", "A", "S", "D", "F", "G", "H", "J",
    "K", "L", "SEMICOLON", "QUOTE", "ENTER",
]
_ROW4_KEYS = [
    "LSHIFT", "Z", "X", "C", "V", "B", "N", "M",
    "COMMA", "DOT", "SLASH", "RSHIFT",
]
_ROW5_KEYS = [
    "UP", "LCTRL", "FN", "SUPER", "LALT", "SPACE",
    "RALT", "RCTRL", "LEFT", "DOWN", "RIGHT",
]
_FROW_KEYS = [f"F{i}" for i in range(1, 13)]
_NUMBER_KEYS = ["1", "2", "3", "4", "5", "6", "7", "8", "9", "0"]
_ALPHA_KEYS = [chr(c) for c in range(ord("A"), ord("Z") + 1)]
_TOP_ROW_KEYS = ["Q", "W", "E", "R", "T", "Y", "U", "I", "O", "P"]
_HOME_ROW_KEYS = ["A", "S", "D", "F", "G", "H", "J", "K", "L"]
_BOTTOM_ROW_KEYS = ["Z", "X", "C", "V", "B", "N", "M"]
_MODIFIER_KEYS = [
    "ESC", "TAB", "CAPS", "LSHIFT", "RSHIFT", "LCTRL", "FN",
    "SUPER", "LALT", "RALT", "RCTRL", "ENTER", "BACKSPACE", "DEL",
]

# Named keyboard zones mapping zone name -> list of canonical key names.
KEY_ZONES: dict[str, list[str]] = {
    "ALL": list(ANSI_KEY_TO_LEDS.keys()),
    "WASD": ["W", "A", "S", "D"],
    "ESDF": ["E", "S", "D", "F"],
    "HJKL": ["H", "J", "K", "L"],
    "VIM": ["H", "J", "K", "L"],
    "ARROWS": ["UP", "DOWN", "LEFT", "RIGHT"],
    "FROW": list(_FROW_KEYS),
    "F-ROW": list(_FROW_KEYS),
    "FUNCTION": list(_FROW_KEYS),
    "NUMBERS": list(_NUMBER_KEYS),
    "NUMROW": list(_NUMBER_KEYS),
    "NUM-ROW": list(_NUMBER_KEYS),
    "ALPHA": list(_ALPHA_KEYS),
    "LETTERS": list(_ALPHA_KEYS),
    "TOP_ROW": list(_TOP_ROW_KEYS),
    "QWERTY": list(_TOP_ROW_KEYS),
    "HOME_ROW": list(_HOME_ROW_KEYS),
    "BOTTOM_ROW": list(_BOTTOM_ROW_KEYS),
    "MODIFIERS": list(_MODIFIER_KEYS),
    "MODS": list(_MODIFIER_KEYS),
    "ROW0": list(_ROW0_KEYS),
    "ROW1": list(_ROW1_KEYS),
    "ROW2": list(_ROW2_KEYS),
    "ROW3": list(_ROW3_KEYS),
    "ROW4": list(_ROW4_KEYS),
    "ROW5": list(_ROW5_KEYS),
}

# Standard USB HID Usage Page 0x07 (Keyboard/Keypad) / QMK 8-bit keycodes.
HID_KEYCODE_NAMES: dict[int, str] = {
    **{0x04 + i: chr(ord("A") + i) for i in range(26)},
    **{0x1E + i: str(i + 1) for i in range(9)},
    0x27: "0",
    0x28: "ENTER",
    0x29: "ESC",
    0x2A: "BACKSPACE",
    0x2B: "TAB",
    0x2C: "SPACE",
    0x2D: "MINUS",
    0x2E: "EQUAL",
    0x2F: "LBRACKET",
    0x30: "RBRACKET",
    0x31: "BACKSLASH",
    0x32: "NONUS_HASH",
    0x33: "SEMICOLON",
    0x34: "QUOTE",
    0x35: "GRAVE",
    0x36: "COMMA",
    0x37: "DOT",
    0x38: "SLASH",
    0x39: "CAPS",
    **{0x3A + i: f"F{i + 1}" for i in range(12)},
    0x46: "PSCR",
    0x47: "SCRL",
    0x48: "PAUSE",
    0x49: "INS",
    0x4A: "HOME",
    0x4B: "PGUP",
    0x4C: "DEL",
    0x4D: "END",
    0x4E: "PGDN",
    0x4F: "RIGHT",
    0x50: "LEFT",
    0x51: "DOWN",
    0x52: "UP",
    0x53: "NUMLOCK",
    0x54: "KP_SLASH",
    0x55: "KP_ASTERISK",
    0x56: "KP_MINUS",
    0x57: "KP_PLUS",
    0x58: "KP_ENTER",
    **{0x59 + i: f"KP_{i + 1}" for i in range(9)},
    0x62: "KP_0",
    0x63: "KP_DOT",
    0x64: "NONUS_BSLASH",
    0x65: "APP",
    **{0x68 + i: f"F{i + 13}" for i in range(12)},
    0x7F: "MUTE",
    0x80: "VOLU",
    0x81: "VOLD",
    0xE0: "LCTRL",
    0xE1: "LSHIFT",
    0xE2: "LALT",
    0xE3: "SUPER",
    0xE4: "RCTRL",
    0xE5: "RSHIFT",
    0xE6: "RALT",
    0xE7: "RGUI",
}

_INT_RE = re.compile(r"^\d+$")
_NEG_INT_RE = re.compile(r"^-\d+$")
_NUM_RANGE_RE = re.compile(r"^(\d+)\s*-\s*(\d+)$")
_FKEY_RANGE_RE = re.compile(r"^[Ff](\d{1,2})\s*-\s*[Ff](\d{1,2})$")
_ROW_ALIAS_RE = re.compile(r"^ROW_([0-5])$")

_NORMALIZED_ZONES: dict[str, list[str]] = {}
for _zname, _zkeys in KEY_ZONES.items():
    _NORMALIZED_ZONES[_zname] = _zkeys
    _NORMALIZED_ZONES[re.sub(r"[\s\-]+", "_", _zname.upper())] = _zkeys


def keycode_to_name(keycode: int) -> str | None:
    """Decode a standard USB HID / QMK 8-bit keycode into a canonical key name.

    Returns ``None`` for unmapped values (such as ``0x00`` / ``KC_NO`` or ``0xFF``).
    """
    if isinstance(keycode, bool) or not isinstance(keycode, int):
        return None
    return HID_KEYCODE_NAMES.get(keycode)


def led_index_to_key_name(index: int, keycode: int | None = None) -> str:
    """Return the canonical key name for a physical LED index.

    Uses the verified 97-LED Framework 16 ANSI mapping for indices ``0..96``.
    For indices outside the standard ANSI range, falls back to decoding
    ``keycode`` via :func:`keycode_to_name`, or ``f"LED_{index}"`` if unknown.
    """
    if isinstance(index, bool) or not isinstance(index, int):
        raise ValueError(f"LED index must be an integer, got {type(index).__name__}")
    if index < 0:
        raise ValueError(f"LED index must be non-negative, got {index}")

    canonical = ANSI_LED_TO_KEY.get(index)
    if canonical is not None:
        return canonical

    if keycode is not None:
        decoded = keycode_to_name(keycode)
        if decoded is not None:
            return decoded

    return f"LED_{index}"


def _dedupe_in_order(indices: list[int]) -> list[int]:
    seen: set[int] = set()
    result: list[int] = []
    for idx in indices:
        if idx not in seen:
            seen.add(idx)
            result.append(idx)
    return result


def _expand_canonical_keys(keys: tuple[str, ...] | list[str], led_count: int) -> list[int]:
    indices: list[int] = []
    for key in keys:
        for idx in ANSI_KEY_TO_LEDS[key]:
            if not (0 <= idx < led_count):
                raise ValueError(
                    f"Key {key!r} maps to LED index {idx}, which is out of range "
                    f"(expected 0..{led_count - 1})"
                )
            indices.append(idx)
    return _dedupe_in_order(indices)


def _resolve_explicit_key_name(key_part: str, led_count: int, original: str) -> list[int]:
    if key_part == " ":
        return _expand_canonical_keys(("SPACE",), led_count)

    stripped = key_part.strip()
    if not stripped:
        raise ValueError(f"Empty key name after 'key:' in selector {original!r}")

    if stripped in KEY_ALIASES:
        return _expand_canonical_keys(KEY_ALIASES[stripped], led_count)

    upper = stripped.upper()
    if upper in ANSI_KEY_TO_LEDS:
        return _expand_canonical_keys((upper,), led_count)

    norm = re.sub(r"[\s\-]+", "_", upper)
    if upper in KEY_ALIASES:
        return _expand_canonical_keys(KEY_ALIASES[upper], led_count)
    if norm in KEY_ALIASES:
        return _expand_canonical_keys(KEY_ALIASES[norm], led_count)

    raise ValueError(
        f"Unknown key name {key_part!r} in selector {original!r}. "
        f"Use a canonical key name (e.g. 'W', 'SPACE', '1', 'ESC') or alias."
    )


def _resolve_single_token(token: str, led_count: int) -> list[int]:
    if token == " ":
        return _expand_canonical_keys(("SPACE",), led_count)
    if token == ",":
        return _expand_canonical_keys(("COMMA",), led_count)

    # Check explicit 'key:' prefix before stripping trailing space so 'key: ' works.
    lstripped = token.lstrip()
    if lstripped.lower().startswith("key:"):
        return _resolve_explicit_key_name(lstripped[4:], led_count, token)

    raw = token.strip()
    if not raw:
        raise ValueError("Key selector cannot be empty")

    # 1. Pure integer string -> raw LED index (preserves backwards compatibility
    #    with CLI commands like `kb set-key 0 red` and `kb set-key 42 blue`).
    if _INT_RE.match(raw):
        idx = int(raw)
        if not (0 <= idx < led_count):
            raise ValueError(f"LED index {idx} out of range (expected 0..{led_count - 1})")
        return [idx]

    if _NEG_INT_RE.match(raw):
        raise ValueError(f"LED index {raw} out of range (expected 0..{led_count - 1})")

    # 2. Numeric LED range (e.g. "0-16").
    m_num_range = _NUM_RANGE_RE.match(raw)
    if m_num_range:
        start = int(m_num_range.group(1))
        end = int(m_num_range.group(2))
        if start > end:
            raise ValueError(f"Invalid LED range {raw!r}: start ({start}) > end ({end})")
        if not (0 <= start < led_count and 0 <= end < led_count):
            raise ValueError(
                f"LED range {raw!r} out of bounds (expected 0..{led_count - 1})"
            )
        return list(range(start, end + 1))

    # 3. F-key range (e.g. "F1-F12").
    m_fkey_range = _FKEY_RANGE_RE.match(raw)
    if m_fkey_range:
        f_start = int(m_fkey_range.group(1))
        f_end = int(m_fkey_range.group(2))
        if not (1 <= f_start <= 12 and 1 <= f_end <= 12):
            raise ValueError(f"Invalid F-key range {raw!r}: expected F1..F12")
        if f_start > f_end:
            raise ValueError(f"Invalid F-key range {raw!r}: F{f_start} > F{f_end}")
        return _expand_canonical_keys([f"F{i}" for i in range(f_start, f_end + 1)], led_count)

    # 4. Exact punctuation / symbol aliases (e.g. "`", "~", "-", "=", "[", "]", "\\", ";", "'", ".", "/").
    if raw in KEY_ALIASES:
        return _expand_canonical_keys(KEY_ALIASES[raw], led_count)

    upper = raw.upper()
    norm = re.sub(r"[\s\-]+", "_", upper)

    # 5. "ALL" zone adapts cleanly to requested led_count.
    if upper == "ALL":
        return list(range(led_count))

    # 6. Canonical key name (note: bare digits "0".."9" were already handled in step 1).
    if upper in ANSI_KEY_TO_LEDS:
        return _expand_canonical_keys((upper,), led_count)

    # 7. Aliases (including multi-key shorthands SHIFT/CTRL/ALT and KEY_0..KEY_9 / NUM0..NUM9 / DIGIT0..DIGIT9).
    if upper in KEY_ALIASES:
        return _expand_canonical_keys(KEY_ALIASES[upper], led_count)
    if norm in KEY_ALIASES:
        return _expand_canonical_keys(KEY_ALIASES[norm], led_count)

    # 8. Zones (including normalized hyphen/space variants such as "F-ROW", "F_ROW", "ROW_0").
    if upper in _NORMALIZED_ZONES:
        return _expand_canonical_keys(_NORMALIZED_ZONES[upper], led_count)
    if norm in _NORMALIZED_ZONES:
        return _expand_canonical_keys(_NORMALIZED_ZONES[norm], led_count)

    m_row = _ROW_ALIAS_RE.match(norm)
    if m_row:
        return _expand_canonical_keys(KEY_ZONES[f"ROW{m_row.group(1)}"], led_count)

    raise ValueError(
        f"Unknown key selector {token!r}. Expected an LED index (0..{led_count - 1}), "
        f"range ('0-16', 'F1-F12'), key name ('W', 'SPACE', 'ESC', 'KEY_1', 'key:1'), "
        f"zone ('WASD', 'ARROWS', 'FROW', 'ALL'), or comma-separated combination ('W,A,S,D')."
    )


def resolve_key_selector(selector: str | int, led_count: int = ANSI_LED_COUNT) -> list[int]:
    """Resolve a key name, alias, zone, range, combo, or LED index to LED indices.

    Resolution rules (preserving CLI backwards compatibility):
    - ``int`` (e.g. ``0``, ``42``): literal LED index validated against ``0..led_count - 1``.
    - Pure digit string (e.g. ``"0"``, ``"42"``): literal LED index.
    - Explicit number-row key selectors: ``"KEY_1"``, ``"NUM1"``, ``"DIGIT1"``, or ``"key:1"``
      resolve to physical number-row key ``"1"`` (LED 18); ``"KEY_0"`` / ``"key:0"`` -> LED 27.
    - Canonical key names & aliases: ``"W"``, ``"SPACE"``, ``"ESC"``, ``"SHIFT"``, ``"CTRL"``, ``"ALT"``, etc.
    - Zones: ``"ALL"``, ``"WASD"``, ``"ESDF"``, ``"HJKL"``, ``"VIM"``, ``"ARROWS"``,
      ``"FROW"``, ``"NUMBERS"``, ``"ALPHA"``, ``"MODIFIERS"``, ``"ROW0"``..``"ROW5"``, etc.
    - Ranges: numeric LED ranges (``"0-16"``) and F-key ranges (``"F1-F12"``).
    - Comma-separated combinations: ``"W,A,S,D"``, ``"ESC,SPACE,ENTER"``, ``"F1-F4,WASD"``
      (deduplicated while preserving order).
    """
    if isinstance(led_count, bool) or not isinstance(led_count, int) or led_count < 1:
        raise ValueError(f"led_count must be a positive integer, got {led_count!r}")

    if isinstance(selector, bool):
        raise ValueError("Key selector must be a string or int, not bool")

    if isinstance(selector, int):
        if not (0 <= selector < led_count):
            raise ValueError(f"LED index {selector} out of range (expected 0..{led_count - 1})")
        return [selector]

    if not isinstance(selector, str):
        raise ValueError(
            f"Key selector must be a string or int, got {type(selector).__name__}"
        )

    if selector == " ":
        return _expand_canonical_keys(("SPACE",), led_count)
    if selector == ",":
        return _expand_canonical_keys(("COMMA",), led_count)
    if selector.strip().lower() == "key:,":
        return _expand_canonical_keys(("COMMA",), led_count)

    if "," in selector:
        parts = selector.split(",")
        combined: list[int] = []
        for part in parts:
            if not part.strip():
                raise ValueError(
                    f"Empty token in comma-separated key selector {selector!r}"
                )
            combined.extend(_resolve_single_token(part, led_count))
        return _dedupe_in_order(combined)

    return _resolve_single_token(selector, led_count)


def list_available_zones() -> dict[str, list[int]]:
    """Return a mapping of every available zone name to its ordered LED index list."""
    return {
        zone: _expand_canonical_keys(keys, ANSI_LED_COUNT)
        for zone, keys in KEY_ZONES.items()
    }


def describe_keyboard_layout() -> dict[str, Any]:
    """Return a compact, machine-readable summary of the 97-LED ANSI keyboard layout."""
    canonical_zones = {
        zone: list(KEY_ZONES[zone])
        for zone in (
            "ALL",
            "WASD",
            "ESDF",
            "HJKL",
            "ARROWS",
            "FROW",
            "NUMBERS",
            "ALPHA",
            "TOP_ROW",
            "HOME_ROW",
            "BOTTOM_ROW",
            "MODIFIERS",
            "ROW0",
            "ROW1",
            "ROW2",
            "ROW3",
            "ROW4",
            "ROW5",
        )
    }
    return {
        "layout": "framework16_ansi",
        "led_count": ANSI_LED_COUNT,
        "key_count": len(ANSI_KEY_TO_LEDS),
        "rows": {
            f"ROW{i}": list(KEY_ZONES[f"ROW{i}"])
            for i in range(6)
        },
        "wide_keys": {
            key: list(leds)
            for key, leds in ANSI_KEY_TO_LEDS.items()
            if len(leds) > 1
        },
        "key_to_leds": {
            key: list(leds)
            for key, leds in ANSI_KEY_TO_LEDS.items()
        },
        "zones": canonical_zones,
        "zone_aliases": {
            "VIM": "HJKL",
            "F-ROW": "FROW",
            "FUNCTION": "FROW",
            "NUMROW": "NUMBERS",
            "NUM-ROW": "NUMBERS",
            "LETTERS": "ALPHA",
            "QWERTY": "TOP_ROW",
            "MODS": "MODIFIERS",
        },
        "shorthand_aliases": {
            "SHIFT": ["LSHIFT", "RSHIFT"],
            "CTRL": ["LCTRL", "RCTRL"],
            "ALT": ["LALT", "RALT"],
        },
        "selector_syntax": (
            "Accepts raw LED index (0..96 or '42'), LED range ('0-16'), F-key range ('F1-F12'), "
            "key name ('W', 'SPACE', 'ESC'), explicit number-row key ('KEY_1', 'NUM1', 'DIGIT1', 'key:1'), "
            "zone ('WASD', 'ARROWS', 'FROW', 'ALL', 'ROW0'..'ROW5'), or comma combos ('W,A,S,D')."
        ),
    }


__all__ = [
    "ANSI_LED_COUNT",
    "ANSI_KEY_TO_LEDS",
    "ANSI_LED_TO_KEY",
    "KEY_ALIASES",
    "KEY_ZONES",
    "HID_KEYCODE_NAMES",
    "keycode_to_name",
    "led_index_to_key_name",
    "resolve_key_selector",
    "list_available_zones",
    "describe_keyboard_layout",
]
