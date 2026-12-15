"""Framework Laptop 16 ANSI RGB Keyboard Raw HID controller.

Implements OpenRGB Protocol v14 (0x0E) plus custom Framework 16 v0.3.3
extensions (universal brightness 0xF0, per-key hardware brightness 0xF1-0xF3,
and magic-guarded software bootloader jump 0xFE) using Python stdlib only.

Hardware safety notes:
- Strictly targets Framework Laptop 16 ANSI RGB Keyboard (USB VID 32AC, PID 0012).
- All mode and universal brightness helpers default to ``save=False`` (RAM-only)
  to avoid wearing emulated RP2040 EEPROM flash during scripts or animations.
- Software bootloader entry (0xFE) requires explicit ``confirm_magic=True`` and
  sends the 4-byte magic token ``0xCA 0xFE 0xBA 0xBE``.
"""

from __future__ import annotations

import dataclasses
import errno
import json
import os
import pathlib
import re
import select
import time
from typing import Any, Protocol, Sequence, runtime_checkable

# --- Hardware Identifiers ---
FRAMEWORK_VID = 0x32AC
ANSI_KEYBOARD_PID = 0x0012
UNSUPPORTED_KEYBOARD_PIDS: dict[int, str] = {
    0x0013: "Framework 16 RGB Macropad",
    0x0014: "Framework 16 Numpad",
    0x0018: "Framework 16 ISO Keyboard",
    0x0019: "Framework 16 JIS Keyboard",
}

# --- Wire Protocol Constants ---
RAW_EPSIZE = 64
OPENRGB_PROTOCOL_VERSION = 0x0E
OPENRGB_SUCCESS = 50
OPENRGB_FAILURE = 25
OPENRGB_END_OF_MESSAGE = 100

# Standard OpenRGB Protocol v14 command IDs
CMD_GET_PROTOCOL_VERSION = 1
CMD_GET_QMK_VERSION = 2
CMD_GET_DEVICE_INFO = 3
CMD_GET_MODE_INFO = 4
CMD_GET_LED_INFO = 5
CMD_GET_ENABLED_MODES = 6
CMD_SET_MODE = 7
CMD_SET_SINGLE_LED = 8
CMD_SET_LEDS = 9

# Custom v0.3.3 Framework 16 firmware extension command IDs
CMD_EXT_SET_UNIVERSAL_BRIGHTNESS = 0xF0
CMD_EXT_SET_PER_KEY_BRIGHTNESS = 0xF1
CMD_EXT_FILL_PER_KEY_BRIGHTNESS = 0xF2
CMD_EXT_GET_PER_KEY_BRIGHTNESS = 0xF3
CMD_EXT_BOOTLOADER_JUMP = 0xFE
BOOTLOADER_MAGIC = bytes([0xCA, 0xFE, 0xBA, 0xBE])

# Built-in QMK RGB Matrix mode IDs (verified against v0.3.3 rgb_matrix_effects.inc)
MODE_OFF = 0
MODE_STATIC = 1
MODE_DIRECT = 42

OPENRGB_MODE_NAMES: dict[int, str] = {
    1: "static",
    2: "alphas_mods",
    3: "gradient_up_down",
    4: "gradient_left_right",
    5: "breathing",
    6: "band_sat",
    7: "band_val",
    8: "band_pinwheel_sat",
    9: "band_pinwheel_val",
    10: "band_spiral_sat",
    11: "band_spiral_val",
    12: "cycle_all",
    13: "cycle_left_right",
    14: "cycle_up_down",
    15: "rainbow_moving_chevron",
    16: "cycle_out_in",
    17: "cycle_out_in_dual",
    18: "cycle_pinwheel",
    19: "cycle_spiral",
    20: "dual_beacon",
    21: "rainbow_beacon",
    22: "rainbow_pinwheels",
    23: "raindrops",
    24: "jellybean_raindrops",
    25: "hue_breathing",
    26: "hue_pendulum",
    27: "hue_wave",
    28: "typing_heatmap",
    29: "digital_rain",
    30: "solid_reactive_simple",
    31: "solid_reactive",
    32: "solid_reactive_wide",
    33: "solid_reactive_multiwide",
    34: "solid_reactive_cross",
    35: "solid_reactive_multicross",
    36: "solid_reactive_nexus",
    37: "solid_reactive_multinexus",
    38: "splash",
    39: "multisplash",
    40: "solid_splash",
    41: "solid_multisplash",
    42: "direct",
}

_MODE_NAME_TO_ID: dict[str, int] = {
    name: mode_id for mode_id, name in OPENRGB_MODE_NAMES.items()
}
_MODE_NAME_TO_ID.update(
    {
        "off": MODE_OFF,
        "none": MODE_OFF,
        "solid": MODE_STATIC,
        "solid_color": MODE_STATIC,
        "openrgb_direct": MODE_DIRECT,
    }
)

NAMED_COLORS: dict[str, tuple[int, int, int]] = {
    "off": (0, 0, 0),
    "black": (0, 0, 0),
    "white": (255, 255, 255),
    "warm": (255, 214, 170),
    "warm-white": (255, 214, 170),
    "cool-white": (210, 230, 255),
    "night": (20, 10, 40),
    "indigo": (48, 20, 120),
    "amber": (255, 140, 20),
    "red": (255, 0, 0),
    "green": (0, 255, 0),
    "blue": (0, 100, 255),
    "cyan": (0, 220, 255),
    "magenta": (255, 0, 220),
    "purple": (150, 30, 255),
    "pink": (255, 60, 160),
    "orange": (255, 100, 0),
    "yellow": (255, 220, 0),
    "emerald": (0, 255, 120),
}

_HEX6_RE = re.compile(r"^#?([0-9a-fA-F]{6})$")
_HEX3_RE = re.compile(r"^#([0-9a-fA-F]{3})$")
_RGB_CSV_RE = re.compile(r"^\s*(-?\d+)\s*,\s*(-?\d+)\s*,\s*(-?\d+)\s*$")
_HID_ID_PATTERN = re.compile(r"000032AC:0000([0-9A-F]{4})(?:\b|$)")


def _clamp_u8(value: int) -> int:
    if isinstance(value, bool):
        raise ValueError("Boolean values are not valid uint8 byte values")
    return max(0, min(255, int(value)))


def resolve_mode_id(mode_spec: int | str) -> int:
    """Resolve a mode ID (0..42) or mode name string to its numeric firmware ID."""
    if isinstance(mode_spec, bool):
        raise ValueError("Mode must be an integer (0..42) or mode name, not bool")
    if isinstance(mode_spec, int):
        if 0 <= mode_spec <= MODE_DIRECT:
            return mode_spec
        raise ValueError(f"Mode ID out of range: {mode_spec} (expected 0..{MODE_DIRECT})")
    if isinstance(mode_spec, str):
        raw = mode_spec.strip()
        if not raw:
            raise ValueError("Mode specification cannot be empty")
        if re.fullmatch(r"[+-]?\d+", raw):
            val = int(raw)
            if 0 <= val <= MODE_DIRECT:
                return val
            raise ValueError(f"Mode ID out of range: {val} (expected 0..{MODE_DIRECT})")
        normalized = raw.lower().replace("-", "_").replace(" ", "_")
        if normalized in _MODE_NAME_TO_ID:
            return _MODE_NAME_TO_ID[normalized]
        raise ValueError(
            f"Unknown keyboard mode {mode_spec!r}. Use 0..{MODE_DIRECT} or a known mode name "
            f"(e.g. 'static', 'breathing', 'cycle_left_right', 'digital_rain', 'direct')."
        )
    raise ValueError(f"Invalid mode specification type: {type(mode_spec).__name__}")


def parse_color(spec: str) -> tuple[int, int, int]:
    """Parse a color string (named, ``#RRGGBB``, ``RRGGBB``, ``#RGB``, or ``R,G,B``)."""
    if not isinstance(spec, str):
        raise ValueError(f"Color specification must be a string, got {type(spec).__name__}")
    raw = spec.strip()
    if not raw:
        raise ValueError("Color specification cannot be empty")

    key = raw.lower().replace("_", "-")
    if key in NAMED_COLORS:
        return NAMED_COLORS[key]

    m3 = _HEX3_RE.match(raw)
    if m3:
        h = m3.group(1)
        return (int(h[0] * 2, 16), int(h[1] * 2, 16), int(h[2] * 2, 16))

    m6 = _HEX6_RE.match(raw)
    if m6:
        h = m6.group(1)
        return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))

    m_csv = _RGB_CSV_RE.match(raw)
    if m_csv:
        r, g, b = (int(m_csv.group(1)), int(m_csv.group(2)), int(m_csv.group(3)))
        if all(0 <= c <= 255 for c in (r, g, b)):
            return (r, g, b)
        raise ValueError(f"RGB channels must be within 0..255, got ({r}, {g}, {b})")

    raise ValueError(
        f"Invalid color {spec!r}. Expected a named color ({', '.join(sorted(NAMED_COLORS))}), "
        f"'#RRGGBB', 'RRGGBB', '#RGB', or 'R,G,B'."
    )


@dataclasses.dataclass(frozen=True)
class LedInfo:
    """Per-LED metadata and current Direct-mode RGB color returned by command 0x05."""

    index: int
    x: int
    y: int
    flags: int
    r: int
    g: int
    b: int
    keycode: int

    def to_dict(self) -> dict[str, int]:
        return {
            "index": self.index,
            "x": self.x,
            "y": self.y,
            "flags": self.flags,
            "r": self.r,
            "g": self.g,
            "b": self.b,
            "keycode": self.keycode,
        }


@dataclasses.dataclass
class KeyboardState:
    """Complete RAM snapshot of mode, HSV, Direct RGB buffer, and per-key brightness."""

    mode: int
    speed: int
    h: int
    s: int
    v: int
    direct_colors: list[tuple[int, int, int]]
    per_key_brightness: list[int] | None
    led_count: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "speed": self.speed,
            "h": self.h,
            "s": self.s,
            "v": self.v,
            "direct_colors": [[r, g, b] for r, g, b in self.direct_colors],
            "per_key_brightness": list(self.per_key_brightness)
            if self.per_key_brightness is not None
            else None,
            "led_count": self.led_count,
        }


@runtime_checkable
class HidTransport(Protocol):
    """Abstract Raw HID packet transport for hardware and unit-test injection."""

    def write(self, packet: bytes) -> Any:
        """Write a 65-byte report-ID-prefixed HID output report."""
        ...

    def read(self, size: int, timeout: float = 0.5) -> bytes:
        """Read up to ``size`` bytes from the HID input report endpoint."""
        ...

    def close(self) -> None:
        """Close the underlying transport handle."""
        ...


class HidrawTransport:
    """Linux ``/dev/hidraw*`` transport using non-blocking I/O with ``select`` timeouts."""

    def __init__(self, dev_path: str) -> None:
        self.dev_path = dev_path
        self._fd: int | None = os.open(dev_path, os.O_RDWR | os.O_NONBLOCK)

    def write(self, packet: bytes, timeout: float = 0.5) -> int:
        if self._fd is None:
            raise OSError(errno.EBADF, "HID transport is closed")
        if len(packet) != RAW_EPSIZE + 1:
            raise ValueError(
                f"HID output report must be {RAW_EPSIZE + 1} bytes (0x00 report ID + "
                f"{RAW_EPSIZE}-byte payload), got {len(packet)}"
            )
        view = memoryview(packet)
        written = 0
        deadline = time.monotonic() + max(0.0, timeout)
        while written < len(packet):
            try:
                n = os.write(self._fd, view[written:])
                if n <= 0:
                    raise OSError(errno.EIO, f"Short write to {self.dev_path}")
                written += n
            except BlockingIOError:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError(f"Timed out writing HID packet to {self.dev_path}")
                _, ready, _ = select.select([], [self._fd], [], remaining)
                if not ready:
                    raise TimeoutError(f"Timed out writing HID packet to {self.dev_path}")
        return written

    def read(self, size: int = RAW_EPSIZE, timeout: float = 0.5) -> bytes:
        if self._fd is None:
            raise OSError(errno.EBADF, "HID transport is closed")
        deadline = time.monotonic() + max(0.0, timeout)
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(
                    f"Timed out waiting for HID reply from {self.dev_path} after {timeout:.2f}s"
                )
            ready, _, _ = select.select([self._fd], [], [], remaining)
            if not ready:
                raise TimeoutError(
                    f"Timed out waiting for HID reply from {self.dev_path} after {timeout:.2f}s"
                )
            try:
                data = os.read(self._fd, size)
                if data:
                    return data
            except BlockingIOError:
                continue

    def close(self) -> None:
        fd = self._fd
        if fd is not None:
            self._fd = None
            os.close(fd)

    def __enter__(self) -> HidrawTransport:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()


def find_openrgb_hidraw(sysfs_root: str = "/sys/class/hidraw") -> str:
    """Discover the ``/dev/hidraw*`` node for the Framework 16 ANSI OpenRGB v14 endpoint.

    Strictly verifies zero-padded USB VID/PID ``000032AC:00000012`` in sysfs
    ``device/uevent`` before opening and probing with OpenRGB command ``0x01``.
    """
    root = pathlib.Path(sysfs_root)
    ansi_token = f"0000{FRAMEWORK_VID:04X}:0000{ANSI_KEYBOARD_PID:04X}"

    ansi_candidates: list[str] = []
    unsupported_found: dict[int, str] = {}

    if root.is_dir():
        entries = sorted(
            (p for p in root.iterdir() if p.name.startswith("hidraw")),
            key=lambda p: p.name,
        )
        for entry in entries:
            uevent_path = entry / "device" / "uevent"
            try:
                uevent_text = uevent_path.read_text(encoding="utf-8", errors="replace").upper()
            except OSError:
                continue

            if ansi_token in uevent_text:
                ansi_candidates.append(f"/dev/{entry.name}")
                continue

            for match in _HID_ID_PATTERN.finditer(uevent_text):
                pid = int(match.group(1), 16)
                if pid in UNSUPPORTED_KEYBOARD_PIDS:
                    unsupported_found[pid] = UNSUPPORTED_KEYBOARD_PIDS[pid]

    permission_denied: list[str] = []
    opened_any = False
    probe_pkt = bytearray(RAW_EPSIZE + 1)
    probe_pkt[0] = 0x00
    probe_pkt[1] = CMD_GET_PROTOCOL_VERSION
    probe_bytes = bytes(probe_pkt)

    for dev in ansi_candidates:
        fd: int | None = None
        try:
            fd = os.open(dev, os.O_RDWR | os.O_NONBLOCK)
            opened_any = True
        except PermissionError:
            permission_denied.append(dev)
            continue
        except OSError:
            continue

        try:
            os.write(fd, probe_bytes)
            deadline = time.monotonic() + 0.25
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                ready, _, _ = select.select([fd], [], [], remaining)
                if not ready:
                    break
                try:
                    resp = os.read(fd, RAW_EPSIZE)
                except BlockingIOError:
                    continue
                if (
                    len(resp) >= 2
                    and resp[0] == CMD_GET_PROTOCOL_VERSION
                    and resp[1] == OPENRGB_PROTOCOL_VERSION
                ):
                    return dev
        except OSError:
            continue
        finally:
            if fd is not None:
                try:
                    os.close(fd)
                except OSError:
                    pass

    if ansi_candidates:
        if permission_denied and not opened_any:
            raise RuntimeError(
                f"Framework 16 ANSI Keyboard (32ac:0012) detected at {', '.join(permission_denied)}, "
                "but permission was denied. Install a udev rule granting uaccess on hidraw for "
                'ATTRS{idVendor}=="32ac", ATTRS{idProduct}=="0012".'
            )
        raise RuntimeError(
            f"Framework 16 ANSI Keyboard (32ac:0012) detected ({', '.join(ansi_candidates)}), "
            "but none replied to OpenRGB Protocol v14 (0x01 -> 0x0E). "
            "It may be running stock VIA firmware (flash OpenRGB v0.3.3+ firmware) or require udev permissions."
        )

    if unsupported_found:
        details = ", ".join(
            f"{name} (32ac:{pid:04x})" for pid, name in sorted(unsupported_found.items())
        )
        raise RuntimeError(
            f"Framework 16 ANSI Keyboard (32ac:0012) is required, but only unsupported Framework "
            f"input module(s) were detected: {details}."
        )

    raise RuntimeError(
        "Framework 16 ANSI Keyboard (32ac:0012) OpenRGB v14 hidraw interface not found."
    )


class FW16Keyboard:
    """High-level controller for the Framework Laptop 16 ANSI RGB Keyboard."""

    def __init__(
        self,
        dev: str | None = None,
        transport: HidTransport | None = None,
        probe_extensions: bool = True,
    ) -> None:
        if transport is not None:
            self._transport: HidTransport = transport
            self.dev = dev or str(getattr(transport, "dev_path", "<custom-transport>"))
        else:
            self.dev = dev or find_openrgb_hidraw()
            self._transport = HidrawTransport(self.dev)

        self.supports_ext_brightness: bool = False
        self._extensions_probed: bool = False
        self._closed: bool = False

        try:
            self.led_count, self.matrix_size = self.get_device_info()
            if not (1 <= self.led_count <= 255):
                raise RuntimeError(
                    f"Invalid LED count {self.led_count} reported by keyboard {self.dev}"
                )
            if probe_extensions:
                self._extensions_probed = True
                self.supports_ext_brightness = self._probe_ext_brightness()
        except Exception:
            self.close()
            raise

    def _probe_ext_brightness(self) -> bool:
        """Non-destructively probe read-only command 0xF3 to detect v0.3.3 extensions."""
        try:
            resp = self._xfer(bytes([CMD_EXT_GET_PER_KEY_BRIGHTNESS, 0, 1]), expect_reply=True)
        except (TimeoutError, OSError, RuntimeError):
            return False
        return (
            len(resp) >= 63
            and resp[0] == CMD_EXT_GET_PER_KEY_BRIGHTNESS
            and resp[62] == OPENRGB_SUCCESS
        )

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            self._transport.close()

    def __enter__(self) -> FW16Keyboard:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def _xfer(
        self,
        payload: bytes,
        expect_reply: bool = True,
        timeout: float = 0.5,
    ) -> bytes:
        if len(payload) > RAW_EPSIZE:
            raise ValueError(
                f"HID payload length {len(payload)} exceeds RAW_EPSIZE ({RAW_EPSIZE})"
            )
        pkt = bytearray(RAW_EPSIZE + 1)
        pkt[0] = 0x00
        pkt[1 : 1 + len(payload)] = payload
        self._transport.write(bytes(pkt))
        if not expect_reply:
            return b""
        return self._transport.read(RAW_EPSIZE, timeout=timeout)

    def get_protocol_version(self) -> int:
        r = self._xfer(bytes([CMD_GET_PROTOCOL_VERSION]))
        if len(r) < 2:
            raise RuntimeError(f"Short HID reply for protocol version ({len(r)} bytes)")
        return int(r[1])

    def get_qmk_version(self) -> str:
        r = self._xfer(bytes([CMD_GET_QMK_VERSION]))
        if len(r) < 2:
            raise RuntimeError(f"Short HID reply for QMK version ({len(r)} bytes)")
        raw = bytes(r[1 : min(len(r), RAW_EPSIZE - 2)])
        return raw.split(b"\x00", 1)[0].decode("ascii", errors="replace")

    def get_device_info(self) -> tuple[int, int]:
        r = self._xfer(bytes([CMD_GET_DEVICE_INFO]))
        if len(r) < 3:
            raise RuntimeError(f"Short HID reply for device info ({len(r)} bytes)")
        return int(r[1]), int(r[2])

    def get_mode_info(self) -> tuple[int, int, int, int, int]:
        r = self._xfer(bytes([CMD_GET_MODE_INFO]))
        if len(r) < 6:
            raise RuntimeError(f"Short HID reply for mode info ({len(r)} bytes)")
        return int(r[1]), int(r[2]), int(r[3]), int(r[4]), int(r[5])

    def get_enabled_modes(self) -> list[int]:
        r = self._xfer(bytes([CMD_GET_ENABLED_MODES]))
        if len(r) < 2:
            raise RuntimeError(f"Short HID reply for enabled modes ({len(r)} bytes)")
        modes: list[int] = []
        for b in r[1 : min(len(r), RAW_EPSIZE - 2)]:
            if b == 0:
                break
            modes.append(int(b))
        return modes

    def get_info_dict(self) -> dict[str, Any]:
        protocol_version = self.get_protocol_version()
        qmk_version = self.get_qmk_version()
        mode, speed, h, s, v = self.get_mode_info()
        mode_name = OPENRGB_MODE_NAMES.get(
            mode,
            "off" if mode == MODE_OFF else f"mode_{mode}",
        )
        return {
            "device": self.dev,
            "led_count": self.led_count,
            "matrix_size": self.matrix_size,
            "protocol_version": protocol_version,
            "qmk_version": qmk_version,
            "mode": mode,
            "mode_name": mode_name,
            "speed": speed,
            "hsv": (h, s, v),
            "supports_ext_brightness": self.supports_ext_brightness,
        }

    def get_leds_info(self) -> list[LedInfo]:
        """Query all LEDs via command 0x05 (7 bytes/LED: x, y, flags, r, g, b, keycode)."""
        out: list[LedInfo] = []
        idx = 0
        while idx < self.led_count:
            n = min(8, self.led_count - idx)
            r = self._xfer(bytes([CMD_GET_LED_INFO, idx, n]))
            needed = 1 + n * 7
            if len(r) < needed:
                raise RuntimeError(
                    f"Short HID reply for LED info at idx={idx} (got {len(r)}, expected >= {needed})"
                )
            for i in range(n):
                b = 1 + i * 7
                out.append(
                    LedInfo(
                        index=idx + i,
                        x=int(r[b]),
                        y=int(r[b + 1]),
                        flags=int(r[b + 2]),
                        r=int(r[b + 3]),
                        g=int(r[b + 4]),
                        b=int(r[b + 5]),
                        keycode=int(r[b + 6]),
                    )
                )
            idx += n
        return out

    def get_led_positions(self) -> list[tuple[int, int, int, int]]:
        """Return ``(index, x, y, flags)`` tuples for every LED on the keyboard."""
        return [(led.index, led.x, led.y, led.flags) for led in self.get_leds_info()]

    def set_mode(
        self,
        mode: int,
        speed: int = 128,
        h: int = 0,
        s: int = 255,
        v: int = 255,
        save: bool = False,
    ) -> None:
        """Set QMK RGB Matrix mode, speed, and HSV (RAM-only by default: ``save=False``)."""
        if isinstance(mode, bool) or not isinstance(mode, int) or not (0 <= mode <= MODE_DIRECT):
            raise ValueError(f"Mode must be an integer in 0..{MODE_DIRECT}, got {mode!r}")
        payload = bytes(
            [
                CMD_SET_MODE,
                _clamp_u8(h),
                _clamp_u8(s),
                _clamp_u8(v),
                mode,
                _clamp_u8(speed),
                1 if save else 0,
            ]
        )
        r = self._xfer(payload)
        if len(r) < 63 or r[62] != OPENRGB_SUCCESS:
            raise RuntimeError(f"Keyboard rejected set_mode(mode={mode})")

    def set_direct_mode(self) -> None:
        """Switch to OpenRGB Direct mode (42) in RAM while preserving non-zero brightness."""
        _, _, h, s, v = self.get_mode_info()
        self.set_mode(MODE_DIRECT, 128, h, s, v if v > 0 else 255, save=False)

    def set_universal_brightness(self, val: int, save: bool = False) -> int:
        """Set hardware universal brightness (0..255) across all 42 modes (v0.3.3+ 0xF0)."""
        clamped = _clamp_u8(val)
        r = self._xfer(bytes([CMD_EXT_SET_UNIVERSAL_BRIGHTNESS, clamped, 1 if save else 0]))
        if len(r) < 63 or r[62] != OPENRGB_SUCCESS:
            raise RuntimeError(
                "Firmware does not support 0xF0 universal brightness (flash custom v0.3.3+ firmware)"
            )
        return int(r[1])

    def set_per_key_brightness(self, brightness_map: list[int] | dict[int, int]) -> None:
        """Set per-key hardware brightness (0..255) in Direct mode (v0.3.3+ 0xF1 fire-and-forget)."""
        if self._extensions_probed and not self.supports_ext_brightness:
            raise RuntimeError(
                "Firmware does not support 0xF1 per-key brightness (flash custom v0.3.3+ firmware)"
            )
        if isinstance(brightness_map, dict):
            pairs = [
                (k, _clamp_u8(v))
                for k, v in brightness_map.items()
                if isinstance(k, int) and not isinstance(k, bool) and 0 <= k < self.led_count
            ]
        else:
            pairs = [
                (i, _clamp_u8(v))
                for i, v in enumerate(brightness_map)
                if 0 <= i < self.led_count
            ]

        i = 0
        while i < len(pairs):
            chunk = pairs[i : i + 30]
            buf = bytearray(2 + len(chunk) * 2)
            buf[0] = CMD_EXT_SET_PER_KEY_BRIGHTNESS
            buf[1] = len(chunk)
            for j, (led_idx, bval) in enumerate(chunk):
                buf[2 + j * 2] = led_idx
                buf[3 + j * 2] = bval
            self._xfer(bytes(buf), expect_reply=False)
            i += len(chunk)

    def fill_per_key_brightness(self, val: int = 255) -> None:
        """Fill all per-key brightness multipliers with a single value (0..255) via 0xF2."""
        clamped = _clamp_u8(val)
        r = self._xfer(bytes([CMD_EXT_FILL_PER_KEY_BRIGHTNESS, clamped]))
        if len(r) < 63 or r[62] != OPENRGB_SUCCESS:
            raise RuntimeError(
                "Firmware does not support 0xF2 per-key brightness (flash custom v0.3.3+ firmware)"
            )

    def get_per_key_brightness(self) -> list[int]:
        """Read all per-key brightness multipliers (0..255) via 0xF3."""
        out: list[int] = []
        idx = 0
        while idx < self.led_count:
            n = min(60, self.led_count - idx)
            r = self._xfer(bytes([CMD_EXT_GET_PER_KEY_BRIGHTNESS, idx, n]))
            if len(r) < 63 or r[62] != OPENRGB_SUCCESS:
                raise RuntimeError(
                    "Firmware does not support 0xF3 per-key brightness (flash custom v0.3.3+ firmware)"
                )
            out.extend(int(b) for b in r[1 : 1 + n])
            idx += n
        return out

    def set_single_led(self, led_index: int, r: int, g: int, b: int) -> None:
        """Set a single LED's RGB color in Direct mode via command 0x08 (bounds-checked)."""
        if (
            isinstance(led_index, bool)
            or not isinstance(led_index, int)
            or not (0 <= led_index < self.led_count)
        ):
            raise ValueError(
                f"LED index {led_index!r} out of range (expected 0..{self.led_count - 1})"
            )
        resp = self._xfer(
            bytes([CMD_SET_SINGLE_LED, led_index, _clamp_u8(r), _clamp_u8(g), _clamp_u8(b)])
        )
        if len(resp) < 63 or resp[62] != OPENRGB_SUCCESS:
            raise RuntimeError(f"Keyboard rejected set_single_led(led_index={led_index})")

    def set_frame(self, colors: Sequence[tuple[int, int, int]]) -> None:
        """Stream LED RGB colors in 15-LED fire-and-forget chunks via command 0x09."""
        n_total = min(self.led_count, len(colors))
        i = 0
        while i < n_total:
            chunk = min(15, n_total - i)
            buf = bytearray(2 + chunk * 4)
            buf[0] = CMD_SET_LEDS
            buf[1] = chunk
            for j in range(chunk):
                led = i + j
                r, g, b = colors[led]
                off = 2 + j * 4
                buf[off] = led
                buf[off + 1] = _clamp_u8(r)
                buf[off + 2] = _clamp_u8(g)
                buf[off + 3] = _clamp_u8(b)
            self._xfer(bytes(buf), expect_reply=False)
            i += chunk

    def capture_state(self) -> KeyboardState:
        """Capture current mode, HSV, Direct RGB colors, and per-key brightness (if supported)."""
        mode, speed, h, s, v = self.get_mode_info()
        direct_colors = [(led.r, led.g, led.b) for led in self.get_leds_info()]
        per_key_brightness = (
            self.get_per_key_brightness() if self.supports_ext_brightness else None
        )
        return KeyboardState(
            mode=mode,
            speed=speed,
            h=h,
            s=s,
            v=v,
            direct_colors=direct_colors,
            per_key_brightness=per_key_brightness,
            led_count=self.led_count,
        )

    def restore_state(self, state: KeyboardState) -> None:
        """Restore a captured KeyboardState to RAM (``save=False``, never writes EEPROM)."""
        if state.direct_colors:
            self.set_frame(state.direct_colors)
        if self.supports_ext_brightness and state.per_key_brightness is not None:
            self.set_per_key_brightness(state.per_key_brightness)
        self.set_mode(state.mode, state.speed, state.h, state.s, state.v, save=False)
        if self.supports_ext_brightness:
            # Explicitly restore universal brightness after set_mode because v0.3.3
            # preserves existing non-zero brightness when entering Direct mode with v=255.
            self.set_universal_brightness(state.v, save=False)

    def jump_bootloader(self, *, confirm_magic: bool = False) -> None:
        """Jump into RP2040 ROM BOOTSEL mode via command 0xFE + 0xCAFEBABE.

        Requires explicit ``confirm_magic=True`` to prevent accidental bootloader entry.
        """
        if confirm_magic is not True:
            raise ValueError(
                "Refusing to enter RP2040 bootloader without explicit confirm_magic=True"
            )
        r = self._xfer(bytes([CMD_EXT_BOOTLOADER_JUMP]) + BOOTLOADER_MAGIC)
        if len(r) < 63 or r[62] != OPENRGB_SUCCESS:
            raise RuntimeError(
                "Bootloader jump rejected (requires custom v0.3.3+ firmware with 0xFE support)"
            )


def _validate_int_range(value: Any, name: str, lo: int, hi: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not (lo <= value <= hi):
        raise ValueError(f"Snapshot field {name!r} must be an integer in {lo}..{hi}, got {value!r}")
    return value


def save_snapshot(kb: FW16Keyboard, path: str | pathlib.Path) -> dict[str, Any]:
    """Capture keyboard colors and brightness from ``kb`` and write a version-1 JSON snapshot."""
    state = kb.capture_state()
    snapshot: dict[str, Any] = {
        "version": 1,
        "led_count": state.led_count,
        "colors": [[r, g, b] for r, g, b in state.direct_colors],
        "per_key_brightness": list(state.per_key_brightness)
        if state.per_key_brightness is not None
        else None,
        "universal_brightness": state.v,
    }
    out_path = pathlib.Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(snapshot, indent=2) + "\n", encoding="utf-8")
    return snapshot


def load_snapshot(path: str | pathlib.Path) -> dict[str, Any]:
    """Load and strictly validate a version-1 keyboard JSON snapshot."""
    in_path = pathlib.Path(path)
    try:
        raw_text = in_path.read_text(encoding="utf-8")
    except FileNotFoundError:
        raise
    except OSError as exc:
        raise ValueError(f"Cannot read snapshot file {in_path}: {exc}") from exc

    try:
        data = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in snapshot file {in_path}: {exc}") from exc

    if not isinstance(data, dict):
        raise ValueError(f"Snapshot root must be a JSON object, got {type(data).__name__}")

    version = _validate_int_range(data.get("version"), "version", 1, 1)
    led_count = _validate_int_range(data.get("led_count"), "led_count", 1, 255)
    universal_brightness = _validate_int_range(
        data.get("universal_brightness"), "universal_brightness", 0, 255
    )

    colors_raw = data.get("colors")
    if not isinstance(colors_raw, list) or len(colors_raw) != led_count:
        raise ValueError(
            f"Snapshot field 'colors' must be a list of {led_count} [r, g, b] entries"
        )
    colors: list[list[int]] = []
    for idx, entry in enumerate(colors_raw):
        if not isinstance(entry, list) or len(entry) != 3:
            raise ValueError(f"Snapshot color at index {idx} must be a 3-element [r, g, b] list")
        r = _validate_int_range(entry[0], f"colors[{idx}][0]", 0, 255)
        g = _validate_int_range(entry[1], f"colors[{idx}][1]", 0, 255)
        b = _validate_int_range(entry[2], f"colors[{idx}][2]", 0, 255)
        colors.append([r, g, b])

    pkb_raw = data.get("per_key_brightness")
    per_key_brightness: list[int] | None
    if pkb_raw is None:
        per_key_brightness = None
    else:
        if not isinstance(pkb_raw, list) or len(pkb_raw) != led_count:
            raise ValueError(
                f"Snapshot field 'per_key_brightness' must be null or a list of {led_count} ints"
            )
        per_key_brightness = [
            _validate_int_range(val, f"per_key_brightness[{idx}]", 0, 255)
            for idx, val in enumerate(pkb_raw)
        ]

    return {
        "version": version,
        "led_count": led_count,
        "colors": colors,
        "per_key_brightness": per_key_brightness,
        "universal_brightness": universal_brightness,
    }
