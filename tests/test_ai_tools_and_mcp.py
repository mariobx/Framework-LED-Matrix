"""Hardware-free unit tests for unified AI tools, MCP stdio server, and AI/MCP safety invariants."""

from __future__ import annotations

import ast
import io
import json
import pathlib
import re
import sys
import tempfile
import threading
import time
import unittest
from typing import Any
from unittest import mock

from framework_led_matrix import ai_tools, mcp_server
from framework_led_matrix.core import keyboard_hid as khid
from framework_led_matrix.core import led_commands, surfaces
from framework_led_matrix.core.led_commands import HEIGHT, WIDTH

try:
    from tests.test_keyboard_hid import FakeHidTransport
except ImportError:
    from test_keyboard_hid import FakeHidTransport  # type: ignore[no-redef]

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------------------
# Reusable Hardware-Free Test Doubles & Packet Safety Spy
# ---------------------------------------------------------------------------


class _SessionHidHandle:
    """Per-connection HID handle delegating to a persistent FakeHidTransport device."""

    def __init__(self, device: _AuditingHidDevice) -> None:
        self._device = device
        self.dev_path = device.dev_path
        self.closed = False

    def write(self, packet: bytes) -> int:
        if self.closed:
            raise OSError("Transport closed")
        return self._device.write(packet)

    def read(self, size: int = khid.RAW_EPSIZE, timeout: float = 0.5) -> bytes:
        if self.closed:
            raise OSError("Transport closed")
        return self._device.read(size=size, timeout=timeout)

    def close(self) -> None:
        self.closed = True


class _AuditingHidDevice(FakeHidTransport):
    """Thread-safe FakeHidTransport subclass auditing every packet for EEPROM/bootloader safety."""

    def __init__(self, *, supports_ext: bool = True, led_count: int = 97) -> None:
        super().__init__(led_count=led_count, supports_ext=supports_ext)
        self._lock = threading.RLock()
        self.mode_packets: list[bytes] = []
        self.universal_brightness_packets: list[bytes] = []
        self.bootloader_packets: list[bytes] = []

    def open_handle(self) -> _SessionHidHandle:
        return _SessionHidHandle(self)

    def write(self, packet: bytes) -> int:
        with self._lock:
            raw = bytes(packet)
            if len(raw) >= 2:
                cmd = raw[1]
                if cmd == khid.CMD_SET_MODE:
                    self.mode_packets.append(raw)
                elif cmd == khid.CMD_EXT_SET_UNIVERSAL_BRIGHTNESS:
                    self.universal_brightness_packets.append(raw)
                elif cmd == khid.CMD_EXT_BOOTLOADER_JUMP:
                    self.bootloader_packets.append(raw)
            return super().write(raw)

    def read(self, size: int = khid.RAW_EPSIZE, timeout: float = 0.5) -> bytes:
        with self._lock:
            return super().read(size=size, timeout=timeout)

    def snapshot_state(
        self,
    ) -> tuple[int, int, int, int, int, list[tuple[int, int, int]], list[int]]:
        with self._lock:
            return (
                self.mode,
                self.speed,
                self.h,
                self.s,
                self.v,
                [(led["r"], led["g"], led["b"]) for led in self.leds],
                list(self.per_key_brightness),
            )

    def assert_zero_eeprom_and_bootloader(self, tc: unittest.TestCase) -> None:
        with self._lock:
            tc.assertEqual(
                self.eeprom_saves,
                [],
                f"Unexpected EEPROM write (save=1) detected: {self.eeprom_saves!r}",
            )
            for pkt in self.mode_packets:
                tc.assertEqual(
                    pkt[7],
                    0,
                    f"CMD_SET_MODE (0x07) packet had save={pkt[7]} != 0: {pkt[:8].hex()}",
                )
            for pkt in self.universal_brightness_packets:
                tc.assertEqual(
                    pkt[3],
                    0,
                    f"CMD_EXT_SET_UNIVERSAL_BRIGHTNESS (0xF0) had save={pkt[3]} != 0: {pkt[:4].hex()}",
                )
            tc.assertEqual(
                self.bootloader_packets,
                [],
                "Unexpected CMD_EXT_BOOTLOADER_JUMP (0xFE) packet sent!",
            )
            tc.assertFalse(self.bootloader_jumped)


class _FakeLedBackend:
    """In-memory LED Matrix backend implementing both led_commands & surfaces interfaces."""

    COMMANDS = led_commands.COMMANDS
    HEIGHT = HEIGHT
    WIDTH = WIDTH

    def __init__(
        self,
        *,
        connected: bool = True,
        probe_error: Exception | None = None,
        noisy_print: bool = False,
    ) -> None:
        self._lock = threading.RLock()
        self.connected = connected
        self.probe_error = probe_error
        self.noisy_print = noisy_print
        self.bw_frames: list[tuple[str, list[list[int]]]] = []
        self.grey_frames: list[tuple[str, list[list[int]]]] = []
        self.brightness_calls: list[tuple[str, int]] = []
        self.sent_commands: list[tuple[int, list[int], str]] = []
        self.stop_calls: int = 0
        self.close_calls: int = 0

    def get_module_paths(self) -> dict[str, str | None]:
        if self.probe_error is not None:
            raise self.probe_error
        if not self.connected:
            return {"left": None, "right": None}
        return {"left": "/dev/ttyACM0", "right": "/dev/ttyACM1"}

    def get_firmware_version_dict(self) -> dict[str, str]:
        return {"left": "0.2.0", "right": "0.2.0"}

    def draw_matrix_on_board(self, matrix: list[list[int]], which: str = "both") -> None:
        if self.noisy_print:
            print("NOISE_FROM_LED_BACKEND")
        with self._lock:
            self.bw_frames.append((which, [list(row) for row in matrix]))

    def draw_greyscale_on_board(self, matrix: list[list[int]], which: str = "both") -> None:
        if self.noisy_print:
            print("NOISE_FROM_LED_GREY_BACKEND")
        with self._lock:
            self.grey_frames.append((which, [list(row) for row in matrix]))

    def set_brightness(self, val: int, which: str = "both") -> None:
        with self._lock:
            self.brightness_calls.append((which, int(val)))

    def stop_animation(self) -> None:
        with self._lock:
            self.stop_calls += 1

    def send_command(
        self,
        cmd: int,
        params: list[int] | None = None,
        which: str = "both",
    ) -> None:
        if cmd == 0x02:
            raise AssertionError("FORBIDDEN LED matrix bootloader command 0x02 sent!")
        with self._lock:
            self.sent_commands.append((cmd, list(params or []), which))

    def close_modules(self) -> None:
        with self._lock:
            self.close_calls += 1


def _build_controller(
    device: _AuditingHidDevice,
    led_backend: _FakeLedBackend,
    *,
    kb_error: Exception | None = None,
) -> ai_tools.DeckToolController:
    """Create a DeckToolController wired to in-memory fakes (zero real hardware access)."""

    def _kb_factory() -> khid.FW16Keyboard:
        if kb_error is not None:
            raise kb_error
        return khid.FW16Keyboard(transport=device.open_handle())

    def _surface_factory(
        target: str = "ledmatrix",
        **kwargs: Any,
    ) -> surfaces.DisplaySurface:
        if target in ("keyboard", "deck") and "kb" not in kwargs:
            kwargs = {**kwargs, "kb": _kb_factory()}
        return surfaces.create_surface(target=target, **kwargs)

    return ai_tools.DeckToolController(
        kb_factory=_kb_factory,
        surface_factory=_surface_factory,
        led_backend=led_backend,
    )


def _wait_until(predicate: Any, timeout: float = 3.0, poll: float = 0.01) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(poll)
    return bool(predicate())


# ---------------------------------------------------------------------------
# 1. AI & MCP Hardware Safety Invariants (CRITICAL)
# ---------------------------------------------------------------------------


class TestAiAndMcpSafetyInvariants(unittest.TestCase):
    """Enforce zero flashing/bootloader/EEPROM-wear exposure across AI tools & MCP."""

    def test_no_flash_bootloader_or_uf2_tools_in_any_registry(self) -> None:
        expected_names = {
            "deck_status",
            "matrix_display",
            "keyboard_paint",
            "set_brightness",
            "start_animation",
            "stop_animation",
            "keyboard_snapshot",
        }
        forbidden_substrings = ("flash", "bootloader", "uf2")

        spec_names = [s["name"] for s in ai_tools.TOOL_SPECS]
        mcp_names = [s["name"] for s in ai_tools.get_mcp_tools()]
        openai_names = [s["function"]["name"] for s in ai_tools.get_openai_tools()]

        self.assertEqual(len(spec_names), 7)
        self.assertEqual(set(spec_names), expected_names)
        self.assertEqual(mcp_names, spec_names)
        self.assertEqual(openai_names, spec_names)

        for source_label, names in (
            ("TOOL_SPECS", spec_names),
            ("get_mcp_tools", mcp_names),
            ("get_openai_tools", openai_names),
        ):
            for name in names:
                low = name.lower()
                for forbidden in forbidden_substrings:
                    self.assertNotIn(
                        forbidden,
                        low,
                        f"Forbidden token {forbidden!r} found in {source_label} tool {name!r}",
                    )

    def test_source_ast_forbids_flasher_bootloader_0x02_and_save_true(self) -> None:
        files = [
            REPO_ROOT / "framework_led_matrix" / "ai_tools.py",
            REPO_ROOT / "framework_led_matrix" / "mcp_server.py",
        ]
        hex_0x02_re = re.compile(r"\b0x0?2\b", re.IGNORECASE)

        for file_path in files:
            with self.subTest(file=file_path.name):
                source = file_path.read_text(encoding="utf-8")
                tree = ast.parse(source, filename=str(file_path))

                # 1. Never reference LED matrix bootloader command 0x02
                self.assertIsNone(
                    hex_0x02_re.search(source),
                    f"Forbidden hex literal 0x02 found in {file_path.name}",
                )

                for node in ast.walk(tree):
                    # 2. Never import keyboard_flasher
                    if isinstance(node, ast.Import):
                        for alias in node.names:
                            self.assertNotIn("keyboard_flasher", alias.name)
                    elif isinstance(node, ast.ImportFrom):
                        mod = node.module or ""
                        self.assertNotIn("keyboard_flasher", mod)
                        for alias in node.names:
                            self.assertNotEqual(alias.name, "keyboard_flasher")
                            self.assertNotEqual(alias.name, "jump_bootloader")

                    # 3. Never reference or call jump_bootloader
                    if isinstance(node, ast.Name):
                        self.assertNotEqual(node.id, "jump_bootloader")
                    elif isinstance(node, ast.Attribute):
                        self.assertNotEqual(node.attr, "jump_bootloader")

                    # 4. Never pass save=True or save=1 in any call
                    if isinstance(node, ast.Call):
                        for kw in node.keywords:
                            if kw.arg == "save":
                                self.assertIsInstance(
                                    kw.value,
                                    ast.Constant,
                                    f"Non-constant save= argument in {file_path.name}:{node.lineno}",
                                )
                                self.assertIs(
                                    kw.value.value,
                                    False,
                                    f"Forbidden save={kw.value.value!r} in {file_path.name}:{node.lineno}",
                                )

    def test_mcp_server_pure_stdlib_imports_and_zero_print_calls(self) -> None:
        mcp_path = REPO_ROOT / "framework_led_matrix" / "mcp_server.py"
        source = mcp_path.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(mcp_path))

        imported_roots: set[str] = set()
        print_lines: list[int] = []

        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    imported_roots.add(alias.name.split(".")[0])
            elif isinstance(node, ast.ImportFrom):
                if node.module:
                    imported_roots.add(node.module.split(".")[0])
            elif isinstance(node, ast.Call):
                if isinstance(node.func, ast.Name) and node.func.id == "print":
                    print_lines.append(node.lineno)

        allowed_stdlib = set(sys.stdlib_module_names) | {"__future__", "framework_led_matrix"}
        third_party = sorted(imported_roots - allowed_stdlib)
        self.assertEqual(
            third_party,
            [],
            f"mcp_server.py must have ZERO third-party imports, found: {third_party}",
        )
        self.assertEqual(
            print_lines,
            [],
            f"mcp_server.py must have ZERO print() calls, found at lines: {print_lines}",
        )

    def test_transport_write_spy_zero_eeprom_and_zero_bootloader_across_all_keyboard_tools(
        self,
    ) -> None:
        for supports_ext in (True, False):
            with self.subTest(supports_ext=supports_ext):
                device = _AuditingHidDevice(supports_ext=supports_ext)
                led = _FakeLedBackend()
                ctrl = _build_controller(device, led)

                with (
                    mock.patch.object(surfaces, "led_commands", led),
                    mock.patch.object(device, "write", wraps=device.write) as spy_write,
                    tempfile.TemporaryDirectory() as tmpdir,
                ):
                    try:
                        # 1. keyboard_paint presets, keys, QMK mode
                        ctrl.call_tool("keyboard_paint", {"preset": "cyberpunk"})
                        ctrl.call_tool("keyboard_paint", {"preset": "rainbow"})
                        ctrl.call_tool(
                            "keyboard_paint",
                            {"keys": {"WASD": "cyan", "SPACE": {"color": "magenta", "brightness": 200}}},
                        )
                        ctrl.call_tool(
                            "keyboard_paint",
                            {"mode": "digital_rain", "speed": 140, "base_brightness": 190},
                        )

                        # 2. set_brightness
                        ctrl.call_tool("set_brightness", {"keyboard": 150})

                        # 3. start_animation + stop_animation (keyboard & deck)
                        ctrl.call_tool(
                            "start_animation",
                            {
                                "sim": "gof",
                                "target": "keyboard",
                                "steps": 0,
                                "delay_sec": 0.005,
                            },
                        )
                        _wait_until(
                            lambda: (ctrl.deck_status(check_hardware=False)["active_job"] or {}).get(
                                "frames_rendered", 0
                            )
                            >= 2
                        )
                        ctrl.call_tool("stop_animation", {"restore_keyboard": True})

                        ctrl.call_tool(
                            "start_animation",
                            {
                                "sim": "gof",
                                "target": "deck",
                                "steps": 1,
                                "delay_sec": 0.0,
                            },
                        )

                        # 4. keyboard_snapshot save & apply
                        snap_path = str(pathlib.Path(tmpdir) / "kb_snap.json")
                        ctrl.call_tool("keyboard_snapshot", {"action": "save", "path": snap_path})
                        ctrl.call_tool("keyboard_snapshot", {"action": "apply", "path": snap_path})

                        # 5. keyboard_paint restore
                        ctrl.call_tool("keyboard_paint", {"restore": True})
                    finally:
                        ctrl.close()

                    # Spy confirmed real packet traffic occurred and obeyed every invariant
                    self.assertGreater(spy_write.call_count, 10)
                    self.assertGreater(len(device.mode_packets), 0)
                    if supports_ext:
                        self.assertGreater(len(device.universal_brightness_packets), 0)
                    device.assert_zero_eeprom_and_bootloader(self)


# ---------------------------------------------------------------------------
# 2. DeckToolController (All 7 Unified Tools with Injected Fakes)
# ---------------------------------------------------------------------------


class TestDeckToolController(unittest.TestCase):
    """Comprehensive tests for all 7 tools on DeckToolController without hardware."""

    def setUp(self) -> None:
        self._prev_log_verbose = led_commands.log.verbose
        led_commands.log.verbose = False

    def tearDown(self) -> None:
        led_commands.log.verbose = self._prev_log_verbose

    def test_deck_status_connected_layout_and_disconnected_graceful_handling(self) -> None:
        device = _AuditingHidDevice(supports_ext=True)
        led = _FakeLedBackend(connected=True)
        with _build_controller(device, led) as ctrl:
            status = ctrl.deck_status(include_layout=True, check_hardware=True)
            self.assertIsNone(status["active_job"])
            self.assertTrue(status["led_matrix"]["connected"])
            self.assertEqual(status["led_matrix"]["width"], WIDTH)
            self.assertEqual(status["led_matrix"]["height"], HEIGHT)
            self.assertEqual(status["led_matrix"]["versions"], {"left": "0.2.0", "right": "0.2.0"})

            self.assertTrue(status["keyboard"]["connected"])
            self.assertEqual(status["keyboard"]["led_count"], 97)
            self.assertTrue(status["keyboard"]["supports_ext_brightness"])

            self.assertEqual(set(status["available"]["sims"]), set(ai_tools.SIM_NAMES))
            self.assertEqual(
                set(status["available"]["moods"]), set(ai_tools.KEYBOARD_MOOD_PRESETS.keys())
            )
            self.assertEqual(len(status["available"]["icons"]), 15)
            self.assertIn("keyboard_layout", status)
            self.assertEqual(status["keyboard_layout"]["led_count"], 97)

            # check_hardware=False skips hardware probing
            no_hw = ctrl.deck_status(include_layout=False, check_hardware=False)
            self.assertFalse(no_hw["led_matrix"]["checked"])
            self.assertFalse(no_hw["keyboard"]["checked"])
            self.assertNotIn("keyboard_layout", no_hw)

        # Disconnected hardware reports clear errors without crashing
        led_off = _FakeLedBackend(connected=False)
        with _build_controller(
            device, led_off, kb_error=RuntimeError("No 32AC:0012 keyboard found")
        ) as ctrl_off:
            status_off = ctrl_off.deck_status(check_hardware=True)
            self.assertFalse(status_off["led_matrix"]["connected"])
            self.assertIn("32AC:0020", status_off["led_matrix"]["error"])
            self.assertFalse(status_off["keyboard"]["connected"])
            self.assertIn("32AC:0012", status_off["keyboard"]["error"])

        # Probe exception on LED matrix also handled gracefully
        led_err = _FakeLedBackend(probe_error=OSError("serial scan failed"))
        with _build_controller(
            device, led_err, kb_error=OSError("hidraw permission denied")
        ) as ctrl_err:
            status_err = ctrl_err.deck_status(check_hardware=True)
            self.assertFalse(status_err["led_matrix"]["connected"])
            self.assertIn("serial scan failed", status_err["led_matrix"]["error"])
            self.assertFalse(status_err["keyboard"]["connected"])
            self.assertIn("hidraw permission denied", status_err["keyboard"]["error"])

    def test_matrix_display_all_actions_and_nonblocking_scroll_lifecycle(self) -> None:
        device = _AuditingHidDevice(supports_ext=True)
        led = _FakeLedBackend()
        with _build_controller(device, led) as ctrl:
            # 1. text (vertical & horizontal)
            res_tv = ctrl.matrix_display(action="text", text="HI", orientation="vertical", which="left")
            self.assertTrue(res_tv["ok"])
            self.assertEqual(res_tv["orientation"], "vertical")
            self.assertGreater(res_tv["lit_pixels"], 0)
            self.assertEqual(led.bw_frames[-1][0], "left")

            res_th = ctrl.matrix_display(action="text", text="A", orientation="horizontal", which="right")
            self.assertTrue(res_th["ok"])
            self.assertEqual(res_th["orientation"], "horizontal")
            self.assertEqual(led.bw_frames[-1][0], "right")

            # 2. art (preset "heart" -> binary, custom greyscale -> greyscale)
            res_heart = ctrl.matrix_display(action="art", art="heart", which="both")
            self.assertTrue(res_heart["ok"])
            self.assertEqual(res_heart["preset"], "heart")
            self.assertFalse(res_heart["greyscale"])
            self.assertGreater(res_heart["lit_pixels"], 0)

            bw_before = len(led.bw_frames)
            res_grey = ctrl.matrix_display(action="art", art="0369\n1479", which="left")
            self.assertTrue(res_grey["ok"])
            self.assertIsNone(res_grey["preset"])
            self.assertTrue(res_grey["greyscale"])
            self.assertEqual(len(led.bw_frames), bw_before)
            self.assertEqual(len(led.grey_frames), 1)
            self.assertEqual(led.grey_frames[0][0], "left")

            # 3. bar (percent=75 across vertical and meter)
            res_bar = ctrl.matrix_display(action="bar", percent=75, bar_style="vertical")
            self.assertTrue(res_bar["ok"])
            self.assertEqual(res_bar["percent"], 75.0)
            self.assertFalse(res_bar["greyscale"])
            self.assertGreater(res_bar["lit_pixels"], 0)

            res_meter = ctrl.matrix_display(action="bar", percent=75, bar_style="meter")
            self.assertTrue(res_meter["ok"])
            self.assertTrue(res_meter["greyscale"])
            self.assertEqual(len(led.grey_frames), 2)

            # 4. math ("sin" and safe AST expression "x**2"; reject unsafe code)
            with mock.patch.object(led_commands, "log"):
                res_sin = ctrl.matrix_display(action="math", math_func="sin", which="both")
                self.assertTrue(res_sin["ok"])
                self.assertEqual(res_sin["math_func"], "sin")
                self.assertGreater(res_sin["lit_pixels"], 0)

                res_expr = ctrl.matrix_display(action="math", math_func="x**2")
                self.assertTrue(res_expr["ok"])
                self.assertEqual(res_expr["math_func"], "x**2")

            with self.assertRaises(ValueError):
                ctrl.matrix_display(action="math", math_func="__import__('os').system('ls')")

            # 5. clear
            res_clr = ctrl.matrix_display(action="clear", which="both")
            self.assertTrue(res_clr["ok"])
            self.assertEqual(sum(sum(row) for row in led.bw_frames[-1][1]), 0)

            # 6. non-blocking scroll -> deck_status shows active job -> stop_animation stops cleanly
            res_scr = ctrl.matrix_display(
                action="scroll",
                text="FRAMEWORK",
                direction="horizontal",
                speed_sec=0.005,
                loops=0,
                blocking=False,
            )
            self.assertTrue(res_scr["ok"])
            self.assertTrue(res_scr["running"])
            self.assertGreaterEqual(res_scr["frames_rendered"], 1)

            self.assertTrue(
                _wait_until(
                    lambda: (ctrl.deck_status(check_hardware=False)["active_job"] or {}).get(
                        "frames_rendered", 0
                    )
                    >= 2
                )
            )
            st = ctrl.deck_status(check_hardware=False)
            self.assertIsNotNone(st["active_job"])
            self.assertEqual(st["active_job"]["kind"], "matrix_scroll")
            self.assertEqual(st["active_job"]["target"], "ledmatrix")

            stop_res = ctrl.stop_animation(restore_keyboard=False, clear_matrix=True)
            self.assertTrue(stop_res["ok"])
            self.assertTrue(stop_res["stopped"])
            self.assertTrue(stop_res["matrix_cleared"])
            self.assertIsNone(ctrl.deck_status(check_hardware=False)["active_job"])
            # Clear matrix drew all-zero frame
            self.assertEqual(sum(sum(row) for row in led.bw_frames[-1][1]), 0)

            # Blocking scroll validation (loops=0 + blocking=True rejected)
            with self.assertRaises(ValueError):
                ctrl.matrix_display(action="scroll", text="HI", loops=0, blocking=True)

    def test_keyboard_paint_all_8_presets_keys_qmk_mode_v032_and_restore(self) -> None:
        device = _AuditingHidDevice(supports_ext=True)
        # Configure distinctive pre-session OpenRGB state
        device.mode = khid.MODE_DIRECT
        device.speed = 77
        device.h, device.s, device.v = 33, 200, 166
        for i in range(97):
            device.leds[i]["r"] = (i * 2 + 10) % 256
            device.leds[i]["g"] = (i * 3 + 20) % 256
            device.leds[i]["b"] = (i * 5 + 30) % 256
        device.per_key_brightness = [(i * 4 + 50) % 256 for i in range(97)]
        original_state = device.snapshot_state()

        led = _FakeLedBackend()
        with _build_controller(device, led) as ctrl:
            # All 8 mood presets
            expected_presets = (
                "cyberpunk",
                "cozy",
                "vaporwave",
                "gaming",
                "coding",
                "nightlight",
                "rainbow",
                "matrix",
            )
            self.assertEqual(set(ai_tools.KEYBOARD_MOOD_PRESETS.keys()), set(expected_presets))

            for preset_name in expected_presets:
                with self.subTest(preset=preset_name):
                    res = ctrl.keyboard_paint(preset=preset_name)
                    self.assertTrue(res["ok"])
                    self.assertEqual(res["preset"], preset_name)
                    self.assertEqual(res["mode"], khid.MODE_DIRECT)
                    self.assertEqual(res["updated_leds"], 97)
                    self.assertEqual(res["brightness_mode"], "hardware_per_key")
                    self.assertFalse(res["save"])

                    if preset_name == "cyberpunk":
                        for idx in (35, 50, 51, 52):  # WASD -> cyan
                            self.assertEqual(
                                (device.leds[idx]["r"], device.leds[idx]["g"], device.leds[idx]["b"]),
                                khid.NAMED_COLORS["cyan"],
                            )
                    elif preset_name == "cozy":
                        self.assertEqual(
                            (device.leds[86]["r"], device.leds[86]["g"], device.leds[86]["b"]),
                            khid.NAMED_COLORS["amber"],
                        )
                    elif preset_name == "vaporwave":
                        self.assertEqual(
                            (device.leds[0]["r"], device.leds[0]["g"], device.leds[0]["b"]),
                            khid.NAMED_COLORS["pink"],
                        )
                        self.assertEqual(
                            (device.leds[86]["r"], device.leds[86]["g"], device.leds[86]["b"]),
                            khid.NAMED_COLORS["cyan"],
                        )
                    elif preset_name == "gaming":
                        for idx in (35, 50, 51, 52):  # WASD -> emerald
                            self.assertEqual(
                                (device.leds[idx]["r"], device.leds[idx]["g"], device.leds[idx]["b"]),
                                khid.NAMED_COLORS["emerald"],
                            )
                    elif preset_name == "coding":
                        for idx in (55, 56, 57, 58):  # HJKL -> cyan
                            self.assertEqual(
                                (device.leds[idx]["r"], device.leds[idx]["g"], device.leds[idx]["b"]),
                                khid.NAMED_COLORS["cyan"],
                            )
                    elif preset_name == "nightlight":
                        self.assertEqual(device.per_key_brightness[0], 45)
                        self.assertEqual(
                            (device.leds[0]["r"], device.leds[0]["g"], device.leds[0]["b"]),
                            (255, 255, 255),
                        )
                    elif preset_name == "rainbow":
                        distinct_colors = {
                            (led_d["r"], led_d["g"], led_d["b"]) for led_d in device.leds
                        }
                        self.assertGreater(len(distinct_colors), 10)
                    elif preset_name == "matrix":
                        self.assertEqual(
                            (device.leds[50]["r"], device.leds[50]["g"], device.leds[50]["b"]),
                            khid.NAMED_COLORS["emerald"],
                        )

            # keys with WASD + SPACE verifies ALL 6 spacebar LEDs (86..91) get painted
            res_keys = ctrl.keyboard_paint(
                base_color="black",
                base_brightness=10,
                keys={
                    "WASD": "emerald",
                    "SPACE": {"color": "cyan", "brightness": 210},
                },
            )
            self.assertTrue(res_keys["ok"])
            self.assertFalse(res_keys["save"])
            for idx in (35, 50, 51, 52):
                self.assertEqual(
                    (device.leds[idx]["r"], device.leds[idx]["g"], device.leds[idx]["b"]),
                    khid.NAMED_COLORS["emerald"],
                )
                self.assertEqual(device.per_key_brightness[idx], 255)
            for space_idx in range(86, 92):
                self.assertEqual(
                    (
                        device.leds[space_idx]["r"],
                        device.leds[space_idx]["g"],
                        device.leds[space_idx]["b"],
                    ),
                    khid.NAMED_COLORS["cyan"],
                )
                self.assertEqual(device.per_key_brightness[space_idx], 210)

            # Built-in QMK mode (RAM-only)
            res_mode = ctrl.keyboard_paint(
                mode="digital_rain", speed=160, base_color="cyan", base_brightness=190
            )
            self.assertTrue(res_mode["ok"])
            self.assertEqual(res_mode["mode"], 29)
            self.assertEqual(res_mode["mode_name"], "digital_rain")
            self.assertEqual(res_mode["speed"], 160)
            self.assertFalse(res_mode["save"])
            self.assertEqual(device.mode, 29)
            self.assertEqual(device.v, 190)

            # Cannot combine non-Direct QMK mode with preset or keys
            with self.assertRaises(ValueError):
                ctrl.keyboard_paint(mode="digital_rain", preset="cyberpunk")
            with self.assertRaises(ValueError):
                ctrl.keyboard_paint(mode="digital_rain", keys={"WASD": "red"})

            # restore=True restores exact pre-session OpenRGB state!
            res_restore = ctrl.keyboard_paint(restore=True)
            self.assertTrue(res_restore["ok"])
            self.assertTrue(res_restore["restored"])
            self.assertFalse(res_restore["save"])
            self.assertEqual(device.snapshot_state(), original_state)
            device.assert_zero_eeprom_and_bootloader(self)

        # v0.3.2 software brightness fallback
        dev32 = _AuditingHidDevice(supports_ext=False)
        with _build_controller(dev32, led) as ctrl32:
            res32 = ctrl32.keyboard_paint(
                base_color="black",
                keys={"SPACE": {"color": "red", "brightness": 128}},
            )
            self.assertTrue(res32["ok"])
            self.assertEqual(res32["brightness_mode"], "software_rgb_scale")
            self.assertFalse(res32["save"])
            expected_red = int(round(255 * 128 / 255.0))
            for space_idx in range(86, 92):
                self.assertEqual(
                    (dev32.leds[space_idx]["r"], dev32.leds[space_idx]["g"], dev32.leds[space_idx]["b"]),
                    (expected_red, 0, 0),
                )
            dev32.assert_zero_eeprom_and_bootloader(self)

    def test_set_brightness_targets_errors_and_v032_fallback(self) -> None:
        device = _AuditingHidDevice(supports_ext=True)
        led = _FakeLedBackend()
        with _build_controller(device, led) as ctrl:
            # Neither passed -> ValueError
            with self.assertRaises(ValueError):
                ctrl.set_brightness()

            # Keyboard only (v0.3.3 -> 0xF0 RAM-only)
            r_kb = ctrl.set_brightness(keyboard=170)
            self.assertTrue(r_kb["ok"])
            self.assertFalse(r_kb["save"])
            self.assertEqual(r_kb["keyboard"]["brightness"], 170)
            self.assertEqual(r_kb["keyboard"]["method"], "universal_0xF0")
            self.assertEqual(device.v, 170)
            self.assertNotIn("ledmatrix", r_kb)

            # LED matrix only
            r_lm = ctrl.set_brightness(ledmatrix=95, which="left")
            self.assertTrue(r_lm["ok"])
            self.assertEqual(r_lm["ledmatrix"], {"brightness": 95, "which": "left"})
            self.assertEqual(led.brightness_calls[-1], ("left", 95))
            self.assertNotIn("keyboard", r_lm)

            # Both targets
            r_both = ctrl.set_brightness(keyboard=210, ledmatrix=180, which="both")
            self.assertTrue(r_both["ok"])
            self.assertEqual(r_both["keyboard"]["brightness"], 210)
            self.assertEqual(r_both["ledmatrix"], {"brightness": 180, "which": "both"})
            self.assertEqual(device.v, 210)
            self.assertEqual(led.brightness_calls[-1], ("both", 180))

            # Refuses keyboard brightness while a keyboard animation is active
            ctrl.start_animation(sim="gof", target="keyboard", steps=0, delay_sec=0.05)
            try:
                with self.assertRaises(RuntimeError):
                    ctrl.set_brightness(keyboard=100)
            finally:
                ctrl.stop_animation()

            device.assert_zero_eeprom_and_bootloader(self)

        # v0.3.2 fallback uses CMD_SET_MODE HSV V with save=False
        dev32 = _AuditingHidDevice(supports_ext=False)
        with _build_controller(dev32, led) as ctrl32:
            r32 = ctrl32.set_brightness(keyboard=111)
            self.assertTrue(r32["ok"])
            self.assertEqual(r32["keyboard"]["brightness"], 111)
            self.assertEqual(r32["keyboard"]["method"], "mode_hsv_v")
            self.assertFalse(r32["keyboard"]["save"])
            self.assertEqual(dev32.v, 111)
            dev32.assert_zero_eeprom_and_bootloader(self)

    def test_start_animation_white_bg_rainbow_gof_reseed_and_restore(self) -> None:
        device = _AuditingHidDevice(supports_ext=True)
        device.mode = khid.MODE_DIRECT
        device.speed = 100
        device.h, device.s, device.v = 12, 180, 210
        device.per_key_brightness = [140] * 97
        initial_state = device.snapshot_state()

        led = _FakeLedBackend()
        with _build_controller(device, led) as ctrl:
            # board="block" is a Conway still life -> halts immediately -> auto-reseeds on steps=0!
            res = ctrl.start_animation(
                sim="gof",
                target="keyboard",
                board="block",
                bg_color="white",
                bg_brightness=80,
                palette="rainbow",
                trail_decay=0.0,
                delay_sec=0.005,
                steps=0,
            )
            self.assertTrue(res["ok"])
            self.assertTrue(res["running"])
            self.assertEqual(res["sim"], "gof")
            self.assertEqual(res["target"], "keyboard")
            self.assertEqual((res["height"], res["width"]), (6, 16))

            # Wait until continuous loop auto-reseeded at least once and rendered multiple frames
            reseeded = _wait_until(
                lambda: (
                    (job := ctrl.deck_status(check_hardware=False)["active_job"]) is not None
                    and job["reseed_count"] >= 1
                    and job["frames_rendered"] >= 3
                ),
                timeout=3.0,
            )
            self.assertTrue(reseeded, "Expected continuous GoF still life to auto-reseed")

            # Verify live composited frame has both white background (@80) and active rainbow LEDs
            _, _, _, _, _, live_rgb, live_pkb = device.snapshot_state()
            self.assertIn((255, 255, 255), live_rgb)
            self.assertIn(80, live_pkb)
            self.assertTrue(any(rgb != (255, 255, 255) for rgb in live_rgb))
            self.assertTrue(any(bri > 80 for bri in live_pkb))

            status = ctrl.deck_status(check_hardware=True)
            self.assertTrue(status["keyboard"]["busy"])
            self.assertEqual(status["active_job"]["kind"], "animation")
            self.assertGreaterEqual(status["active_job"]["reseed_count"], 1)

            # Stop animation and verify pre-session OpenRGB state is fully restored
            stop_res = ctrl.stop_animation(restore_keyboard=True, clear_matrix=False)
            self.assertTrue(stop_res["ok"])
            self.assertTrue(stop_res["stopped"])
            self.assertTrue(stop_res["keyboard_restored"])
            self.assertIsNone(ctrl.deck_status(check_hardware=False)["active_job"])
            self.assertEqual(device.snapshot_state(), initial_state)
            device.assert_zero_eeprom_and_bootloader(self)

    def test_start_animation_unified_deck_all_sims_and_bg_source_current(self) -> None:
        device = _AuditingHidDevice(supports_ext=True)
        led = _FakeLedBackend()

        with (
            mock.patch.object(surfaces, "led_commands", led),
            _build_controller(device, led) as ctrl,
        ):
            # 1. Unified 34x34 deck animation touches left matrix, keyboard, and right matrix
            deck_res = ctrl.start_animation(
                sim="gof",
                target="deck",
                palette="cyber",
                delay_sec=0.005,
                steps=0,
            )
            self.assertTrue(deck_res["ok"])
            self.assertTrue(deck_res["running"])
            self.assertEqual((deck_res["height"], deck_res["width"]), (34, 34))

            self.assertTrue(
                _wait_until(
                    lambda: (ctrl.deck_status(check_hardware=False)["active_job"] or {}).get(
                        "frames_rendered", 0
                    )
                    >= 2
                )
            )
            which_targets = {w for w, _ in led.bw_frames}
            self.assertIn("left", which_targets)
            self.assertIn("right", which_targets)

            stop_deck = ctrl.stop_animation(restore_keyboard=True, clear_matrix=True)
            self.assertTrue(stop_deck["stopped"])
            self.assertTrue(stop_deck["keyboard_restored"])
            self.assertTrue(stop_deck["matrix_cleared"])

            # 2. All other simulation families: brians_brain, generations, elementary, bml, hpp
            sim_configs: list[dict[str, Any]] = [
                {"sim": "brians_brain", "target": "keyboard", "steps": 2, "delay_sec": 0.0},
                {"sim": "generations", "target": "keyboard", "states": 4, "steps": 2, "delay_sec": 0.0},
                {"sim": "elementary", "target": "keyboard", "rule": 30, "steps": 2, "delay_sec": 0.0},
                {"sim": "bml", "target": "keyboard", "density": 0.3, "steps": 2, "delay_sec": 0.0},
                {"sim": "hpp", "target": "keyboard", "density": 0.4, "steps": 2, "delay_sec": 0.0},
            ]
            for cfg in sim_configs:
                with self.subTest(sim=cfg["sim"]):
                    res = ctrl.start_animation(**cfg)
                    self.assertTrue(res["ok"])
                    self.assertEqual(res["sim"], cfg["sim"])
                    # Wait for short 2-step worker to finish cleanly
                    self.assertTrue(
                        _wait_until(
                            lambda: ctrl.deck_status(check_hardware=False)["active_job"] is None,
                            timeout=2.0,
                        )
                    )

            # 3. OpenRGB bg_source="current" preserves per-LED live base colors on inactive keys
            device.mode = khid.MODE_DIRECT
            for i in range(97):
                device.leds[i]["r"] = (i * 2 + 15) % 256
                device.leds[i]["g"] = (i * 3 + 25) % 256
                device.leds[i]["b"] = (i * 5 + 35) % 256
            device.per_key_brightness = [123] * 97
            expected_base_rgb = [(l["r"], l["g"], l["b"]) for l in device.leds]

            # Start GoF with density=0.0 (all cells inactive => pure base layer!)
            res_cur = ctrl.start_animation(
                sim="gof",
                target="keyboard",
                bg_source="current",
                density=0.0,
                steps=0,
                delay_sec=5.0,  # Hold frame 0 while we inspect hardware LEDs
            )
            self.assertTrue(res_cur["ok"])
            actual_rgb = [(l["r"], l["g"], l["b"]) for l in device.leds]
            self.assertEqual(actual_rgb, expected_base_rgb)
            self.assertEqual(device.per_key_brightness, [123] * 97)

            ctrl.stop_animation(restore_keyboard=True)
            device.assert_zero_eeprom_and_bootloader(self)

    def test_starting_second_animation_cleanly_stops_first_without_overlap(self) -> None:
        device = _AuditingHidDevice(supports_ext=True)
        led = _FakeLedBackend()
        with _build_controller(device, led) as ctrl:
            r1 = ctrl.start_animation(sim="gof", target="keyboard", steps=0, delay_sec=0.01)
            job1 = ctrl._active_job
            self.assertIsNotNone(job1)
            assert job1 is not None
            thread1 = job1.thread
            self.assertTrue(thread1.is_alive())

            r2 = ctrl.start_animation(sim="brians_brain", target="keyboard", steps=0, delay_sec=0.01)
            job2 = ctrl._active_job
            self.assertIsNotNone(job2)
            assert job2 is not None
            thread2 = job2.thread

            self.assertGreater(r2["job_id"], r1["job_id"])
            self.assertFalse(thread1.is_alive(), "First worker thread must exit before second starts")
            self.assertIsNot(thread1, thread2)
            self.assertTrue(thread2.is_alive())

            ctrl.stop_animation()
            self.assertFalse(thread2.is_alive())
            self.assertIsNone(ctrl._active_job)

    def test_start_animation_surfaces_hardware_open_error_immediately(self) -> None:
        device = _AuditingHidDevice(supports_ext=True)
        led = _FakeLedBackend()

        class _FailingSurface(surfaces.DisplaySurface):
            def __init__(self) -> None:
                super().__init__(name="keyboard", height=6, width=16, supports_rgb=True)

            def open(self) -> _FailingSurface:
                raise RuntimeError("Simulated hidraw open failure on 32AC:0012")

            def close(self) -> None:
                pass

            def render(self, frame: Any) -> None:
                pass

            def clear(self) -> None:
                pass

        ctrl = ai_tools.DeckToolController(
            kb_factory=lambda: khid.FW16Keyboard(transport=device.open_handle()),
            surface_factory=lambda **kwargs: _FailingSurface(),
            led_backend=led,
        )
        try:
            with self.assertRaises(RuntimeError) as ctx:
                ctrl.start_animation(sim="gof", target="keyboard", steps=0)
            self.assertIn("Simulated hidraw open failure", str(ctx.exception))
            self.assertIsNone(ctrl.deck_status(check_hardware=False)["active_job"])
        finally:
            ctrl.close()

    def test_keyboard_snapshot_save_and_apply_ram_only(self) -> None:
        device = _AuditingHidDevice(supports_ext=True)
        device.v = 185
        for i in range(97):
            device.leds[i]["r"] = (i * 7 + 11) % 256
            device.leds[i]["g"] = (i * 11 + 22) % 256
            device.leds[i]["b"] = (i * 13 + 33) % 256
        device.per_key_brightness = [(i * 5 + 40) % 256 for i in range(97)]
        saved_colors = [(l["r"], l["g"], l["b"]) for l in device.leds]
        saved_pkb = list(device.per_key_brightness)

        led = _FakeLedBackend()
        with (
            tempfile.TemporaryDirectory() as tmpdir,
            _build_controller(device, led) as ctrl,
        ):
            snap_file = pathlib.Path(tmpdir) / "my_layout.json"
            res_save = ctrl.keyboard_snapshot(action="save", path=str(snap_file))
            self.assertTrue(res_save["ok"])
            self.assertEqual(res_save["action"], "save")
            self.assertEqual(res_save["led_count"], 97)
            self.assertEqual(res_save["universal_brightness"], 185)
            self.assertTrue(res_save["has_per_key_brightness"])
            self.assertTrue(snap_file.is_file())

            # Overwrite keyboard completely with a different color & brightness
            ctrl.keyboard_paint(base_color="red", base_brightness=20)
            ctrl.set_brightness(keyboard=40)
            self.assertEqual(device.v, 40)
            self.assertNotEqual([(l["r"], l["g"], l["b"]) for l in device.leds], saved_colors)

            # Apply restores exact colors, per-key brightness, and universal brightness RAM-only
            res_apply = ctrl.keyboard_snapshot(action="apply", path=str(snap_file))
            self.assertTrue(res_apply["ok"])
            self.assertEqual(res_apply["action"], "apply")
            self.assertEqual(res_apply["brightness_mode"], "hardware_per_key")
            self.assertFalse(res_apply["save"])

            self.assertEqual([(l["r"], l["g"], l["b"]) for l in device.leds], saved_colors)
            self.assertEqual(device.per_key_brightness, saved_pkb)
            self.assertEqual(device.v, 185)
            device.assert_zero_eeprom_and_bootloader(self)

            # Also verify v0.3.2 software fallback apply stays RAM-only
            dev32 = _AuditingHidDevice(supports_ext=False)
            with _build_controller(dev32, led) as ctrl32:
                r32 = ctrl32.keyboard_snapshot(action="apply", path=str(snap_file))
                self.assertTrue(r32["ok"])
                self.assertEqual(r32["brightness_mode"], "software_rgb_scale")
                self.assertFalse(r32["save"])
                self.assertEqual(dev32.v, 185)
                dev32.assert_zero_eeprom_and_bootloader(self)

    def test_schema_exports_deep_copy_and_unknown_tool_error(self) -> None:
        mcp_tools = ai_tools.get_mcp_tools()
        openai_tools = ai_tools.get_openai_tools()

        self.assertEqual(len(mcp_tools), 7)
        self.assertEqual(len(openai_tools), 7)

        for spec in mcp_tools:
            self.assertIn("name", spec)
            self.assertIn("description", spec)
            self.assertIn("inputSchema", spec)
            self.assertEqual(spec["inputSchema"]["type"], "object")
            self.assertIn("properties", spec["inputSchema"])

        for spec in openai_tools:
            self.assertEqual(spec["type"], "function")
            fn = spec["function"]
            self.assertIn("name", fn)
            self.assertIn("description", fn)
            self.assertEqual(fn["parameters"]["type"], "object")

        # Deep-copy verification: mutating returned objects does not corrupt registry
        orig_name = ai_tools.TOOL_SPECS[0]["name"]
        orig_desc = ai_tools.TOOL_SPECS[0]["description"]
        mcp_tools[0]["name"] = "CORRUPTED"
        mcp_tools[0]["inputSchema"]["properties"]["injected"] = {"type": "string"}
        openai_tools[0]["function"]["description"] = "MUTATED"
        openai_tools[0]["function"]["parameters"]["properties"]["evil"] = {"type": "boolean"}

        fresh_mcp = ai_tools.get_mcp_tools()
        self.assertEqual(fresh_mcp[0]["name"], orig_name)
        self.assertEqual(fresh_mcp[0]["description"], orig_desc)
        self.assertNotIn("injected", fresh_mcp[0]["inputSchema"]["properties"])
        self.assertNotIn("evil", fresh_mcp[0]["inputSchema"]["properties"])

        # UnknownToolError & argument validation on call_tool
        device = _AuditingHidDevice(supports_ext=True)
        led = _FakeLedBackend()
        with _build_controller(device, led) as ctrl:
            with self.assertRaises(ai_tools.UnknownToolError):
                ctrl.call_tool("does_not_exist", {})
            with self.assertRaises(ValueError):
                ctrl.call_tool("deck_status", {"unexpected_param": True})
            with self.assertRaises(ValueError):
                ctrl.call_tool("matrix_display", {})  # missing required 'action'


# ---------------------------------------------------------------------------
# 3. MCPStdioServer (Full JSON-RPC 2.0 E2E Over In-Memory StringIO Streams)
# ---------------------------------------------------------------------------


class TestMCPStdioServer(unittest.TestCase):
    """Protocol compliance, error handling, stdout isolation, and EOF cleanup."""

    def _run_session(
        self,
        lines: list[str],
        controller: Any,
    ) -> tuple[list[dict[str, Any]], str, mcp_server.MCPStdioServer]:
        stdin = io.StringIO("\n".join(lines) + ("\n" if lines else ""))
        stdout = io.StringIO()
        stderr = io.StringIO()
        server = mcp_server.MCPStdioServer(
            controller=controller,
            stdin=stdin,
            stdout=stdout,
            stderr=stderr,
        )
        server.serve_forever()
        raw_out = stdout.getvalue()
        responses = [json.loads(line) for line in raw_out.splitlines() if line.strip()]
        return responses, stderr.getvalue(), server

    def test_initialize_version_negotiation_ping_and_notification(self) -> None:
        device = _AuditingHidDevice(supports_ext=True)
        led = _FakeLedBackend()

        # 2025-03-26, 2024-11-05, unknown -> 2024-11-05, omitted -> 2024-11-05
        cases = [
            ("2025-03-26", "2025-03-26"),
            ("2024-11-05", "2024-11-05"),
            ("1999-01-01", "2024-11-05"),
            (None, "2024-11-05"),
        ]
        for client_ver, expected_ver in cases:
            with self.subTest(client_version=client_ver):
                ctrl = _build_controller(device, led)
                init_params: dict[str, Any] = {}
                if client_ver is not None:
                    init_params["protocolVersion"] = client_ver
                msgs = [
                    json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": init_params}),
                    json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}),
                    json.dumps({"jsonrpc": "2.0", "id": 2, "method": "ping"}),
                ]
                responses, _, server = self._run_session(msgs, ctrl)

                # notifications/initialized MUST produce NO response -> exactly 2 lines!
                self.assertEqual(len(responses), 2)
                self.assertTrue(server.initialized)
                self.assertEqual(server.protocol_version, expected_ver)

                init_resp = responses[0]
                self.assertEqual(init_resp["jsonrpc"], "2.0")
                self.assertEqual(init_resp["id"], 1)
                self.assertEqual(init_resp["result"]["protocolVersion"], expected_ver)
                self.assertEqual(init_resp["result"]["capabilities"], {"tools": {}})
                self.assertEqual(
                    init_resp["result"]["serverInfo"],
                    {"name": mcp_server.SERVER_NAME, "version": mcp_server.SERVER_VERSION},
                )

                ping_resp = responses[1]
                self.assertEqual(ping_resp, {"jsonrpc": "2.0", "id": 2, "result": {}})

    def test_full_stdio_tools_list_and_tools_call_e2e(self) -> None:
        device = _AuditingHidDevice(supports_ext=True)
        led = _FakeLedBackend()
        ctrl = _build_controller(device, led)

        requests = [
            {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-03-26"}},
            {"jsonrpc": "2.0", "method": "notifications/initialized"},
            {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
            {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "deck_status"}},
            {
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": {
                    "name": "keyboard_paint",
                    "arguments": {"base_color": "night", "keys": {"SPACE": "cyan"}},
                },
            },
            {
                "jsonrpc": "2.0",
                "id": 5,
                "method": "tools/call",
                "params": {
                    "name": "matrix_display",
                    "arguments": {"action": "art", "art": "heart"},
                },
            },
            {
                "jsonrpc": "2.0",
                "id": 6,
                "method": "tools/call",
                "params": {
                    "name": "start_animation",
                    "arguments": {"sim": "gof", "target": "keyboard", "steps": 0, "delay_sec": 0.01},
                },
            },
            {
                "jsonrpc": "2.0",
                "id": 7,
                "method": "tools/call",
                "params": {"name": "stop_animation", "arguments": {"restore_keyboard": True}},
            },
        ]
        lines = [json.dumps(r) for r in requests]
        responses, _, _ = self._run_session(lines, ctrl)

        # 7 requests + 1 notification => 7 responses
        self.assertEqual([r["id"] for r in responses], [1, 2, 3, 4, 5, 6, 7])

        # tools/list returns all 7 tools with valid schema
        tools_list = responses[1]["result"]["tools"]
        self.assertEqual(len(tools_list), 7)
        for tool in tools_list:
            self.assertIsInstance(tool["name"], str)
            self.assertIsInstance(tool["description"], str)
            self.assertEqual(tool["inputSchema"]["type"], "object")

        # Validate every tools/call response envelope & payload
        for resp in responses[2:]:
            res = resp["result"]
            self.assertFalse(res["isError"])
            self.assertEqual(len(res["content"]), 1)
            self.assertEqual(res["content"][0]["type"], "text")
            payload = json.loads(res["content"][0]["text"])
            self.assertIsInstance(payload, dict)

        status_payload = json.loads(responses[2]["result"]["content"][0]["text"])
        self.assertTrue(status_payload["keyboard"]["connected"])
        self.assertTrue(status_payload["led_matrix"]["connected"])

        paint_payload = json.loads(responses[3]["result"]["content"][0]["text"])
        self.assertTrue(paint_payload["ok"])
        self.assertFalse(paint_payload["save"])

        art_payload = json.loads(responses[4]["result"]["content"][0]["text"])
        self.assertTrue(art_payload["ok"])
        self.assertEqual(art_payload["preset"], "heart")

        start_payload = json.loads(responses[5]["result"]["content"][0]["text"])
        self.assertTrue(start_payload["ok"])
        self.assertTrue(start_payload["running"])

        stop_payload = json.loads(responses[6]["result"]["content"][0]["text"])
        self.assertTrue(stop_payload["ok"])
        self.assertTrue(stop_payload["stopped"])
        self.assertTrue(stop_payload["keyboard_restored"])

        device.assert_zero_eeprom_and_bootloader(self)

    def test_jsonrpc_error_codes_and_mcp_tool_runtime_error(self) -> None:
        device = _AuditingHidDevice(supports_ext=True)
        led = _FakeLedBackend()
        ctrl = _build_controller(device, led)

        raw_lines = [
            "{this is invalid json",  # -32700 parse error
            json.dumps([1, 2, 3]),  # -32600 invalid request (non-object)
            json.dumps({"jsonrpc": "1.0", "id": "r1", "method": "ping"}),  # -32600 wrong version
            json.dumps({"jsonrpc": "2.0", "id": "r2"}),  # -32600 missing method
            json.dumps({"jsonrpc": "2.0", "id": True, "method": "ping"}),  # -32600 bool id
            json.dumps({"jsonrpc": "2.0", "id": "r3", "method": "unknown/method"}),  # -32601
            json.dumps({"jsonrpc": "2.0", "id": "r4", "method": "ping", "params": [1]}),  # -32602
            json.dumps({"jsonrpc": "2.0", "id": "r5", "method": "tools/call", "params": {}}),  # -32602 missing name
            json.dumps(
                {"jsonrpc": "2.0", "id": "r6", "method": "tools/call", "params": {"name": "deck_status", "arguments": "bad"}}
            ),  # -32602 non-dict arguments
            json.dumps(
                {"jsonrpc": "2.0", "id": "r7", "method": "tools/call", "params": {"name": "flash_keyboard", "arguments": {}}}
            ),  # -32602 unknown tool
            json.dumps(
                {
                    "jsonrpc": "2.0",
                    "id": "r8",
                    "method": "tools/call",
                    "params": {"name": "matrix_display", "arguments": {"action": "bar"}},
                }
            ),  # tool runtime ValueError -> MCP isError: True
        ]

        responses, _, _ = self._run_session(raw_lines, ctrl)
        self.assertEqual(len(responses), 11)

        self.assertEqual(responses[0]["error"]["code"], mcp_server.ERR_PARSE_ERROR)
        self.assertEqual(responses[1]["error"]["code"], mcp_server.ERR_INVALID_REQUEST)
        self.assertEqual(responses[2]["error"]["code"], mcp_server.ERR_INVALID_REQUEST)
        self.assertEqual(responses[3]["error"]["code"], mcp_server.ERR_INVALID_REQUEST)
        self.assertEqual(responses[4]["error"]["code"], mcp_server.ERR_INVALID_REQUEST)
        self.assertEqual(responses[5]["error"]["code"], mcp_server.ERR_METHOD_NOT_FOUND)
        self.assertEqual(responses[6]["error"]["code"], mcp_server.ERR_INVALID_PARAMS)
        self.assertEqual(responses[7]["error"]["code"], mcp_server.ERR_INVALID_PARAMS)
        self.assertEqual(responses[8]["error"]["code"], mcp_server.ERR_INVALID_PARAMS)
        self.assertEqual(responses[9]["error"]["code"], mcp_server.ERR_INVALID_PARAMS)

        # Tool runtime error returns valid JSON-RPC result with MCP isError=True
        tool_err = responses[10]
        self.assertIn("result", tool_err)
        self.assertTrue(tool_err["result"]["isError"])
        err_body = json.loads(tool_err["result"]["content"][0]["text"])
        self.assertIn("error", err_body)
        self.assertIn("percent", err_body["error"])

    def test_stdout_isolation_routes_print_and_led_log_to_stderr(self) -> None:
        class _NoisyController:
            def __init__(self) -> None:
                self.closed = False

            def call_tool(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
                print("NOISE_FROM_PRINT")
                led_commands.log("NOISE_FROM_LED_LOG")
                return {"ok": True, "echo": name}

            def close(self) -> None:
                self.closed = True

        noisy_ctrl = _NoisyController()
        req = json.dumps(
            {
                "jsonrpc": "2.0",
                "id": 99,
                "method": "tools/call",
                "params": {"name": "deck_status", "arguments": {}},
            }
        )

        # Test both custom stream and sys.stdout binding
        prev_verbose = led_commands.log.verbose
        led_commands.log.verbose = True
        try:
            # Case A: custom StringIO stdout
            stdin_a = io.StringIO(req + "\n")
            stdout_a = io.StringIO()
            stderr_a = io.StringIO()
            srv_a = mcp_server.MCPStdioServer(
                controller=noisy_ctrl,  # type: ignore[arg-type]
                stdin=stdin_a,
                stdout=stdout_a,
                stderr=stderr_a,
            )
            srv_a.serve_forever()

            out_a = stdout_a.getvalue()
            self.assertNotIn("NOISE", out_a)
            lines_a = [ln for ln in out_a.splitlines() if ln.strip()]
            self.assertEqual(len(lines_a), 1)
            parsed_a = json.loads(lines_a[0])
            self.assertEqual(parsed_a["id"], 99)
            self.assertFalse(parsed_a["result"]["isError"])
            self.assertIn("NOISE_FROM_PRINT", stderr_a.getvalue())
            self.assertIn("NOISE_FROM_LED_LOG", stderr_a.getvalue())

            # Case B: server bound directly to sys.stdout redirects sys.stdout -> stderr during serve
            stdin_b = io.StringIO(req + "\n")
            fake_sys_stdout = io.StringIO()
            stderr_b = io.StringIO()
            with mock.patch.object(sys, "stdout", fake_sys_stdout):
                srv_b = mcp_server.MCPStdioServer(
                    controller=noisy_ctrl,  # type: ignore[arg-type]
                    stdin=stdin_b,
                    stdout=fake_sys_stdout,
                    stderr=stderr_b,
                )
                srv_b.serve_forever()
                # sys.stdout restored cleanly on exit
                self.assertIs(sys.stdout, fake_sys_stdout)

            out_b = fake_sys_stdout.getvalue()
            self.assertNotIn("NOISE", out_b)
            parsed_b = json.loads(out_b.strip())
            self.assertEqual(parsed_b["id"], 99)
            self.assertIn("NOISE_FROM_PRINT", stderr_b.getvalue())
            self.assertIn("NOISE_FROM_LED_LOG", stderr_b.getvalue())
        finally:
            led_commands.log.verbose = prev_verbose

    def test_eof_shutdown_closes_controller_stops_animation_and_restores_keyboard(self) -> None:
        device = _AuditingHidDevice(supports_ext=True)
        device.mode = khid.MODE_DIRECT
        device.speed = 64
        device.h, device.s, device.v = 19, 240, 175
        device.per_key_brightness = [(i * 2 + 60) % 256 for i in range(97)]
        original_state = device.snapshot_state()

        led = _FakeLedBackend()
        ctrl = _build_controller(device, led)

        # Start continuous background animation and then hit EOF WITHOUT calling stop_animation!
        requests = [
            {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-03-26"}},
            {
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {
                    "name": "start_animation",
                    "arguments": {
                        "sim": "gof",
                        "target": "keyboard",
                        "bg_color": "white",
                        "palette": "rainbow",
                        "steps": 0,
                        "delay_sec": 0.005,
                    },
                },
            },
        ]
        lines = [json.dumps(r) for r in requests]

        with mock.patch.object(ctrl, "close", wraps=ctrl.close) as spy_close:
            responses, _, _ = self._run_session(lines, ctrl)

        self.assertEqual(len(responses), 2)
        start_payload = json.loads(responses[1]["result"]["content"][0]["text"])
        self.assertTrue(start_payload["ok"])
        self.assertTrue(start_payload["running"])

        # EOF shutdown MUST have invoked controller.close(), joined worker, and restored keyboard!
        spy_close.assert_called_once()
        self.assertIsNone(ctrl._active_job)
        self.assertEqual(device.snapshot_state(), original_state)
        device.assert_zero_eeprom_and_bootloader(self)


if __name__ == "__main__":
    unittest.main()
