"""Repository-wide and architectural anti-brick hardware safety invariant tests."""

from __future__ import annotations

import contextlib
import io
import json
import os
import pathlib
import tempfile
import unittest
from typing import Any
from unittest import mock

import cli
from framework_led_matrix.apps import background_runner, runtime
from framework_led_matrix.core import keyboard_flasher as kf
from framework_led_matrix.core import keyboard_hid as khid
from framework_led_matrix.core import led_commands
from framework_led_matrix.core.surfaces import (
    DECK_HEIGHT,
    DECK_WIDTH,
    KEYBOARD_GRID_COLS,
    KEYBOARD_GRID_ROWS,
    KeyboardSurface,
    UnifiedDeckSurface,
)
from framework_led_matrix.simulations.engine import (
    BMLTrafficSim,
    BriansBrainSim,
    Elementary1DSim,
    FrameStyle,
    GenerationsSim,
    HPPLatticeGasSim,
    InnerTotalisticSim,
    OuterTotalisticSim,
)

try:
    import tomllib
except ImportError:  # pragma: no cover - Python 3.10 fallback
    tomllib = None  # type: ignore[assignment]

try:
    from tests.test_keyboard_flasher import build_synthetic_uf2
    from tests.test_keyboard_hid import FakeHidTransport
except ImportError:
    from test_keyboard_flasher import build_synthetic_uf2  # type: ignore[no-redef]
    from test_keyboard_hid import FakeHidTransport  # type: ignore[no-redef]

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent


class _SafetySpyTransport(FakeHidTransport):
    """FakeHidTransport wrapper that continuously audits every packet for EEPROM/bootloader safety."""

    def __init__(self, *, supports_ext: bool = True) -> None:
        super().__init__(led_count=97, supports_ext=supports_ext)
        self.mode_packets: list[bytes] = []
        self.universal_brightness_packets: list[bytes] = []
        self.bootloader_packets: list[bytes] = []

    def write(self, packet: bytes) -> int:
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

    def assert_zero_eeprom_writes_and_zero_bootloader(self, tc: unittest.TestCase) -> None:
        tc.assertEqual(self.eeprom_saves, [], "Unexpected EEPROM write (save=1) detected!")
        for pkt in self.mode_packets:
            tc.assertEqual(
                pkt[7],
                0,
                f"CMD_SET_MODE (0x07) packet wrote save={pkt[7]} != 0: {pkt[:8].hex()}",
            )
        for pkt in self.universal_brightness_packets:
            tc.assertEqual(
                pkt[3],
                0,
                f"CMD_EXT_SET_UNIVERSAL_BRIGHTNESS (0xF0) packet wrote save={pkt[3]} != 0: {pkt[:4].hex()}",
            )
        tc.assertEqual(
            self.bootloader_packets,
            [],
            "Unexpected CMD_EXT_BOOTLOADER_JUMP (0xFE) packet sent!",
        )
        tc.assertFalse(self.bootloader_jumped)


class TestRepositoryPackagingAndDocsSafety(unittest.TestCase):
    """Invariants 1, 2, 6, 7: zero UF2 blobs, packaging exclusions, PID table, FIRMWARE.md."""

    def test_zero_uf2_binaries_anywhere_in_repository(self) -> None:
        skip_dirs = {".git", "venv", ".venv", "__pycache__"}
        offending: list[str] = []

        for dirpath, dirnames, filenames in os.walk(REPO_ROOT):
            dirnames[:] = [d for d in dirnames if d not in skip_dirs]
            for filename in filenames:
                if filename.lower().endswith(".uf2"):
                    offending.append(os.path.join(dirpath, filename))

        self.assertEqual(
            offending,
            [],
            f"Repository MUST contain ZERO .uf2 binaries (BYO-UF2 policy), found: {offending}",
        )

    def test_gitignore_and_pyproject_enforce_uf2_exclusion_and_single_script(self) -> None:
        gitignore_path = REPO_ROOT / ".gitignore"
        self.assertTrue(gitignore_path.is_file(), ".gitignore must exist")
        gitignore_lines = [
            line.strip()
            for line in gitignore_path.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.strip().startswith("#")
        ]
        self.assertIn("*.uf2", gitignore_lines)
        self.assertIn("*.UF2", gitignore_lines)

        pyproject_path = REPO_ROOT / "pyproject.toml"
        self.assertTrue(pyproject_path.is_file(), "pyproject.toml must exist")
        raw_toml = pyproject_path.read_text(encoding="utf-8")

        if tomllib is not None:
            parsed = tomllib.loads(raw_toml)
            scripts = parsed["project"]["scripts"]
            self.assertEqual(
                scripts,
                {"frameworkled": "cli:main"},
                f"[project.scripts] must expose ONLY 'frameworkled', got {scripts!r}",
            )
            excl = parsed["tool"]["setuptools"]["exclude-package-data"]
            self.assertIn("*", excl)
            self.assertIn("*.uf2", excl["*"])
        else:  # pragma: no cover - Python 3.10 fallback
            self.assertIn("[tool.setuptools.exclude-package-data]", raw_toml)
            self.assertIn("*.uf2", raw_toml)
            self.assertIn('frameworkled = "cli:main"', raw_toml)

    def test_verified_primary_source_usb_vid_pid_mapping_invariants(self) -> None:
        # Vendor ID & supported module PIDs match across all hardware modules
        self.assertEqual(khid.FRAMEWORK_VID, 0x32AC)
        self.assertEqual(led_commands.FRAMEWORK_VID, 0x32AC)
        self.assertEqual(kf.FRAMEWORK_VID, 0x32AC)

        self.assertEqual(khid.ANSI_KEYBOARD_PID, 0x0012)
        self.assertEqual(kf.ANSI_KEYBOARD_PID, 0x0012)

        self.assertEqual(led_commands.LED_MATRIX_PID, 0x0020)
        self.assertEqual(kf.LED_MATRIX_PID, 0x0020)

        # Primary-source unsupported keyboard/input module PIDs
        unsupported = khid.UNSUPPORTED_KEYBOARD_PIDS
        self.assertEqual(set(unsupported.keys()), {0x0013, 0x0014, 0x0018, 0x0019})
        self.assertIn("Macropad", unsupported[0x0013])
        self.assertIn("Numpad", unsupported[0x0014])
        self.assertIn("ISO", unsupported[0x0018])
        self.assertIn("JIS", unsupported[0x0019])

        # Supported PIDs must never appear in unsupported table
        self.assertNotIn(0x0012, unsupported)
        self.assertNotIn(0x0020, unsupported)

    def test_docs_firmware_md_exists_and_documents_critical_safety_policies(self) -> None:
        fw_doc = REPO_ROOT / "docs" / "FIRMWARE.md"
        self.assertTrue(fw_doc.is_file(), "docs/FIRMWARE.md must exist")
        content = fw_doc.read_text(encoding="utf-8")
        self.assertIn("32ac:0012", content.lower())
        self.assertIn("04.02", content)
        self.assertIn("Left Alt + Right Alt", content)
        self.assertIn("BYO-UF2", content)
        self.assertIn("Bring-Your-Own-UF2", content)
        self.assertIn("0x02", content)


class TestLedMatrixBootloaderForbidden(unittest.TestCase):
    """Invariant 3: LED Matrix bootloader command 0x02 is completely uncallable."""

    def setUp(self) -> None:
        self._orig_verbose = led_commands.log.verbose
        led_commands.log.verbose = False
        led_commands.clear_module_cache()

    def tearDown(self) -> None:
        led_commands.clear_module_cache()
        led_commands.log.verbose = self._orig_verbose

    def test_led_matrix_bootloader_0x02_is_forbidden_and_uncallable(self) -> None:
        self.assertNotIn("bootloader", led_commands.COMMANDS)
        self.assertIn(0x02, led_commands.FORBIDDEN_COMMANDS)
        self.assertNotIn(0x02, led_commands.COMMANDS.values())

        with (
            mock.patch.object(led_commands, "get_module_paths") as m_paths,
            mock.patch.object(led_commands.serial, "Serial") as m_serial,
        ):
            for which in ("left", "right", "both"):
                for params in (None, [], [0]):
                    with self.assertRaises(ValueError):
                        led_commands.send_command(0x02, params, which=which)
            m_paths.assert_not_called()
            m_serial.assert_not_called()


class TestZeroEepromWritesAndBootloaderIsolation(unittest.TestCase):
    """Invariants 4 & 5: zero save=1 writes and zero 0xFE calls across all animations/surfaces/CLI."""

    def setUp(self) -> None:
        self._orig_verbose = led_commands.log.verbose
        led_commands.log.verbose = False

    def tearDown(self) -> None:
        led_commands.log.verbose = self._orig_verbose

    def test_zero_eeprom_writes_across_surfaces_simulations_demo_and_background(self) -> None:
        style = FrameStyle(
            palette="rainbow",
            bg_color=(255, 255, 255),
            bg_brightness=55,
            fg_brightness=255,
            trail_decay=0.65,
        )

        # 1. KeyboardSurface across all bg_sources (solid, current, file)
        with tempfile.TemporaryDirectory() as tmpdir:
            snap_path = pathlib.Path(tmpdir) / "base.json"
            t_snap = _SafetySpyTransport(supports_ext=True)
            with khid.FW16Keyboard(transport=t_snap) as kb_snap:
                khid.save_snapshot(kb_snap, snap_path)
            t_snap.assert_zero_eeprom_writes_and_zero_bootloader(self)

            for bg_source in ("solid", "current", "file"):
                with self.subTest(surface="KeyboardSurface", bg_source=bg_source):
                    transport = _SafetySpyTransport(supports_ext=True)
                    with khid.FW16Keyboard(transport=transport) as kb:
                        surf = KeyboardSurface(
                            kb=kb,
                            bg_source=bg_source,
                            bg_file=snap_path if bg_source == "file" else None,
                            bg_color=(255, 255, 255),
                            bg_brightness=55,
                            fg_brightness=255,
                        )
                        sim = OuterTotalisticSim(KEYBOARD_GRID_ROWS, KEYBOARD_GRID_COLS)
                        with surf:
                            for _ in range(3):
                                surf.render(sim.render(style=style))
                                sim.step()
                            surf.clear()
                    self.assertGreater(len(transport.mode_packets), 0)
                    self.assertGreater(len(transport.universal_brightness_packets), 0)
                    transport.assert_zero_eeprom_writes_and_zero_bootloader(self)

        # 2. UnifiedDeckSurface lifecycle + rendering
        deck_transport = _SafetySpyTransport(supports_ext=True)
        with (
            mock.patch.object(led_commands, "send_command"),
            mock.patch.object(led_commands, "close_modules"),
            khid.FW16Keyboard(transport=deck_transport) as kb_deck,
        ):
            deck = UnifiedDeckSurface(kb=kb_deck)
            sim_deck = OuterTotalisticSim(DECK_HEIGHT, DECK_WIDTH)
            with deck:
                for _ in range(3):
                    deck.render(sim_deck.render(style=style))
                    sim_deck.step()
                deck.clear()
        self.assertGreater(len(deck_transport.mode_packets), 0)
        self.assertGreater(len(deck_transport.universal_brightness_packets), 0)
        deck_transport.assert_zero_eeprom_writes_and_zero_bootloader(self)

        # 3. run_simulation_loop with ALL simulation families
        sims = [
            ("GoF", OuterTotalisticSim(KEYBOARD_GRID_ROWS, KEYBOARD_GRID_COLS)),
            ("Inner", InnerTotalisticSim(KEYBOARD_GRID_ROWS, KEYBOARD_GRID_COLS, rule_number=777)),
            ("BriansBrain", BriansBrainSim(KEYBOARD_GRID_ROWS, KEYBOARD_GRID_COLS)),
            ("Generations", GenerationsSim(KEYBOARD_GRID_ROWS, KEYBOARD_GRID_COLS)),
            ("Elementary1D", Elementary1DSim(KEYBOARD_GRID_ROWS, KEYBOARD_GRID_COLS, rule_number=30)),
            ("BML", BMLTrafficSim(KEYBOARD_GRID_ROWS, KEYBOARD_GRID_COLS)),
            ("HPP", HPPLatticeGasSim(KEYBOARD_GRID_ROWS, KEYBOARD_GRID_COLS)),
        ]
        for label, sim in sims:
            with self.subTest(simulation=label):
                t_sim = _SafetySpyTransport(supports_ext=True)
                with khid.FW16Keyboard(transport=t_sim) as kb_sim:
                    surf = KeyboardSurface(kb=kb_sim)
                    runtime.run_simulation_loop(
                        sim, surf, timesteps=4, delay_sec=0.0, style=style, manage_surface=True
                    )
                self.assertGreater(len(t_sim.mode_packets), 0)
                t_sim.assert_zero_eeprom_writes_and_zero_bootloader(self)

        # 4. kb demo on both v0.3.3 (sends 0xF0 universal pulse!) and v0.3.2
        for supports_ext in (True, False):
            with self.subTest(kb_demo_supports_ext=supports_ext):
                t_demo = _SafetySpyTransport(supports_ext=supports_ext)
                times = iter([0.0, 0.0, 0.04, 0.08, 1.0])
                with (
                    mock.patch.object(
                        cli, "FW16Keyboard", side_effect=lambda *a, **kw: khid.FW16Keyboard(transport=t_demo)
                    ),
                    mock.patch.object(cli.time, "monotonic", side_effect=lambda: next(times, 2.0)),
                    mock.patch.object(cli.time, "sleep"),
                ):
                    cli._run_kb_demo(duration=0.15)
                self.assertGreater(len(t_demo.mode_packets), 0)
                if supports_ext:
                    # Demo pulses 0xF0 every frame + restore_state sends 0xF0; ALL must have save==0
                    self.assertGreaterEqual(len(t_demo.universal_brightness_packets), 3)
                t_demo.assert_zero_eeprom_writes_and_zero_bootloader(self)

        # 5. background_runner on both keyboard and deck targets
        real_run_loop = runtime.run_simulation_loop

        def capped_loop(sim: Any, surface: Any, **kwargs: Any) -> dict[str, Any]:
            kwargs["timesteps"] = 2
            kwargs["delay_sec"] = 0.0
            return real_run_loop(sim, surface, **kwargs)

        real_kb_cls = khid.FW16Keyboard
        for target in ("keyboard", "deck"):
            with self.subTest(background_target=target):
                t_bg = _SafetySpyTransport(supports_ext=True)
                with (
                    mock.patch.object(runtime, "run_simulation_loop", side_effect=capped_loop),
                    mock.patch.object(
                        khid, "FW16Keyboard", side_effect=lambda *a, **kw: real_kb_cls(transport=t_bg)
                    ),
                    mock.patch.object(led_commands, "send_command"),
                    mock.patch.object(led_commands, "close_modules"),
                ):
                    ran = background_runner.run_background_mode(
                        target=target, max_scenes=3, pause_sec=0.0
                    )
                self.assertEqual(ran, 3)
                self.assertGreater(len(t_bg.mode_packets), 0)
                self.assertGreater(len(t_bg.universal_brightness_packets), 0)
                t_bg.assert_zero_eeprom_writes_and_zero_bootloader(self)

    def test_keyboard_bootloader_0xfe_requires_explicit_confirm_and_unreachable_from_ordinary_cli(
        self,
    ) -> None:
        # 1. FW16Keyboard.jump_bootloader strictly enforces confirm_magic is True
        t_guard = _SafetySpyTransport(supports_ext=True)
        with khid.FW16Keyboard(transport=t_guard) as kb:
            t_guard.written_packets.clear()
            for invalid in (False, 0, 1, "yes", "true", None):
                with self.assertRaises(ValueError):
                    kb.jump_bootloader(confirm_magic=invalid)  # type: ignore[arg-type]
            with self.assertRaises(ValueError):
                kb.jump_bootloader()
            self.assertEqual(t_guard.written_packets, [])
            self.assertFalse(t_guard.bootloader_jumped)

        # 2. CLI `kb bootloader` without --confirm exits with code 2 and sends ZERO bytes
        with mock.patch.object(cli, "FW16Keyboard") as m_kb_cls:
            err = io.StringIO()
            with contextlib.redirect_stderr(err):
                with self.assertRaises(SystemExit) as ctx:
                    cli.main(["kb", "bootloader"])
            self.assertEqual(ctx.exception.code, 2)
            m_kb_cls.assert_not_called()

        # 3. Ordinary kb CLI commands (without --save) never send 0xFE or save=1
        t_cli = _SafetySpyTransport(supports_ext=True)

        def make_kb(*args: Any, **kwargs: Any) -> khid.FW16Keyboard:
            t_cli.closed = False
            return khid.FW16Keyboard(transport=t_cli)

        with (
            tempfile.TemporaryDirectory() as tmpdir,
            mock.patch.object(cli, "FW16Keyboard", side_effect=make_kb),
        ):
            snap_file = pathlib.Path(tmpdir) / "snap.json"
            ordinary_cmds = [
                ["kb", "info", "--json"],
                ["kb", "leds", "--json"],
                ["kb", "mode", "static", "--speed", "128", "--json"],
                ["kb", "brightness", "160", "--json"],
                ["kb", "key-brightness", "all", "100", "--json"],
                ["kb", "set-key", "0", "white", "--brightness", "255", "--json"],
                ["kb", "set-keys", '{"1": "cyan"}', "--json"],
                ["kb", "fill", "warm", "--brightness", "80", "--restore", "--json"],
                ["kb", "snapshot", str(snap_file), "--json"],
                ["kb", "clear", "--json"],
                ["kb", "apply", str(snap_file), "--json"],
            ]
            for argv in ordinary_cmds:
                out_buf = io.StringIO()
                err_buf = io.StringIO()
                with contextlib.redirect_stdout(out_buf), contextlib.redirect_stderr(err_buf):
                    cli.main(argv)
                # Every --json command yields valid JSON
                json.loads(out_buf.getvalue())

            # Also check kb flash --dry-run cannot send 0xFE
            uf2_path = pathlib.Path(tmpdir) / "valid.uf2"
            uf2_path.write_bytes(build_synthetic_uf2(num_blocks=2))
            fake_report = kf.PreflightReport(
                ansi_keyboard_present=True,
                ansi_usb_path="/dev/bus/usb/001/002",
                reset_iface_num=3,
                unsupported_modules=[],
                rp2_usb_devices=[],
                rp2_block_devices=[],
                available_bootloader_paths=["hid_0xfe"],
                warnings=[],
                errors=[],
            )
            with mock.patch.object(kf, "run_preflight_checks", return_value=fake_report):
                out_buf = io.StringIO()
                with contextlib.redirect_stdout(out_buf):
                    cli.main(["kb", "flash", str(uf2_path), "--dry-run", "--json"])
                self.assertTrue(json.loads(out_buf.getvalue())["dry_run"])

        self.assertGreater(len(t_cli.mode_packets), 0)
        self.assertGreater(len(t_cli.universal_brightness_packets), 0)
        t_cli.assert_zero_eeprom_writes_and_zero_bootloader(self)


if __name__ == "__main__":
    unittest.main()
