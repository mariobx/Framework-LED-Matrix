"""Hardware-mocked integration tests for DisplaySurfaces, runtime, background_runner, and cli."""

from __future__ import annotations

import contextlib
import io
import json
import pathlib
import tempfile
import unittest
from typing import Any
from unittest import mock

import numpy as np

import cli
from framework_led_matrix.apps import background_runner, runtime
from framework_led_matrix.core import keyboard_flasher as kf
from framework_led_matrix.core import keyboard_hid as khid
from framework_led_matrix.core import led_commands, surfaces
from framework_led_matrix.core.surfaces import (
    DECK_HEIGHT,
    DECK_WIDTH,
    KEYBOARD_GRID_COLS,
    KEYBOARD_GRID_ROWS,
    DisplaySurface,
    KeyboardSurface,
    LedMatrixSurface,
    UnifiedDeckSurface,
    _compute_led_to_cell,
    _compute_led_to_deck_region,
    create_surface,
)
from framework_led_matrix.simulations.engine import (
    FrameStyle,
    OuterTotalisticSim,
    RenderedFrame,
)

try:
    from tests.test_keyboard_flasher import build_synthetic_uf2
    from tests.test_keyboard_hid import FakeHidTransport
except ImportError:
    from test_keyboard_flasher import build_synthetic_uf2  # type: ignore[no-redef]
    from test_keyboard_hid import FakeHidTransport  # type: ignore[no-redef]


def _make_grid_aligned_transport(
    *,
    led_count: int = 97,
    supports_ext: bool = True,
) -> FakeHidTransport:
    """Create a FakeHidTransport whose first 96 LEDs map 1:1 onto the 6x16 logical grid."""
    transport = FakeHidTransport(led_count=led_count, supports_ext=supports_ext)
    for i in range(led_count):
        row = min(KEYBOARD_GRID_ROWS - 1, i // KEYBOARD_GRID_COLS)
        col = i % KEYBOARD_GRID_COLS
        transport.leds[i]["x"] = col * 14  # 0..210 => exact c in 0..15
        transport.leds[i]["y"] = row * 12  # 0..60  => exact r in 0..5
    return transport


def _make_sample_frame(height: int, width: int) -> RenderedFrame:
    mono = np.zeros((height, width), dtype=np.uint8)
    grey = np.zeros((height, width), dtype=np.uint8)
    activity = np.zeros((height, width), dtype=np.float32)
    fg_rgb = np.zeros((height, width, 3), dtype=np.uint8)
    rgb = np.zeros((height, width, 3), dtype=np.uint8)
    brightness = np.full((height, width), 55, dtype=np.uint8)

    mono[0, 0] = 1
    mono[height - 1, width - 1] = 1
    grey[0, 0] = 255
    grey[height - 1, width - 1] = 128
    activity[0, 0] = 1.0
    activity[height - 1, width - 1] = 0.5
    fg_rgb[0, 0] = (255, 0, 128)
    fg_rgb[height - 1, width - 1] = (0, 220, 255)
    rgb[0, 0] = (255, 0, 128)
    brightness[0, 0] = 255
    return RenderedFrame(
        rgb=rgb,
        brightness=brightness,
        mono=mono,
        grey=grey,
        activity=activity,
        fg_rgb=fg_rgb,
    )


def _create_fake_usb_env(root: pathlib.Path) -> tuple[str, str, str]:
    """Create minimal fake sysfs directories showing a clean ANSI 32ac:0012 keyboard."""
    usb_root = root / "usb"
    hidraw_root = root / "hidraw"
    by_label = root / "disk" / "by-label"
    for directory in (usb_root, hidraw_root, by_label):
        directory.mkdir(parents=True, exist_ok=True)

    dev_dir = usb_root / "1-4.2"
    dev_dir.mkdir(parents=True, exist_ok=True)
    (dev_dir / "idVendor").write_text("32ac\n", encoding="utf-8")
    (dev_dir / "idProduct").write_text("0012\n", encoding="utf-8")
    (dev_dir / "busnum").write_text("1\n", encoding="utf-8")
    (dev_dir / "devnum").write_text("7\n", encoding="utf-8")
    (dev_dir / "product").write_text("Laptop 16 Keyboard Module - ANSI\n", encoding="utf-8")
    (dev_dir / "manufacturer").write_text("Framework\n", encoding="utf-8")
    (dev_dir / "bcdDevice").write_text("0033\n", encoding="utf-8")

    rst_iface = dev_dir / "1-4.2:1.3"
    rst_iface.mkdir(exist_ok=True)
    (rst_iface / "bInterfaceClass").write_text("ff\n", encoding="utf-8")
    (rst_iface / "bInterfaceSubClass").write_text("00\n", encoding="utf-8")
    (rst_iface / "bInterfaceProtocol").write_text("01\n", encoding="utf-8")
    (rst_iface / "bInterfaceNumber").write_text("03\n", encoding="utf-8")

    hid_dev = hidraw_root / "hidraw0" / "device"
    hid_dev.mkdir(parents=True, exist_ok=True)
    (hid_dev / "uevent").write_text(
        "DRIVER=hid-generic\nHID_ID=0003:000032AC:00000012\n",
        encoding="utf-8",
    )
    return str(usb_root), str(hidraw_root), str(by_label)


class TestLedMatrixSurface(unittest.TestCase):
    """Integration tests for LedMatrixSurface isolation, rendering modes, and lifecycle."""

    def setUp(self) -> None:
        self._orig_verbose = led_commands.log.verbose
        led_commands.log.verbose = False

    def tearDown(self) -> None:
        led_commands.log.verbose = self._orig_verbose

    def test_left_right_both_isolation_and_never_touches_keyboard(self) -> None:
        frame = _make_sample_frame(led_commands.HEIGHT, led_commands.WIDTH)

        for which in ("left", "right", "both"):
            with self.subTest(which=which):
                with (
                    mock.patch.object(led_commands, "send_command") as m_send,
                    mock.patch.object(led_commands, "stop_animation") as m_stop,
                    mock.patch.object(led_commands, "draw_matrix_on_board") as m_draw_bw,
                    mock.patch.object(led_commands, "draw_greyscale_on_board") as m_draw_grey,
                    mock.patch.object(led_commands, "close_modules") as m_close,
                    mock.patch.object(khid, "FW16Keyboard") as m_kb,
                ):
                    surf = LedMatrixSurface(which=which, greyscale=False)
                    with surf:
                        self.assertTrue(surf.is_open)
                        self.assertEqual((surf.height, surf.width), (34, 9))
                        self.assertFalse(surf.supports_rgb)
                        surf.render(frame)
                        surf.clear()

                    self.assertFalse(surf.is_open)
                    m_kb.assert_not_called()
                    m_draw_grey.assert_not_called()
                    m_close.assert_called_once()

                    # Every draw_matrix_on_board call strictly targets requested `which`
                    self.assertEqual(m_draw_bw.call_count, 3)  # render + clear + close.clear
                    for call in m_draw_bw.call_args_list:
                        self.assertEqual(call.kwargs.get("which"), which)

                    if which == "both":
                        # open + close both use stop_animation()
                        self.assertEqual(m_stop.call_count, 2)
                        m_send.assert_not_called()
                    else:
                        # left/right strictly use send_command(..., which=which), never stop_animation()
                        m_stop.assert_not_called()
                        self.assertEqual(m_send.call_count, 2)
                        for call in m_send.call_args_list:
                            self.assertEqual(call.args[0], led_commands.COMMANDS["animate"])
                            self.assertEqual(call.args[1], [0])
                            self.assertEqual(call.kwargs.get("which"), which)

    def test_binary_vs_greyscale_render_and_auto_fitting(self) -> None:
        frame = _make_sample_frame(led_commands.HEIGHT, led_commands.WIDTH)
        small_frame = _make_sample_frame(6, 16)
        small_frame.mono[5, 14] = 1  # (33*6//34, 8*16//9) == (5, 14)

        with (
            mock.patch.object(led_commands, "send_command") as m_send,
            mock.patch.object(led_commands, "stop_animation"),
            mock.patch.object(led_commands, "draw_matrix_on_board") as m_draw_bw,
            mock.patch.object(led_commands, "draw_greyscale_on_board") as m_draw_grey,
            mock.patch.object(led_commands, "close_modules"),
        ):
            with LedMatrixSurface(which="left", greyscale=False) as bw_surf:
                bw_surf.render(frame)
                bw_surf.render(small_frame)

            # 2 renders + 1 close clear
            self.assertEqual(m_draw_bw.call_count, 3)
            m_draw_grey.assert_not_called()
            first_grid = m_draw_bw.call_args_list[0].args[0]
            self.assertEqual(len(first_grid), 34)
            self.assertEqual(len(first_grid[0]), 9)
            self.assertEqual(first_grid[0][0], 1)
            self.assertEqual(first_grid[33][8], 1)

            fitted_grid = m_draw_bw.call_args_list[1].args[0]
            self.assertEqual((len(fitted_grid), len(fitted_grid[0])), (34, 9))
            self.assertEqual(fitted_grid[0][0], 1)
            self.assertEqual(fitted_grid[33][8], 1)

            m_draw_bw.reset_mock()
            with LedMatrixSurface(which="right", greyscale=True) as grey_surf:
                grey_surf.render(frame)

            m_draw_grey.assert_called_once()
            grey_grid = m_draw_grey.call_args.args[0]
            self.assertEqual(m_draw_grey.call_args.kwargs.get("which"), "right")
            self.assertEqual(grey_grid[0][0], 255)
            self.assertEqual(grey_grid[33][8], 128)
            # close() still clears via draw_matrix_on_board
            m_draw_bw.assert_called_once()
            # open+close on left & right used send_command(animate, [0], which=...)
            self.assertEqual(m_send.call_count, 4)

    def test_double_open_double_close_idempotence_and_invalid_which(self) -> None:
        with self.assertRaises(ValueError):
            LedMatrixSurface(which="center")
        with self.assertRaises(ValueError):
            create_surface("unknown_target")

        with (
            mock.patch.object(led_commands, "stop_animation") as m_stop,
            mock.patch.object(led_commands, "draw_matrix_on_board") as m_draw_bw,
            mock.patch.object(led_commands, "close_modules") as m_close,
        ):
            surf = LedMatrixSurface(which="both")
            surf.close()  # Closing before open is a no-op
            m_close.assert_not_called()

            self.assertIs(surf.open(), surf)
            self.assertIs(surf.open(), surf)  # Idempotent second open
            self.assertEqual(m_stop.call_count, 1)

            surf.close()
            surf.close()  # Idempotent second close
            self.assertFalse(surf.is_open)
            self.assertEqual(m_draw_bw.call_count, 1)
            self.assertEqual(m_stop.call_count, 2)
            self.assertEqual(m_close.call_count, 1)


class TestKeyboardSurface(unittest.TestCase):
    """Integration tests for KeyboardSurface compositing, bg_sources, and v0.3.2 fallback."""

    def test_solid_white_background_plus_rainbow_gof_inactive_active_dying(self) -> None:
        transport = _make_grid_aligned_transport(led_count=97, supports_ext=True)
        kb = khid.FW16Keyboard(transport=transport)

        # Blinker at (2, 7): after 1 step, horizontal cells die (trail_decay=0.65)
        # while vertical cells fire (activity=1.0), and far corners remain inactive (0.0).
        init = np.zeros((KEYBOARD_GRID_ROWS, KEYBOARD_GRID_COLS), dtype=np.uint8)
        init[2, 6:9] = 1
        style = FrameStyle(
            palette="rainbow",
            bg_color=(255, 255, 255),
            bg_brightness=55,
            fg_brightness=255,
            trail_decay=0.65,
        )
        sim = OuterTotalisticSim(
            height=KEYBOARD_GRID_ROWS,
            width=KEYBOARD_GRID_COLS,
            b_rule=[3],
            s_rule=[2, 3],
            initial_state=init,
            trail_decay=0.65,
        )
        sim.step()
        frame = sim.render(style=style)

        with KeyboardSurface(
            kb=kb,
            bg_source="solid",
            bg_color=(255, 255, 255),
            bg_brightness=55,
            fg_brightness=255,
        ) as surf:
            self.assertTrue(surf.supports_per_key_brightness)
            surf.render(frame)

            inactive_checked = 0
            active_checked = 0
            dying_checked = 0

            for idx in range(96):
                r, c = surf.led_to_cell[idx]
                act = float(frame.activity[r, c])
                led = transport.leds[idx]
                actual_rgb = (led["r"], led["g"], led["b"])
                actual_bri = transport.per_key_brightness[idx]
                fg_rgb = (
                    int(frame.fg_rgb[r, c, 0]),
                    int(frame.fg_rgb[r, c, 1]),
                    int(frame.fg_rgb[r, c, 2]),
                )

                if act == 0.0:
                    self.assertEqual(actual_rgb, (255, 255, 255))
                    self.assertEqual(actual_bri, 55)
                    inactive_checked += 1
                elif act >= 1.0:
                    self.assertEqual(actual_rgb, fg_rgb)
                    # Rainbow active cell should be vibrant, not plain white/black
                    self.assertNotEqual(actual_rgb, (0, 0, 0))
                    self.assertEqual(actual_bri, 255)
                    active_checked += 1
                else:
                    # Dying trail cell blends smoothly between white@55 and fg@255
                    expected_bri = int(round(55 * (1.0 - act) + 255 * act))
                    self.assertGreater(actual_bri, 55)
                    self.assertLess(actual_bri, 255)
                    self.assertEqual(actual_bri, expected_bri)
                    expected_rgb = tuple(
                        int(round(255 * (1.0 - act) + fg_ch * act))
                        for fg_ch in fg_rgb
                    )
                    self.assertEqual(actual_rgb, expected_rgb)
                    dying_checked += 1

            self.assertGreater(inactive_checked, 50)
            self.assertEqual(active_checked, 3)  # Vertical blinker cells
            self.assertEqual(dying_checked, 2)  # Two dying horizontal tips

        self.assertEqual(transport.eeprom_saves, [])
        kb.close()

    def test_live_openrgb_bg_source_current_overlays_and_restores_exact_state(self) -> None:
        transport = _make_grid_aligned_transport(led_count=97, supports_ext=True)
        # Configure distinct pre-existing OpenRGB layout and mode/HSV
        transport.mode = 13
        transport.speed = 111
        transport.h = 42
        transport.s = 200
        transport.v = 175
        for i in range(97):
            transport.leds[i]["r"] = (i * 7 + 13) % 256
            transport.leds[i]["g"] = (i * 11 + 29) % 256
            transport.leds[i]["b"] = (i * 19 + 53) % 256
        transport.per_key_brightness = [30 + ((i * 17) % 200) for i in range(97)]

        orig_colors = [(l["r"], l["g"], l["b"]) for l in transport.leds]
        orig_pkb = list(transport.per_key_brightness)

        kb = khid.FW16Keyboard(transport=transport)
        frame = _make_sample_frame(KEYBOARD_GRID_ROWS, KEYBOARD_GRID_COLS)

        with KeyboardSurface(kb=kb, bg_source="current", fg_brightness=255) as surf:
            surf.render(frame)
            # Active cell (0, 0) -> LED 0 overlaid with fg_rgb (255, 0, 128) & bri 255
            self.assertEqual(
                (transport.leds[0]["r"], transport.leds[0]["g"], transport.leds[0]["b"]),
                (255, 0, 128),
            )
            self.assertEqual(transport.per_key_brightness[0], 255)

            # Inactive cell (0, 5) -> LED 5 retains exact live OpenRGB color & brightness
            self.assertEqual(
                (transport.leds[5]["r"], transport.leds[5]["g"], transport.leds[5]["b"]),
                orig_colors[5],
            )
            self.assertEqual(transport.per_key_brightness[5], orig_pkb[5])

        # After close(): exact original mode/HSV + 97 RGBs + 97 per-key brightnesses restored
        self.assertEqual(
            (transport.mode, transport.speed, transport.h, transport.s, transport.v),
            (13, 111, 42, 200, 175),
        )
        self.assertEqual([(l["r"], l["g"], l["b"]) for l in transport.leds], orig_colors)
        self.assertEqual(transport.per_key_brightness, orig_pkb)
        self.assertEqual(transport.eeprom_saves, [])
        for pkt in transport.written_packets:
            if pkt[1] == khid.CMD_SET_MODE:
                self.assertEqual(pkt[7], 0)
            elif pkt[1] == khid.CMD_EXT_SET_UNIVERSAL_BRIGHTNESS:
                self.assertEqual(pkt[3], 0)
        kb.close()

    def test_snapshot_bg_source_file_pads_and_truncates_safely(self) -> None:
        with self.assertRaises(ValueError):
            KeyboardSurface(bg_source="file", bg_file=None)

        with tempfile.TemporaryDirectory() as tmpdir:
            root = pathlib.Path(tmpdir)

            # Case 1: Short snapshot (3 LEDs) pads to 97 with (0,0,0) and brightness 255
            short_path = root / "short.json"
            short_path.write_text(
                json.dumps(
                    {
                        "version": 1,
                        "led_count": 3,
                        "colors": [[10, 20, 30], [40, 50, 60], [70, 80, 90]],
                        "per_key_brightness": [100, 150, 200],
                        "universal_brightness": 180,
                    }
                ),
                encoding="utf-8",
            )
            t1 = _make_grid_aligned_transport(led_count=97, supports_ext=True)
            with khid.FW16Keyboard(transport=t1) as kb1:
                with KeyboardSurface(kb=kb1, bg_source="file", bg_file=short_path) as surf1:
                    self.assertEqual(len(surf1._base_led_colors), 97)
                    self.assertEqual(len(surf1._base_led_brightness), 97)
                    self.assertEqual(surf1._base_led_colors[:3], [(10, 20, 30), (40, 50, 60), (70, 80, 90)])
                    self.assertEqual(surf1._base_led_colors[3:], [(0, 0, 0)] * 94)
                    self.assertEqual(surf1._base_led_brightness[:3], [100, 150, 200])
                    self.assertEqual(surf1._base_led_brightness[3:], [255] * 94)

            # Case 2: Long snapshot (120 LEDs) with None per_key_brightness truncates to 97
            long_path = root / "long.json"
            long_path.write_text(
                json.dumps(
                    {
                        "version": 1,
                        "led_count": 120,
                        "colors": [[i % 256, (i * 2) % 256, 99] for i in range(120)],
                        "per_key_brightness": None,
                        "universal_brightness": 200,
                    }
                ),
                encoding="utf-8",
            )
            t2 = _make_grid_aligned_transport(led_count=97, supports_ext=True)
            with khid.FW16Keyboard(transport=t2) as kb2:
                with KeyboardSurface(kb=kb2, bg_source="file", bg_file=long_path) as surf2:
                    self.assertEqual(len(surf2._base_led_colors), 97)
                    self.assertEqual(surf2._base_led_colors[96], (96, 192, 99))
                    self.assertEqual(surf2._base_led_brightness, [255] * 97)

    def test_v032_fallback_scales_rgb_in_software_and_never_sends_0xf1_or_0xf2(self) -> None:
        transport = _make_grid_aligned_transport(led_count=97, supports_ext=False)
        frame = _make_sample_frame(KEYBOARD_GRID_ROWS, KEYBOARD_GRID_COLS)

        with khid.FW16Keyboard(transport=transport) as kb:
            transport.written_packets.clear()
            with KeyboardSurface(
                kb=kb,
                bg_source="solid",
                bg_color=(200, 100, 50),
                bg_brightness=51,  # 51 / 255 == 0.2 exactly
                fg_brightness=255,
            ) as surf:
                self.assertFalse(surf.supports_per_key_brightness)
                surf.render(frame)
                # Active LED 0 gets unscaled fg_rgb (255, 0, 128)
                self.assertEqual(
                    (transport.leds[0]["r"], transport.leds[0]["g"], transport.leds[0]["b"]),
                    (255, 0, 128),
                )
                # Inactive LED 1 gets software-scaled RGB: (200, 100, 50) * 0.2 = (40, 20, 10)
                self.assertEqual(
                    (transport.leds[1]["r"], transport.leds[1]["g"], transport.leds[1]["b"]),
                    (40, 20, 10),
                )
                surf.clear()

        sent_cmds = {pkt[1] for pkt in transport.written_packets}
        self.assertNotIn(khid.CMD_EXT_SET_PER_KEY_BRIGHTNESS, sent_cmds)
        self.assertNotIn(khid.CMD_EXT_FILL_PER_KEY_BRIGHTNESS, sent_cmds)
        self.assertNotIn(khid.CMD_EXT_SET_UNIVERSAL_BRIGHTNESS, sent_cmds)

    def test_degenerate_physical_xy_mapping_max_x_zero_and_max_y_zero(self) -> None:
        self.assertEqual(_compute_led_to_cell([], 6, 16), [])
        self.assertEqual(_compute_led_to_deck_region([]), [])

        all_zero = [khid.LedInfo(i, 0, 0, 4, 0, 0, 0, 0) for i in range(4)]
        self.assertEqual(_compute_led_to_cell(all_zero, 6, 16), [(0, 0)] * 4)
        regions = _compute_led_to_deck_region(all_zero)
        self.assertEqual(len(regions), 4)
        for r0, r1, c in regions:
            self.assertGreaterEqual(r0, 0)
            self.assertLess(r0, r1)
            self.assertLessEqual(r1, DECK_HEIGHT)
            self.assertEqual(c, led_commands.WIDTH)

        x_zero_y_pos = [
            khid.LedInfo(0, 0, 0, 4, 0, 0, 0, 0),
            khid.LedInfo(1, 0, 50, 4, 0, 0, 0, 0),
        ]
        self.assertEqual(_compute_led_to_cell(x_zero_y_pos, 6, 16), [(0, 0), (5, 0)])

        x_pos_y_zero = [
            khid.LedInfo(0, 0, 0, 4, 0, 0, 0, 0),
            khid.LedInfo(1, 150, 0, 4, 0, 0, 0, 0),
        ]
        self.assertEqual(_compute_led_to_cell(x_pos_y_zero, 6, 16), [(0, 0), (0, 15)])

        # Also exercise KeyboardSurface.open() end-to-end with max_x == 0, max_y == 0
        transport = FakeHidTransport(led_count=5, supports_ext=True)
        for led in transport.leds:
            led["x"] = 0
            led["y"] = 0
        with khid.FW16Keyboard(transport=transport) as kb:
            with KeyboardSurface(kb=kb) as surf:
                self.assertEqual(surf.led_to_cell, [(0, 0)] * 5)
                surf.render(_make_sample_frame(6, 16))

    def test_invalid_bg_source_and_unopened_surface_guards(self) -> None:
        with self.assertRaises(ValueError):
            KeyboardSurface(bg_source="invalid")

        surf = KeyboardSurface()
        with self.assertRaises(RuntimeError):
            surf.render(_make_sample_frame(6, 16))
        with self.assertRaises(RuntimeError):
            surf.clear()


class TestUnifiedDeckSurface(unittest.TestCase):
    """Integration tests for 34x34 UnifiedDeckSurface traversal, rollback, and fault isolation."""

    def setUp(self) -> None:
        self._orig_verbose = led_commands.log.verbose
        led_commands.log.verbose = False

    def tearDown(self) -> None:
        led_commands.log.verbose = self._orig_verbose

    def test_34x34_conway_glider_traverses_left_matrix_keyboard_right_matrix(self) -> None:
        transport = _make_grid_aligned_transport(led_count=97, supports_ext=True)
        orig_colors = [(l["r"], l["g"], l["b"]) for l in transport.leds]
        orig_pkb = list(transport.per_key_brightness)
        kb = khid.FW16Keyboard(transport=transport)

        # Standard SE-moving glider placed inside Left Matrix (cols 1..3, rows 1..3)
        grid = np.zeros((DECK_HEIGHT, DECK_WIDTH), dtype=np.uint8)
        grid[1, 2] = 1
        grid[2, 3] = 1
        grid[3, 1:4] = 1

        base_color = (20, 10, 40)
        style = FrameStyle(
            palette="rainbow",
            bg_color=base_color,
            bg_brightness=55,
            fg_brightness=255,
            trail_decay=0.0,
        )
        sim = OuterTotalisticSim(
            height=DECK_HEIGHT,
            width=DECK_WIDTH,
            b_rule=[3],
            s_rule=[2, 3],
            initial_state=grid,
            trail_decay=0.0,
        )

        left_frames: list[np.ndarray] = []
        right_frames: list[np.ndarray] = []
        kb_lit_cols_per_tick: list[set[int]] = []

        def fake_draw_bw(matrix_data: Any, which: str = "both") -> None:
            arr = np.asarray(matrix_data, dtype=np.uint8)
            if which == "left":
                left_frames.append(arr)
            elif which == "right":
                right_frames.append(arr)

        with (
            mock.patch.object(led_commands, "stop_animation"),
            mock.patch.object(led_commands, "close_modules"),
            mock.patch.object(led_commands, "draw_matrix_on_board", side_effect=fake_draw_bw),
        ):
            with UnifiedDeckSurface(
                kb=kb,
                bg_source="solid",
                bg_color=base_color,
                bg_brightness=55,
                fg_brightness=255,
            ) as deck:
                self.assertEqual((deck.height, deck.width), (34, 34))
                for _ in range(112):
                    deck.render(sim.render(style=style))

                    lit_cols: set[int] = set()
                    for idx, (_r0, _r1, deck_col) in enumerate(deck.led_to_deck_region):
                        rgb = (
                            transport.leds[idx]["r"],
                            transport.leds[idx]["g"],
                            transport.leds[idx]["b"],
                        )
                        bri = transport.per_key_brightness[idx]
                        if rgb != base_color or bri != 55:
                            self.assertEqual(bri, 255)
                            lit_cols.add(deck_col)
                    kb_lit_cols_per_tick.append(lit_cols)
                    sim.step()

        # Phase 1 (ticks 0..16): glider is purely on Left Matrix (cols 0..8)
        self.assertTrue(all(int(left_frames[t].sum()) == 5 for t in range(16)))
        self.assertTrue(all(int(right_frames[t].sum()) == 0 for t in range(16)))
        self.assertTrue(all(len(kb_lit_cols_per_tick[t]) == 0 for t in range(16)))

        # Phase 2 (middle ticks): glider traverses Keyboard across cols 9..24
        all_kb_cols_ever_lit = set().union(*kb_lit_cols_per_tick)
        self.assertTrue(all_kb_cols_ever_lit.issubset(set(range(9, 25))))
        self.assertEqual(all_kb_cols_ever_lit, set(range(9, 25)))
        # During middle of keyboard crossing (ticks 44..72), left & right matrices are dark
        self.assertTrue(all(int(left_frames[t].sum()) == 0 for t in range(44, 72)))
        self.assertTrue(all(int(right_frames[t].sum()) == 0 for t in range(44, 72)))
        self.assertTrue(all(len(kb_lit_cols_per_tick[t]) > 0 for t in range(44, 72)))

        # Phase 3 (ticks 100..111): glider arrives cleanly on Right Matrix (cols 25..33)
        self.assertTrue(any(int(right_frames[t].sum()) == 5 for t in range(100, 112)))

        # Restored keyboard state with zero EEPROM writes
        self.assertEqual([(l["r"], l["g"], l["b"]) for l in transport.leds], orig_colors)
        self.assertEqual(transport.per_key_brightness, orig_pkb)
        self.assertEqual(transport.eeprom_saves, [])
        kb.close()

    def test_partial_open_rollback_cleans_up_matrices_when_keyboard_open_fails(self) -> None:
        with (
            mock.patch.object(led_commands, "stop_animation") as m_stop,
            mock.patch.object(led_commands, "draw_matrix_on_board") as m_draw_bw,
            mock.patch.object(led_commands, "close_modules") as m_close,
            mock.patch.object(
                KeyboardSurface, "open", side_effect=RuntimeError("Keyboard HID missing")
            ),
        ):
            deck = UnifiedDeckSurface()
            with self.assertRaises(RuntimeError):
                deck.open()

            self.assertFalse(deck.is_open)
            self.assertFalse(deck._matrix_surface.is_open)
            # Matrices were opened then rolled back via clear + stop + close_modules
            m_draw_bw.assert_called_once()
            self.assertEqual(m_stop.call_count, 2)
            m_close.assert_called_once()

    def test_fault_isolated_close_when_keyboard_or_matrix_raises(self) -> None:
        # Case 1: keyboard restore raises -> LED matrices STILL close cleanly
        transport1 = _make_grid_aligned_transport(led_count=97, supports_ext=True)
        kb1 = khid.FW16Keyboard(transport=transport1)
        with (
            mock.patch.object(led_commands, "stop_animation") as m_stop,
            mock.patch.object(led_commands, "draw_matrix_on_board") as m_draw_bw,
            mock.patch.object(led_commands, "close_modules") as m_close,
            mock.patch.object(kb1, "restore_state", side_effect=OSError("USB unplugged")),
            self.assertLogs(surfaces.logger, level="WARNING") as cm1,
        ):
            deck1 = UnifiedDeckSurface(kb=kb1)
            deck1.open()
            deck1.close()  # Must not propagate keyboard error
            self.assertFalse(deck1.is_open)
            self.assertFalse(deck1._matrix_surface.is_open)
            m_draw_bw.assert_called_once()
            self.assertEqual(m_stop.call_count, 2)
            m_close.assert_called_once()
        self.assertTrue(any("USB unplugged" in line for line in cm1.output))
        kb1.close()

        # Case 2: matrix close raises -> keyboard STILL restores cleanly
        transport2 = _make_grid_aligned_transport(led_count=97, supports_ext=True)
        kb2 = khid.FW16Keyboard(transport=transport2)
        with (
            mock.patch.object(led_commands, "stop_animation"),
            mock.patch.object(led_commands, "close_modules"),
            mock.patch.object(kb2, "restore_state", wraps=kb2.restore_state) as spy_restore,
            self.assertLogs(surfaces.logger, level="WARNING") as cm2,
        ):
            deck2 = UnifiedDeckSurface(kb=kb2)
            deck2.open()
            with mock.patch.object(
                deck2._matrix_surface, "close", side_effect=RuntimeError("Serial gone")
            ):
                deck2.close()  # Must not propagate matrix error
            self.assertFalse(deck2.is_open)
            self.assertFalse(deck2._keyboard_surface.is_open)
            spy_restore.assert_called_once()
        self.assertTrue(any("Serial gone" in line for line in cm2.output))
        kb2.close()

    def test_greyscale_matrix_mode_routes_left_and_right_to_draw_greyscale(self) -> None:
        transport = _make_grid_aligned_transport(led_count=97, supports_ext=True)
        frame = _make_sample_frame(DECK_HEIGHT, DECK_WIDTH)
        with khid.FW16Keyboard(transport=transport) as kb:
            with (
                mock.patch.object(led_commands, "stop_animation"),
                mock.patch.object(led_commands, "close_modules"),
                mock.patch.object(led_commands, "draw_matrix_on_board"),
                mock.patch.object(led_commands, "draw_greyscale_on_board") as m_grey,
            ):
                with UnifiedDeckSurface(kb=kb, greyscale_matrix=True) as deck:
                    deck.render(frame)
                self.assertEqual(m_grey.call_count, 2)
                self.assertEqual(m_grey.call_args_list[0].kwargs.get("which"), "left")
                self.assertEqual(m_grey.call_args_list[1].kwargs.get("which"), "right")


class _RecordingSurface(DisplaySurface):
    """Lightweight in-memory DisplaySurface for fast end-to-end runtime tests."""

    def __init__(self, name: str = "recording", height: int = 8, width: int = 12) -> None:
        super().__init__(
            name=name,
            height=height,
            width=width,
            supports_rgb=True,
            supports_per_key_brightness=True,
        )
        self.frames: list[RenderedFrame] = []
        self.open_count = 0
        self.close_count = 0
        self.clear_count = 0

    def open(self) -> _RecordingSurface:
        if not self._is_open:
            self.open_count += 1
            self._is_open = True
        return self

    def render(self, frame: RenderedFrame) -> None:
        self.frames.append(frame)

    def clear(self) -> None:
        self.clear_count += 1

    def close(self) -> None:
        if self._is_open:
            self.close_count += 1
            self._is_open = False


class TestRuntimeAndBackgroundRunner(unittest.TestCase):
    """Integration tests for runtime.py simulations and every background_runner scene."""

    def setUp(self) -> None:
        self._orig_verbose = led_commands.log.verbose
        led_commands.log.verbose = False

    def tearDown(self) -> None:
        led_commands.log.verbose = self._orig_verbose

    def test_outer_totalistic_halts_on_still_life_oscillation_and_empty(self) -> None:
        # 1. Still life (2x2 block)
        block = np.zeros((8, 8), dtype=np.uint8)
        block[3:5, 3:5] = 1
        surf_still = _RecordingSurface(height=8, width=8)
        res_still = runtime.run_outer_totalistic_simulation(
            initial_state=block,
            b_rule=[3],
            s_rule=[2, 3],
            timesteps=100,
            delay_sec=0.0,
            still_board_max_steps=3,
            surface=surf_still,
        )
        self.assertTrue(res_still["halted"])
        self.assertEqual(res_still["halt_reason"], "still_life")
        self.assertLess(res_still["steps_run"], 100)
        self.assertEqual((surf_still.open_count, surf_still.close_count), (1, 1))

        # 2. Oscillation (period-2 blinker)
        blinker = np.zeros((8, 8), dtype=np.uint8)
        blinker[4, 3:6] = 1
        surf_osc = _RecordingSurface(height=8, width=8)
        res_osc = runtime.run_outer_totalistic_simulation(
            initial_state=blinker,
            b_rule=[3],
            s_rule=[2, 3],
            timesteps=100,
            delay_sec=0.0,
            oscilation_max_steps=4,
            surface=surf_osc,
        )
        self.assertTrue(res_osc["halted"])
        self.assertEqual(res_osc["halt_reason"], "oscillation")
        self.assertLess(res_osc["steps_run"], 100)

        # 3. Empty board (single cell dies on step 1)
        single = np.zeros((8, 8), dtype=np.uint8)
        single[4, 4] = 1
        surf_empty = _RecordingSurface(height=8, width=8)
        res_empty = runtime.run_outer_totalistic_simulation(
            initial_state=single,
            b_rule=[3],
            s_rule=[2, 3],
            timesteps=100,
            delay_sec=0.0,
            empty_board_max_steps=2,
            surface=surf_empty,
        )
        self.assertTrue(res_empty["halted"])
        self.assertEqual(res_empty["halt_reason"], "empty")
        self.assertLess(res_empty["steps_run"], 100)

    def test_game_of_life_glider_runs_cleanly_on_ledmatrix_keyboard_and_deck(self) -> None:
        # 1. ledmatrix
        with (
            mock.patch.object(led_commands, "stop_animation"),
            mock.patch.object(led_commands, "close_modules"),
            mock.patch.object(led_commands, "draw_matrix_on_board") as m_draw,
        ):
            res_mat = runtime.game_of_life_totalistic_sim(
                pattern_name="glider",
                generations=5,
                delay_sec=0.0,
                target="ledmatrix",
            )
        self.assertEqual(res_mat["target"], "ledmatrix")
        self.assertEqual(res_mat["steps_run"], 5)
        self.assertGreaterEqual(m_draw.call_count, 6)

        # 2. keyboard
        real_kb_cls = khid.FW16Keyboard
        kb_transport = _make_grid_aligned_transport(led_count=97, supports_ext=True)
        with (
            mock.patch.object(
                khid, "FW16Keyboard", side_effect=lambda *a, **kw: real_kb_cls(transport=kb_transport)
            ),
            mock.patch.object(led_commands, "send_command") as m_led_send,
        ):
            res_kb = runtime.game_of_life_totalistic_sim(
                pattern_name="glider",
                generations=5,
                delay_sec=0.0,
                target="keyboard",
            )
        self.assertEqual(res_kb["target"], "keyboard")
        self.assertEqual(res_kb["steps_run"], 5)
        m_led_send.assert_not_called()
        self.assertEqual(kb_transport.eeprom_saves, [])

        # 3. deck
        deck_transport = _make_grid_aligned_transport(led_count=97, supports_ext=True)
        with (
            mock.patch.object(led_commands, "stop_animation"),
            mock.patch.object(led_commands, "close_modules"),
            mock.patch.object(led_commands, "draw_matrix_on_board") as m_deck_draw,
            mock.patch.object(
                khid, "FW16Keyboard", side_effect=lambda *a, **kw: real_kb_cls(transport=deck_transport)
            ),
        ):
            res_deck = runtime.game_of_life_totalistic_sim(
                pattern_name="glider",
                generations=5,
                delay_sec=0.0,
                target="deck",
            )
        self.assertEqual(res_deck["target"], "deck")
        self.assertEqual(res_deck["steps_run"], 5)
        self.assertGreaterEqual(m_deck_draw.call_count, 12)  # left+right * 6 frames + close clear
        self.assertEqual(deck_transport.eeprom_saves, [])

    def test_all_runtime_simulation_runners_execute_end_to_end(self) -> None:
        surf = _RecordingSurface(height=10, width=12)

        res_bb = runtime.run_brians_brain_simulation(
            density=0.3, timesteps=5, delay_sec=0.0, surface=surf
        )
        self.assertEqual(res_bb["steps_run"], 5)

        res_gen = runtime.run_generations_simulation(
            s_rule=(3, 4, 5), b_rule=(2,), num_states=4, timesteps=5, delay_sec=0.0, surface=surf
        )
        self.assertEqual(res_gen["steps_run"], 5)

        res_elem = runtime.run_elementary_1d_simulation(
            rule_number=30, seed_mode="center", timesteps=5, delay_sec=0.0, surface=surf
        )
        self.assertEqual(res_elem["steps_run"], 5)

        res_bml = runtime.run_bml_simulation(
            density=0.35, timesteps=5, delay_sec=0.0, surface=surf
        )
        self.assertEqual(res_bml["steps_run"], 5)

        res_hpp = runtime.run_hpp_simulation_surface(
            density=0.4, timesteps=5, delay_sec=0.0, surface=surf
        )
        self.assertEqual(res_hpp["steps_run"], 5)

        res_inner = runtime.run_inner_totalistic_simulation(
            rule_number=777, timesteps=4, delay_sec=0.0, surface=surf
        )
        self.assertEqual(res_inner["steps_run"], 4)

        res_hpp_math = runtime.run_hpp_with_math(
            density=0.3, timesteps=3, delay_sec=0.0, graphs_count=2, surface=surf
        )
        self.assertEqual(len(res_hpp_math), 2)
        for item in res_hpp_math:
            self.assertEqual(item["steps_run"], 3)

        self.assertGreater(len(surf.frames), 30)

        # Verify run_bml_simulation temporarily toggles greyscale on LedMatrixSurface and restores it
        with (
            mock.patch.object(led_commands, "stop_animation"),
            mock.patch.object(led_commands, "close_modules"),
            mock.patch.object(led_commands, "draw_matrix_on_board"),
            mock.patch.object(led_commands, "draw_greyscale_on_board") as m_grey,
        ):
            mat_surf = LedMatrixSurface(which="both", greyscale=False)
            runtime.run_bml_simulation(
                density=0.3, timesteps=2, delay_sec=0.0, surface=mat_surf, greyscale=True
            )
            self.assertFalse(mat_surf.greyscale)
            self.assertEqual(m_grey.call_count, 3)

    def test_every_scene_in_ledmatrix_keyboard_and_deck_executes_without_type_error(self) -> None:
        """Regression test verifying EVERY scene across all 3 targets executes cleanly."""
        real_run_loop = runtime.run_simulation_loop

        def fast_run_loop(sim: Any, surface: DisplaySurface, **kwargs: Any) -> dict[str, Any]:
            # Preserve exact kwargs checking while capping timesteps & zeroing sleep
            kwargs["timesteps"] = min(int(kwargs.get("timesteps", 3)), 3)
            kwargs["delay_sec"] = 0.0
            return real_run_loop(sim, surface, **kwargs)

        clock_ticks = [1000.0]

        def fast_time() -> float:
            # Advances by 20s each call so random_greyscale_animation runs 1 frame then exits
            val = clock_ticks[0]
            clock_ticks[0] += 20.0
            return val

        fake_words = ["cat", "act", "dog", "god", "tea", "eat"]

        # 1. All LEDMATRIX_SCENES (12 scenes including anagrams, math_gof, math_graphs, random_noise)
        with (
            mock.patch.object(runtime, "run_simulation_loop", side_effect=fast_run_loop),
            mock.patch.object(runtime.time, "sleep"),
            mock.patch.object(runtime.time, "time", side_effect=fast_time),
            mock.patch.object(runtime, "MATH_OPERATIONS", runtime.MATH_OPERATIONS[:2]),
            mock.patch.object(led_commands, "send_command"),
            mock.patch.object(runtime, "send_command"),
            mock.patch.object(led_commands, "close_modules"),
            mock.patch("framework_led_matrix.utils.anagrams.time.sleep"),
            mock.patch("framework_led_matrix.utils.anagrams.ensure_nltk_words", return_value=True),
            mock.patch("nltk.corpus.words.words", return_value=fake_words),
        ):
            mat_surface = LedMatrixSurface(which="both")
            with mat_surface:
                for scene in background_runner.LEDMATRIX_SCENES:
                    with self.subTest(target="ledmatrix", scene=scene.__name__):
                        scene(
                            target="ledmatrix",
                            which="both",
                            style=FrameStyle(),
                            surface=mat_surface,
                        )

        # 2. All KEYBOARD_SCENES (8 scenes)
        kb_transport = _make_grid_aligned_transport(led_count=97, supports_ext=True)
        with (
            mock.patch.object(runtime, "run_simulation_loop", side_effect=fast_run_loop),
            mock.patch.object(runtime.time, "sleep"),
            mock.patch.object(led_commands, "send_command") as m_led_send,
        ):
            with khid.FW16Keyboard(transport=kb_transport) as kb:
                with KeyboardSurface(kb=kb) as kb_surface:
                    for scene in background_runner.KEYBOARD_SCENES:
                        with self.subTest(target="keyboard", scene=scene.__name__):
                            scene(
                                target="keyboard",
                                style=FrameStyle(),
                                surface=kb_surface,
                            )
            m_led_send.assert_not_called()
        self.assertEqual(kb_transport.eeprom_saves, [])

        # 3. All DECK_SCENES (8 scenes)
        deck_transport = _make_grid_aligned_transport(led_count=97, supports_ext=True)
        with (
            mock.patch.object(runtime, "run_simulation_loop", side_effect=fast_run_loop),
            mock.patch.object(runtime.time, "sleep"),
            mock.patch.object(led_commands, "send_command"),
            mock.patch.object(runtime, "send_command"),
            mock.patch.object(led_commands, "close_modules"),
        ):
            with khid.FW16Keyboard(transport=deck_transport) as kb:
                with UnifiedDeckSurface(kb=kb) as deck_surface:
                    for scene in background_runner.DECK_SCENES:
                        with self.subTest(target="deck", scene=scene.__name__):
                            scene(
                                target="deck",
                                style=FrameStyle(),
                                surface=deck_surface,
                            )
        self.assertEqual(deck_transport.eeprom_saves, [])

    def test_background_mode_keyboard_never_touches_led_matrix_or_reset_modules(self) -> None:
        real_run_loop = runtime.run_simulation_loop

        def fast_run_loop(sim: Any, surface: DisplaySurface, **kwargs: Any) -> dict[str, Any]:
            kwargs["timesteps"] = 2
            kwargs["delay_sec"] = 0.0
            return real_run_loop(sim, surface, **kwargs)

        real_kb_cls = khid.FW16Keyboard
        transport = _make_grid_aligned_transport(led_count=97, supports_ext=True)
        orig_colors = [(l["r"], l["g"], l["b"]) for l in transport.leds]

        with (
            mock.patch.object(runtime, "run_simulation_loop", side_effect=fast_run_loop),
            mock.patch.object(
                khid,
                "FW16Keyboard",
                side_effect=lambda *a, **kw: real_kb_cls(transport=transport),
            ),
            mock.patch.object(led_commands, "send_command") as m_send,
            mock.patch.object(led_commands, "reset_modules") as m_reset,
            mock.patch.object(led_commands, "clear_graph") as m_clear,
            mock.patch.object(led_commands, "stop_animation") as m_stop,
            mock.patch.object(led_commands, "close_modules") as m_close,
            mock.patch.object(led_commands, "draw_matrix_on_board") as m_draw_bw,
            mock.patch.object(led_commands, "draw_greyscale_on_board") as m_draw_grey,
        ):
            ran = background_runner.run_background_mode(
                target="keyboard",
                max_scenes=2,
                pause_sec=0.0,
            )

        self.assertEqual(ran, 2)
        m_send.assert_not_called()
        m_reset.assert_not_called()
        m_clear.assert_not_called()
        m_stop.assert_not_called()
        m_close.assert_not_called()
        m_draw_bw.assert_not_called()
        m_draw_grey.assert_not_called()
        self.assertEqual([(l["r"], l["g"], l["b"]) for l in transport.leds], orig_colors)
        self.assertEqual(transport.eeprom_saves, [])


class TestCliEndToEnd(unittest.TestCase):
    """End-to-end CLI argument parsing, dispatch, JSON hygiene, and safety guards."""

    def setUp(self) -> None:
        self._orig_verbose = led_commands.log.verbose
        led_commands.log.verbose = False

    def tearDown(self) -> None:
        led_commands.log.verbose = self._orig_verbose

    def _run_cli(self, argv: list[str]) -> tuple[str, str]:
        out_buf = io.StringIO()
        err_buf = io.StringIO()
        with contextlib.redirect_stdout(out_buf), contextlib.redirect_stderr(err_buf):
            cli.main(argv)
        return out_buf.getvalue(), err_buf.getvalue()

    def test_legacy_led_cli_commands_parse_and_dispatch(self) -> None:
        # led version (text + json)
        with (
            mock.patch.object(cli, "get_firmware_version") as m_ver,
            mock.patch.object(cli, "reset_modules") as m_reset,
        ):
            out, _ = self._run_cli(["led", "version"])
            m_ver.assert_called_once()
            m_reset.assert_not_called()
            self.assertIn("Done.", out)

        version_payload = {"left": "v0.2.0", "right": "v0.2.0", "paths": {"left": "/dev/ttyACM0", "right": "/dev/ttyACM1"}}
        with (
            mock.patch.object(cli, "get_firmware_version_dict", return_value=version_payload),
            mock.patch.object(cli, "reset_modules") as m_reset,
        ):
            out, _ = self._run_cli(["led", "version", "--json"])
            self.assertNotIn("Done.", out)
            self.assertEqual(json.loads(out), version_payload)
            m_reset.assert_not_called()

        # led clear
        with (
            mock.patch.object(cli, "clear_graph") as m_clear,
            mock.patch.object(cli, "reset_modules") as m_reset,
        ):
            self._run_cli(["led", "clear"])
            m_clear.assert_called_once()
            m_reset.assert_called_once()

        # led fill
        with (
            mock.patch.object(cli, "fill_graph") as m_fill,
            mock.patch.object(cli, "reset_modules") as m_reset,
        ):
            self._run_cli(["led", "fill", "--hold", "0"])
            m_fill.assert_called_once()
            m_reset.assert_called_once()

        # led ports (text + json)
        ports_payload = [{"device": "/dev/ttyACM0", "vid": 0x32AC, "pid": 0x0020}]
        with mock.patch.object(cli, "output_ports") as m_ports:
            self._run_cli(["led", "ports"])
            m_ports.assert_called_once()

        with mock.patch.object(cli, "list_ports_data", return_value=ports_payload):
            out, _ = self._run_cli(["led", "ports", "--json"])
            self.assertNotIn("Done.", out)
            self.assertEqual(json.loads(out), ports_payload)

        # led brightness
        with (
            mock.patch.object(cli, "set_brightness") as m_bri,
            mock.patch.object(cli, "reset_modules") as m_reset,
        ):
            self._run_cli(["led", "brightness", "180", "--which", "left"])
            m_bri.assert_called_once_with(180, which="left")
            m_reset.assert_not_called()

    def test_legacy_sim_text_anagram_math_and_background_dispatch(self) -> None:
        # sim gof
        with (
            mock.patch.object(cli, "game_of_life_totalistic_sim") as m_gof,
            mock.patch.object(cli, "reset_modules") as m_reset,
        ):
            self._run_cli(["sim", "gof", "--board", "glider", "--steps", "10", "--delay", "0"])
            m_gof.assert_called_once()
            kw = m_gof.call_args.kwargs
            self.assertEqual(kw["pattern_name"], "glider")
            self.assertEqual(kw["generations"], 10)
            self.assertEqual(kw["target"], "ledmatrix")
            m_reset.assert_not_called()

        # sim outer
        with mock.patch.object(cli, "run_outer_totalistic_simulation") as m_outer:
            self._run_cli(["sim", "outer", "--b-rule", "3,6", "--s-rule", "2,3", "--steps", "12"])
            m_outer.assert_called_once()
            self.assertEqual(m_outer.call_args.kwargs["b_rule"], [3, 6])
            self.assertEqual(m_outer.call_args.kwargs["s_rule"], [2, 3])

        # sim inner
        with mock.patch.object(cli, "run_inner_totalistic_simulation") as m_inner:
            self._run_cli(["sim", "inner", "777", "--steps", "15"])
            m_inner.assert_called_once()
            self.assertEqual(m_inner.call_args.kwargs["rule_number"], 777)

        # sim bml
        with mock.patch.object(cli, "run_bml_simulation") as m_bml:
            self._run_cli(["sim", "bml", "--density", "0.4", "--steps", "20"])
            m_bml.assert_called_once()
            self.assertAlmostEqual(m_bml.call_args.kwargs["density"], 0.4)

        # sim hpp
        with mock.patch.object(cli, "run_hpp_simulation_surface") as m_hpp:
            self._run_cli(["sim", "hpp", "--density", "0.5", "--steps", "25"])
            m_hpp.assert_called_once()
            self.assertAlmostEqual(m_hpp.call_args.kwargs["density"], 0.5)

        # text vertical & horizontal
        with (
            mock.patch.object(cli, "draw_text_vertical") as m_tv,
            mock.patch.object(cli, "reset_modules") as m_reset,
        ):
            self._run_cli(["text", "vertical", "HELLO", "--which", "left", "--hold", "0"])
            m_tv.assert_called_once_with("HELLO", None, "left", 0)
            m_reset.assert_called_once()

        with (
            mock.patch.object(cli, "draw_text_horizontal") as m_th,
            mock.patch.object(cli, "reset_modules") as m_reset,
        ):
            self._run_cli(["text", "horizontal", "SCROLL", "--x-offset", "2", "--hold", "0"])
            m_th.assert_called_once_with("SCROLL", None, "both", 2, 0)
            m_reset.assert_called_once()

        # anagram draw
        with (
            mock.patch.object(cli, "draw_anagram_on_matrix") as m_ana,
            mock.patch.object(cli, "reset_modules") as m_reset,
        ):
            self._run_cli(["anagram", "draw", "post", "--no-animate"])
            m_ana.assert_called_once_with("post", "both", False)
            m_reset.assert_called_once()

        # math plot
        with (
            mock.patch.object(cli, "pick_largest_graph", return_value=[[0] * 9 for _ in range(34)]) as m_pick,
            mock.patch.object(cli, "draw_matrix_on_board") as m_draw,
            mock.patch.object(cli, "plot_function") as m_plot,
            mock.patch.object(cli, "reset_modules") as m_reset,
        ):
            self._run_cli(["math", "plot", "sin", "--points", "100"])
            m_pick.assert_called_once()
            m_draw.assert_called_once()
            m_plot.assert_called_once()
            m_reset.assert_called_once()

        # background
        with (
            mock.patch.object(cli, "run_background_mode") as m_bg,
            mock.patch.object(cli, "reset_modules") as m_reset,
        ):
            self._run_cli(["background", "--max-scenes", "3"])
            m_bg.assert_called_once()
            self.assertEqual(m_bg.call_args.kwargs["target"], "ledmatrix")
            self.assertEqual(m_bg.call_args.kwargs["max_scenes"], 3)
            m_reset.assert_not_called()

    def test_new_multi_target_sim_commands_with_rgb_and_bg_options(self) -> None:
        common_flags = [
            "--target", "keyboard",
            "--bg-color", "white",
            "--bg-brightness", "55",
            "--palette", "rainbow",
            "--bg-source", "current",
            "--steps", "8",
            "--delay", "0",
        ]

        # sim brians-brain
        with (
            mock.patch.object(cli, "run_brians_brain_simulation") as m_bb,
            mock.patch.object(cli, "reset_modules") as m_reset,
        ):
            self._run_cli(["sim", "brians-brain", *common_flags])
            m_bb.assert_called_once()
            kw = m_bb.call_args.kwargs
            self.assertEqual(kw["target"], "keyboard")
            self.assertEqual(kw["bg_source"], "current")
            self.assertEqual(kw["style"].bg_color, (255, 255, 255))
            self.assertEqual(kw["style"].bg_brightness, 55)
            self.assertEqual(kw["style"].palette, "rainbow")
            m_reset.assert_not_called()

        # sim generations
        with (
            mock.patch.object(cli, "run_generations_simulation") as m_gen,
            mock.patch.object(cli, "reset_modules") as m_reset,
        ):
            self._run_cli(
                [
                    "sim", "generations",
                    "--s-rule", "3,4,5",
                    "--b-rule", "2",
                    "--states", "4",
                    *common_flags,
                ]
            )
            m_gen.assert_called_once()
            kw = m_gen.call_args.kwargs
            self.assertEqual(kw["s_rule"], [3, 4, 5])
            self.assertEqual(kw["b_rule"], [2])
            self.assertEqual(kw["num_states"], 4)
            self.assertEqual(kw["target"], "keyboard")
            self.assertEqual(kw["bg_source"], "current")
            m_reset.assert_not_called()

        # sim elementary 30
        with (
            mock.patch.object(cli, "run_elementary_1d_simulation") as m_elem,
            mock.patch.object(cli, "reset_modules") as m_reset,
        ):
            self._run_cli(["sim", "elementary", "30", "--seed", "center", *common_flags])
            m_elem.assert_called_once()
            kw = m_elem.call_args.kwargs
            self.assertEqual(kw["rule_number"], 30)
            self.assertEqual(kw["seed_mode"], "center")
            self.assertEqual(kw["target"], "keyboard")
            self.assertEqual(kw["bg_source"], "current")
            self.assertEqual(kw["style"].bg_color, (255, 255, 255))
            self.assertEqual(kw["style"].bg_brightness, 55)
            self.assertEqual(kw["style"].palette, "rainbow")
            m_reset.assert_not_called()

        # --bg-file automatically implies bg_source="file"
        with (
            mock.patch.object(cli, "game_of_life_totalistic_sim") as m_gof,
            mock.patch.object(cli, "reset_modules") as m_reset,
        ):
            self._run_cli(
                ["sim", "gof", "--target", "keyboard", "--bg-file", "/tmp/my_layout.json"]
            )
            m_gof.assert_called_once()
            kw = m_gof.call_args.kwargs
            self.assertEqual(kw["bg_source"], "file")
            self.assertEqual(kw["bg_file"], "/tmp/my_layout.json")
            m_reset.assert_not_called()

    def test_kb_commands_end_to_end_json_hygiene_and_led_matrix_isolation(self) -> None:
        transport = _make_grid_aligned_transport(led_count=97, supports_ext=True)

        def make_kb(*args: Any, **kwargs: Any) -> khid.FW16Keyboard:
            transport.closed = False
            return khid.FW16Keyboard(transport=transport)

        with (
            mock.patch.object(cli, "FW16Keyboard", side_effect=make_kb),
            mock.patch.object(cli, "reset_modules") as m_cli_reset,
            mock.patch.object(led_commands, "reset_modules") as m_led_reset,
            mock.patch.object(led_commands, "send_command") as m_led_send,
            tempfile.TemporaryDirectory() as tmpdir,
        ):
            root = pathlib.Path(tmpdir)

            # kb info --json (and keyboard alias)
            out, _ = self._run_cli(["kb", "info", "--json"])
            self.assertNotIn("Done.", out)
            info = json.loads(out)
            self.assertEqual(info["led_count"], 97)
            self.assertTrue(info["supports_ext_brightness"])

            out_alias, _ = self._run_cli(["keyboard", "info", "--json"])
            self.assertNotIn("Done.", out_alias)
            self.assertEqual(json.loads(out_alias)["led_count"], 97)

            # kb leds --json
            out, _ = self._run_cli(["kb", "leds", "--json"])
            self.assertNotIn("Done.", out)
            leds_json = json.loads(out)
            self.assertEqual(len(leds_json), 97)
            self.assertIn("brightness", leds_json[0])

            # kb mode --json (RAM-only default)
            out, _ = self._run_cli(["kb", "mode", "cycle_left_right", "--speed", "140", "--json"])
            self.assertNotIn("Done.", out)
            mode_res = json.loads(out)
            self.assertEqual(mode_res["mode"], 13)
            self.assertEqual(mode_res["speed"], 140)
            self.assertFalse(mode_res["saved"])
            self.assertEqual(transport.eeprom_saves, [])

            # kb brightness --json (RAM-only default)
            out, _ = self._run_cli(["kb", "brightness", "180", "--json"])
            self.assertNotIn("Done.", out)
            bri_res = json.loads(out)
            self.assertEqual(bri_res, {"brightness": 180, "saved": False})
            self.assertEqual(transport.v, 180)
            self.assertEqual(transport.eeprom_saves, [])

            # kb key-brightness all & single index
            out, _ = self._run_cli(["kb", "key-brightness", "all", "90", "--json"])
            self.assertNotIn("Done.", out)
            self.assertEqual(json.loads(out), {"led": "all", "brightness": 90})
            self.assertEqual(transport.per_key_brightness, [90] * 97)

            out, _ = self._run_cli(["kb", "key-brightness", "7", "210", "--json"])
            self.assertNotIn("Done.", out)
            self.assertEqual(json.loads(out), {"led": 7, "brightness": 210})
            self.assertEqual(transport.per_key_brightness[7], 210)

            # kb set-key
            out, _ = self._run_cli(["kb", "set-key", "0", "cyan", "--brightness", "255", "--json"])
            self.assertNotIn("Done.", out)
            self.assertEqual(
                json.loads(out),
                {"index": 0, "color": [0, 220, 255], "brightness": 255},
            )
            self.assertEqual(
                (transport.leds[0]["r"], transport.leds[0]["g"], transport.leds[0]["b"]),
                (0, 220, 255),
            )
            self.assertEqual(transport.per_key_brightness[0], 255)

            # kb set-keys: dict payload
            dict_spec = json.dumps({"1": "#ff0000", "2": [0, 255, 0], "3": {"color": "white", "brightness": 120}})
            out, _ = self._run_cli(["kb", "set-keys", dict_spec, "--json"])
            self.assertNotIn("Done.", out)
            res_dict = json.loads(out)
            self.assertEqual(res_dict["updated"], 3)
            self.assertEqual(res_dict["indices"], [1, 2, 3])
            self.assertEqual((transport.leds[1]["r"], transport.leds[1]["g"], transport.leds[1]["b"]), (255, 0, 0))
            self.assertEqual((transport.leds[2]["r"], transport.leds[2]["g"], transport.leds[2]["b"]), (0, 255, 0))
            self.assertEqual(transport.per_key_brightness[3], 120)

            # kb set-keys: list payload
            list_spec = json.dumps([{"index": 4, "color": "magenta", "brightness": 222}])
            out, _ = self._run_cli(["kb", "set-keys", list_spec, "--json"])
            self.assertNotIn("Done.", out)
            res_list = json.loads(out)
            self.assertEqual(res_list["indices"], [4])
            self.assertEqual(transport.per_key_brightness[4], 222)

            # kb set-keys: @file payload
            spec_file = root / "keys.json"
            spec_file.write_text(json.dumps({"5": {"r": 12, "g": 34, "b": 56, "brightness": 77}}), encoding="utf-8")
            out, _ = self._run_cli(["kb", "set-keys", f"@{spec_file}", "--json"])
            self.assertNotIn("Done.", out)
            res_file = json.loads(out)
            self.assertEqual(res_file["indices"], [5])
            self.assertEqual((transport.leds[5]["r"], transport.leds[5]["g"], transport.leds[5]["b"]), (12, 34, 56))
            self.assertEqual(transport.per_key_brightness[5], 77)

            # kb snapshot -> kb clear -> kb apply roundtrip
            snap_file = root / "snap.json"
            expected_led5 = (transport.leds[5]["r"], transport.leds[5]["g"], transport.leds[5]["b"])
            out, _ = self._run_cli(["kb", "snapshot", str(snap_file), "--json"])
            self.assertNotIn("Done.", out)
            snap_res = json.loads(out)
            self.assertEqual(snap_res["led_count"], 97)
            self.assertTrue(snap_res["has_per_key_brightness"])

            out, _ = self._run_cli(["kb", "clear", "--json"])
            self.assertNotIn("Done.", out)
            self.assertEqual(json.loads(out), {"cleared": True, "led_count": 97})
            self.assertEqual((transport.leds[5]["r"], transport.leds[5]["g"], transport.leds[5]["b"]), (0, 0, 0))

            out, _ = self._run_cli(["kb", "apply", str(snap_file), "--json"])
            self.assertNotIn("Done.", out)
            apply_res = json.loads(out)
            self.assertTrue(apply_res["applied"])
            self.assertEqual((transport.leds[5]["r"], transport.leds[5]["g"], transport.leds[5]["b"]), expected_led5)

            # kb fill with --restore
            out, _ = self._run_cli(
                ["kb", "fill", "white", "--brightness", "60", "--hold", "0", "--restore", "--json"]
            )
            self.assertNotIn("Done.", out)
            fill_res = json.loads(out)
            self.assertEqual(fill_res["color"], [255, 255, 255])
            self.assertTrue(fill_res["restored"])
            # Previous color restored after fill --restore
            self.assertEqual((transport.leds[5]["r"], transport.leds[5]["g"], transport.leds[5]["b"]), expected_led5)

            # kb demo (controlled monotonic clock so 2 frames run cleanly without sleeping)
            mono_times = iter([0.0, 0.0, 0.05, 0.5])
            with (
                mock.patch.object(cli.time, "monotonic", side_effect=lambda: next(mono_times, 1.0)),
                mock.patch.object(cli.time, "sleep"),
            ):
                out, _ = self._run_cli(["kb", "demo", "--duration", "0.2"])
                self.assertIn("Done.", out)
            self.assertEqual((transport.leds[5]["r"], transport.leds[5]["g"], transport.leds[5]["b"]), expected_led5)

            # ZERO LED matrix interference across EVERY kb command!
            m_cli_reset.assert_not_called()
            m_led_reset.assert_not_called()
            m_led_send.assert_not_called()
            self.assertEqual(transport.eeprom_saves, [])
            self.assertFalse(transport.bootloader_jumped)

    def test_kb_bootloader_requires_confirm_flag_and_never_jumps_without_it(self) -> None:
        transport = _make_grid_aligned_transport(led_count=97, supports_ext=True)

        # Without --confirm: exit code 2, FW16Keyboard never opened, jump never called
        with (
            mock.patch.object(cli, "FW16Keyboard") as m_kb_cls,
            mock.patch.object(cli, "reset_modules") as m_reset,
        ):
            err_buf = io.StringIO()
            with contextlib.redirect_stderr(err_buf):
                with self.assertRaises(SystemExit) as ctx:
                    cli.main(["kb", "bootloader"])
            self.assertEqual(ctx.exception.code, 2)
            self.assertIn("--confirm", err_buf.getvalue())
            m_kb_cls.assert_not_called()
            m_reset.assert_not_called()

        # With --confirm: sends 0xFE + 0xCAFEBABE magic and never touches LED matrix
        with (
            mock.patch.object(
                cli, "FW16Keyboard", side_effect=lambda *a, **kw: khid.FW16Keyboard(transport=transport)
            ),
            mock.patch.object(cli, "reset_modules") as m_reset,
        ):
            out, _ = self._run_cli(["kb", "bootloader", "--confirm"])
            self.assertTrue(transport.bootloader_jumped)
            self.assertIn("RPI-RP2", out)
            m_reset.assert_not_called()

    def test_kb_flash_dry_run_json_returns_valid_report_and_zero_mutations(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = pathlib.Path(tmpdir)
            usb_root, hidraw_root, by_label = _create_fake_usb_env(root)
            uf2_path = root / "synthetic_fw16_ansi.uf2"
            uf2_path.write_bytes(build_synthetic_uf2(num_blocks=4))

            real_preflight = kf.run_preflight_checks

            def fake_preflight(
                from_bootloader: bool = False, **kwargs: Any
            ) -> kf.PreflightReport:
                return real_preflight(
                    from_bootloader=from_bootloader,
                    usb_sysfs_root=usb_root,
                    hidraw_sysfs_root=hidraw_root,
                    by_label_dir=by_label,
                )

            with (
                mock.patch.object(kf, "run_preflight_checks", side_effect=fake_preflight),
                mock.patch.object(kf.shutil, "which", return_value=None),
                mock.patch.object(kf, "try_hid_bootloader") as m_hid,
                mock.patch.object(kf, "try_via_bootloader") as m_via,
                mock.patch.object(kf, "trigger_usb_reset_interface") as m_usb,
                mock.patch.object(kf, "_mount_rp2") as m_mount,
                mock.patch.object(kf.shutil, "copyfile") as m_copy,
                mock.patch.object(kf.os, "sync") as m_sync,
                mock.patch.object(cli, "reset_modules") as m_reset,
            ):
                out, err = self._run_cli(["kb", "flash", str(uf2_path), "--dry-run", "--json"])

            self.assertEqual(err, "")
            self.assertNotIn("Done.", out)
            report = json.loads(out)
            self.assertTrue(report["dry_run"])
            self.assertFalse(report["flashed"])
            self.assertFalse(report["aborted"])
            self.assertEqual(report["uf2"]["num_blocks"], 4)
            self.assertEqual(report["uf2"]["family_id_hex"], "0xe48bff56")
            self.assertTrue(report["preflight"]["ansi_keyboard_present"])
            self.assertEqual(report["preflight"]["errors"], [])

            # Strictly ZERO mutating hardware actions
            m_hid.assert_not_called()
            m_via.assert_not_called()
            m_usb.assert_not_called()
            m_mount.assert_not_called()
            m_copy.assert_not_called()
            m_sync.assert_not_called()
            m_reset.assert_not_called()

    def test_new_creative_keymap_mood_and_mcp_cli_commands(self) -> None:
        # 1. mcp subcommand: exclusive stdout, never calls reset_modules or prints "Done."
        with (
            mock.patch.object(cli, "run_mcp_server") as m_mcp,
            mock.patch.object(cli, "reset_modules") as m_reset,
        ):
            out, err = self._run_cli(["mcp"])
            self.assertEqual(out, "")
            self.assertEqual(err, "")
            m_mcp.assert_called_once_with()
            m_reset.assert_not_called()

        # 2. led art --list, led art heart, led bar 75, text scroll
        with (
            mock.patch.object(cli, "draw_ascii_art", return_value={"width": 9, "height": 34, "lit_pixels": 20, "greyscale": False, "which": "both"}) as m_art,
            mock.patch.object(cli, "draw_progress_bar", return_value={"width": 9, "height": 34, "percent": 75.0, "style": "meter", "which": "both"}) as m_bar,
            mock.patch.object(cli, "scroll_text_on_matrix", return_value=12) as m_scroll,
            mock.patch.object(cli, "reset_modules") as m_reset,
        ):
            out, _ = self._run_cli(["led", "art", "--list", "--json"])
            self.assertNotIn("Done.", out)
            icons = json.loads(out)
            self.assertIn("heart", icons)
            self.assertIn("framework", icons)
            m_art.assert_not_called()
            m_reset.assert_not_called()

            out, _ = self._run_cli(["led", "art", "heart", "--json"])
            self.assertEqual(json.loads(out)["lit_pixels"], 20)
            m_art.assert_called_once()
            m_reset.assert_not_called()

            out, _ = self._run_cli(["led", "bar", "75", "--style", "meter", "--json"])
            self.assertEqual(json.loads(out)["percent"], 75.0)
            m_bar.assert_called_once()
            m_reset.assert_not_called()

            self._run_cli(["text", "scroll", "HI", "--direction", "horizontal", "--speed", "0", "--loops", "1"])
            m_scroll.assert_called_once()
            m_reset.assert_called_once()

        # 3. kb leds key_name, kb set-key SPACE, kb set-keys WASD/ESC, kb mood --list & cyberpunk
        transport = FakeHidTransport(led_count=97, supports_ext=True)

        def make_kb(*args: Any, **kwargs: Any) -> khid.FW16Keyboard:
            transport.closed = False
            return khid.FW16Keyboard(transport=transport)

        with (
            mock.patch.object(cli, "FW16Keyboard", side_effect=make_kb),
            mock.patch.object(cli, "reset_modules") as m_reset,
        ):
            out, _ = self._run_cli(["kb", "leds", "--json"])
            leds_data = json.loads(out)
            self.assertEqual(len(leds_data), 97)
            self.assertEqual(leds_data[0]["key_name"], "ESC")
            for idx in range(86, 92):
                self.assertEqual(leds_data[idx]["key_name"], "SPACE")

            out, _ = self._run_cli(["kb", "set-key", "SPACE", "amber", "--json"])
            res = json.loads(out)
            self.assertEqual(res["indices"], [86, 87, 88, 89, 90, 91])
            for idx in range(86, 92):
                self.assertEqual(
                    (transport.leds[idx]["r"], transport.leds[idx]["g"], transport.leds[idx]["b"]),
                    (255, 140, 20),
                )

            out, _ = self._run_cli(["kb", "set-keys", '{"WASD": "cyan", "ESC": "red"}', "--json"])
            res = json.loads(out)
            self.assertEqual(res["updated"], 6)  # W, A, S, D + ESC (0, 1)
            self.assertEqual(
                (transport.leds[35]["r"], transport.leds[35]["g"], transport.leds[35]["b"]),
                (0, 220, 255),
            )
            self.assertEqual(
                (transport.leds[0]["r"], transport.leds[0]["g"], transport.leds[0]["b"]),
                (255, 0, 0),
            )

            out, _ = self._run_cli(["kb", "mood", "--list", "--json"])
            moods = json.loads(out)
            self.assertIn("cyberpunk", moods)
            self.assertIn("nightlight", moods)

            out, _ = self._run_cli(["kb", "mood", "cyberpunk", "--json"])
            mood_res = json.loads(out)
            self.assertEqual(mood_res["preset"], "cyberpunk")

            # Verify zero LED matrix resets and zero EEPROM saves
            m_reset.assert_not_called()
            self.assertEqual(transport.eeprom_saves, [])
            for pkt in transport.written_packets:
                if pkt[1] == khid.CMD_SET_MODE:
                    self.assertEqual(pkt[7], 0)
                elif pkt[1] == khid.CMD_EXT_SET_UNIVERSAL_BRIGHTNESS:
                    self.assertEqual(pkt[3], 0)


if __name__ == "__main__":
    unittest.main()
