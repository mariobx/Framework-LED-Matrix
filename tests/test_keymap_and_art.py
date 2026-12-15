"""Hardware-free unit tests for 97-LED ANSI keymap and LED matrix creative art utilities."""

from __future__ import annotations

import json
import math
import threading
import time
import unittest
from unittest import mock

from framework_led_matrix.core import keyboard_keymap as km
from framework_led_matrix.core import led_commands
from framework_led_matrix.core.led_commands import HEIGHT, WIDTH
from framework_led_matrix.utils import matrix_art as ma


class TestKeyboardKeymap(unittest.TestCase):
    """Exact 97-LED Framework 16 ANSI mapping, selector resolution, and layout helpers."""

    def test_exact_97_led_full_coverage_zero_gaps_zero_overlaps(self) -> None:
        self.assertEqual(km.ANSI_LED_COUNT, 97)
        self.assertEqual(len(km.ANSI_LED_TO_KEY), 97)
        self.assertEqual(set(km.ANSI_LED_TO_KEY.keys()), set(range(97)))

        all_indices: list[int] = []
        for key_name, leds in km.ANSI_KEY_TO_LEDS.items():
            self.assertGreater(len(leds), 0, f"Key {key_name!r} has empty LED tuple")
            for idx in leds:
                all_indices.append(idx)
                self.assertEqual(km.ANSI_LED_TO_KEY[idx], key_name)

        # Zero overlaps and zero gaps across 0..96
        self.assertEqual(len(all_indices), 97)
        self.assertEqual(len(set(all_indices)), 97)
        self.assertEqual(set(all_indices), set(range(97)))

    def test_exact_multi_led_wide_key_expansions(self) -> None:
        expected_wide: dict[str, list[int]] = {
            "SPACE": [86, 87, 88, 89, 90, 91],
            "RSHIFT": [76, 77, 78, 79],
            "LSHIFT": [63, 64, 65],
            "CAPS": [47, 48, 49],
            "TAB": [32, 33],
            "ENTER": [61, 62],
            "BACKSPACE": [30, 31],
            "LCTRL": [81, 82],
            "ESC": [0, 1],
            "F11": [12, 13],
            "F12": [14, 15],
        }
        actual_wide = {
            key: list(leds) for key, leds in km.ANSI_KEY_TO_LEDS.items() if len(leds) > 1
        }
        self.assertEqual(actual_wide, expected_wide)

        for key_name, expected_leds in expected_wide.items():
            with self.subTest(key=key_name):
                self.assertEqual(list(km.ANSI_KEY_TO_LEDS[key_name]), expected_leds)
                self.assertEqual(km.resolve_key_selector(key_name), expected_leds)
                self.assertEqual(km.resolve_key_selector(key_name.lower()), expected_leds)

    def test_resolve_key_selector_int_and_digit_strings_backwards_compat(self) -> None:
        for idx in (0, 1, 9, 18, 42, 86, 96):
            with self.subTest(idx=idx):
                self.assertEqual(km.resolve_key_selector(idx), [idx])
                self.assertEqual(km.resolve_key_selector(str(idx)), [idx])
                self.assertEqual(km.resolve_key_selector(f"  {idx}  "), [idx])

    def test_resolve_key_selector_explicit_number_row_selectors(self) -> None:
        # KEY_1 / NUM1 / DIGIT1 / key:1 -> physical key "1" (LED 18)
        for sel in ("KEY_1", "KEY1", "NUM_1", "NUM1", "DIGIT_1", "DIGIT1", "key:1", "KEY:1", "num1"):
            with self.subTest(selector=sel):
                self.assertEqual(km.resolve_key_selector(sel), [18])

        # KEY_0 / NUM0 / DIGIT0 / key:0 -> physical key "0" (LED 27)
        for sel in ("KEY_0", "KEY0", "NUM_0", "NUM0", "DIGIT_0", "DIGIT0", "key:0", "Key:0"):
            with self.subTest(selector=sel):
                self.assertEqual(km.resolve_key_selector(sel), [27])

        # Verify every digit 1..9 -> 18..26 and 0 -> 27
        expected_digits = {str(d): [17 + d] for d in range(1, 10)}
        expected_digits["0"] = [27]
        for digit, expected in expected_digits.items():
            for prefix in ("KEY_", "NUM", "DIGIT", "key:"):
                with self.subTest(selector=f"{prefix}{digit}"):
                    self.assertEqual(km.resolve_key_selector(f"{prefix}{digit}"), expected)

    def test_resolve_key_selector_names_symbols_and_aliases(self) -> None:
        cases: list[tuple[str, list[int]]] = [
            ("W", [35]),
            ("w", [35]),
            ("SPACEBAR", [86, 87, 88, 89, 90, 91]),
            ("spc", [86, 87, 88, 89, 90, 91]),
            (" ", [86, 87, 88, 89, 90, 91]),
            ("key: ", [86, 87, 88, 89, 90, 91]),
            ("SHIFT", [63, 64, 65, 76, 77, 78, 79]),
            ("CTRL", [81, 82, 93]),
            ("control", [81, 82, 93]),
            ("ALT", [85, 92]),
            ("MUTE", [2]),
            (",", [73]),
            ("key:,", [73]),
            ("-", [28]),
            ("dash", [28]),
            ("`", [17]),
            ("~", [17]),
            ("=", [29]),
            ("[", [44]),
            ("]", [45]),
            ("\\", [46]),
            (";", [59]),
            ("'", [60]),
            (".", [74]),
            ("/", [75]),
            ("ESCAPE", [0, 1]),
            ("RETURN", [61, 62]),
            ("DELETE", [16]),
            ("BSPC", [30, 31]),
            ("CAPSLOCK", [47, 48, 49]),
            ("left-shift", [63, 64, 65]),
            ("right_ctrl", [93]),
            ("FRAMEWORK", [84]),
            ("WIN", [84]),
            ("CMD", [84]),
            ("UP_ARROW", [80]),
            ("BRIGHT_UP", [9]),
            ("VOL_DOWN", [3]),
        ]
        for selector, expected in cases:
            with self.subTest(selector=selector):
                self.assertEqual(km.resolve_key_selector(selector), expected)

    def test_resolve_key_selector_zones_and_rows(self) -> None:
        self.assertEqual(km.resolve_key_selector("WASD"), [35, 50, 51, 52])
        self.assertEqual(km.resolve_key_selector("wasd"), [35, 50, 51, 52])
        self.assertEqual(km.resolve_key_selector("ESDF"), [36, 51, 52, 53])
        self.assertEqual(km.resolve_key_selector("ARROWS"), [80, 95, 94, 96])
        self.assertEqual(km.resolve_key_selector("HJKL"), [55, 56, 57, 58])
        self.assertEqual(km.resolve_key_selector("VIM"), [55, 56, 57, 58])

        frow = list(range(2, 16))
        for alias in ("F-ROW", "FROW", "F_ROW", "f-row", "FUNCTION"):
            self.assertEqual(km.resolve_key_selector(alias), frow)

        numbers = list(range(18, 28))
        for alias in ("NUMBERS", "NUMROW", "NUM-ROW"):
            self.assertEqual(km.resolve_key_selector(alias), numbers)

        alpha = km.resolve_key_selector("ALPHA")
        self.assertEqual(len(alpha), 26)
        self.assertEqual(alpha, km.resolve_key_selector("LETTERS"))
        self.assertEqual(
            set(alpha),
            {km.ANSI_KEY_TO_LEDS[chr(c)][0] for c in range(ord("A"), ord("Z") + 1)},
        )

        self.assertEqual(km.resolve_key_selector("TOP_ROW"), km.resolve_key_selector("QWERTY"))
        self.assertEqual(len(km.resolve_key_selector("HOME_ROW")), 9)
        self.assertEqual(len(km.resolve_key_selector("BOTTOM_ROW")), 7)

        mods = km.resolve_key_selector("MODIFIERS")
        self.assertEqual(mods, km.resolve_key_selector("MODS"))
        self.assertIn(0, mods)   # ESC
        self.assertIn(16, mods)  # DEL
        self.assertIn(63, mods)  # LSHIFT
        self.assertIn(79, mods)  # RSHIFT

        expected_rows = {
            "ROW0": list(range(0, 17)),
            "ROW1": list(range(17, 32)),
            "ROW2": list(range(32, 47)),
            "ROW3": list(range(47, 63)),
            "ROW4": list(range(63, 80)),
            "ROW5": list(range(80, 97)),
        }
        row_union: list[int] = []
        for idx, (row_name, expected) in enumerate(expected_rows.items()):
            self.assertEqual(km.resolve_key_selector(row_name), expected)
            self.assertEqual(km.resolve_key_selector(f"ROW_{idx}"), expected)
            row_union.extend(expected)
        self.assertEqual(row_union, list(range(97)))

        all_leds = km.resolve_key_selector("ALL")
        self.assertEqual(len(all_leds), 97)
        self.assertEqual(all_leds, list(range(97)))
        self.assertEqual(km.resolve_key_selector("ALL", led_count=12), list(range(12)))

    def test_resolve_key_selector_ranges_and_deduplicated_combos(self) -> None:
        self.assertEqual(km.resolve_key_selector("0-16"), list(range(0, 17)))
        self.assertEqual(km.resolve_key_selector("5-5"), [5])
        self.assertEqual(km.resolve_key_selector("10 - 12"), [10, 11, 12])

        self.assertEqual(km.resolve_key_selector("F1-F12"), list(range(2, 16)))
        self.assertEqual(km.resolve_key_selector("f1-f4"), [2, 3, 4, 5])
        self.assertEqual(km.resolve_key_selector("F11-F12"), [12, 13, 14, 15])

        self.assertEqual(km.resolve_key_selector("W,A,S,D"), [35, 50, 51, 52])
        self.assertEqual(
            km.resolve_key_selector("ESC,SPACE,ESC"),
            [0, 1, 86, 87, 88, 89, 90, 91],
        )
        self.assertEqual(
            km.resolve_key_selector("F1-F2,0-2,WASD,W"),
            [2, 3, 0, 1, 35, 50, 51, 52],
        )
        self.assertEqual(
            km.resolve_key_selector("key:1, key:0, SPACE"),
            [18, 27, 86, 87, 88, 89, 90, 91],
        )

    def test_resolve_key_selector_error_handling(self) -> None:
        invalid_selectors: list[object] = [
            "",
            "   ",
            "NOT_A_KEY",
            "key:",
            "key:   ",
            "key:NOT_A_KEY",
            "W,,A",
            "W,",
            ",W",
            -1,
            "-1",
            "-42",
            97,
            "97",
            200,
            "16-0",
            "0-97",
            "95-100",
            "F12-F1",
            "F0-F5",
            "F1-F13",
            True,
            False,
            None,
            3.14,
            ["W"],
        ]
        for bad in invalid_selectors:
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    km.resolve_key_selector(bad)  # type: ignore[arg-type]

        # Out of range for smaller led_count
        with self.assertRaises(ValueError):
            km.resolve_key_selector(10, led_count=10)
        with self.assertRaises(ValueError):
            km.resolve_key_selector("10", led_count=10)
        with self.assertRaises(ValueError):
            km.resolve_key_selector("SPACE", led_count=10)

        # Invalid led_count values
        for bad_count in (0, -1, True, False):
            with self.subTest(led_count=bad_count):
                with self.assertRaises(ValueError):
                    km.resolve_key_selector("0", led_count=bad_count)  # type: ignore[arg-type]

    def test_keycode_to_name_and_led_index_to_key_name(self) -> None:
        self.assertEqual(km.keycode_to_name(0x04), "A")
        self.assertEqual(km.keycode_to_name(0x1D), "Z")
        self.assertEqual(km.keycode_to_name(0x1E), "1")
        self.assertEqual(km.keycode_to_name(0x27), "0")
        self.assertEqual(km.keycode_to_name(0x28), "ENTER")
        self.assertEqual(km.keycode_to_name(0x29), "ESC")
        self.assertEqual(km.keycode_to_name(0x2C), "SPACE")
        self.assertEqual(km.keycode_to_name(0x3A), "F1")
        self.assertEqual(km.keycode_to_name(0x45), "F12")
        self.assertEqual(km.keycode_to_name(0xE0), "LCTRL")
        self.assertEqual(km.keycode_to_name(0xE5), "RSHIFT")

        for unmapped in (0x00, 0xFF, -1, 999, True, False, "A", None):
            self.assertIsNone(km.keycode_to_name(unmapped))  # type: ignore[arg-type]

        for idx in range(97):
            self.assertEqual(km.led_index_to_key_name(idx), km.ANSI_LED_TO_KEY[idx])
        self.assertEqual(km.led_index_to_key_name(0), "ESC")
        for idx in range(86, 92):
            self.assertEqual(km.led_index_to_key_name(idx), "SPACE")

        # Fallback outside standard 0..96 range
        self.assertEqual(km.led_index_to_key_name(100, keycode=0x04), "A")
        self.assertEqual(km.led_index_to_key_name(100, keycode=0x00), "LED_100")
        self.assertEqual(km.led_index_to_key_name(100), "LED_100")

        for bad_idx in (-1, True, False, "0"):
            with self.assertRaises(ValueError):
                km.led_index_to_key_name(bad_idx)  # type: ignore[arg-type]

    def test_list_available_zones_and_describe_keyboard_layout(self) -> None:
        zones = km.list_available_zones()
        self.assertEqual(set(zones.keys()), set(km.KEY_ZONES.keys()))
        self.assertEqual(zones["ALL"], list(range(97)))
        self.assertEqual(zones["WASD"], [35, 50, 51, 52])
        for zone_name, leds in zones.items():
            self.assertGreater(len(leds), 0, f"Zone {zone_name!r} empty")
            self.assertTrue(all(0 <= i < 97 for i in leds))

        # Mutating returned zone list does not corrupt future calls
        zones["WASD"].append(999)
        self.assertEqual(km.list_available_zones()["WASD"], [35, 50, 51, 52])

        layout = km.describe_keyboard_layout()
        # Verify JSON serializable
        encoded = json.dumps(layout)
        self.assertIsInstance(encoded, str)

        self.assertEqual(layout["layout"], "framework16_ansi")
        self.assertEqual(layout["led_count"], 97)
        self.assertEqual(layout["key_count"], len(km.ANSI_KEY_TO_LEDS))
        self.assertEqual(set(layout["rows"].keys()), {f"ROW{i}" for i in range(6)})
        self.assertEqual(layout["wide_keys"]["SPACE"], [86, 87, 88, 89, 90, 91])
        self.assertEqual(layout["wide_keys"]["RSHIFT"], [76, 77, 78, 79])
        self.assertEqual(len(layout["key_to_leds"]), len(km.ANSI_KEY_TO_LEDS))
        self.assertIn("WASD", layout["zones"])
        self.assertIn("VIM", layout["zone_aliases"])
        self.assertIn("SHIFT", layout["shorthand_aliases"])
        self.assertIsInstance(layout["selector_syntax"], str)


class TestMatrixArt(unittest.TestCase):
    """Preset icons, binary & greyscale ASCII art, progress bars, and marquee scrolling."""

    def setUp(self) -> None:
        self._prev_log_verbose = led_commands.log.verbose
        led_commands.log.verbose = False

    def tearDown(self) -> None:
        led_commands.log.verbose = self._prev_log_verbose

    def test_all_15_preset_icons_parse_to_valid_34x9_binary_matrices(self) -> None:
        self.assertEqual(len(ma.PRESET_ICONS), 15)

        for name in ma.PRESET_ICONS:
            with self.subTest(preset=name):
                mono, grey, is_greyscale = ma.parse_ascii_art(name)
                self.assertFalse(is_greyscale)
                self.assertEqual(len(mono), HEIGHT)
                self.assertEqual(len(grey), HEIGHT)

                lit = 0
                for r in range(HEIGHT):
                    self.assertEqual(len(mono[r]), WIDTH)
                    self.assertEqual(len(grey[r]), WIDTH)
                    for c in range(WIDTH):
                        self.assertIn(mono[r][c], (0, 1))
                        self.assertEqual(grey[r][c], 255 if mono[r][c] else 0)
                        lit += mono[r][c]
                self.assertGreater(lit, 0, f"Preset {name!r} has zero lit pixels")

        # Case / whitespace / hyphen normalization
        mono_a, _, _ = ma.parse_ascii_art("arrow_up")
        mono_b, _, _ = ma.parse_ascii_art("  ARROW-UP  ")
        self.assertEqual(mono_a, mono_b)

    def test_parse_ascii_art_binary_symbols_centering_and_clipping(self) -> None:
        # Multiline string with #, ., *, _, and surrounding blank lines
        multiline = "\n\n#.*_\n_@Xo\n"
        mono_c, grey_c, is_grey_c = ma.parse_ascii_art(multiline, height=6, width=6, center=True)
        self.assertFalse(is_grey_c)
        # Stripped rows: 2x4 centered in 6x6 -> row_offset=2, col_offset=1
        expected_c = [
            [0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0],
            [0, 1, 0, 1, 0, 0],
            [0, 0, 1, 1, 1, 0],
            [0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0],
        ]
        self.assertEqual(mono_c, expected_c)
        self.assertEqual(grey_c, [[255 if v else 0 for v in row] for row in expected_c])

        # List of strings, uncentered (top-left)
        list_art = ["#*._", " +0x"]
        mono_tl, _, is_grey_tl = ma.parse_ascii_art(list_art, height=4, width=5, center=False)
        self.assertFalse(is_grey_tl)
        self.assertEqual(
            mono_tl,
            [
                [1, 1, 0, 0, 0],
                [0, 1, 0, 1, 0],
                [0, 0, 0, 0, 0],
                [0, 0, 0, 0, 0],
            ],
        )

        # Oversized art clips safely without IndexError (centered & uncentered)
        oversized = ["#" * 15 for _ in range(40)]
        for centered in (True, False):
            mono_ov, grey_ov, is_grey_ov = ma.parse_ascii_art(
                oversized, height=HEIGHT, width=WIDTH, center=centered
            )
            self.assertFalse(is_grey_ov)
            self.assertEqual(len(mono_ov), HEIGHT)
            self.assertTrue(all(len(row) == WIDTH for row in mono_ov))
            self.assertEqual(sum(sum(row) for row in mono_ov), HEIGHT * WIDTH)
            self.assertEqual(grey_ov[0][0], 255)

        # Empty inputs
        for empty_art in ("", [], ["", ""]):
            mono_e, grey_e, is_grey_e = ma.parse_ascii_art(empty_art)
            self.assertFalse(is_grey_e)
            self.assertEqual(len(mono_e), HEIGHT)
            self.assertEqual(sum(sum(row) for row in mono_e), 0)
            self.assertEqual(sum(sum(row) for row in grey_e), 0)

        # Invalid inputs
        with self.assertRaises(ValueError):
            ma.parse_ascii_art(12345)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            ma.parse_ascii_art(["###", 42])  # type: ignore[list-item]
        with self.assertRaises(ValueError):
            ma.parse_ascii_art("###", height=0)
        with self.assertRaises(ValueError):
            ma.parse_ascii_art("###", width=-1)

    def test_parse_greyscale_digits_and_draw_ascii_art_dispatch(self) -> None:
        mono, grey, is_greyscale = ma.parse_ascii_art(
            "0123456789", height=1, width=10, center=False
        )
        self.assertTrue(is_greyscale)
        expected_grey = [int(round(d * 255 / 9)) for d in range(10)]
        self.assertEqual(grey[0], expected_grey)
        self.assertEqual(grey[0][0], 0)
        self.assertEqual(grey[0][9], 255)
        self.assertEqual(mono[0], [0, 1, 1, 1, 1, 1, 1, 1, 1, 1])

        # Only '0' and '9' stays on the fast binary path (is_greyscale == False)
        _, grey_09, is_grey_09 = ma.parse_ascii_art("0909", height=1, width=4, center=False)
        self.assertFalse(is_grey_09)
        self.assertEqual(grey_09[0], [0, 255, 0, 255])

        # draw_ascii_art dispatches greyscale -> draw_greyscale_on_board
        with (
            mock.patch.object(ma, "draw_greyscale_on_board") as mock_grey,
            mock.patch.object(ma, "draw_matrix_on_board") as mock_bw,
            mock.patch.object(ma, "log"),
        ):
            res_grey = ma.draw_ascii_art("0369\n1479", which="left", center=True)
            mock_grey.assert_called_once()
            mock_bw.assert_not_called()
            sent_matrix = mock_grey.call_args.args[0]
            self.assertEqual(mock_grey.call_args.kwargs["which"], "left")
            self.assertEqual(len(sent_matrix), HEIGHT)
            self.assertEqual(len(sent_matrix[0]), WIDTH)
            self.assertTrue(res_grey["greyscale"])
            self.assertEqual(res_grey["which"], "left")
            self.assertEqual(res_grey["lit_pixels"], 7)

            mock_grey.reset_mock()
            mock_bw.reset_mock()

            # draw_ascii_art dispatches binary / preset -> draw_matrix_on_board
            res_bin = ma.draw_ascii_art("heart", which="right", center=True)
            mock_bw.assert_called_once()
            mock_grey.assert_not_called()
            self.assertEqual(mock_bw.call_args.kwargs["which"], "right")
            self.assertFalse(res_bin["greyscale"])
            self.assertEqual(res_bin["which"], "right")
            self.assertGreater(res_bin["lit_pixels"], 0)

            with self.assertRaises(ValueError):
                ma.draw_ascii_art("heart", which="middle")

    def test_render_and_draw_progress_bar_all_styles_and_clamping(self) -> None:
        # 0% and clamped -10% -> all zero across all 3 styles
        for style in ("vertical", "center", "meter"):
            zero = ma.render_progress_bar(0, style=style)
            neg = ma.render_progress_bar(-10, style=style)
            self.assertEqual(zero, neg)
            self.assertEqual(len(zero), HEIGHT)
            self.assertEqual(sum(sum(row) for row in zero), 0)

        # 100% and clamped 150% -> identical full bar across all 3 styles
        for style in ("vertical", "center", "meter"):
            full = ma.render_progress_bar(100, style=style)
            over = ma.render_progress_bar(150, style=style)
            self.assertEqual(full, over)
            self.assertTrue(all(all(px > 0 for px in row) for row in full))

        # 50% geometry checks (filled_rows = round(0.5 * 34) = 17)
        vert_50 = ma.render_progress_bar(50, style="vertical")
        self.assertTrue(all(all(px == 0 for px in vert_50[r]) for r in range(0, 17)))
        self.assertTrue(all(all(px == 1 for px in vert_50[r]) for r in range(17, 34)))

        center_50 = ma.render_progress_bar(50, style="center")
        # start_row = (34 - 17) // 2 = 8, rows 8..24 lit (17 rows)
        self.assertTrue(all(all(px == 0 for px in center_50[r]) for r in range(0, 8)))
        self.assertTrue(all(all(px == 1 for px in center_50[r]) for r in range(8, 25)))
        self.assertTrue(all(all(px == 0 for px in center_50[r]) for r in range(25, 34)))

        meter_50 = ma.render_progress_bar(50, style="meter")
        self.assertTrue(all(all(px == 0 for px in meter_50[r]) for r in range(0, 17)))
        # Bottom row (33) starts at base_level=40, top lit tip (row 17) reaches 255
        self.assertEqual(meter_50[33][0], 40)
        self.assertEqual(meter_50[17][0], 255)
        for r in range(33, 17, -1):
            self.assertLess(meter_50[r][0], meter_50[r - 1][0])

        # Single-row meter tip is full brightness (255)
        meter_tiny = ma.render_progress_bar(1, style="meter")
        self.assertEqual(meter_tiny[33][0], 255)
        self.assertEqual(meter_tiny[32][0], 0)

        # draw_progress_bar dispatch
        with (
            mock.patch.object(ma, "draw_greyscale_on_board") as mock_grey,
            mock.patch.object(ma, "draw_matrix_on_board") as mock_bw,
            mock.patch.object(ma, "log"),
        ):
            r_vert = ma.draw_progress_bar(150, style="vertical", which="both")
            mock_bw.assert_called_once()
            mock_grey.assert_not_called()
            self.assertEqual(r_vert["percent"], 100.0)
            self.assertFalse(r_vert["greyscale"])
            self.assertEqual(r_vert["lit_pixels"], HEIGHT * WIDTH)

            mock_bw.reset_mock()
            r_meter = ma.draw_progress_bar(-10, style="meter", which="left")
            mock_grey.assert_called_once()
            mock_bw.assert_not_called()
            self.assertEqual(r_meter["percent"], 0.0)
            self.assertTrue(r_meter["greyscale"])
            self.assertEqual(r_meter["lit_pixels"], 0)

        # Validation errors
        with self.assertRaises(ValueError):
            ma.render_progress_bar(50, style="diagonal")
        with self.assertRaises(ValueError):
            ma.render_progress_bar(math.nan)
        with self.assertRaises(ValueError):
            ma.render_progress_bar(True)  # type: ignore[arg-type]

    def test_generate_scroll_frames_horizontal_vertical_empty_and_errors(self) -> None:
        # Empty & whitespace return single all-zero matrix
        for empty in ("", "   ", "\t  "):
            frames = ma.generate_scroll_frames(empty)
            self.assertEqual(len(frames), 1)
            self.assertEqual(len(frames[0]), HEIGHT)
            self.assertEqual(len(frames[0][0]), WIDTH)
            self.assertEqual(sum(sum(r) for r in frames[0]), 0)

        # Horizontal scrolling
        h_frames = ma.generate_scroll_frames("HI", direction="horizontal", step=1)
        self.assertGreater(len(h_frames), WIDTH)
        self.assertTrue(all(len(f) == HEIGHT and len(f[0]) == WIDTH for f in h_frames))
        self.assertTrue(any(sum(sum(r) for r in f) > 0 for f in h_frames))
        # All pixel values are strictly binary 0/1
        for frame in h_frames:
            for row in frame:
                self.assertTrue(all(px in (0, 1) for px in row))

        h_step2 = ma.generate_scroll_frames("HI", direction="horizontal", step=2)
        self.assertLess(len(h_step2), len(h_frames))

        # Vertical scrolling (90-degree rotated, bottom -> top)
        v_frames = ma.generate_scroll_frames("HI", direction="vertical", step=1)
        self.assertGreater(len(v_frames), HEIGHT)
        self.assertTrue(all(len(f) == HEIGHT and len(f[0]) == WIDTH for f in v_frames))
        lit_indices = [i for i, f in enumerate(v_frames) if sum(sum(r) for r in f) > 0]
        self.assertGreater(len(lit_indices), 2)

        # First lit frame appears near bottom; later lit frame has pixels near top
        first_lit_rows = [
            r for r in range(HEIGHT) if any(v_frames[lit_indices[0]][r])
        ]
        last_lit_rows = [
            r for r in range(HEIGHT) if any(v_frames[lit_indices[-1]][r])
        ]
        self.assertGreater(min(first_lit_rows), max(last_lit_rows))

        # Validation errors
        with self.assertRaises(ValueError):
            ma.generate_scroll_frames("HI", direction="diagonal")
        with self.assertRaises(ValueError):
            ma.generate_scroll_frames("HI", step=0)
        with self.assertRaises(ValueError):
            ma.generate_scroll_frames("HI", step=-2)
        with self.assertRaises(ValueError):
            ma.generate_scroll_frames("HI", step=True)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            ma.generate_scroll_frames("HI", padding=-1)
        with self.assertRaises(ValueError):
            ma.generate_scroll_frames(123)  # type: ignore[arg-type]

    def test_scroll_text_on_matrix_loops_and_immediate_stop_event(self) -> None:
        expected_frames = ma.generate_scroll_frames("OK", direction="horizontal", step=2)
        self.assertGreater(len(expected_frames), 2)

        with mock.patch.object(ma, "draw_matrix_on_board") as mock_draw:
            # loops=1
            count1 = ma.scroll_text_on_matrix(
                "OK", direction="horizontal", speed_sec=0, loops=1, which="left", step=2
            )
            self.assertEqual(count1, len(expected_frames))
            self.assertEqual(mock_draw.call_count, len(expected_frames))
            self.assertTrue(
                all(call.kwargs["which"] == "left" for call in mock_draw.call_args_list)
            )

            # loops=2
            mock_draw.reset_mock()
            count2 = ma.scroll_text_on_matrix(
                "OK", direction="horizontal", speed_sec=0, loops=2, which="both", step=2
            )
            self.assertEqual(count2, 2 * len(expected_frames))
            self.assertEqual(mock_draw.call_count, 2 * len(expected_frames))

            # loops=0 renders nothing
            mock_draw.reset_mock()
            self.assertEqual(
                ma.scroll_text_on_matrix("OK", speed_sec=0, loops=0, step=2), 0
            )
            mock_draw.assert_not_called()

            # Pre-set stop_event returns 0 immediately without drawing
            mock_draw.reset_mock()
            stop_pre = threading.Event()
            stop_pre.set()
            rendered_pre = ma.scroll_text_on_matrix(
                "OK", speed_sec=5.0, loops=None, step=2, stop_event=stop_pre
            )
            self.assertEqual(rendered_pre, 0)
            mock_draw.assert_not_called()

            # Cancelling mid-wait via stop_event wakes instantaneously (not after 5s)
            mock_draw.reset_mock()
            stop_mid = threading.Event()
            first_drawn = threading.Event()

            def _on_draw(frame: list[list[int]], which: str = "both") -> None:
                first_drawn.set()

            mock_draw.side_effect = _on_draw

            result_holder: list[int] = []

            def _runner() -> None:
                result_holder.append(
                    ma.scroll_text_on_matrix(
                        "OK",
                        direction="horizontal",
                        speed_sec=5.0,
                        loops=None,
                        step=2,
                        stop_event=stop_mid,
                    )
                )

            t0 = time.monotonic()
            worker = threading.Thread(target=_runner)
            worker.start()
            self.assertTrue(first_drawn.wait(timeout=2.0))
            stop_mid.set()
            worker.join(timeout=2.0)
            elapsed = time.monotonic() - t0

            self.assertFalse(worker.is_alive())
            self.assertLess(elapsed, 1.0)
            self.assertEqual(result_holder, [1])

        # Validation errors
        with self.assertRaises(ValueError):
            ma.scroll_text_on_matrix("OK", speed_sec=-0.1)
        with self.assertRaises(ValueError):
            ma.scroll_text_on_matrix("OK", speed_sec=math.nan)
        with self.assertRaises(ValueError):
            ma.scroll_text_on_matrix("OK", loops=-1)
        with self.assertRaises(ValueError):
            ma.scroll_text_on_matrix("OK", which="center")


if __name__ == "__main__":
    unittest.main()
