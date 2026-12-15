"""Comprehensive unit tests for math_engine, text_rendering, and anagrams (zero hardware/network)."""

from __future__ import annotations

import math
import unittest
from unittest import mock

import numpy as np

from framework_led_matrix.core import led_commands, math_engine
from framework_led_matrix.core.math_engine import (
    REGULAR_OPERATIONS,
    create_graph_with_horizontal_x_axis,
    create_graph_with_vertical_x_axis,
    pick_largest_graph,
    ridiculously_safe_round,
    safe_arccosh,
    safe_arctanh,
    unguessable_constant,
)
from framework_led_matrix.utils import anagrams as anagrams_mod
from framework_led_matrix.utils import text_rendering
from framework_led_matrix.utils.anagrams import anagrams, draw_anagram_on_matrix
from framework_led_matrix.utils.text_rendering import (
    draw_text_horizontal,
    draw_text_vertical,
    get_font_size,
    get_matrix_from_text_horizontal,
    get_matrix_from_text_vertical,
)


def _assert_valid_matrix_34x9(test_case: unittest.TestCase, matrix: list[list[int]]) -> None:
    """Asserts ``matrix`` is a 34x9 binary list-of-lists."""
    test_case.assertIsInstance(matrix, list)
    test_case.assertEqual(len(matrix), led_commands.HEIGHT)
    for row in matrix:
        test_case.assertIsInstance(row, list)
        test_case.assertEqual(len(row), led_commands.WIDTH)
        for cell in row:
            test_case.assertIn(cell, (0, 1))


class TestMathEngine(unittest.TestCase):
    """Tests for safe math wrappers, rounding, and 34x9 LED matrix graph generators."""

    def setUp(self) -> None:
        self._log_patcher = mock.patch.object(led_commands.log, "verbose", False)
        self._log_patcher.start()

    def tearDown(self) -> None:
        self._log_patcher.stop()

    def test_safe_arctanh_scalars_and_1d_numpy_arrays(self) -> None:
        # Scalar float inputs (inside, on, and outside (-1, 1) domain)
        for val in (-100.0, -1.0, -0.5, 0.0, 0.5, 1.0, 100.0):
            res = safe_arctanh(val)
            self.assertTrue(np.isfinite(res), f"Expected finite result for {val}, got {res}")
        self.assertAlmostEqual(float(safe_arctanh(0.0)), 0.0, places=7)
        self.assertAlmostEqual(float(safe_arctanh(0.5)), math.atanh(0.5), places=7)

        # Regression test: 1D NumPy array must NOT raise TypeError from float(array)
        xs = np.linspace(-10.0, 10.0, 50)
        arr_res = safe_arctanh(xs)
        self.assertIsInstance(arr_res, np.ndarray)
        self.assertEqual(arr_res.shape, xs.shape)
        self.assertTrue(np.all(np.isfinite(arr_res)))
        self.assertFalse(np.isnan(arr_res).any())

    def test_regular_operations_arccosh_handles_negative_and_sub_one(self) -> None:
        arccosh_fn = REGULAR_OPERATIONS["arccosh"]

        # Scalar inputs <= 1.0 clamp to 1.0 -> arccosh(1.0) == 0.0
        for x in (-10.0, -1.0, 0.0, 0.5, 0.999, 1.0):
            y = arccosh_fn(x)
            self.assertTrue(np.isfinite(y))
            self.assertFalse(np.isnan(y))
            self.assertAlmostEqual(float(y), 0.0, places=7)

        # Array input spanning negative, sub-1, and > 1 values
        xs = np.array([-10.0, -2.5, 0.0, 0.5, 1.0, 2.0, 5.0])
        ys = arccosh_fn(xs)
        self.assertEqual(ys.shape, xs.shape)
        self.assertFalse(np.isnan(ys).any())
        self.assertTrue(np.all(np.isfinite(ys)))
        np.testing.assert_allclose(ys[:5], np.zeros(5), atol=1e-7)
        np.testing.assert_allclose(ys[5:], np.arccosh(xs[5:]), rtol=1e-6)
        # Also verify direct safe_arccosh matches
        np.testing.assert_allclose(safe_arccosh(xs), ys)

    def test_every_regular_operation_evaluates_cleanly_on_linspace(self) -> None:
        xs = np.linspace(-10.0, 10.0, 50)
        self.assertGreater(len(REGULAR_OPERATIONS), 0)

        for name, fn in REGULAR_OPERATIONS.items():
            with self.subTest(operation=name):
                ys = fn(xs)
                arr = np.asarray(ys)
                self.assertEqual(arr.shape, (50,))
                self.assertFalse(np.isnan(arr).any(), f"{name} produced NaN")
                self.assertTrue(np.all(np.isfinite(arr)), f"{name} produced Inf")

    def test_ridiculously_safe_round_edge_cases_and_valid_values(self) -> None:
        # Invalid / non-finite / complex / non-numeric inputs -> unguessable_constant
        invalid_inputs = [
            1 + 2j,
            complex(3.0, 0.0),
            np.complex128(1.0 + 0.0j),
            float("nan"),
            np.nan,
            float("inf"),
            float("-inf"),
            np.inf,
            -np.inf,
            "3.14",
            "hello",
            "",
            None,
        ]
        for bad in invalid_inputs:
            with self.subTest(value=bad):
                self.assertEqual(ridiculously_safe_round(bad), unguessable_constant)  # type: ignore[arg-type]

        # Valid finite scalars
        self.assertEqual(ridiculously_safe_round(0), 0)
        self.assertEqual(ridiculously_safe_round(2.3), 2)
        self.assertEqual(ridiculously_safe_round(2.7), 3)
        self.assertEqual(ridiculously_safe_round(-1.8), -2)
        self.assertEqual(ridiculously_safe_round(np.float64(4.2)), 4)

    def test_graph_generators_return_34x9_without_hardware_io(self) -> None:
        with mock.patch.object(math_engine, "draw_matrix_on_board") as mock_draw:
            # Normal function, horizontal and vertical
            m_h = create_graph_with_horizontal_x_axis(
                axis=False, function=lambda x: x**2, draw_function=False
            )
            m_v = create_graph_with_vertical_x_axis(
                axis=False, function=lambda x: np.sin(x) * 3, draw_function=False
            )
            _assert_valid_matrix_34x9(self, m_h)
            _assert_valid_matrix_34x9(self, m_v)
            self.assertGreater(sum(sum(row) for row in m_h), 0)
            self.assertGreater(sum(sum(row) for row in m_v), 0)

            # Axes drawn cleanly when axis=True and function=None
            m_h_axes = create_graph_with_horizontal_x_axis(
                axis=True, function=None, draw_function=False  # type: ignore[arg-type]
            )
            m_v_axes = create_graph_with_vertical_x_axis(
                axis=True, function=None, draw_function=False  # type: ignore[arg-type]
            )
            _assert_valid_matrix_34x9(self, m_h_axes)
            _assert_valid_matrix_34x9(self, m_v_axes)
            self.assertTrue(all(cell == 1 for cell in m_h_axes[17]))
            self.assertTrue(all(row[4] == 1 for row in m_h_axes))
            self.assertTrue(all(cell == 1 for cell in m_v_axes[17]))
            self.assertTrue(all(row[4] == 1 for row in m_v_axes))

            # function=None with axis=False -> all-zero 34x9 matrix
            m_h_none = create_graph_with_horizontal_x_axis(
                axis=False, function=None, draw_function=False  # type: ignore[arg-type]
            )
            m_v_none = create_graph_with_vertical_x_axis(
                axis=False, function=None, draw_function=False  # type: ignore[arg-type]
            )
            _assert_valid_matrix_34x9(self, m_h_none)
            _assert_valid_matrix_34x9(self, m_v_none)
            self.assertEqual(sum(sum(row) for row in m_h_none), 0)
            self.assertEqual(sum(sum(row) for row in m_v_none), 0)

            # ZeroDivisionError handled cleanly
            def always_div_zero(x: float) -> float:
                return 1.0 / 0.0

            m_h_zde = create_graph_with_horizontal_x_axis(
                axis=False, function=always_div_zero, draw_function=False
            )
            m_v_zde = create_graph_with_vertical_x_axis(
                axis=False, function=always_div_zero, draw_function=False
            )
            _assert_valid_matrix_34x9(self, m_h_zde)
            _assert_valid_matrix_34x9(self, m_v_zde)
            self.assertEqual(sum(sum(row) for row in m_h_zde), 0)
            self.assertEqual(sum(sum(row) for row in m_v_zde), 0)

            # Function with singular point at x == 0 still plots valid points around it
            m_h_recip = create_graph_with_horizontal_x_axis(
                axis=False, function=lambda x: 4.0 / x, draw_function=False
            )
            _assert_valid_matrix_34x9(self, m_h_recip)
            self.assertGreater(sum(sum(row) for row in m_h_recip), 0)

            # pick_largest_graph also never touches hardware
            best = pick_largest_graph(lambda x: 4 * np.cos(x))
            _assert_valid_matrix_34x9(self, best)

            mock_draw.assert_not_called()

    def test_graph_generators_delegate_when_draw_function_true(self) -> None:
        with mock.patch.object(math_engine, "draw_matrix_on_board") as mock_draw:
            m_h = create_graph_with_horizontal_x_axis(
                axis=False, function=lambda x: x, draw_function=True
            )
            mock_draw.assert_called_once_with(m_h, "both")

        with mock.patch.object(math_engine, "draw_matrix_on_board") as mock_draw:
            m_v = create_graph_with_vertical_x_axis(
                axis=False, function=lambda x: x, draw_function=True
            )
            mock_draw.assert_called_once_with(m_v, "both")


class TestTextRendering(unittest.TestCase):
    """Tests for PIL-based vertical and horizontal 34x9 LED matrix text rendering."""

    def setUp(self) -> None:
        self._log_patcher = mock.patch.object(led_commands.log, "verbose", False)
        self._log_patcher.start()

    def tearDown(self) -> None:
        self._log_patcher.stop()

    def test_vertical_and_horizontal_text_various_inputs(self) -> None:
        non_empty_cases = [
            ("normal", "HELLO"),
            ("single_char", "A"),
            ("long_text", "FRAMEWORKLEDMATRIXTESTINGSTRING"),
            ("digits_symbols", "12:34!"),
        ]
        for label, text in non_empty_cases:
            with self.subTest(case=label, text=text):
                m_v = get_matrix_from_text_vertical(text)
                m_h = get_matrix_from_text_horizontal(text)
                _assert_valid_matrix_34x9(self, m_v)
                _assert_valid_matrix_34x9(self, m_h)
                self.assertGreater(sum(sum(r) for r in m_v), 0)
                self.assertGreater(sum(sum(r) for r in m_h), 0)

        # Empty and whitespace strings must NOT crash PIL and must return all-zero 34x9
        for blank in ("", "   ", "\t\n  "):
            with self.subTest(blank=repr(blank)):
                m_v = get_matrix_from_text_vertical(blank)
                m_h = get_matrix_from_text_horizontal(blank)
                _assert_valid_matrix_34x9(self, m_v)
                _assert_valid_matrix_34x9(self, m_h)
                self.assertEqual(sum(sum(r) for r in m_v), 0)
                self.assertEqual(sum(sum(r) for r in m_h), 0)

    def test_get_font_size_bounds(self) -> None:
        self.assertEqual(get_font_size(0), 10)
        self.assertEqual(get_font_size(1), 10)
        self.assertEqual(get_font_size(5), 9)
        self.assertEqual(get_font_size(14), 5)
        self.assertEqual(get_font_size(50), 4)

    def test_fallback_when_default_font_path_missing(self) -> None:
        # 1. Missing DEFAULT_FONT_PATH alone falls back to candidate paths or PIL default
        with mock.patch.object(
            text_rendering, "DEFAULT_FONT_PATH", "/nonexistent/path/NoSuchFont.ttf"
        ):
            m_v = get_matrix_from_text_vertical("TEST")
            m_h = get_matrix_from_text_horizontal("TEST")
            _assert_valid_matrix_34x9(self, m_v)
            _assert_valid_matrix_34x9(self, m_h)
            self.assertGreater(sum(sum(r) for r in m_v), 0)
            self.assertGreater(sum(sum(r) for r in m_h), 0)

        # 2. All TrueType paths missing -> forces ImageFont.load_default(); must NOT hang
        #    even for huge requested font_size and long text!
        with (
            mock.patch.object(
                text_rendering, "DEFAULT_FONT_PATH", "/nonexistent/path/NoSuchFont.ttf"
            ),
            mock.patch.object(text_rendering, "_FALLBACK_FONT_PATHS", ()),
        ):
            m_v = get_matrix_from_text_vertical("LONGFRAMEWORKSTRING", font_size=48)
            m_h = get_matrix_from_text_horizontal("LONGFRAMEWORKSTRING", font_size=48)
            _assert_valid_matrix_34x9(self, m_v)
            _assert_valid_matrix_34x9(self, m_h)
            self.assertGreater(sum(sum(r) for r in m_v), 0)
            self.assertGreater(sum(sum(r) for r in m_h), 0)

    def test_draw_text_delegates_to_draw_matrix_on_board(self) -> None:
        with mock.patch.object(text_rendering, "draw_matrix_on_board") as mock_draw:
            returned_v = draw_text_vertical("HI", font_size=8, which="left", row_offset=2)
            _assert_valid_matrix_34x9(self, returned_v)
            mock_draw.assert_called_once_with(returned_v, "left")

        with mock.patch.object(text_rendering, "draw_matrix_on_board") as mock_draw:
            returned_h = draw_text_horizontal(
                "HI", font_size=8, which="right", x_offset=1, y_offset=4
            )
            _assert_valid_matrix_34x9(self, returned_h)
            mock_draw.assert_called_once_with(returned_h, "right")


class TestAnagrams(unittest.TestCase):
    """Tests for anagram lookup and rendering with mocked NLTK corpus (zero network)."""

    _MOCK_CORPUS = [
        "Listen",
        "SILENT",
        "enlist",
        "tinsel",
        "google",
        "cat",
        "Act",
        "TAC",
        "rat",
        "tar",
        "art",
    ]

    def setUp(self) -> None:
        self._log_patcher = mock.patch.object(led_commands.log, "verbose", False)
        self._log_patcher.start()

    def tearDown(self) -> None:
        self._log_patcher.stop()

    def test_case_insensitive_anagram_matching(self) -> None:
        with (
            mock.patch.object(
                anagrams_mod.words, "words", return_value=self._MOCK_CORPUS
            ) as mock_words,
            mock.patch.object(anagrams_mod.nltk, "download") as mock_download,
        ):
            self.assertEqual(
                anagrams("Listen"), {"listen", "silent", "enlist", "tinsel"}
            )
            self.assertEqual(
                anagrams("SILENT"), {"listen", "silent", "enlist", "tinsel"}
            )
            self.assertEqual(anagrams("  CaT  "), {"cat", "act", "tac"})
            self.assertEqual(anagrams("xyz"), set())
            self.assertEqual(mock_words.call_count, 4)
            mock_download.assert_not_called()

    def test_empty_and_whitespace_returns_empty_set_without_corpus_access(self) -> None:
        with (
            mock.patch.object(
                anagrams_mod.words, "words", return_value=self._MOCK_CORPUS
            ) as mock_words,
            mock.patch.object(anagrams_mod.nltk, "download") as mock_download,
        ):
            self.assertEqual(anagrams(""), set())
            self.assertEqual(anagrams("   "), set())
            self.assertEqual(anagrams("\t\n"), set())
            self.assertEqual(anagrams(None), set())  # type: ignore[arg-type]
            mock_words.assert_not_called()
            mock_download.assert_not_called()

    def test_lookup_error_triggers_ensure_nltk_words_mocked(self) -> None:
        with (
            mock.patch.object(
                anagrams_mod.words,
                "words",
                side_effect=[LookupError("missing"), self._MOCK_CORPUS],
            ) as mock_words,
            mock.patch.object(
                anagrams_mod, "ensure_nltk_words", return_value=True
            ) as mock_ensure,
            mock.patch.object(anagrams_mod.nltk, "download") as mock_download,
        ):
            result = anagrams("art")
            self.assertEqual(result, {"art", "rat", "tar"})
            self.assertEqual(mock_words.call_count, 2)
            mock_ensure.assert_called_once()
            mock_download.assert_not_called()

    def test_draw_anagram_on_matrix_mocked_no_hardware_or_sleep(self) -> None:
        with (
            mock.patch.object(anagrams_mod, "ensure_nltk_words", return_value=True),
            mock.patch.object(anagrams_mod.words, "words", return_value=self._MOCK_CORPUS),
            mock.patch.object(anagrams_mod, "draw_text_vertical") as mock_draw,
            mock.patch.object(anagrams_mod, "stop_animation") as mock_stop,
            mock.patch.object(anagrams_mod, "start_animation") as mock_start,
            mock.patch.object(anagrams_mod, "reset_modules") as mock_reset,
            mock.patch.object(anagrams_mod.time, "sleep") as mock_sleep,
        ):
            # Empty string is a no-op
            draw_anagram_on_matrix("   ", which="left")
            mock_draw.assert_not_called()
            mock_reset.assert_not_called()

            # Valid word draws sorted anagrams and resets modules
            draw_anagram_on_matrix("Cat", which="left", animate=True)
            rendered_words = [call.args[0] for call in mock_draw.call_args_list]
            self.assertEqual(rendered_words, ["act", "cat", "tac"])
            for call in mock_draw.call_args_list:
                self.assertEqual(call.kwargs.get("which"), "left")
            self.assertEqual(mock_stop.call_count, 3)
            self.assertEqual(mock_start.call_count, 3)
            self.assertEqual(mock_sleep.call_count, 6)
            mock_reset.assert_called_once()


if __name__ == "__main__":
    unittest.main()
