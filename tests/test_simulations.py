"""Comprehensive unit tests for cellular automata engines, RGB compositing, and legacy wrappers."""

from __future__ import annotations

import unittest
from unittest import mock

import numpy as np

from framework_led_matrix.core import led_commands
from framework_led_matrix.simulations.BihamMiddletonLevineTrafficModel import (
    bml_rule,
    create_bml_board_np,
)
from framework_led_matrix.simulations.HardyPomeauPazzis import (
    E_PARTICLE,
    EMPTY,
    N_PARTICLE,
    NS_COLLIDE,
    S_PARTICLE,
    W_PARTICLE,
    WE_COLLIDE,
    create_hpp_board_np,
    hpp_collide,
    hpp_lga_rule,
)
from framework_led_matrix.simulations.engine import (
    BML_BLUE_DOWN,
    BML_EMPTY,
    BML_RED_RIGHT,
    GOF_PATTERNS_RELATIVE,
    HPP_E,
    HPP_EMPTY,
    HPP_N,
    HPP_NS_COLLIDE,
    HPP_S,
    HPP_W,
    HPP_WE_COLLIDE,
    PALETTES,
    BMLTrafficSim,
    BriansBrainSim,
    Elementary1DSim,
    FrameStyle,
    GenerationsSim,
    HPPLatticeGasSim,
    InnerTotalisticSim,
    OuterTotalisticSim,
    RenderedFrame,
    hsv_to_rgb_array,
    place_pattern_centered,
)
from framework_led_matrix.simulations.inner_totalistic import (
    create_simple_state,
    run_totalistic_ca,
)
from framework_led_matrix.simulations.outer_totalistic import (
    NAMED_RULES,
    STARTING_STATES_GOF,
    game_of_life_rules,
    run_outer_totalistic_ca,
)


def _reference_inner_totalistic_step(grid: np.ndarray, rule_number: int) -> np.ndarray:
    """Brute-force toroidal 9-cell Moore totalistic reference oracle."""
    h, w = grid.shape
    out = np.zeros((h, w), dtype=np.uint8)
    for r in range(h):
        for c in range(w):
            total = 0
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    total += int(grid[(r + dr) % h, (c + dc) % w] != 0)
            out[r, c] = (rule_number >> total) & 1
    return out


def _reference_elementary_1d_row(row: np.ndarray, rule_number: int) -> np.ndarray:
    """Brute-force circular Wolfram 1D elementary CA next-row reference oracle."""
    w = len(row)
    out = np.zeros(w, dtype=np.uint8)
    for i in range(w):
        left = int(row[(i - 1) % w])
        center = int(row[i])
        right = int(row[(i + 1) % w])
        pattern = (left << 2) | (center << 1) | right
        out[i] = (rule_number >> pattern) & 1
    return out


class TestOuterTotalisticSim(unittest.TestCase):
    """Tests for OuterTotalisticSim (Conway's Game of Life & B/S rules)."""

    def test_blinker_period_2_oscillation(self) -> None:
        init = np.zeros((7, 7), dtype=np.uint8)
        init[3, 2:5] = 1  # horizontal bar

        expected_vertical = np.zeros((7, 7), dtype=np.uint8)
        expected_vertical[2:5, 3] = 1

        sim = OuterTotalisticSim(7, 7, initial_state=init)
        g1 = sim.step()
        np.testing.assert_array_equal(g1, expected_vertical)
        g2 = sim.step()
        np.testing.assert_array_equal(g2, init)
        g3 = sim.step()
        np.testing.assert_array_equal(g3, expected_vertical)

    def test_block_still_life(self) -> None:
        init = np.zeros((6, 6), dtype=np.uint8)
        init[2:4, 2:4] = 1

        sim = OuterTotalisticSim(6, 6, initial_state=init)
        for _ in range(10):
            g = sim.step()
            np.testing.assert_array_equal(g, init)

    def test_glider_diagonal_displacement_and_toroidal_wrap(self) -> None:
        h, w = 8, 8
        init = np.zeros((h, w), dtype=np.uint8)
        glider_coords = [(0, 1), (1, 2), (2, 0), (2, 1), (2, 2)]
        for r, c in glider_coords:
            init[r, c] = 1

        sim = OuterTotalisticSim(h, w, initial_state=init, oscil_max=0, still_max=0)

        # After 4 ticks, glider moves (+1, +1) diagonally on toroidal grid
        for _ in range(4):
            sim.step()
        expected_4 = np.roll(np.roll(init, 1, axis=0), 1, axis=1)
        np.testing.assert_array_equal(sim.grid, expected_4)

        # After 4 * 8 = 32 total ticks on an 8x8 torus, glider wraps back to exact start
        for _ in range(28):
            sim.step()
        np.testing.assert_array_equal(sim.grid, init)

    def test_halt_detection_still_life_not_empty(self) -> None:
        init = np.zeros((6, 6), dtype=np.uint8)
        init[2:4, 2:4] = 1  # 2x2 block

        sim = OuterTotalisticSim(
            6, 6, initial_state=init, still_max=3, empty_max=1, oscil_max=1
        )
        sim.step()
        self.assertFalse(sim.halted)
        sim.step()
        self.assertFalse(sim.halted)
        sim.step()
        self.assertTrue(sim.halted)
        self.assertEqual(sim.halt_reason, "still_life")
        self.assertNotEqual(sim.halt_reason, "empty")

    def test_halt_detection_oscillation_blinker(self) -> None:
        init = np.zeros((7, 7), dtype=np.uint8)
        init[3, 2:5] = 1  # period-2 blinker

        sim = OuterTotalisticSim(
            7, 7, initial_state=init, oscil_max=4, still_max=1, empty_max=1
        )
        # Step 1: vertical (no prev_prev yet), Steps 2..5 match prev_prev -> 4 matches
        for _ in range(4):
            sim.step()
            self.assertFalse(sim.halted)
        sim.step()
        self.assertTrue(sim.halted)
        self.assertEqual(sim.halt_reason, "oscillation")

    def test_halt_detection_empty_excludes_still_life(self) -> None:
        # Empty board is static too, so still_max=1 < empty_max=3 strictly proves
        # mutual exclusion between "empty" and "still_life".
        init = np.zeros((6, 6), dtype=np.uint8)
        sim = OuterTotalisticSim(
            6, 6, initial_state=init, still_max=1, empty_max=3, oscil_max=1
        )
        sim.step()
        self.assertFalse(sim.halted)
        sim.step()
        self.assertFalse(sim.halted)
        sim.step()
        self.assertTrue(sim.halted)
        self.assertEqual(sim.halt_reason, "empty")

    def test_halt_detection_dying_single_cell_halts_empty(self) -> None:
        init = np.zeros((5, 5), dtype=np.uint8)
        init[2, 2] = 1  # dies on step 1
        sim = OuterTotalisticSim(
            5, 5, initial_state=init, still_max=1, empty_max=2, oscil_max=1
        )
        sim.step()
        self.assertFalse(sim.halted)
        self.assertEqual(int(sim.grid.sum()), 0)
        sim.step()
        self.assertTrue(sim.halted)
        self.assertEqual(sim.halt_reason, "empty")

    def test_trail_decay_progression_and_snap_to_zero(self) -> None:
        init = np.zeros((5, 5), dtype=np.uint8)
        init[2, 2] = 1  # single cell dies immediately on step 1

        sim = OuterTotalisticSim(
            5, 5, initial_state=init, trail_decay=0.5, empty_max=0
        )
        self.assertAlmostEqual(float(sim.decay[2, 2]), 1.0, places=6)
        self.assertAlmostEqual(float(sim.decay[0, 0]), 0.0, places=6)

        expected_decays = [0.5, 0.25, 0.125, 0.0625, 0.03125, 0.0, 0.0]
        for expected in expected_decays:
            sim.step()
            self.assertAlmostEqual(float(sim.decay[2, 2]), expected, places=6)
            self.assertAlmostEqual(float(sim.decay[0, 0]), 0.0, places=6)

    def test_render_override_style_trail_decay(self) -> None:
        init = np.zeros((5, 5), dtype=np.uint8)
        init[2, 2] = 1
        sim = OuterTotalisticSim(5, 5, initial_state=init, trail_decay=0.65, empty_max=0)
        sim.step()  # cell dies (dead_ticks == 1)

        # Override trail_decay to 0.0 -> dead cell has 0.0 activity
        frame_no_trail = sim.render(FrameStyle(trail_decay=0.0))
        self.assertAlmostEqual(float(frame_no_trail.activity[2, 2]), 0.0, places=6)

        # Override trail_decay to 0.4 -> dead cell has 0.4**1 = 0.4 activity
        frame_custom = sim.render(FrameStyle(trail_decay=0.4))
        self.assertAlmostEqual(float(frame_custom.activity[2, 2]), 0.4, places=5)


class TestInnerTotalisticSim(unittest.TestCase):
    """Tests for InnerTotalisticSim (Wolfram NKS k=2 Moore 9-cell totalistic CA)."""

    def test_rule_0_clears_everything(self) -> None:
        rng = np.random.default_rng(123)
        init = rng.integers(0, 2, size=(9, 9), dtype=np.uint8)
        sim = InnerTotalisticSim(9, 9, rule_number=0, initial_state=init)
        g1 = sim.step()
        np.testing.assert_array_equal(g1, np.zeros((9, 9), dtype=np.uint8))

    def test_rule_1023_fills_everything(self) -> None:
        init = np.zeros((7, 7), dtype=np.uint8)
        sim = InnerTotalisticSim(7, 7, rule_number=1023, initial_state=init)
        g1 = sim.step()
        np.testing.assert_array_equal(g1, np.ones((7, 7), dtype=np.uint8))

    def test_rule_777_exact_mathematical_transitions(self) -> None:
        # 777 == 0b1100001001 -> surviving/born 9-cell sums are {0, 3, 8, 9}
        # Construct a 7x7 grid containing neighborhoods with sums 0, 1, 3, 8, and 9
        init = np.zeros((7, 7), dtype=np.uint8)
        # 3x3 solid block at rows 0..2, cols 0..2 -> center (1, 1) has sum 9
        init[0:3, 0:3] = 1
        # Single isolated cell at (5, 5) -> sum 1 for itself and neighbors
        init[5, 5] = 1

        sim = InnerTotalisticSim(7, 7, rule_number=777, initial_state=init)
        expected_1 = _reference_inner_totalistic_step(init, 777)
        g1 = sim.step()
        np.testing.assert_array_equal(g1, expected_1)
        # Spot-check exact sums: (1, 1) had sum=9 -> bit 9 of 777 is 1
        self.assertEqual(int(g1[1, 1]), 1)
        # (5, 5) had sum=1 -> bit 1 of 777 is 0
        self.assertEqual(int(g1[5, 5]), 0)
        # (3, 5) had sum=0 -> bit 0 of 777 is 1
        self.assertEqual(int(g1[3, 5]), 1)

        # Multi-step equivalence against brute-force oracle on a random seed
        rng = np.random.default_rng(777)
        rand_init = rng.integers(0, 2, size=(8, 8), dtype=np.uint8)
        sim2 = InnerTotalisticSim(8, 8, rule_number=777, initial_state=rand_init)
        ref = rand_init.copy()
        for _ in range(6):
            ref = _reference_inner_totalistic_step(ref, 777)
            actual = sim2.step()
            np.testing.assert_array_equal(actual, ref)

    def test_rule_777_hollow_3x3_sum_8_and_sum_3(self) -> None:
        # Hollow 3x3 centered at (3, 3): center (3, 3) has 9-cell sum = 8 -> bit 8 == 1
        # Cell (1, 3) sees 3 top cells of the hollow 3x3 -> sum = 3 -> bit 3 == 1
        init = np.zeros((7, 7), dtype=np.uint8)
        init[2:5, 2:5] = 1
        init[3, 3] = 0
        sim = InnerTotalisticSim(7, 7, rule_number=777, initial_state=init)
        g1 = sim.step()
        expected = _reference_inner_totalistic_step(init, 777)
        np.testing.assert_array_equal(g1, expected)
        self.assertEqual(int(g1[3, 3]), 1)  # sum 8 -> 1
        self.assertEqual(int(g1[1, 3]), 1)  # sum 3 -> 1
        self.assertEqual(int(g1[0, 0]), 1)  # sum 0 -> 1

    def test_negative_rule_raises(self) -> None:
        with self.assertRaises(ValueError):
            InnerTotalisticSim(5, 5, rule_number=-1)


class TestBMLTrafficSim(unittest.TestCase):
    """Tests for BMLTrafficSim (Biham-Middleton-Levine Traffic Model)."""

    def test_car_conservation_over_50_ticks(self) -> None:
        sim = BMLTrafficSim(16, 12, density=0.35, seed=42)
        initial_red = int(np.sum(sim.grid == BML_RED_RIGHT))
        initial_blue = int(np.sum(sim.grid == BML_BLUE_DOWN))
        self.assertGreater(initial_red, 0)
        self.assertGreater(initial_blue, 0)

        for _ in range(50):
            g = sim.step()
            self.assertEqual(int(np.sum(g == BML_RED_RIGHT)), initial_red)
            self.assertEqual(int(np.sum(g == BML_BLUE_DOWN)), initial_blue)
            self.assertTrue(
                np.all((g == BML_EMPTY) | (g == BML_RED_RIGHT) | (g == BML_BLUE_DOWN))
            )

    def test_odd_steps_red_east_even_steps_blue_south_with_wrap_and_blocking(self) -> None:
        # 4x4 grid:
        # - Red at (0, 3) wraps East to (0, 0) on step 1
        # - Red at (2, 1) is blocked by Blue at (2, 2) on step 1
        # - Blue at (3, 1) wraps South to (0, 1) on step 2
        # - Blue at (2, 2) moves South to (3, 2) on step 2
        init = np.zeros((4, 4), dtype=np.uint8)
        init[0, 3] = BML_RED_RIGHT
        init[2, 1] = BML_RED_RIGHT
        init[2, 2] = BML_BLUE_DOWN
        init[3, 1] = BML_BLUE_DOWN

        sim = BMLTrafficSim(4, 4, initial_state=init)

        # Step 1 (odd): ONLY Red moves East; Blue stays stationary
        g1 = sim.step()
        expected_1 = np.zeros((4, 4), dtype=np.uint8)
        expected_1[0, 0] = BML_RED_RIGHT  # wrapped from (0, 3)
        expected_1[2, 1] = BML_RED_RIGHT  # blocked by blue at (2, 2)
        expected_1[2, 2] = BML_BLUE_DOWN  # untouched on odd step
        expected_1[3, 1] = BML_BLUE_DOWN  # untouched on odd step
        np.testing.assert_array_equal(g1, expected_1)

        # Step 2 (even): ONLY Blue moves South; Red stays stationary
        g2 = sim.step()
        expected_2 = np.zeros((4, 4), dtype=np.uint8)
        expected_2[0, 0] = BML_RED_RIGHT  # untouched on even step
        expected_2[2, 1] = BML_RED_RIGHT  # untouched on even step
        expected_2[3, 2] = BML_BLUE_DOWN  # moved South from (2, 2)
        expected_2[0, 1] = BML_BLUE_DOWN  # wrapped South from (3, 1)
        np.testing.assert_array_equal(g2, expected_2)

        # Step 3 (odd): Now (2, 2) is free so Red at (2, 1) advances to (2, 2),
        # while Red at (0, 0) is blocked by Blue at (0, 1)!
        g3 = sim.step()
        expected_3 = np.zeros((4, 4), dtype=np.uint8)
        expected_3[0, 0] = BML_RED_RIGHT  # blocked by blue at (0, 1)
        expected_3[2, 2] = BML_RED_RIGHT  # moved East from (2, 1)
        expected_3[3, 2] = BML_BLUE_DOWN
        expected_3[0, 1] = BML_BLUE_DOWN
        np.testing.assert_array_equal(g3, expected_3)

    def test_gridlock_detection_on_diagonal_jam(self) -> None:
        # Classic 4x4 diagonal BML jam: 50% empty cells, yet every red is blocked
        # East by a blue and every blue is blocked South by a red.
        jammed = np.array(
            [
                [1, 2, 0, 0],
                [0, 1, 2, 0],
                [0, 0, 1, 2],
                [2, 0, 0, 1],
            ],
            dtype=np.uint8,
        )
        sim = BMLTrafficSim(4, 4, initial_state=jammed, gridlock_max=6)
        for _ in range(10):
            g = sim.step()
            np.testing.assert_array_equal(g, jammed)
            if sim.halted:
                break

        self.assertTrue(sim.halted)
        self.assertEqual(sim.halt_reason, "gridlock")

    def test_rgb_and_greyscale_rendering(self) -> None:
        board = np.array(
            [
                [BML_EMPTY, BML_RED_RIGHT, BML_BLUE_DOWN],
                [BML_BLUE_DOWN, BML_EMPTY, BML_RED_RIGHT],
            ],
            dtype=np.uint8,
        )
        sim = BMLTrafficSim(2, 3, initial_state=board)
        style = FrameStyle(palette="rainbow", bg_color=(10, 20, 30), bg_brightness=40)
        frame = sim.render(style)

        # Distinct red and blue foreground colors
        red_rgb = tuple(int(v) for v in frame.rgb[0, 1])
        blue_rgb = tuple(int(v) for v in frame.rgb[0, 2])
        empty_rgb = tuple(int(v) for v in frame.rgb[0, 0])

        self.assertEqual(red_rgb, (255, 40, 40))
        self.assertEqual(blue_rgb, (40, 120, 255))
        self.assertEqual(empty_rgb, (10, 20, 30))
        self.assertNotEqual(red_rgb, blue_rgb)

        # Exact greyscale values: 255 for red, 128 for blue, 0 for empty
        self.assertEqual(int(frame.grey[0, 0]), 0)
        self.assertEqual(int(frame.grey[0, 1]), 255)
        self.assertEqual(int(frame.grey[0, 2]), 128)
        self.assertEqual(int(frame.grey[1, 0]), 128)
        self.assertEqual(int(frame.grey[1, 2]), 255)

        # Mono palette distinct luminance
        mono_frame = sim.render(FrameStyle(palette="mono"))
        self.assertEqual(tuple(int(v) for v in mono_frame.fg_rgb[0, 1]), (255, 255, 255))
        self.assertEqual(tuple(int(v) for v in mono_frame.fg_rgb[0, 2]), (140, 140, 140))


class TestHPPLatticeGasSim(unittest.TestCase):
    """Tests for HPPLatticeGasSim (Hardy-Pomeau-Pazzis Lattice Gas Automaton)."""

    def test_exact_particle_conservation_over_50_ticks(self) -> None:
        sim = HPPLatticeGasSim(14, 12, density=0.5, seed=99)
        initial_particles = sim.particle_count()
        self.assertGreater(initial_particles, 0)

        for _ in range(50):
            sim.step()
            self.assertEqual(sim.particle_count(), initial_particles)

    def test_head_on_we_collision_scatters_ns(self) -> None:
        # Two particles approaching head-on horizontally: E at (2, 1), W at (2, 3)
        init = np.zeros((5, 5), dtype=np.uint8)
        init[2, 1] = HPP_E
        init[2, 3] = HPP_W
        sim = HPPLatticeGasSim(5, 5, initial_state=init, preserve_bitmasks=True)

        # Tick 1: meet at center (2, 2) as HPP_WE_COLLIDE (3)
        g1 = sim.step()
        expected_1 = np.zeros((5, 5), dtype=np.uint8)
        expected_1[2, 2] = HPP_WE_COLLIDE
        np.testing.assert_array_equal(g1, expected_1)
        self.assertEqual(sim.particle_count(), 2)

        # Tick 2: WE_COLLIDE -> NS_COLLIDE, propagating N to (1, 2) and S to (3, 2)
        g2 = sim.step()
        expected_2 = np.zeros((5, 5), dtype=np.uint8)
        expected_2[1, 2] = HPP_N
        expected_2[3, 2] = HPP_S
        np.testing.assert_array_equal(g2, expected_2)
        self.assertEqual(sim.particle_count(), 2)

    def test_head_on_ns_collision_scatters_we(self) -> None:
        # Two particles approaching head-on vertically: S at (1, 2), N at (3, 2)
        init = np.zeros((5, 5), dtype=np.uint8)
        init[1, 2] = HPP_S
        init[3, 2] = HPP_N
        sim = HPPLatticeGasSim(5, 5, initial_state=init, preserve_bitmasks=True)

        # Tick 1: meet at center (2, 2) as HPP_NS_COLLIDE (12)
        g1 = sim.step()
        expected_1 = np.zeros((5, 5), dtype=np.uint8)
        expected_1[2, 2] = HPP_NS_COLLIDE
        np.testing.assert_array_equal(g1, expected_1)
        self.assertEqual(sim.particle_count(), 2)

        # Tick 2: NS_COLLIDE -> WE_COLLIDE, propagating W to (2, 1) and E to (2, 3)
        g2 = sim.step()
        expected_2 = np.zeros((5, 5), dtype=np.uint8)
        expected_2[2, 1] = HPP_W
        expected_2[2, 3] = HPP_E
        np.testing.assert_array_equal(g2, expected_2)
        self.assertEqual(sim.particle_count(), 2)

    def test_direct_collision_cells_and_non_colliding_passthrough(self) -> None:
        # Direct WE_COLLIDE at (2, 2) -> N at (1, 2) and S at (3, 2)
        we_grid = np.zeros((5, 5), dtype=np.uint8)
        we_grid[2, 2] = HPP_WE_COLLIDE
        sim_we = HPPLatticeGasSim(5, 5, initial_state=we_grid, preserve_bitmasks=True)
        g_we = sim_we.step()
        self.assertEqual(int(g_we[1, 2]), HPP_N)
        self.assertEqual(int(g_we[3, 2]), HPP_S)
        self.assertEqual(int(g_we[2, 2]), HPP_EMPTY)

        # Direct NS_COLLIDE at (2, 2) -> W at (2, 1) and E at (2, 3)
        ns_grid = np.zeros((5, 5), dtype=np.uint8)
        ns_grid[2, 2] = HPP_NS_COLLIDE
        sim_ns = HPPLatticeGasSim(5, 5, initial_state=ns_grid, preserve_bitmasks=True)
        g_ns = sim_ns.step()
        self.assertEqual(int(g_ns[2, 1]), HPP_W)
        self.assertEqual(int(g_ns[2, 3]), HPP_E)
        self.assertEqual(int(g_ns[2, 2]), HPP_EMPTY)

        # Non-head-on 2-particle state (N | E) passes straight through without colliding
        ne_grid = np.zeros((5, 5), dtype=np.uint8)
        ne_grid[2, 2] = HPP_N | HPP_E
        sim_ne = HPPLatticeGasSim(5, 5, initial_state=ne_grid, preserve_bitmasks=True)
        g_ne = sim_ne.step()
        self.assertEqual(int(g_ne[1, 2]), HPP_N)
        self.assertEqual(int(g_ne[2, 3]), HPP_E)
        self.assertEqual(sim_ne.particle_count(), 2)

    def test_binary_seed_and_auto_conversion_do_not_mutate_input(self) -> None:
        rng = np.random.default_rng(7)
        binary_input = rng.integers(0, 2, size=(10, 10), dtype=np.int32)
        # Ensure plenty of 1s so random direction assignment hits multiple directions
        binary_input[:5, :] = 1
        snapshot = binary_input.copy()

        # 1. Auto-conversion on {0, 1} grid when preserve_bitmasks=False
        sim_auto = HPPLatticeGasSim(10, 10, initial_state=binary_input, seed=12)
        np.testing.assert_array_equal(binary_input, snapshot)  # NOT mutated!
        nz = binary_input != 0
        self.assertTrue(np.all(sim_auto.grid[~nz] == HPP_EMPTY))
        assigned_vals = set(int(v) for v in np.unique(sim_auto.grid[nz]))
        self.assertTrue(assigned_vals.issubset({HPP_W, HPP_E, HPP_S, HPP_N}))
        self.assertGreater(len(assigned_vals), 1)

        # 2. Explicit binary_seed=True even on a non-binary array (values > 1)
        non_binary = np.zeros((8, 8), dtype=np.int32)
        non_binary[:4, :] = HPP_NS_COLLIDE
        non_binary_snapshot = non_binary.copy()
        sim_bin = HPPLatticeGasSim(
            8, 8, initial_state=non_binary, binary_seed=True, seed=34
        )
        np.testing.assert_array_equal(non_binary, non_binary_snapshot)  # NOT mutated!
        assigned_bin = set(int(v) for v in np.unique(sim_bin.grid[non_binary != 0]))
        self.assertTrue(assigned_bin.issubset({HPP_W, HPP_E, HPP_S, HPP_N}))
        self.assertGreater(len(assigned_bin), 1)

    def test_preserve_bitmasks_keeps_exact_values(self) -> None:
        # Even for an all-{0, 1} array, preserve_bitmasks=True keeps exact HPP_W (1)
        only_west = np.zeros((6, 6), dtype=np.uint8)
        only_west[1:4, 1:4] = HPP_W
        snapshot = only_west.copy()

        sim_west = HPPLatticeGasSim(
            6, 6, initial_state=only_west, preserve_bitmasks=True, seed=5
        )
        np.testing.assert_array_equal(sim_west.grid, snapshot)
        np.testing.assert_array_equal(only_west, snapshot)

        # Multi-bit bitmasks (0..15) preserved exactly
        bitmasks = np.array(
            [
                [HPP_EMPTY, HPP_W, HPP_E, HPP_S],
                [HPP_N, HPP_WE_COLLIDE, HPP_NS_COLLIDE, 15],
            ],
            dtype=np.uint8,
        )
        sim_masks = HPPLatticeGasSim(
            2, 4, initial_state=bitmasks, preserve_bitmasks=True
        )
        np.testing.assert_array_equal(sim_masks.grid, bitmasks)

    def test_conflicting_flags_and_invalid_bitmasks_raise(self) -> None:
        with self.assertRaises(ValueError):
            HPPLatticeGasSim(4, 4, binary_seed=True, preserve_bitmasks=True)
        bad = np.full((3, 3), 16, dtype=np.int32)
        with self.assertRaises(ValueError):
            HPPLatticeGasSim(3, 3, initial_state=bad, preserve_bitmasks=True)


class TestBriansBrainSim(unittest.TestCase):
    """Tests for BriansBrainSim (0=Off, 1=On, 2=Dying)."""

    def test_exact_3_state_transitions(self) -> None:
        # 5x5 grid:
        # - (2, 1) = 1 (On), (2, 3) = 1 (On)
        # - (2, 2) = 0 (Off) -> has exactly 2 On neighbors -> becomes 1 (On)
        # - (1, 2) = 2 (Dying) -> even though it has 2 On neighbors, Dying ALWAYS -> 0!
        # - (3, 2) = 0 (Off) -> has 2 On neighbors -> becomes 1 (On)
        # - (0, 0) = 0 (Off) -> has 0 On neighbors -> stays 0 (Off)
        init = np.zeros((5, 5), dtype=np.uint8)
        init[2, 1] = 1
        init[2, 3] = 1
        init[1, 2] = 2

        sim = BriansBrainSim(5, 5, initial_state=init)
        g1 = sim.step()

        self.assertEqual(int(g1[2, 1]), 2)  # On -> Dying
        self.assertEqual(int(g1[2, 3]), 2)  # On -> Dying
        self.assertEqual(int(g1[1, 2]), 0)  # Dying -> Off unconditionally
        self.assertEqual(int(g1[2, 2]), 1)  # Off + 2 On neighbors -> On
        self.assertEqual(int(g1[3, 2]), 1)  # Off + 2 On neighbors -> On
        self.assertEqual(int(g1[0, 0]), 0)  # Off + 0 On neighbors -> Off

        # Verify Dying neighbors do NOT count toward birth
        # Grid with 2 Dying neighbors and 0 On neighbors around (2, 2)
        only_dying = np.zeros((5, 5), dtype=np.uint8)
        only_dying[2, 1] = 2
        only_dying[2, 3] = 2
        sim2 = BriansBrainSim(5, 5, initial_state=only_dying)
        g_next = sim2.step()
        np.testing.assert_array_equal(g_next, np.zeros((5, 5), dtype=np.uint8))

    def test_render_activity_and_channels(self) -> None:
        board = np.array([[0, 1, 2]], dtype=np.uint8)
        sim = BriansBrainSim(1, 3, initial_state=board)
        frame = sim.render(FrameStyle(palette="cyber"))

        self.assertAlmostEqual(float(frame.activity[0, 0]), 0.0, places=6)
        self.assertAlmostEqual(float(frame.activity[0, 1]), 1.0, places=6)
        self.assertAlmostEqual(float(frame.activity[0, 2]), 0.55, places=6)

        self.assertEqual(int(frame.mono[0, 0]), 0)
        self.assertEqual(int(frame.mono[0, 1]), 1)
        self.assertEqual(int(frame.mono[0, 2]), 0)

        self.assertEqual(int(frame.grey[0, 0]), 0)
        self.assertEqual(int(frame.grey[0, 1]), 255)
        self.assertEqual(int(frame.grey[0, 2]), 140)


class TestGenerationsSim(unittest.TestCase):
    """Tests for GenerationsSim (default Star Wars 345/2/4)."""

    def test_star_wars_lifecycle_0_1_2_3_0(self) -> None:
        # Default Star Wars: s_rule=(3, 4, 5), b_rule=(2,), num_states=4
        init = np.zeros((7, 7), dtype=np.uint8)
        init[2, 1] = 1
        init[2, 3] = 1
        # Cell (2, 2) starts at 0 with 2 alive neighbors -> born as 1 on tick 1.
        # On tick 1, (1, 2), (2, 2), (3, 2) are 1; (2, 1), (2, 3) decay to 2.
        # On tick 2, (2, 2) has 2 alive neighbors (not in S=345) -> decays to 2.
        # On tick 3, (2, 2) decays 2 -> 3.
        # On tick 4, (2, 2) decays 3 -> 0.
        sim = GenerationsSim(7, 7, initial_state=init)
        self.assertEqual(int(sim.grid[2, 2]), 0)

        g1 = sim.step()
        self.assertEqual(int(g1[2, 2]), 1)
        self.assertEqual(int(g1[2, 1]), 2)
        self.assertEqual(int(g1[2, 3]), 2)

        g2 = sim.step()
        self.assertEqual(int(g2[2, 2]), 2)
        self.assertEqual(int(g2[2, 1]), 3)
        self.assertEqual(int(g2[2, 3]), 3)

        g3 = sim.step()
        self.assertEqual(int(g3[2, 2]), 3)
        self.assertEqual(int(g3[2, 1]), 0)
        self.assertEqual(int(g3[2, 3]), 0)

        g4 = sim.step()
        self.assertEqual(int(g4[2, 2]), 0)

    def test_star_wars_survival_and_activity_levels(self) -> None:
        # 2x2 block of alive cells: each has 3 alive neighbors (in s_rule=(3,4,5)) -> survives as 1!
        init = np.zeros((6, 6), dtype=np.uint8)
        init[2:4, 2:4] = 1
        sim = GenerationsSim(6, 6, initial_state=init)
        g1 = sim.step()
        self.assertTrue(np.all(g1[2:4, 2:4] == 1))

        # Verify activity mapping for states 0, 1, 2, 3 with num_states=4
        states = np.array([[0, 1, 2, 3]], dtype=np.uint8)
        sim_act = GenerationsSim(1, 4, initial_state=states)
        frame = sim_act.render(FrameStyle(palette="fire"))
        np.testing.assert_allclose(
            frame.activity[0], [0.0, 1.0, 2.0 / 3.0, 1.0 / 3.0], atol=1e-5
        )


class TestElementary1DSim(unittest.TestCase):
    """Tests for Elementary1DSim (Rules 30, 90, 110 truth table & upward scrolling)."""

    def test_exact_truth_table_rules_30_90_110(self) -> None:
        # Circular de Bruijn sequence of length 8 hits every 3-bit pattern 000..111 once!
        debruijn = np.array([0, 0, 0, 1, 0, 1, 1, 1], dtype=np.uint8)

        for rule in (30, 90, 110):
            with self.subTest(rule=rule):
                sim = Elementary1DSim(4, 8, rule_number=rule, initial_row=debruijn)
                expected_bottom = _reference_elementary_1d_row(debruijn, rule)
                g1 = sim.step()
                np.testing.assert_array_equal(g1[-1], expected_bottom)
                np.testing.assert_array_equal(g1[-2], debruijn)
                np.testing.assert_array_equal(g1[:-2], np.zeros((2, 8), dtype=np.uint8))

    def test_upward_scrolling_across_device_shapes(self) -> None:
        shapes = [(6, 16), (34, 9), (34, 34)]
        for rule in (30, 90, 110):
            for h, w in shapes:
                with self.subTest(rule=rule, shape=(h, w)):
                    sim = Elementary1DSim(h, w, rule_number=rule, seed_mode="center")
                    # Initial state has center 1 on bottom row and zeros above
                    self.assertEqual(int(sim.grid[-1, w // 2]), 1)
                    self.assertEqual(int(sim.grid[:-1].sum()), 0)

                    history = [sim.grid[-1].copy()]
                    for _ in range(h + 2):
                        prev_grid = sim.grid.copy()
                        expected_next_row = _reference_elementary_1d_row(
                            prev_grid[-1], rule
                        )
                        g = sim.step()
                        # Previous rows 1..H-1 scrolled up to 0..H-2
                        np.testing.assert_array_equal(g[:-1], prev_grid[1:])
                        # New bottom row matches exact Wolfram rule
                        np.testing.assert_array_equal(g[-1], expected_next_row)
                        history.append(expected_next_row)

                    # Entire (h, w) buffer now equals the last h rows of history
                    expected_window = np.stack(history[-h:], axis=0)
                    np.testing.assert_array_equal(sim.grid, expected_window)


class TestFrameStyleAndCompositing(unittest.TestCase):
    """Tests for FrameStyle, RenderedFrame compositing, PALETTES, and pattern centering."""

    def test_white_background_rainbow_game_of_life_compositing(self) -> None:
        # Grid with:
        # - 2x2 block at (1..2, 1..2) -> stays alive (activity=1.0)
        # - isolated cell at (5, 5) -> dies on tick 1 (activity=0.5), decays further
        # - (0, 0) -> never alive (activity=0.0)
        init = np.zeros((8, 8), dtype=np.uint8)
        init[1:3, 1:3] = 1
        init[5, 5] = 1

        style = FrameStyle(
            palette="rainbow",
            bg_color=(255, 255, 255),
            bg_brightness=75,
            fg_brightness=255,
            trail_decay=0.5,
        )
        sim = OuterTotalisticSim(8, 8, initial_state=init, trail_decay=0.5, empty_max=0)
        sim.step()  # tick 1: block alive (age=2), (5, 5) dead (decay=0.5), (0, 0) dead (0.0)

        frame = sim.render(style)
        self.assertIsInstance(frame, RenderedFrame)

        # 1. Inactive cell -> EXACT white (255, 255, 255) at exact bg_brightness (75)
        self.assertAlmostEqual(float(frame.activity[0, 0]), 0.0, places=6)
        self.assertEqual(tuple(int(v) for v in frame.rgb[0, 0]), (255, 255, 255))
        self.assertEqual(int(frame.brightness[0, 0]), 75)

        # 2. Active live cell -> vibrant rainbow RGB (matches fg_rgb, high chroma, not white)
        #    at exact fg_brightness (255)
        self.assertAlmostEqual(float(frame.activity[1, 1]), 1.0, places=6)
        live_rgb = frame.rgb[1, 1]
        live_fg = frame.fg_rgb[1, 1]
        np.testing.assert_array_equal(live_rgb, live_fg)
        # Full-saturation HSV rainbow for age>=2 has max=255 and min=0 -> chroma == 255
        self.assertEqual(int(live_rgb.max()), 255)
        self.assertEqual(int(live_rgb.min()), 0)
        self.assertNotEqual(tuple(int(v) for v in live_rgb), (255, 255, 255))
        self.assertEqual(int(frame.brightness[1, 1]), 255)

        # 3. Dying cell -> smoothly blends RGB & brightness between rainbow fg_rgb and white
        self.assertAlmostEqual(float(frame.activity[5, 5]), 0.5, places=6)
        dying_fg = frame.fg_rgb[5, 5].astype(np.float32)
        expected_dying_rgb = np.clip(
            np.rint(0.5 * dying_fg + 0.5 * 255.0), 0.0, 255.0
        ).astype(np.uint8)
        np.testing.assert_array_equal(frame.rgb[5, 5], expected_dying_rgb)
        # Strictly between fg_rgb and white (since full-sat rainbow has min channel 0 -> 128)
        self.assertNotEqual(
            tuple(int(v) for v in frame.rgb[5, 5]),
            tuple(int(v) for v in frame.fg_rgb[5, 5]),
        )
        self.assertNotEqual(tuple(int(v) for v in frame.rgb[5, 5]), (255, 255, 255))
        # Exact blended brightness: 0.5 * 255 + 0.5 * 75 = 165
        self.assertEqual(int(frame.brightness[5, 5]), 165)

        # 4. Subsequent decay ticks monotonically approach white & bg_brightness until snapping
        prev_dist_to_white = float(
            np.linalg.norm(255.0 - frame.rgb[5, 5].astype(np.float32))
        )
        prev_bri = int(frame.brightness[5, 5])
        for _ in range(6):
            sim.step()
            f_next = sim.render(style)
            dist = float(np.linalg.norm(255.0 - f_next.rgb[5, 5].astype(np.float32)))
            bri = int(f_next.brightness[5, 5])
            self.assertLessEqual(dist, prev_dist_to_white + 1e-5)
            self.assertLessEqual(bri, prev_bri)
            prev_dist_to_white = dist
            prev_bri = bri

        # After 7 total steps (0.5**7 < 0.02), dying cell has snapped completely to white/bg
        self.assertEqual(tuple(int(v) for v in f_next.rgb[5, 5]), (255, 255, 255))
        self.assertEqual(int(f_next.brightness[5, 5]), 75)

    def test_custom_per_cell_base_rgb_and_base_brightness_preserved(self) -> None:
        h, w = 4, 5
        init = np.zeros((h, w), dtype=np.uint8)
        init[1, 1] = 1  # dies on tick 1 -> activity = 0.5
        init[2:4, 3:5] = 1  # stays alive (2x2 block) -> activity = 1.0

        sim = OuterTotalisticSim(h, w, initial_state=init, trail_decay=0.5)
        sim.step()  # (1, 1) has activity 0.5, (2, 3) has activity 1.0, (0, 0)/(0, 4) have 0.0

        # Distinct per-cell base RGB and per-cell base brightness
        rng = np.random.default_rng(2026)
        base_rgb = rng.integers(0, 256, size=(h, w, 3), dtype=np.uint8)
        base_brightness = rng.integers(10, 200, size=(h, w), dtype=np.uint8)

        style = FrameStyle(fg_color=(10, 250, 20), fg_brightness=240, trail_decay=0.5)
        frame = sim.render(style, base_rgb=base_rgb, base_brightness=base_brightness)

        # Inactive cells preserve exact per-cell base_rgb and base_brightness
        inactive = frame.activity == 0.0
        self.assertTrue(np.any(inactive))
        np.testing.assert_array_equal(frame.rgb[inactive], base_rgb[inactive])
        np.testing.assert_array_equal(
            frame.brightness[inactive], base_brightness[inactive]
        )

        # Live cells use exact fg_color and fg_brightness
        np.testing.assert_array_equal(frame.rgb[2, 3], np.array([10, 250, 20], dtype=np.uint8))
        self.assertEqual(int(frame.brightness[2, 3]), 240)

        # Partially active cell blends linearly with that cell's specific base_rgb/base_brightness
        exp_rgb = np.clip(
            np.rint(0.5 * np.array([10, 250, 20], dtype=np.float32) + 0.5 * base_rgb[1, 1]),
            0.0,
            255.0,
        ).astype(np.uint8)
        exp_bri = int(
            np.clip(np.rint(0.5 * 240.0 + 0.5 * float(base_brightness[1, 1])), 0.0, 255.0)
        )
        np.testing.assert_array_equal(frame.rgb[1, 1], exp_rgb)
        self.assertEqual(int(frame.brightness[1, 1]), exp_bri)

        # Shape validation errors
        with self.assertRaises(ValueError):
            sim.render(style, base_rgb=np.zeros((2, 2, 3), dtype=np.uint8))
        with self.assertRaises(ValueError):
            sim.render(style, base_brightness=np.zeros((2, 2), dtype=np.uint8))

    def test_all_palettes_valid_across_shapes_and_all_simulations(self) -> None:
        shapes = [(6, 16), (34, 9), (34, 34), (1, 1)]
        sim_factories = [
            ("outer", lambda h, w: OuterTotalisticSim(h, w, density=0.4, seed=1)),
            ("inner", lambda h, w: InnerTotalisticSim(h, w, rule_number=777, density=0.4, seed=2)),
            ("bml", lambda h, w: BMLTrafficSim(h, w, density=0.4, seed=3)),
            ("hpp", lambda h, w: HPPLatticeGasSim(h, w, density=0.5, seed=4)),
            ("brain", lambda h, w: BriansBrainSim(h, w, density=0.35, seed=5)),
            ("gen", lambda h, w: GenerationsSim(h, w, density=0.35, seed=6)),
            ("elem1d", lambda h, w: Elementary1DSim(h, w, rule_number=30, seed_mode="center")),
        ]

        for sim_name, factory in sim_factories:
            for h, w in shapes:
                sim = factory(h, w)
                sim.step()
                for palette in PALETTES:
                    with self.subTest(sim=sim_name, shape=(h, w), palette=palette):
                        frame = sim.render(FrameStyle(palette=palette))
                        self.assertEqual(frame.rgb.shape, (h, w, 3))
                        self.assertEqual(frame.rgb.dtype, np.uint8)
                        self.assertEqual(frame.fg_rgb.shape, (h, w, 3))
                        self.assertEqual(frame.fg_rgb.dtype, np.uint8)
                        self.assertEqual(frame.brightness.shape, (h, w))
                        self.assertEqual(frame.brightness.dtype, np.uint8)
                        self.assertEqual(frame.mono.shape, (h, w))
                        self.assertEqual(frame.mono.dtype, np.uint8)
                        self.assertEqual(frame.grey.shape, (h, w))
                        self.assertEqual(frame.grey.dtype, np.uint8)
                        self.assertEqual(frame.activity.shape, (h, w))
                        self.assertEqual(frame.activity.dtype, np.float32)

                        self.assertFalse(np.isnan(frame.activity).any())
                        self.assertFalse(np.isinf(frame.activity).any())
                        self.assertTrue(np.all(frame.activity >= 0.0))
                        self.assertTrue(np.all(frame.activity <= 1.0))
                        self.assertTrue(np.all((frame.mono == 0) | (frame.mono == 1)))

    def test_frame_style_validation_and_hsv_helper(self) -> None:
        with self.assertRaises(ValueError):
            FrameStyle(palette="not_a_real_palette")
        with self.assertRaises(ValueError):
            FrameStyle(bg_color=(255, 255))  # type: ignore[arg-type]

        # Known HSV primary colors: red (h=0), green (h=1/3), blue (h=2/3)
        hues = np.array([0.0, 1.0 / 3.0, 2.0 / 3.0], dtype=np.float32)
        rgb = hsv_to_rgb_array(hues, 1.0, 1.0)
        np.testing.assert_array_equal(rgb[0], [255, 0, 0])
        np.testing.assert_array_equal(rgb[1], [0, 255, 0])
        np.testing.assert_array_equal(rgb[2], [0, 0, 255])

    def test_place_pattern_centered_all_11_patterns_all_target_grids(self) -> None:
        self.assertEqual(len(GOF_PATTERNS_RELATIVE), 11)
        for name, coords in GOF_PATTERNS_RELATIVE.items():
            for h, w in ((34, 9), (6, 16), (34, 34)):
                with self.subTest(pattern=name, shape=(h, w)):
                    grid = place_pattern_centered(coords, h, w)
                    self.assertEqual(grid.shape, (h, w))
                    self.assertEqual(grid.dtype, np.uint8)
                    self.assertTrue(np.all((grid == 0) | (grid == 1)))
                    self.assertGreater(int(grid.sum()), 0)
                    # Every one of the 11 patterns fits completely (auto-rotating when needed)
                    self.assertEqual(int(grid.sum()), len(coords))


class TestLegacySimulationWrappers(unittest.TestCase):
    """Tests for backwards-compatible legacy simulation wrappers and pattern dictionaries."""

    def setUp(self) -> None:
        self._log_patcher = mock.patch.object(led_commands.log, "verbose", False)
        self._log_patcher.start()

    def tearDown(self) -> None:
        self._log_patcher.stop()

    def test_starting_states_gof_has_11_unique_keys_and_valid_matrices(self) -> None:
        self.assertEqual(len(STARTING_STATES_GOF), 11)
        self.assertEqual(set(STARTING_STATES_GOF.keys()), set(GOF_PATTERNS_RELATIVE.keys()))

        seen_fingerprints: set[bytes] = set()
        for name, matrix in STARTING_STATES_GOF.items():
            with self.subTest(pattern=name):
                arr = np.asarray(matrix)
                self.assertEqual(arr.shape, (led_commands.HEIGHT, led_commands.WIDTH))
                self.assertGreater(int(arr.sum()), 0)
                self.assertTrue(np.all((arr == 0) | (arr == 1)))
                seen_fingerprints.add(arr.astype(np.uint8).tobytes())

        self.assertEqual(len(seen_fingerprints), 11)
        self.assertIn("Original", game_of_life_rules)
        self.assertIn("Life", NAMED_RULES)

    def test_run_outer_totalistic_ca_matches_engine(self) -> None:
        init = np.zeros((7, 7), dtype=int)
        init[3, 2:5] = 1  # blinker

        history = run_outer_totalistic_ca(init, timesteps=5, b_rule=[3], s_rule=[2, 3])
        self.assertEqual(history.shape, (5, 7, 7))
        np.testing.assert_array_equal(history[0], init)
        np.testing.assert_array_equal(history[2], init)
        np.testing.assert_array_equal(history[4], init)
        self.assertFalse(np.array_equal(history[1], init))

        # Edge case: timesteps=0 returns empty (0, H, W)
        empty_hist = run_outer_totalistic_ca(init, timesteps=0, b_rule=[3], s_rule=[2, 3])
        self.assertEqual(empty_hist.shape, (0, 7, 7))

        with self.assertRaises(ValueError):
            run_outer_totalistic_ca(np.zeros((5,), dtype=int), 3, [3], [2, 3])

    def test_run_totalistic_ca_and_create_simple_state(self) -> None:
        seed_board = create_simple_state(k=2, val=1, height=7, width=7)
        self.assertEqual(seed_board.shape, (7, 7))
        self.assertEqual(int(seed_board[3, 3]), 1)
        self.assertEqual(int(seed_board.sum()), 1)

        history = run_totalistic_ca(seed_board, timesteps=4, rule_number=777)
        self.assertEqual(history.shape, (4, 7, 7))
        np.testing.assert_array_equal(history[0], seed_board)

        sim = InnerTotalisticSim(7, 7, rule_number=777, initial_state=seed_board)
        for t in range(1, 4):
            np.testing.assert_array_equal(history[t], sim.step())

        empty_hist = run_totalistic_ca(seed_board, timesteps=0, rule_number=777)
        self.assertEqual(empty_hist.shape, (0, 7, 7))

    def test_create_bml_board_np_and_bml_rule(self) -> None:
        board = create_bml_board_np(density=0.4, height=10, width=8)
        self.assertEqual(board.shape, (10, 8))
        self.assertTrue(np.issubdtype(board.dtype, np.integer))
        self.assertTrue(
            np.all(
                (board == BML_EMPTY)
                | (board == BML_RED_RIGHT)
                | (board == BML_BLUE_DOWN)
            )
        )
        expected_cars = int(10 * 8 * 0.4)
        self.assertEqual(int(np.sum(board != BML_EMPTY)), expected_cars)

        # Single-cell legacy bml_rule: red car moves east on odd t, blue south on even t
        nb_red_free = np.array([[0, 0, 0], [0, 1, 0], [0, 0, 0]])
        self.assertEqual(bml_rule(nb_red_free, (1, 1), t=0), BML_RED_RIGHT)
        self.assertEqual(bml_rule(nb_red_free, (1, 1), t=1), BML_EMPTY)
        self.assertEqual(bml_rule(nb_red_free, (1, 1), t=2), BML_RED_RIGHT)

        nb_blue_free = np.array([[0, 0, 0], [0, 2, 0], [0, 0, 0]])
        self.assertEqual(bml_rule(nb_blue_free, (1, 1), t=1), BML_BLUE_DOWN)
        self.assertEqual(bml_rule(nb_blue_free, (1, 1), t=2), BML_EMPTY)

    def test_create_hpp_board_np_and_legacy_helpers(self) -> None:
        # Random board creation
        rand_board = create_hpp_board_np(density=0.5, height=10, width=8)
        self.assertEqual(rand_board.shape, (10, 8))
        self.assertTrue(np.issubdtype(rand_board.dtype, np.integer))
        self.assertTrue(np.all((rand_board >= 0) & (rand_board <= 15)))
        self.assertEqual(int(np.sum(rand_board != EMPTY)), int(10 * 8 * 0.5))

        # Binary seed conversion without mutating caller array
        bin_seed = np.zeros((6, 6), dtype=int)
        bin_seed[1:5, 1:5] = 1
        snapshot = bin_seed.copy()
        converted = create_hpp_board_np(initial_state=bin_seed)
        np.testing.assert_array_equal(bin_seed, snapshot)
        nz_vals = set(int(v) for v in np.unique(converted[bin_seed == 1]))
        self.assertTrue(nz_vals.issubset({W_PARTICLE, E_PARTICLE, S_PARTICLE, N_PARTICLE}))

        # Preserving bitmasks
        masks = np.array([[EMPTY, WE_COLLIDE], [NS_COLLIDE, W_PARTICLE]], dtype=int)
        preserved = create_hpp_board_np(initial_state=masks, preserve_bitmasks=True)
        np.testing.assert_array_equal(preserved, masks)

        # Single-cell collision and propagation helpers
        self.assertEqual(hpp_collide(WE_COLLIDE), NS_COLLIDE)
        self.assertEqual(hpp_collide(NS_COLLIDE), WE_COLLIDE)
        self.assertEqual(hpp_collide(N_PARTICLE | E_PARTICLE), N_PARTICLE | E_PARTICLE)

        # Neighborhood with WE_COLLIDE directly north -> scatters NS, sending S into center
        nb = np.zeros((3, 3), dtype=int)
        nb[0, 1] = WE_COLLIDE
        self.assertEqual(hpp_lga_rule(nb, (1, 1), t=1), S_PARTICLE)


if __name__ == "__main__":
    unittest.main()
