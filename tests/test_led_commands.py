"""Hardware-mocked unit tests for framework_led_matrix.core.led_commands."""

from __future__ import annotations

import contextlib
import io
import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np
import serial

from framework_led_matrix.core import led_commands


def _make_port(
    device: str,
    vid: int | None,
    pid: int | None,
    location: str | None = None,
    name: str | None = None,
    description: str = "Serial Port",
    hwid: str | None = None,
) -> SimpleNamespace:
    if hwid is None:
        if vid is not None and pid is not None:
            hwid = f"USB VID:PID={vid:04X}:{pid:04X}"
        else:
            hwid = "n/a"
    return SimpleNamespace(
        device=device,
        name=name or os.path.basename(device),
        description=description,
        hwid=hwid,
        vid=vid,
        pid=pid,
        location=location,
    )


class FakeSerial:
    """In-memory serial.Serial double that records writes, flushes, reads, and close."""

    def __init__(
        self,
        port: str,
        baudrate: int = 115200,
        timeout: float | None = 1.0,
        *,
        responses: list[bytes] | None = None,
        write_errors: list[Exception | None] | None = None,
    ) -> None:
        self.port = port
        self.baudrate = baudrate
        self.timeout = timeout
        self.is_open = True
        self.writes: list[bytes] = []
        self.flush_count = 0
        self.close_count = 0
        self._responses = list(responses or [])
        self._write_errors = list(write_errors or [])

    def write(self, data: bytes) -> int:
        if self._write_errors:
            err = self._write_errors.pop(0)
            if err is not None:
                raise err
        payload = bytes(data)
        self.writes.append(payload)
        return len(payload)

    def flush(self) -> None:
        self.flush_count += 1

    def read(self, size: int = 1) -> bytes:
        if self._responses:
            return self._responses.pop(0)[:size]
        return b""

    def close(self) -> None:
        self.is_open = False
        self.close_count += 1


class TestLedCommandsSafety(unittest.TestCase):
    """Hardware safety invariants: forbidden bootloader 0x02 and 64-byte packet cap."""

    def setUp(self) -> None:
        self._orig_verbose = led_commands.log.verbose
        led_commands.log.verbose = False
        led_commands.clear_module_cache()

    def tearDown(self) -> None:
        led_commands.clear_module_cache()
        led_commands.log.verbose = self._orig_verbose

    def test_bootloader_command_is_omitted_and_forbidden(self) -> None:
        self.assertNotIn("bootloader", led_commands.COMMANDS)
        self.assertNotIn(0x02, led_commands.COMMANDS.values())
        self.assertIn(0x02, led_commands.FORBIDDEN_COMMANDS)

    def test_send_command_rejects_0x02_before_opening_serial(self) -> None:
        with (
            mock.patch.object(led_commands, "get_module_paths") as mock_paths,
            mock.patch.object(led_commands.serial, "Serial") as mock_serial,
        ):
            for params in (None, [], [0x00], [0x01, 0x02]):
                for which in ("left", "right", "both"):
                    with self.assertRaises(ValueError):
                        led_commands.send_command(0x02, params, which=which)
            mock_paths.assert_not_called()
            mock_serial.assert_not_called()

    def test_send_command_rejects_payload_exceeding_max_packet_length(self) -> None:
        # Header is 3 bytes ([0x32, 0xAC, cmd]); 62 parameter bytes => 65 bytes (> 64).
        oversized_params = [0] * (led_commands.MAX_PACKET_LENGTH - 3 + 1)
        with (
            mock.patch.object(led_commands, "get_module_paths") as mock_paths,
            mock.patch.object(led_commands.serial, "Serial") as mock_serial,
        ):
            with self.assertRaises(ValueError):
                led_commands.send_command(
                    led_commands.COMMANDS["drawbw"],
                    oversized_params,
                    which="left",
                )
            mock_paths.assert_not_called()
            mock_serial.assert_not_called()

    def test_send_command_allows_exact_max_packet_length(self) -> None:
        exact_params = [0x55] * (led_commands.MAX_PACKET_LENGTH - 3)
        fake = FakeSerial("/dev/ttyACM0")
        with (
            mock.patch.object(
                led_commands,
                "get_module_paths",
                return_value={"left": "/dev/ttyACM0", "right": None},
            ),
            mock.patch.object(led_commands.serial, "Serial", return_value=fake) as mock_serial,
        ):
            led_commands.send_command(
                led_commands.COMMANDS["drawbw"], exact_params, which="left"
            )
            mock_serial.assert_called_once()
            self.assertEqual(len(fake.writes), 1)
            self.assertEqual(len(fake.writes[0]), led_commands.MAX_PACKET_LENGTH)


class TestLedMatrixDiscovery(unittest.TestCase):
    """Strict 32AC:0020 VID/PID filtering and Linux / non-Linux slot assignment."""

    def setUp(self) -> None:
        self._orig_verbose = led_commands.log.verbose
        led_commands.log.verbose = False
        led_commands.clear_module_cache()

    def tearDown(self) -> None:
        led_commands.clear_module_cache()
        led_commands.log.verbose = self._orig_verbose

    def _non_matrix_ports(self) -> list[SimpleNamespace]:
        return [
            _make_port("/dev/ttyUSB0", 0x0403, 0x6001, location="1-1:1.0", description="FTDI"),
            _make_port("/dev/ttyS0", None, None, location=None, description="Onboard UART"),
            _make_port("/dev/ttyACM10", 0x32AC, 0x0012, location="1-2:1.0", description="ANSI Keyboard"),
            _make_port("/dev/ttyACM11", 0x32AC, 0x0013, location="1-3:1.0", description="RGB Macropad"),
            _make_port("/dev/ttyACM12", 0x32AC, 0x0021, location="1-4:1.0", description="Other FW Module"),
        ]

    def test_strict_vid_pid_ignores_non_matrix_ports_on_linux(self) -> None:
        with (
            mock.patch.object(led_commands, "linux", True),
            mock.patch.object(
                led_commands.serial.tools.list_ports,
                "comports",
                return_value=self._non_matrix_ports(),
            ),
            mock.patch.object(led_commands, "_get_linux_by_path_map", return_value={}),
        ):
            paths = led_commands.get_module_paths()
            self.assertEqual(paths, {"left": None, "right": None})

    def test_strict_vid_pid_ignores_non_matrix_ports_on_non_linux(self) -> None:
        ports = self._non_matrix_ports() + [
            _make_port("COM9", 0x32AC, 0x0020, location="1-9.2"),
            _make_port("COM3", 0x32AC, 0x0020, location="1-2.1"),
        ]
        with (
            mock.patch.object(led_commands, "linux", False),
            mock.patch.object(
                led_commands.serial.tools.list_ports,
                "comports",
                return_value=ports,
            ),
        ):
            paths = led_commands.get_module_paths()
            # Sorted deterministically by location: 1-2.1 -> left, 1-9.2 -> right
            self.assertEqual(paths, {"left": "COM3", "right": "COM9"})

            win_paths = led_commands.find_matching_ports_windows()
            self.assertEqual(win_paths, {"left": "COM3", "right": "COM9"})

    def test_non_linux_ignores_all_when_no_32ac_0020(self) -> None:
        with (
            mock.patch.object(led_commands, "linux", False),
            mock.patch.object(
                led_commands.serial.tools.list_ports,
                "comports",
                return_value=self._non_matrix_ports(),
            ),
        ):
            self.assertEqual(
                led_commands.get_module_paths(), {"left": None, "right": None}
            )
            self.assertEqual(
                led_commands.find_matching_ports_windows(), {"left": None, "right": None}
            )

    def test_linux_pci_symlink_mapping_left_and_right(self) -> None:
        # Intentionally assign ACM0 to right and ACM1 to left so order alone cannot guess right.
        with tempfile.TemporaryDirectory() as tmpdir:
            dev_dir = os.path.join(tmpdir, "dev")
            by_path_dir = os.path.join(tmpdir, "by-path")
            os.makedirs(dev_dir)
            os.makedirs(by_path_dir)

            acm0 = os.path.join(dev_dir, "ttyACM0")
            acm1 = os.path.join(dev_dir, "ttyACM1")
            open(acm0, "wb").close()
            open(acm1, "wb").close()

            os.symlink(acm0, os.path.join(by_path_dir, led_commands.RIGHT_PCI_PATH_LINUX))
            os.symlink(acm1, os.path.join(by_path_dir, led_commands.LEFT_PCI_PATH_LINUX))

            # Verify _get_linux_by_path_map resolves symlinks cleanly
            by_path_map = led_commands._get_linux_by_path_map(by_path_dir=by_path_dir)
            self.assertEqual(
                by_path_map[os.path.realpath(acm0)], [led_commands.RIGHT_PCI_PATH_LINUX]
            )
            self.assertEqual(
                by_path_map[os.path.realpath(acm1)], [led_commands.LEFT_PCI_PATH_LINUX]
            )

            ports = self._non_matrix_ports() + [
                _make_port(acm0, 0x32AC, 0x0020, location="3-3.3:1.0"),
                _make_port(acm1, 0x32AC, 0x0020, location="3-4.2:1.0"),
            ]
            with (
                mock.patch.object(led_commands, "linux", True),
                mock.patch.object(
                    led_commands.serial.tools.list_ports, "comports", return_value=ports
                ),
                mock.patch.object(
                    led_commands, "_get_linux_by_path_map", return_value=by_path_map
                ),
            ):
                paths = led_commands.get_module_paths()
                self.assertEqual(paths, {"left": acm1, "right": acm0})

    def test_linux_unrecognized_pci_path_deterministic_sorted_fallback(self) -> None:
        ports = self._non_matrix_ports() + [
            _make_port("/dev/ttyACM2", 0x32AC, 0x0020, location="9-4.1:1.0"),
            _make_port("/dev/ttyACM1", 0x32AC, 0x0020, location="9-1.2:1.0"),
        ]
        by_path_map = {
            "/dev/ttyACM2": ["pci-0000:ff:00.0-usb-0:4.1:1.0"],
            "/dev/ttyACM1": ["pci-0000:ff:00.0-usb-0:1.2:1.0"],
        }
        with (
            mock.patch.object(led_commands, "linux", True),
            mock.patch.object(
                led_commands.serial.tools.list_ports, "comports", return_value=ports
            ),
            mock.patch.object(
                led_commands, "_get_linux_by_path_map", return_value=by_path_map
            ),
        ):
            paths = led_commands.get_module_paths()
            # Sorted by location: 9-1.2:1.0 -> left, 9-4.1:1.0 -> right
            self.assertEqual(
                paths, {"left": "/dev/ttyACM1", "right": "/dev/ttyACM2"}
            )

    def test_linux_hybrid_known_right_and_unknown_fallback_left(self) -> None:
        ports = [
            _make_port("/dev/ttyACM5", 0x32AC, 0x0020, location="unknown-bus:1.0"),
            _make_port(
                "/dev/ttyACM0",
                0x32AC,
                0x0020,
                location=led_commands.RIGHT_PCI_PATH_LINUX,
            ),
        ]
        with (
            mock.patch.object(led_commands, "linux", True),
            mock.patch.object(
                led_commands.serial.tools.list_ports, "comports", return_value=ports
            ),
            mock.patch.object(led_commands, "_get_linux_by_path_map", return_value={}),
        ):
            paths = led_commands.get_module_paths()
            self.assertEqual(
                paths, {"left": "/dev/ttyACM5", "right": "/dev/ttyACM0"}
            )


class TestSerialHandleLifecycle(unittest.TestCase):
    """Persistent handle reuse, single automatic reconnect, close_modules & clear_module_cache."""

    def setUp(self) -> None:
        self._orig_verbose = led_commands.log.verbose
        led_commands.log.verbose = False
        led_commands.clear_module_cache()

    def tearDown(self) -> None:
        led_commands.clear_module_cache()
        led_commands.log.verbose = self._orig_verbose

    def test_draw_greyscale_reuses_single_serial_handle_per_module(self) -> None:
        opened: list[FakeSerial] = []

        def fake_serial_factory(port: str, baudrate: int, timeout: float = 1.0) -> FakeSerial:
            handle = FakeSerial(port, baudrate, timeout)
            opened.append(handle)
            return handle

        matrix = [
            [(row * 7 + col * 11) % 256 for col in range(led_commands.WIDTH)]
            for row in range(led_commands.HEIGHT)
        ]

        with (
            mock.patch.object(
                led_commands,
                "get_module_paths",
                return_value={"left": "/dev/ttyACM0", "right": "/dev/ttyACM1"},
            ),
            mock.patch.object(
                led_commands.serial, "Serial", side_effect=fake_serial_factory
            ) as mock_serial,
        ):
            led_commands.draw_greyscale_on_board(matrix, which="left")
            # 1 open total (NOT 10!)
            self.assertEqual(mock_serial.call_count, 1)
            self.assertEqual(len(opened), 1)
            left_handle = opened[0]
            self.assertEqual(left_handle.port, "/dev/ttyACM0")
            self.assertEqual(len(left_handle.writes), 10)
            self.assertEqual(left_handle.flush_count, 10)

            # First 9 writes are stagecol (0x07) for columns 0..8, 10th is flushcols (0x08)
            for col in range(led_commands.WIDTH):
                pkt = left_handle.writes[col]
                self.assertEqual(pkt[:4], bytes([0x32, 0xAC, 0x07, col]))
                self.assertEqual(len(pkt), 3 + 1 + led_commands.HEIGHT)
            self.assertEqual(left_handle.writes[9], bytes([0x32, 0xAC, 0x08]))

            # Drawing again on both modules opens right once and reuses existing left handle
            led_commands.draw_greyscale_on_board(matrix, which="both")
            self.assertEqual(mock_serial.call_count, 2)
            self.assertEqual(len(left_handle.writes), 20)
            right_handle = opened[1]
            self.assertEqual(right_handle.port, "/dev/ttyACM1")
            self.assertEqual(len(right_handle.writes), 10)

    def test_automatic_single_reconnect_on_serial_exception(self) -> None:
        h1 = FakeSerial("/dev/ttyACM0", write_errors=[serial.SerialException("USB stall")])
        h2 = FakeSerial("/dev/ttyACM0")
        handles = [h1, h2]

        with (
            mock.patch.object(
                led_commands,
                "get_module_paths",
                return_value={"left": "/dev/ttyACM0", "right": None},
            ),
            mock.patch.object(
                led_commands.serial, "Serial", side_effect=handles
            ) as mock_serial,
        ):
            led_commands.send_command(led_commands.COMMANDS["brightness"], [120], which="left")

        self.assertEqual(mock_serial.call_count, 2)
        self.assertEqual(h1.close_count, 1)
        self.assertFalse(h1.is_open)
        self.assertTrue(h2.is_open)
        self.assertEqual(h2.writes, [bytes([0x32, 0xAC, 0x00, 120])])

    def test_automatic_single_reconnect_on_oserror(self) -> None:
        h1 = FakeSerial("/dev/ttyACM0", write_errors=[OSError("broken pipe")])
        h2 = FakeSerial("/dev/ttyACM0")

        with (
            mock.patch.object(
                led_commands,
                "get_module_paths",
                return_value={"left": "/dev/ttyACM0", "right": None},
            ),
            mock.patch.object(
                led_commands.serial, "Serial", side_effect=[h1, h2]
            ) as mock_serial,
        ):
            led_commands.send_command(led_commands.COMMANDS["animate"], [1], which="left")

        self.assertEqual(mock_serial.call_count, 2)
        self.assertEqual(h1.close_count, 1)
        self.assertEqual(h2.writes, [bytes([0x32, 0xAC, 0x04, 1])])

    def test_reconnect_attempts_at_most_once_when_both_writes_fail(self) -> None:
        h1 = FakeSerial("/dev/ttyACM0", write_errors=[serial.SerialException("fail 1")])
        h2 = FakeSerial("/dev/ttyACM0", write_errors=[serial.SerialException("fail 2")])

        with (
            mock.patch.object(
                led_commands,
                "get_module_paths",
                return_value={"left": "/dev/ttyACM0", "right": None},
            ),
            mock.patch.object(
                led_commands.serial, "Serial", side_effect=[h1, h2]
            ) as mock_serial,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            led_commands.send_command(led_commands.COMMANDS["brightness"], [50], which="left")

        self.assertEqual(mock_serial.call_count, 2)
        self.assertEqual(h1.close_count, 1)
        self.assertEqual(h2.close_count, 1)
        self.assertEqual(led_commands._serial_handles, {})

    def test_open_failure_does_not_retry_blindly(self) -> None:
        with (
            mock.patch.object(
                led_commands,
                "get_module_paths",
                return_value={"left": "/dev/ttyACM0", "right": None},
            ),
            mock.patch.object(
                led_commands.serial,
                "Serial",
                side_effect=serial.SerialException("device unplugged"),
            ) as mock_serial,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            led_commands.send_command(led_commands.COMMANDS["brightness"], [50], which="left")

        self.assertEqual(mock_serial.call_count, 1)
        self.assertEqual(led_commands._serial_handles, {})

    def test_close_modules_and_clear_module_cache(self) -> None:
        ports = [
            _make_port("/dev/ttyACM0", 0x32AC, 0x0020, location="1-1:1.0"),
            _make_port("/dev/ttyACM1", 0x32AC, 0x0020, location="1-2:1.0"),
        ]
        opened: dict[str, FakeSerial] = {}

        def fake_serial_factory(port: str, baudrate: int, timeout: float = 1.0) -> FakeSerial:
            h = FakeSerial(port, baudrate, timeout)
            opened[port] = h
            return h

        with (
            mock.patch.object(led_commands, "linux", False),
            mock.patch.object(
                led_commands.serial.tools.list_ports, "comports", return_value=ports
            ) as mock_comports,
            mock.patch.object(
                led_commands.serial, "Serial", side_effect=fake_serial_factory
            ),
        ):
            led_commands.send_command(led_commands.COMMANDS["brightness"], [80], which="both")
            self.assertEqual(mock_comports.call_count, 1)
            self.assertEqual(len(led_commands._serial_handles), 2)
            self.assertTrue(all(h.is_open for h in opened.values()))

            # close_modules closes handles cleanly while preserving cached paths
            led_commands.close_modules()
            self.assertEqual(led_commands._serial_handles, {})
            self.assertTrue(all(not h.is_open for h in opened.values()))
            self.assertTrue(all(h.close_count == 1 for h in opened.values()))
            self.assertEqual(
                led_commands.modules, {"left": "/dev/ttyACM0", "right": "/dev/ttyACM1"}
            )
            # Cached paths avoid re-scanning comports
            led_commands.get_module_paths()
            self.assertEqual(mock_comports.call_count, 1)

            # Re-open handles, then clear_module_cache closes handles AND clears path cache
            led_commands.send_command(led_commands.COMMANDS["brightness"], [90], which="both")
            self.assertEqual(len(led_commands._serial_handles), 2)
            second_handles = list(led_commands._serial_handles.values())

            led_commands.clear_module_cache()
            self.assertEqual(led_commands._serial_handles, {})
            self.assertTrue(all(not h.is_open for h in second_handles))
            self.assertEqual(led_commands.modules, {"left": None, "right": None})
            self.assertFalse(led_commands._modules_scanned)

            # Next get_module_paths must rescan comports
            led_commands.get_module_paths()
            self.assertEqual(mock_comports.call_count, 2)


class TestLedMatrixHelpersAndCommands(unittest.TestCase):
    """Matrix packing, greyscale clamping, version parsing, brightness, and port listings."""

    def setUp(self) -> None:
        self._orig_verbose = led_commands.log.verbose
        led_commands.log.verbose = False
        led_commands.clear_module_cache()

    def tearDown(self) -> None:
        led_commands.clear_module_cache()
        led_commands.log.verbose = self._orig_verbose

    def test_create_matrix_python_list_and_numpy_array_match(self) -> None:
        py_mat = [[0] * led_commands.WIDTH for _ in range(led_commands.HEIGHT)]
        # Set corner and arbitrary pixels including truthy > 1 values
        coords = [(0, 0), (0, 8), (1, 0), (17, 4), (33, 8)]
        for r, c in coords:
            py_mat[r][c] = 255 if (r + c) % 2 else 1

        np_mat = np.array(py_mat, dtype=np.uint8)

        py_payload = led_commands.create_matrix(py_mat)
        np_payload = led_commands.create_matrix(np_mat)

        self.assertEqual(len(py_payload), 39)
        self.assertEqual(py_payload, np_payload)

        expected = [0] * 39
        for r, c in coords:
            idx = c + r * led_commands.WIDTH
            expected[idx // 8] |= 1 << (idx % 8)
        self.assertEqual(py_payload, expected)

        # Full matrix: 306 pixels = 38 full bytes (0xFF) + 2 low bits (0x03)
        full_np = np.ones((led_commands.HEIGHT, led_commands.WIDTH), dtype=np.int32)
        self.assertEqual(led_commands.create_matrix(full_np), [0xFF] * 38 + [0x03])

    def test_create_greyscale_payloads_clamps_values(self) -> None:
        mat = [[128] * led_commands.WIDTH for _ in range(led_commands.HEIGHT)]
        mat[0][0] = -42
        mat[1][0] = 0
        mat[2][0] = 255
        mat[3][0] = 999
        mat[33][8] = -1
        mat[32][8] = 300

        payloads_py = led_commands.create_greyscale_payloads(mat)
        payloads_np = led_commands.create_greyscale_payloads(np.array(mat, dtype=np.int32))
        self.assertEqual(payloads_py, payloads_np)
        self.assertEqual(len(payloads_py), led_commands.WIDTH)

        for col, payload in enumerate(payloads_py):
            self.assertEqual(len(payload), 1 + led_commands.HEIGHT)
            self.assertEqual(payload[0], col)
            self.assertTrue(all(0 <= v <= 255 for v in payload[1:]))

        self.assertEqual(payloads_py[0][1], 0)     # -42 -> 0
        self.assertEqual(payloads_py[0][2], 0)     # 0 -> 0
        self.assertEqual(payloads_py[0][3], 255)   # 255 -> 255
        self.assertEqual(payloads_py[0][4], 255)   # 999 -> 255
        self.assertEqual(payloads_py[8][33], 255)  # 300 -> 255
        self.assertEqual(payloads_py[8][34], 0)    # -1 -> 0

    def test_parse_version_string(self) -> None:
        self.assertEqual(led_commands.parse_version_string(bytes([1, 0x23, 0])), "v1.2.3")
        self.assertEqual(
            led_commands.parse_version_string(bytes([0, 0x21, 1])), "v0.2.1-pre"
        )
        self.assertEqual(
            led_commands.parse_version_string(bytes([2, 0xF9, 0])), "v2.15.9"
        )
        self.assertEqual(
            led_commands.parse_version_string(None), "v?.?.? (Error: No response)"
        )
        self.assertEqual(
            led_commands.parse_version_string(b""), "v?.?.? (Error: No response)"
        )
        self.assertEqual(
            led_commands.parse_version_string(b"\x01\x02"), "v?.?.? (Error: No response)"
        )

    def test_set_brightness_clamping(self) -> None:
        fake = FakeSerial("/dev/ttyACM0")
        with (
            mock.patch.object(
                led_commands,
                "get_module_paths",
                return_value={"left": "/dev/ttyACM0", "right": None},
            ),
            mock.patch.object(led_commands.serial, "Serial", return_value=fake),
        ):
            led_commands.set_brightness(-100, which="left")
            led_commands.set_brightness(0, which="left")
            led_commands.set_brightness(137, which="left")
            led_commands.set_brightness(500, which="left")

        self.assertEqual(
            fake.writes,
            [
                bytes([0x32, 0xAC, 0x00, 0]),
                bytes([0x32, 0xAC, 0x00, 0]),
                bytes([0x32, 0xAC, 0x00, 137]),
                bytes([0x32, 0xAC, 0x00, 255]),
            ],
        )

    def test_get_firmware_version_dict(self) -> None:
        left_fake = FakeSerial("/dev/ttyACM0", responses=[bytes([0, 0x20, 0])])
        right_fake = FakeSerial("/dev/ttyACM1", responses=[bytes([0, 0x21, 1])])
        by_port = {"/dev/ttyACM0": left_fake, "/dev/ttyACM1": right_fake}

        with (
            mock.patch.object(
                led_commands,
                "get_module_paths",
                return_value={"left": "/dev/ttyACM0", "right": "/dev/ttyACM1"},
            ),
            mock.patch.object(
                led_commands.serial,
                "Serial",
                side_effect=lambda port, *args, **kwargs: by_port[port],
            ),
        ):
            info = led_commands.get_firmware_version_dict()

        self.assertEqual(
            info,
            {
                "left": "v0.2.0",
                "right": "v0.2.1-pre",
                "paths": {"left": "/dev/ttyACM0", "right": "/dev/ttyACM1"},
            },
        )
        self.assertEqual(left_fake.writes, [bytes([0x32, 0xAC, 0x20])])
        self.assertEqual(right_fake.writes, [bytes([0x32, 0xAC, 0x20])])

    def test_send_command_both_with_response_rejected(self) -> None:
        with (
            mock.patch.object(led_commands, "get_module_paths") as mock_paths,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            resp = led_commands.send_command(
                led_commands.COMMANDS["version"], which="both", with_response=True
            )
            self.assertIsNone(resp)
            mock_paths.assert_not_called()

    def test_list_ports_data_flags_only_verified_led_matrix(self) -> None:
        ports = [
            _make_port("/dev/ttyACM0", 0x32AC, 0x0020, location="3-4.2:1.0", description="LED Matrix"),
            _make_port("/dev/ttyACM1", 0x32AC, 0x0012, location="3-1.1:1.0", description="ANSI Keyboard"),
            _make_port("/dev/ttyUSB0", 0x10C4, 0xEA60, location="1-2:1.0", description="CP210x"),
        ]
        with mock.patch.object(
            led_commands.serial.tools.list_ports, "comports", return_value=ports
        ):
            data = led_commands.list_ports_data()

        self.assertEqual(len(data), 3)
        self.assertTrue(data[0]["is_framework_led_matrix"])
        self.assertEqual(data[0]["device"], "/dev/ttyACM0")
        self.assertEqual(data[0]["vid"], 0x32AC)
        self.assertEqual(data[0]["pid"], 0x0020)
        self.assertEqual(data[0]["location"], "3-4.2:1.0")
        self.assertFalse(data[1]["is_framework_led_matrix"])
        self.assertFalse(data[2]["is_framework_led_matrix"])

    def test_set_led_and_coordinates_to_matrix(self) -> None:
        mat = led_commands.coordinates_to_matrix([(0, 0), (33, 8), (-1, 0), (34, 0), (0, 9)])
        self.assertEqual(mat[0][0], 1)
        self.assertEqual(mat[33][8], 1)
        self.assertEqual(sum(sum(row) for row in mat), 2)

        led_commands.set_led(mat, 5, 4, 300)
        self.assertEqual(mat[5][4], 255)
        led_commands.set_led(mat, 5, 4, -20)
        self.assertEqual(mat[5][4], 0)
        with contextlib.redirect_stdout(io.StringIO()):
            led_commands.set_led(mat, 99, 0, 100)  # out of bounds, no crash


if __name__ == "__main__":
    unittest.main()
