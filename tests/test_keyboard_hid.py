"""Hardware-mocked unit tests for framework_led_matrix.core.keyboard_hid."""

from __future__ import annotations

import json
import pathlib
import tempfile
import unittest
from unittest import mock

from framework_led_matrix.core import keyboard_hid as khid


class FakeHidTransport:
    """In-memory HidTransport simulating Framework 16 ANSI Keyboard v0.3.3 or v0.3.2."""

    def __init__(
        self,
        *,
        led_count: int = 97,
        matrix_size: int = 97,
        supports_ext: bool = True,
        qmk_version: str | None = None,
        protocol_version: int = khid.OPENRGB_PROTOCOL_VERSION,
        dev_path: str = "/dev/hidraw99",
    ) -> None:
        self.dev_path = dev_path
        self.led_count = led_count
        self.matrix_size = matrix_size
        self.supports_ext = supports_ext
        self.qmk_version = qmk_version or ("0.3.3" if supports_ext else "0.3.2")
        self.protocol_version = protocol_version
        self.closed = False

        self.mode = khid.MODE_STATIC
        self.speed = 128
        self.h = 10
        self.s = 220
        self.v = 180
        self.enabled_modes = [1, 2, 5, 13, 29, 42]

        # 97 LEDs with deterministic, unique metadata & RGB colors
        self.leds: list[dict[str, int]] = [
            {
                "x": (i * 13) % 224,
                "y": (i // 16) * 10,
                "flags": 4 if i % 5 else 1,
                "r": (i * 3) % 256,
                "g": (i * 5 + 40) % 256,
                "b": (i * 7 + 80) % 256,
                "keycode": 0x04 + (i % 60),
            }
            for i in range(led_count)
        ]
        self.per_key_brightness: list[int] = [255] * led_count

        self.written_packets: list[bytes] = []
        self.eeprom_saves: list[tuple[int, bytes]] = []
        self.bootloader_jumped = False
        self._pending_reply: bytes | None = None

    def _make_reply(self, cmd: int, status: int = khid.OPENRGB_SUCCESS) -> bytearray:
        resp = bytearray(khid.RAW_EPSIZE)
        resp[0] = cmd
        resp[62] = status
        resp[63] = khid.OPENRGB_END_OF_MESSAGE
        return resp

    def write(self, packet: bytes) -> int:
        if self.closed:
            raise OSError("Transport closed")
        if len(packet) != khid.RAW_EPSIZE + 1:
            raise AssertionError(f"Expected 65-byte report-ID packet, got {len(packet)}")
        if packet[0] != 0x00:
            raise AssertionError(f"Expected report ID 0x00 at byte 0, got 0x{packet[0]:02x}")

        raw = bytes(packet)
        self.written_packets.append(raw)
        payload = raw[1:]
        cmd = payload[0]

        if cmd == khid.CMD_GET_PROTOCOL_VERSION:
            r = self._make_reply(cmd)
            r[1] = self.protocol_version
            self._pending_reply = bytes(r)
        elif cmd == khid.CMD_GET_QMK_VERSION:
            r = self._make_reply(cmd)
            enc = self.qmk_version.encode("ascii")
            r[1 : 1 + len(enc)] = enc
            self._pending_reply = bytes(r)
        elif cmd == khid.CMD_GET_DEVICE_INFO:
            r = self._make_reply(cmd)
            r[1] = self.led_count
            r[2] = self.matrix_size
            self._pending_reply = bytes(r)
        elif cmd == khid.CMD_GET_MODE_INFO:
            r = self._make_reply(cmd)
            r[1] = self.mode
            r[2] = self.speed
            r[3] = self.h
            r[4] = self.s
            r[5] = self.v
            self._pending_reply = bytes(r)
        elif cmd == khid.CMD_GET_LED_INFO:
            start_idx = payload[1]
            count = payload[2]
            r = self._make_reply(cmd)
            for i in range(count):
                led = self.leds[start_idx + i]
                off = 1 + i * 7
                r[off] = led["x"]
                r[off + 1] = led["y"]
                r[off + 2] = led["flags"]
                r[off + 3] = led["r"]
                r[off + 4] = led["g"]
                r[off + 5] = led["b"]
                r[off + 6] = led["keycode"]
            self._pending_reply = bytes(r)
        elif cmd == khid.CMD_GET_ENABLED_MODES:
            r = self._make_reply(cmd)
            for i, m in enumerate(self.enabled_modes):
                r[1 + i] = m
            self._pending_reply = bytes(r)
        elif cmd == khid.CMD_SET_MODE:
            h, s, v, mode, speed, save = payload[1:7]
            self.h = h
            self.s = s
            self.v = v
            self.mode = mode
            self.speed = speed
            if save:
                self.eeprom_saves.append((cmd, payload))
            self._pending_reply = bytes(self._make_reply(cmd))
        elif cmd == khid.CMD_SET_SINGLE_LED:
            idx, red, green, blue = payload[1:5]
            if 0 <= idx < self.led_count:
                self.leds[idx]["r"] = red
                self.leds[idx]["g"] = green
                self.leds[idx]["b"] = blue
                self._pending_reply = bytes(self._make_reply(cmd))
            else:
                self._pending_reply = bytes(self._make_reply(cmd, khid.OPENRGB_FAILURE))
        elif cmd == khid.CMD_SET_LEDS:
            count = payload[1]
            for j in range(count):
                off = 2 + j * 4
                idx = payload[off]
                if idx >= self.led_count:
                    raise AssertionError(f"Out-of-bounds LED index {idx} in CMD_SET_LEDS")
                self.leds[idx]["r"] = payload[off + 1]
                self.leds[idx]["g"] = payload[off + 2]
                self.leds[idx]["b"] = payload[off + 3]
            # Fire-and-forget: no reply enqueued
            self._pending_reply = None
        elif cmd == khid.CMD_EXT_SET_UNIVERSAL_BRIGHTNESS:
            if not self.supports_ext:
                self._pending_reply = bytes(self._make_reply(cmd, khid.OPENRGB_FAILURE))
            else:
                val, save = payload[1], payload[2]
                self.v = val
                if save:
                    self.eeprom_saves.append((cmd, payload))
                r = self._make_reply(cmd)
                r[1] = val
                self._pending_reply = bytes(r)
        elif cmd == khid.CMD_EXT_SET_PER_KEY_BRIGHTNESS:
            if self.supports_ext:
                count = payload[1]
                for j in range(count):
                    idx = payload[2 + j * 2]
                    val = payload[3 + j * 2]
                    if idx >= self.led_count:
                        raise AssertionError(
                            f"Out-of-bounds LED index {idx} in CMD_EXT_SET_PER_KEY_BRIGHTNESS"
                        )
                    self.per_key_brightness[idx] = val
            # Fire-and-forget: no reply enqueued
            self._pending_reply = None
        elif cmd == khid.CMD_EXT_FILL_PER_KEY_BRIGHTNESS:
            if not self.supports_ext:
                self._pending_reply = bytes(self._make_reply(cmd, khid.OPENRGB_FAILURE))
            else:
                val = payload[1]
                self.per_key_brightness = [val] * self.led_count
                self._pending_reply = bytes(self._make_reply(cmd))
        elif cmd == khid.CMD_EXT_GET_PER_KEY_BRIGHTNESS:
            if not self.supports_ext:
                self._pending_reply = bytes(self._make_reply(cmd, khid.OPENRGB_FAILURE))
            else:
                start_idx, count = payload[1], payload[2]
                r = self._make_reply(cmd)
                for i in range(count):
                    r[1 + i] = self.per_key_brightness[start_idx + i]
                self._pending_reply = bytes(r)
        elif cmd == khid.CMD_EXT_BOOTLOADER_JUMP:
            if self.supports_ext and payload[1:5] == khid.BOOTLOADER_MAGIC:
                self.bootloader_jumped = True
                self._pending_reply = bytes(self._make_reply(cmd))
            else:
                self._pending_reply = bytes(self._make_reply(cmd, khid.OPENRGB_FAILURE))
        else:
            self._pending_reply = bytes(self._make_reply(cmd, khid.OPENRGB_FAILURE))

        return len(raw)

    def read(self, size: int = khid.RAW_EPSIZE, timeout: float = 0.5) -> bytes:
        if self.closed:
            raise OSError("Transport closed")
        if self._pending_reply is None:
            raise TimeoutError("No reply queued")
        reply = self._pending_reply[:size]
        self._pending_reply = None
        return reply

    def close(self) -> None:
        self.closed = True


class TestFW16KeyboardProtocol(unittest.TestCase):
    """Protocol packets, extension detection, save=False defaults, chunking, state, bootloader."""

    def test_all_commands_send_65_byte_report_id_zero_packets(self) -> None:
        transport = FakeHidTransport(supports_ext=True)
        with khid.FW16Keyboard(transport=transport) as kb:
            self.assertEqual(kb.get_protocol_version(), 0x0E)          # 0x01
            self.assertEqual(kb.get_qmk_version(), "0.3.3")            # 0x02
            self.assertEqual(kb.get_device_info(), (97, 97))           # 0x03
            self.assertEqual(kb.get_mode_info(), (1, 128, 10, 220, 180))  # 0x04
            self.assertEqual(len(kb.get_leds_info()), 97)              # 0x05
            self.assertEqual(kb.get_enabled_modes(), [1, 2, 5, 13, 29, 42])  # 0x06
            kb.set_mode(khid.MODE_DIRECT, 100, 0, 255, 200)            # 0x07
            kb.set_single_led(0, 11, 22, 33)                           # 0x08
            kb.set_frame([(1, 2, 3)] * 5)                              # 0x09
            self.assertEqual(kb.set_universal_brightness(150), 150)    # 0xF0
            kb.set_per_key_brightness({0: 100, 1: 200})                # 0xF1
            kb.fill_per_key_brightness(240)                            # 0xF2
            self.assertEqual(kb.get_per_key_brightness(), [240] * 97)  # 0xF3
            kb.jump_bootloader(confirm_magic=True)                     # 0xFE

        self.assertTrue(transport.closed)
        self.assertTrue(transport.bootloader_jumped)

        observed_cmds = {pkt[1] for pkt in transport.written_packets}
        expected_cmds = {
            0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08, 0x09,
            0xF0, 0xF1, 0xF2, 0xF3, 0xFE,
        }
        self.assertEqual(observed_cmds, expected_cmds)
        for pkt in transport.written_packets:
            self.assertEqual(len(pkt), 65)
            self.assertEqual(pkt[0], 0x00)

    def test_supports_ext_brightness_autodetection_v033_vs_v032(self) -> None:
        t_v033 = FakeHidTransport(supports_ext=True)
        with khid.FW16Keyboard(transport=t_v033) as kb33:
            self.assertTrue(kb33.supports_ext_brightness)
            info = kb33.get_info_dict()
            self.assertTrue(info["supports_ext_brightness"])
            self.assertEqual(info["qmk_version"], "0.3.3")

        t_v032 = FakeHidTransport(supports_ext=False)
        with khid.FW16Keyboard(transport=t_v032) as kb32:
            self.assertFalse(kb32.supports_ext_brightness)
            info = kb32.get_info_dict()
            self.assertFalse(info["supports_ext_brightness"])
            self.assertEqual(info["qmk_version"], "0.3.2")

            with self.assertRaises(RuntimeError):
                kb32.set_universal_brightness(128)
            with self.assertRaises(RuntimeError):
                kb32.set_per_key_brightness([255] * 97)
            with self.assertRaises(RuntimeError):
                kb32.fill_per_key_brightness(255)
            with self.assertRaises(RuntimeError):
                kb32.get_per_key_brightness()

    def test_set_mode_and_universal_brightness_default_to_save_false(self) -> None:
        transport = FakeHidTransport(supports_ext=True)
        with khid.FW16Keyboard(transport=transport) as kb:
            transport.written_packets.clear()

            # Default save=False (RAM-only => byte 0)
            kb.set_mode(khid.MODE_DIRECT, speed=64, h=10, s=200, v=150)
            mode_pkt_default = transport.written_packets[-1]
            self.assertEqual(mode_pkt_default[1], khid.CMD_SET_MODE)
            self.assertEqual(list(mode_pkt_default[2:8]), [10, 200, 150, 42, 64, 0])
            self.assertEqual(transport.eeprom_saves, [])

            # Explicit save=True => byte 1
            kb.set_mode(khid.MODE_STATIC, speed=128, h=30, s=255, v=220, save=True)
            mode_pkt_save = transport.written_packets[-1]
            self.assertEqual(list(mode_pkt_save[2:8]), [30, 255, 220, 1, 128, 1])
            self.assertEqual(len(transport.eeprom_saves), 1)

            # Universal brightness default save=False => byte 0
            ret = kb.set_universal_brightness(123)
            self.assertEqual(ret, 123)
            ub_pkt_default = transport.written_packets[-1]
            self.assertEqual(
                list(ub_pkt_default[1:4]),
                [khid.CMD_EXT_SET_UNIVERSAL_BRIGHTNESS, 123, 0],
            )
            self.assertEqual(len(transport.eeprom_saves), 1)

            # Universal brightness explicit save=True => byte 1 + clamping
            ret_save = kb.set_universal_brightness(999, save=True)
            self.assertEqual(ret_save, 255)
            ub_pkt_save = transport.written_packets[-1]
            self.assertEqual(
                list(ub_pkt_save[1:4]),
                [khid.CMD_EXT_SET_UNIVERSAL_BRIGHTNESS, 255, 1],
            )
            self.assertEqual(len(transport.eeprom_saves), 2)

            # set_direct_mode uses save=False and defaults v=255 if current v==0
            transport.v = 0
            kb.set_direct_mode()
            dm_pkt = transport.written_packets[-1]
            self.assertEqual(dm_pkt[1], khid.CMD_SET_MODE)
            self.assertEqual(dm_pkt[4], 255)  # v promoted to 255
            self.assertEqual(dm_pkt[5], khid.MODE_DIRECT)
            self.assertEqual(dm_pkt[7], 0)    # save=0

    def test_set_frame_chunks_97_leds_into_7_packets_clamps_and_bounds_checks(self) -> None:
        transport = FakeHidTransport(led_count=97, supports_ext=True)
        with khid.FW16Keyboard(transport=transport) as kb:
            transport.written_packets.clear()

            # Provide 110 colors (> 97) including out-of-range channel values
            colors = [(-10, 300, i * 3) for i in range(110)]
            kb.set_frame(colors)

            self.assertEqual(len(transport.written_packets), 7)
            chunk_sizes = [pkt[2] for pkt in transport.written_packets]
            self.assertEqual(chunk_sizes, [15, 15, 15, 15, 15, 15, 7])

            seen_indices: list[int] = []
            for pkt in transport.written_packets:
                self.assertEqual(pkt[0], 0x00)
                self.assertEqual(pkt[1], khid.CMD_SET_LEDS)
                count = pkt[2]
                for j in range(count):
                    off = 3 + j * 4
                    led_idx, r, g, b = pkt[off], pkt[off + 1], pkt[off + 2], pkt[off + 3]
                    self.assertLess(led_idx, 97)
                    self.assertEqual(r, 0)
                    self.assertEqual(g, 255)
                    self.assertEqual(b, min(255, led_idx * 3))
                    seen_indices.append(led_idx)

            self.assertEqual(seen_indices, list(range(97)))

    def test_set_per_key_brightness_chunks_97_leds_into_4_packets_clamps_and_bounds_checks(self) -> None:
        transport = FakeHidTransport(led_count=97, supports_ext=True)
        with khid.FW16Keyboard(transport=transport) as kb:
            transport.written_packets.clear()

            # List input with > 97 entries and values needing clamping
            values = [(-5 if i == 0 else 500 if i == 96 else i * 2) for i in range(115)]
            kb.set_per_key_brightness(values)

            self.assertEqual(len(transport.written_packets), 4)
            chunk_sizes = [pkt[2] for pkt in transport.written_packets]
            self.assertEqual(chunk_sizes, [30, 30, 30, 7])

            seen: list[tuple[int, int]] = []
            for pkt in transport.written_packets:
                self.assertEqual(pkt[0], 0x00)
                self.assertEqual(pkt[1], khid.CMD_EXT_SET_PER_KEY_BRIGHTNESS)
                count = pkt[2]
                for j in range(count):
                    idx = pkt[3 + j * 2]
                    val = pkt[4 + j * 2]
                    self.assertLess(idx, 97)
                    seen.append((idx, val))

            self.assertEqual([i for i, _ in seen], list(range(97)))
            self.assertEqual(transport.per_key_brightness[0], 0)
            self.assertEqual(transport.per_key_brightness[50], 100)
            self.assertEqual(transport.per_key_brightness[96], 255)

            # Dict input ignores negative, >= led_count, and bool keys; clamps valid values
            transport.written_packets.clear()
            kb.set_per_key_brightness({-1: 100, 97: 100, 200: 100, True: 50, 2: -10, 95: 400})
            self.assertEqual(len(transport.written_packets), 1)
            pkt = transport.written_packets[0]
            self.assertEqual(pkt[2], 2)  # only keys 2 and 95
            self.assertEqual(transport.per_key_brightness[2], 0)
            self.assertEqual(transport.per_key_brightness[95], 255)

    def test_get_leds_info_parses_all_97_leds_accurately(self) -> None:
        transport = FakeHidTransport(led_count=97, supports_ext=True)
        with khid.FW16Keyboard(transport=transport) as kb:
            transport.written_packets.clear()
            leds = kb.get_leds_info()

            # 97 LEDs at 8 per packet => ceil(97 / 8) = 13 packets (12*8 + 1)
            self.assertEqual(len(transport.written_packets), 13)
            self.assertEqual(len(leds), 97)
            for idx, led in enumerate(leds):
                expected = transport.leds[idx]
                self.assertEqual(led.index, idx)
                self.assertEqual(led.x, expected["x"])
                self.assertEqual(led.y, expected["y"])
                self.assertEqual(led.flags, expected["flags"])
                self.assertEqual(led.r, expected["r"])
                self.assertEqual(led.g, expected["g"])
                self.assertEqual(led.b, expected["b"])
                self.assertEqual(led.keycode, expected["keycode"])

            positions = kb.get_led_positions()
            self.assertEqual(len(positions), 97)
            self.assertEqual(
                positions[0],
                (0, transport.leds[0]["x"], transport.leds[0]["y"], transport.leds[0]["flags"]),
            )

    def test_capture_and_restore_state_roundtrip_ram_only_v033(self) -> None:
        transport = FakeHidTransport(led_count=97, supports_ext=True)
        transport.mode = khid.MODE_DIRECT
        transport.speed = 91
        transport.h = 44
        transport.s = 211
        transport.v = 147
        for i in range(97):
            transport.leds[i]["r"] = (i * 11 + 5) % 256
            transport.leds[i]["g"] = (i * 17 + 19) % 256
            transport.leds[i]["b"] = (i * 23 + 37) % 256
        transport.per_key_brightness = [(i * 9 + 15) % 256 for i in range(97)]

        orig_colors = [(l["r"], l["g"], l["b"]) for l in transport.leds]
        orig_pkb = list(transport.per_key_brightness)

        with khid.FW16Keyboard(transport=transport) as kb:
            state = kb.capture_state()
            self.assertEqual((state.mode, state.speed, state.h, state.s, state.v), (42, 91, 44, 211, 147))
            self.assertEqual(state.direct_colors, orig_colors)
            self.assertEqual(state.per_key_brightness, orig_pkb)
            self.assertEqual(state.led_count, 97)

            # Scramble hardware state completely
            transport.mode = khid.MODE_STATIC
            transport.speed = 250
            transport.h, transport.s, transport.v = 0, 0, 10
            for i in range(97):
                transport.leds[i]["r"] = 0
                transport.leds[i]["g"] = 0
                transport.leds[i]["b"] = 0
            transport.per_key_brightness = [1] * 97
            transport.written_packets.clear()
            transport.eeprom_saves.clear()

            # Restore and assert exact state + strictly save=0 on every command
            kb.restore_state(state)

            self.assertEqual(
                (transport.mode, transport.speed, transport.h, transport.s, transport.v),
                (42, 91, 44, 211, 147),
            )
            self.assertEqual(
                [(l["r"], l["g"], l["b"]) for l in transport.leds],
                orig_colors,
            )
            self.assertEqual(transport.per_key_brightness, orig_pkb)
            self.assertEqual(transport.eeprom_saves, [])

            for pkt in transport.written_packets:
                if pkt[1] == khid.CMD_SET_MODE:
                    self.assertEqual(pkt[7], 0)
                elif pkt[1] == khid.CMD_EXT_SET_UNIVERSAL_BRIGHTNESS:
                    self.assertEqual(pkt[3], 0)

    def test_capture_and_restore_state_v032_skips_extensions(self) -> None:
        transport = FakeHidTransport(led_count=97, supports_ext=False)
        with khid.FW16Keyboard(transport=transport) as kb:
            state = kb.capture_state()
            self.assertIsNone(state.per_key_brightness)
            transport.written_packets.clear()
            kb.restore_state(state)
            cmds = {pkt[1] for pkt in transport.written_packets}
            self.assertNotIn(khid.CMD_EXT_SET_UNIVERSAL_BRIGHTNESS, cmds)
            self.assertNotIn(khid.CMD_EXT_SET_PER_KEY_BRIGHTNESS, cmds)
            self.assertEqual(transport.eeprom_saves, [])

    def test_jump_bootloader_requires_confirm_magic_true(self) -> None:
        transport = FakeHidTransport(supports_ext=True)
        with khid.FW16Keyboard(transport=transport) as kb:
            transport.written_packets.clear()

            with self.assertRaises(ValueError):
                kb.jump_bootloader()
            with self.assertRaises(ValueError):
                kb.jump_bootloader(confirm_magic=False)
            with self.assertRaises(ValueError):
                kb.jump_bootloader(confirm_magic=1)  # type: ignore[arg-type]

            self.assertEqual(transport.written_packets, [])
            self.assertFalse(transport.bootloader_jumped)

            kb.jump_bootloader(confirm_magic=True)
            self.assertTrue(transport.bootloader_jumped)
            self.assertEqual(len(transport.written_packets), 1)
            pkt = transport.written_packets[0]
            self.assertEqual(len(pkt), 65)
            self.assertEqual(pkt[:6], bytes([0x00, 0xFE, 0xCA, 0xFE, 0xBA, 0xBE]))

    def test_jump_bootloader_raises_on_v032_rejection(self) -> None:
        transport = FakeHidTransport(supports_ext=False)
        with khid.FW16Keyboard(transport=transport) as kb:
            with self.assertRaises(RuntimeError):
                kb.jump_bootloader(confirm_magic=True)

    def test_set_single_led_bounds_checking(self) -> None:
        transport = FakeHidTransport(led_count=97, supports_ext=True)
        with khid.FW16Keyboard(transport=transport) as kb:
            with self.assertRaises(ValueError):
                kb.set_single_led(-1, 255, 0, 0)
            with self.assertRaises(ValueError):
                kb.set_single_led(97, 255, 0, 0)
            with self.assertRaises(ValueError):
                kb.set_single_led(True, 255, 0, 0)
            kb.set_single_led(96, -5, 128, 300)
            self.assertEqual(
                (transport.leds[96]["r"], transport.leds[96]["g"], transport.leds[96]["b"]),
                (0, 128, 255),
            )


class TestFindOpenrgbHidraw(unittest.TestCase):
    """Fake /sys/class/hidraw discovery and strict 32AC:0012 filtering."""

    @staticmethod
    def _create_hidraw(root: pathlib.Path, name: str, vid: str, pid: str) -> None:
        dev_dir = root / name / "device"
        dev_dir.mkdir(parents=True, exist_ok=True)
        uevent = (
            f"DRIVER=hid-generic\n"
            f"HID_ID=0003:0000{vid.upper()}:0000{pid.upper()}\n"
            f"HID_NAME=Mock HID {vid}:{pid}\n"
        )
        (dev_dir / "uevent").write_text(uevent, encoding="utf-8")

    def test_ignores_non_ansi_and_picks_openrgb_v14_interface(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = pathlib.Path(tmpdir)
            self._create_hidraw(root, "hidraw0", "046D", "C52B")  # Logitech mouse
            self._create_hidraw(root, "hidraw1", "32AC", "0020")  # LED Matrix
            self._create_hidraw(root, "hidraw2", "32AC", "0012")  # ANSI keyboard boot iface
            self._create_hidraw(root, "hidraw3", "32AC", "0012")  # ANSI keyboard OpenRGB iface

            opened_devs: list[str] = []
            fd_to_dev = {100: "/dev/hidraw2", 101: "/dev/hidraw3"}
            dev_to_fd = {"/dev/hidraw2": 100, "/dev/hidraw3": 101}

            def fake_open(dev: str, flags: int) -> int:
                opened_devs.append(dev)
                return dev_to_fd[dev]

            def fake_select(rlist: list[int], wlist: list[int], xlist: list[int], timeout: float):
                if rlist and fd_to_dev.get(rlist[0]) == "/dev/hidraw3":
                    return (rlist, [], [])
                return ([], [], [])

            def fake_read(fd: int, size: int) -> bytes:
                if fd_to_dev[fd] == "/dev/hidraw3":
                    resp = bytearray(khid.RAW_EPSIZE)
                    resp[0] = khid.CMD_GET_PROTOCOL_VERSION
                    resp[1] = khid.OPENRGB_PROTOCOL_VERSION
                    return bytes(resp)
                return b""

            with (
                mock.patch.object(khid.os, "open", side_effect=fake_open),
                mock.patch.object(khid.os, "write", return_value=65) as mock_write,
                mock.patch.object(khid.os, "read", side_effect=fake_read),
                mock.patch.object(khid.os, "close") as mock_close,
                mock.patch.object(khid.select, "select", side_effect=fake_select),
            ):
                dev = khid.find_openrgb_hidraw(sysfs_root=str(root))

            self.assertEqual(dev, "/dev/hidraw3")
            # Never attempted to open non-32AC:0012 devices
            self.assertEqual(opened_devs, ["/dev/hidraw2", "/dev/hidraw3"])
            self.assertEqual(mock_write.call_count, 2)
            self.assertEqual(mock_close.call_count, 2)

    def test_reports_specific_unsupported_framework_modules(self) -> None:
        cases = [
            ("0013", "Framework 16 RGB Macropad", "32ac:0013"),
            ("0014", "Framework 16 Numpad", "32ac:0014"),
            ("0018", "Framework 16 ISO Keyboard", "32ac:0018"),
            ("0019", "Framework 16 JIS Keyboard", "32ac:0019"),
        ]
        for pid_hex, expected_name, expected_id in cases:
            with self.subTest(pid=pid_hex):
                with tempfile.TemporaryDirectory() as tmpdir:
                    root = pathlib.Path(tmpdir)
                    self._create_hidraw(root, "hidraw0", "32AC", pid_hex)
                    with self.assertRaises(RuntimeError) as ctx:
                        khid.find_openrgb_hidraw(sysfs_root=str(root))
                    msg = str(ctx.exception)
                    self.assertIn(expected_name, msg)
                    self.assertIn(expected_id, msg)

    def test_permission_denied_message_mentions_udev(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = pathlib.Path(tmpdir)
            self._create_hidraw(root, "hidraw0", "32AC", "0012")
            with mock.patch.object(khid.os, "open", side_effect=PermissionError("denied")):
                with self.assertRaises(RuntimeError) as ctx:
                    khid.find_openrgb_hidraw(sysfs_root=str(root))
            msg = str(ctx.exception).lower()
            self.assertIn("permission", msg)
            self.assertIn("udev", msg)

    def test_missing_device_raises_clear_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            with self.assertRaises(RuntimeError) as ctx:
                khid.find_openrgb_hidraw(sysfs_root=tmpdir)
            self.assertIn("32ac:0012", str(ctx.exception).lower())


class TestColorModeAndSnapshotHelpers(unittest.TestCase):
    """Tests for parse_color, resolve_mode_id, and save_snapshot/load_snapshot."""

    def test_parse_color_all_presets_and_formats(self) -> None:
        # Every preset in NAMED_COLORS
        for name, expected_rgb in khid.NAMED_COLORS.items():
            self.assertEqual(khid.parse_color(name), expected_rgb)
            self.assertEqual(khid.parse_color(name.upper()), expected_rgb)
            self.assertEqual(khid.parse_color(name.replace("-", "_")), expected_rgb)

        # #RGB shorthand
        self.assertEqual(khid.parse_color("#f0a"), (255, 0, 170))
        self.assertEqual(khid.parse_color("#0F8"), (0, 255, 136))

        # #RRGGBB and RRGGBB
        self.assertEqual(khid.parse_color("#123456"), (0x12, 0x34, 0x56))
        self.assertEqual(khid.parse_color("abcdef"), (0xAB, 0xCD, 0xEF))

        # R,G,B with whitespace
        self.assertEqual(khid.parse_color("0, 128, 255"), (0, 128, 255))
        self.assertEqual(khid.parse_color("  12,34,56  "), (12, 34, 56))

        # Invalid inputs
        for bad in ("", "   ", "not-a-color", "#12", "#12345", "#gggggg", "256,0,0", "-1,0,0", "1,2"):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    khid.parse_color(bad)
        with self.assertRaises(ValueError):
            khid.parse_color(123)  # type: ignore[arg-type]

    def test_resolve_mode_id_int_name_aliases_and_invalid(self) -> None:
        self.assertEqual(khid.resolve_mode_id(0), 0)
        self.assertEqual(khid.resolve_mode_id(1), 1)
        self.assertEqual(khid.resolve_mode_id(42), 42)
        self.assertEqual(khid.resolve_mode_id("0"), 0)
        self.assertEqual(khid.resolve_mode_id("42"), 42)

        for mode_id, mode_name in khid.OPENRGB_MODE_NAMES.items():
            self.assertEqual(khid.resolve_mode_id(mode_name), mode_id)
            self.assertEqual(khid.resolve_mode_id(mode_name.upper().replace("_", "-")), mode_id)

        self.assertEqual(khid.resolve_mode_id("off"), 0)
        self.assertEqual(khid.resolve_mode_id("none"), 0)
        self.assertEqual(khid.resolve_mode_id("solid"), 1)
        self.assertEqual(khid.resolve_mode_id("solid_color"), 1)
        self.assertEqual(khid.resolve_mode_id("openrgb_direct"), 42)
        self.assertEqual(khid.resolve_mode_id("digital rain"), 29)

        for bad in (-1, 43, "-1", "43", "", "   ", "unknown_mode", True, False, 1.5):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    khid.resolve_mode_id(bad)  # type: ignore[arg-type]

    def test_save_and_load_snapshot_roundtrip_v033_and_v032(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            snap33_path = pathlib.Path(tmpdir) / "nested" / "snap_v033.json"
            t33 = FakeHidTransport(led_count=97, supports_ext=True)
            t33.v = 199
            t33.per_key_brightness = [(i * 3) % 256 for i in range(97)]
            with khid.FW16Keyboard(transport=t33) as kb33:
                saved = khid.save_snapshot(kb33, snap33_path)
            loaded = khid.load_snapshot(snap33_path)
            self.assertEqual(loaded, saved)
            self.assertEqual(loaded["version"], 1)
            self.assertEqual(loaded["led_count"], 97)
            self.assertEqual(loaded["universal_brightness"], 199)
            self.assertEqual(len(loaded["colors"]), 97)
            self.assertEqual(loaded["per_key_brightness"], t33.per_key_brightness)

            # v0.3.2 snapshot has per_key_brightness = None
            snap32_path = pathlib.Path(tmpdir) / "snap_v032.json"
            t32 = FakeHidTransport(led_count=97, supports_ext=False)
            with khid.FW16Keyboard(transport=t32) as kb32:
                saved32 = khid.save_snapshot(kb32, snap32_path)
            loaded32 = khid.load_snapshot(snap32_path)
            self.assertEqual(loaded32, saved32)
            self.assertIsNone(loaded32["per_key_brightness"])

    def test_load_snapshot_rejects_malformed_json_and_invalid_schemas(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = pathlib.Path(tmpdir)

            # Missing file
            with self.assertRaises(FileNotFoundError):
                khid.load_snapshot(root / "does_not_exist.json")

            # Broken JSON syntax
            broken = root / "broken.json"
            broken.write_text("{not valid json", encoding="utf-8")
            with self.assertRaises(ValueError):
                khid.load_snapshot(broken)

            # Valid base template (2 LEDs for concise mutation tests)
            base = {
                "version": 1,
                "led_count": 2,
                "colors": [[10, 20, 30], [40, 50, 60]],
                "per_key_brightness": [100, 200],
                "universal_brightness": 180,
            }

            bad_payloads: list[tuple[str, object]] = [
                ("root_list", [1, 2, 3]),
                ("bad_version", {**base, "version": 2}),
                ("bool_version", {**base, "version": True}),
                ("zero_led_count", {**base, "led_count": 0, "colors": []}),
                ("oversized_led_count", {**base, "led_count": 256}),
                ("wrong_colors_len", {**base, "colors": [[1, 2, 3]]}),
                ("bad_color_tuple_len", {**base, "colors": [[1, 2], [4, 5, 6]]}),
                ("color_channel_gt_255", {**base, "colors": [[256, 0, 0], [0, 0, 0]]}),
                ("color_channel_neg", {**base, "colors": [[-1, 0, 0], [0, 0, 0]]}),
                ("color_channel_bool", {**base, "colors": [[True, 0, 0], [0, 0, 0]]}),
                ("wrong_pkb_len", {**base, "per_key_brightness": [100]}),
                ("bad_pkb_val", {**base, "per_key_brightness": [100, 300]}),
                ("bad_universal_brightness", {**base, "universal_brightness": 300}),
                ("missing_universal_brightness", {k: v for k, v in base.items() if k != "universal_brightness"}),
            ]

            for label, payload in bad_payloads:
                with self.subTest(case=label):
                    p = root / f"{label}.json"
                    p.write_text(json.dumps(payload), encoding="utf-8")
                    with self.assertRaises(ValueError):
                        khid.load_snapshot(p)


if __name__ == "__main__":
    unittest.main()
