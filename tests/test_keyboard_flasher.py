"""Hardware-mocked unit tests for framework_led_matrix.core.keyboard_flasher."""

from __future__ import annotations

import hashlib
import os
import pathlib
import struct
import tempfile
import unittest
from typing import Any
from unittest import mock

from framework_led_matrix.core import keyboard_flasher as kf


def build_synthetic_uf2(
    *,
    num_blocks: int = 4,
    base_addr: int = kf.RP2040_FLASH_BASE,
    payload_size: int = 256,
    family_id: int = kf.RP2040_FAMILY_ID,
    flags: int = kf.UF2_FLAG_FAMILY_ID_PRESENT,
    block_overrides: dict[int, dict[str, Any]] | None = None,
) -> bytes:
    """Construct synthetic multi-block RP2040 UF2 bytes entirely in memory.

    Optional ``block_overrides`` maps a 0-based block index to header/trailer field
    overrides (``magic0``, ``magic1``, ``flags``, ``target_addr``, ``payload_size``,
    ``block_no``, ``total_blocks``, ``family_id``, ``magic_end``) to test corruption
    detection on arbitrary blocks.
    """
    overrides = block_overrides or {}
    out = bytearray()
    for i in range(num_blocks):
        ov = overrides.get(i, {})
        magic0 = ov.get("magic0", kf.UF2_MAGIC_START0)
        magic1 = ov.get("magic1", kf.UF2_MAGIC_START1)
        blk_flags = ov.get("flags", flags)
        target_addr = ov.get("target_addr", base_addr + i * payload_size)
        blk_payload_size = ov.get("payload_size", payload_size)
        block_no = ov.get("block_no", i)
        total_blocks = ov.get("total_blocks", num_blocks)
        blk_family_id = ov.get("family_id", family_id)
        magic_end = ov.get("magic_end", kf.UF2_MAGIC_END)

        block = bytearray(kf.UF2_BLOCK_SIZE)
        struct.pack_into(
            "<8I",
            block,
            0,
            magic0,
            magic1,
            blk_flags,
            target_addr,
            blk_payload_size,
            block_no,
            total_blocks,
            blk_family_id,
        )
        # Fill deterministic dummy firmware bytes in the 476-byte data area
        fill_len = min(476, max(0, blk_payload_size))
        for j in range(fill_len):
            block[32 + j] = (i * 31 + j) & 0xFF
        struct.pack_into("<I", block, 508, magic_end)
        out.extend(block)
    return bytes(out)


def _write_temp_uf2(tmpdir: pathlib.Path, name: str, data: bytes) -> pathlib.Path:
    """Write UF2 test bytes ONLY inside a TemporaryDirectory (never in git workspace)."""
    p = tmpdir / name
    p.write_bytes(data)
    return p


def _create_usb_device(
    usb_root: pathlib.Path,
    dev_name: str,
    *,
    vid: str,
    pid: str,
    busnum: int = 1,
    devnum: int = 2,
    product: str = "Mock USB Device",
    manufacturer: str = "Framework",
    bcd_device: str = "0001",
    reset_iface_hex: str | None = None,
) -> pathlib.Path:
    dev_dir = usb_root / dev_name
    dev_dir.mkdir(parents=True, exist_ok=True)
    (dev_dir / "idVendor").write_text(f"{vid}\n", encoding="utf-8")
    (dev_dir / "idProduct").write_text(f"{pid}\n", encoding="utf-8")
    (dev_dir / "busnum").write_text(f"{busnum}\n", encoding="utf-8")
    (dev_dir / "devnum").write_text(f"{devnum}\n", encoding="utf-8")
    (dev_dir / "product").write_text(f"{product}\n", encoding="utf-8")
    (dev_dir / "manufacturer").write_text(f"{manufacturer}\n", encoding="utf-8")
    (dev_dir / "bcdDevice").write_text(f"{bcd_device}\n", encoding="utf-8")

    # Standard HID interface (class 03)
    hid_iface = dev_dir / f"{dev_name}:1.0"
    hid_iface.mkdir(exist_ok=True)
    (hid_iface / "bInterfaceClass").write_text("03\n", encoding="utf-8")
    (hid_iface / "bInterfaceSubClass").write_text("01\n", encoding="utf-8")
    (hid_iface / "bInterfaceProtocol").write_text("01\n", encoding="utf-8")
    (hid_iface / "bInterfaceNumber").write_text("00\n", encoding="utf-8")

    if reset_iface_hex is not None:
        rst_iface = dev_dir / f"{dev_name}:1.{int(reset_iface_hex, 16)}"
        rst_iface.mkdir(exist_ok=True)
        (rst_iface / "bInterfaceClass").write_text("ff\n", encoding="utf-8")
        (rst_iface / "bInterfaceSubClass").write_text("00\n", encoding="utf-8")
        (rst_iface / "bInterfaceProtocol").write_text("01\n", encoding="utf-8")
        (rst_iface / "bInterfaceNumber").write_text(f"{reset_iface_hex}\n", encoding="utf-8")

    return dev_dir


def _create_hidraw_node(hidraw_root: pathlib.Path, name: str, vid: str, pid: str) -> None:
    dev_dir = hidraw_root / name / "device"
    dev_dir.mkdir(parents=True, exist_ok=True)
    (dev_dir / "uevent").write_text(
        f"DRIVER=hid-generic\nHID_ID=0003:0000{vid.upper()}:0000{pid.upper()}\n",
        encoding="utf-8",
    )


class TestVerifyUF2(unittest.TestCase):
    """Exhaustive validation tests for every RP2040 UF2 block invariant."""

    def test_valid_synthetic_rp2040_uf2_passes(self) -> None:
        raw = build_synthetic_uf2(num_blocks=6, base_addr=0x10000000, payload_size=256)
        expected_sha = hashlib.sha256(raw).hexdigest()

        with tempfile.TemporaryDirectory() as tmpdir:
            uf2_path = _write_temp_uf2(pathlib.Path(tmpdir), "valid.uf2", raw)
            report = kf.verify_uf2(uf2_path)

        self.assertEqual(report.path, str(uf2_path))
        self.assertEqual(report.size_bytes, 6 * 512)
        self.assertEqual(report.num_blocks, 6)
        self.assertEqual(report.payload_bytes, 6 * 256)
        self.assertEqual(report.min_addr, 0x10000000)
        self.assertEqual(report.max_addr, 0x10000000 + 6 * 256)
        self.assertEqual(report.family_id, kf.RP2040_FAMILY_ID)
        self.assertEqual(report.sha256, expected_sha)
        self.assertEqual(report.warnings, [])
        d = report.to_dict()
        self.assertEqual(d["family_id_hex"], "0xe48bff56")
        self.assertEqual(d["min_addr_hex"], "0x10000000")
        self.assertEqual(d["sha256"], expected_sha)

    def test_valid_uf2_overlapping_1mib_reserved_region_emits_warning(self) -> None:
        raw = build_synthetic_uf2(
            num_blocks=2,
            base_addr=kf._FRAMEWORK_1MIB_RESERVED_START,
            payload_size=256,
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            uf2_path = _write_temp_uf2(pathlib.Path(tmpdir), "high_addr.uf2", raw)
            report = kf.verify_uf2(uf2_path)
        self.assertEqual(len(report.warnings), 1)
        self.assertIn("EEPROM", report.warnings[0])

    def test_rejects_missing_directory_and_non_regular_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = pathlib.Path(tmpdir)

            # Missing file
            with self.assertRaises(kf.FlashSafetyError):
                kf.verify_uf2(root / "nonexistent.uf2")

            # Directory instead of file
            subdir = root / "adir.uf2"
            subdir.mkdir()
            with self.assertRaises(kf.FlashSafetyError):
                kf.verify_uf2(subdir)

            # Non-regular file (named FIFO pipe)
            fifo_path = root / "pipe.uf2"
            os.mkfifo(fifo_path)
            with self.assertRaises(kf.FlashSafetyError):
                kf.verify_uf2(fifo_path)

    def test_rejects_invalid_sizes_too_small_non_multiple_and_over_16mib(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = pathlib.Path(tmpdir)

            for size in (0, 128, 511):
                with self.subTest(small_size=size):
                    p = _write_temp_uf2(root, f"small_{size}.uf2", b"\x00" * size)
                    with self.assertRaises(kf.FlashSafetyError):
                        kf.verify_uf2(p)

            for size in (513, 1000, 1535):
                with self.subTest(unaligned_size=size):
                    p = _write_temp_uf2(root, f"unaligned_{size}.uf2", b"\x00" * size)
                    with self.assertRaises(kf.FlashSafetyError):
                        kf.verify_uf2(p)

            # Sparse > 16 MiB file (takes 0 disk blocks; rejected on stat before read)
            oversized = root / "over_16mib.uf2"
            with open(oversized, "wb") as fh:
                fh.truncate(kf.RP2040_MAX_FLASH_SIZE + kf.UF2_BLOCK_SIZE)
            with self.assertRaises(kf.FlashSafetyError):
                kf.verify_uf2(oversized)

    def test_rejects_corrupt_magics_including_hidden_on_block_3(self) -> None:
        cases = [
            ("block0_magic0", {0: {"magic0": 0xDEADBEEF}}),
            ("block3_magic0", {3: {"magic0": 0xDEADBEEF}}),
            ("block0_magic1", {0: {"magic1": 0x12345678}}),
            ("block3_magic1", {3: {"magic1": 0x12345678}}),
            ("block0_magic_end", {0: {"magic_end": 0x00000000}}),
            ("block3_magic_end", {3: {"magic_end": 0xBAD0BEEF}}),
        ]
        with tempfile.TemporaryDirectory() as tmpdir:
            root = pathlib.Path(tmpdir)
            for label, overrides in cases:
                with self.subTest(case=label):
                    raw = build_synthetic_uf2(num_blocks=5, block_overrides=overrides)
                    p = _write_temp_uf2(root, f"{label}.uf2", raw)
                    with self.assertRaises(kf.FlashSafetyError):
                        kf.verify_uf2(p)

    def test_rejects_bad_flags_and_wrong_family_id(self) -> None:
        samd21_family = 0x68ED2B88
        stm32f4_family = 0x57755A57
        cases = [
            ("missing_family_flag_blk0", {0: {"flags": 0x00000000}}),
            ("missing_family_flag_blk3", {3: {"flags": 0x00000000}}),
            (
                "not_main_flash_flag_blk0",
                {0: {"flags": kf.UF2_FLAG_FAMILY_ID_PRESENT | kf.UF2_FLAG_NOT_MAIN_FLASH}},
            ),
            (
                "not_main_flash_flag_blk3",
                {3: {"flags": kf.UF2_FLAG_FAMILY_ID_PRESENT | kf.UF2_FLAG_NOT_MAIN_FLASH}},
            ),
            ("samd21_family_blk0", {0: {"family_id": samd21_family}}),
            ("stm32_family_blk3", {3: {"family_id": stm32f4_family}}),
        ]
        with tempfile.TemporaryDirectory() as tmpdir:
            root = pathlib.Path(tmpdir)
            for label, overrides in cases:
                with self.subTest(case=label):
                    raw = build_synthetic_uf2(num_blocks=4, block_overrides=overrides)
                    p = _write_temp_uf2(root, f"{label}.uf2", raw)
                    with self.assertRaises(kf.FlashSafetyError):
                        kf.verify_uf2(p)

    def test_rejects_bad_block_sequence_and_mismatched_num_blocks(self) -> None:
        cases = [
            ("block_no_jump", {2: {"block_no": 5}}),
            ("block_no_swapped", {1: {"block_no": 2}, 2: {"block_no": 1}}),
            ("mismatched_num_blocks", {2: {"total_blocks": 9}}),
        ]
        with tempfile.TemporaryDirectory() as tmpdir:
            root = pathlib.Path(tmpdir)
            for label, overrides in cases:
                with self.subTest(case=label):
                    raw = build_synthetic_uf2(num_blocks=4, block_overrides=overrides)
                    p = _write_temp_uf2(root, f"{label}.uf2", raw)
                    with self.assertRaises(kf.FlashSafetyError):
                        kf.verify_uf2(p)

    def test_rejects_invalid_payload_size(self) -> None:
        cases = [
            ("payload_zero", {1: {"payload_size": 0}}),
            ("payload_257", {2: {"payload_size": 257}}),
            ("payload_476", {3: {"payload_size": 476}}),
        ]
        with tempfile.TemporaryDirectory() as tmpdir:
            root = pathlib.Path(tmpdir)
            for label, overrides in cases:
                with self.subTest(case=label):
                    raw = build_synthetic_uf2(num_blocks=4, block_overrides=overrides)
                    p = _write_temp_uf2(root, f"{label}.uf2", raw)
                    with self.assertRaises(kf.FlashSafetyError):
                        kf.verify_uf2(p)

    def test_rejects_out_of_bounds_target_addresses(self) -> None:
        cases = [
            ("rom_zero", {0: {"target_addr": 0x00000000}}, kf.FRAMEWORK_FLASH_SIZE),
            ("just_below_xip", {1: {"target_addr": 0x0FFFFFFF}}, kf.FRAMEWORK_FLASH_SIZE),
            ("sram_addr", {2: {"target_addr": 0x20000000}}, kf.FRAMEWORK_FLASH_SIZE),
            (
                "crosses_2mib_limit",
                {3: {"target_addr": kf.RP2040_FLASH_BASE + kf.FRAMEWORK_FLASH_SIZE - 128}},
                kf.FRAMEWORK_FLASH_SIZE,
            ),
            (
                "exceeds_custom_max_flash",
                {3: {"target_addr": kf.RP2040_FLASH_BASE + 768}},
                768,
            ),
        ]
        with tempfile.TemporaryDirectory() as tmpdir:
            root = pathlib.Path(tmpdir)
            for label, overrides, max_flash in cases:
                with self.subTest(case=label):
                    raw = build_synthetic_uf2(num_blocks=4, block_overrides=overrides)
                    p = _write_temp_uf2(root, f"{label}.uf2", raw)
                    with self.assertRaises(kf.FlashSafetyError):
                        kf.verify_uf2(p, max_flash_bytes=max_flash)

    def test_rejects_overlapping_and_duplicate_target_ranges(self) -> None:
        cases = [
            # Block 0 covers [0x10000000, 0x10000100), block 1 starts at 0x10000080 (overlap)
            ("partial_overlap", {1: {"target_addr": 0x10000080}}),
            # Block 0 and block 2 both write [0x10000000, 0x10000100) (duplicate)
            ("duplicate_range", {2: {"target_addr": 0x10000000}}),
        ]
        with tempfile.TemporaryDirectory() as tmpdir:
            root = pathlib.Path(tmpdir)
            for label, overrides in cases:
                with self.subTest(case=label):
                    raw = build_synthetic_uf2(num_blocks=4, block_overrides=overrides)
                    p = _write_temp_uf2(root, f"{label}.uf2", raw)
                    with self.assertRaises(kf.FlashSafetyError):
                        kf.verify_uf2(p)

    def test_rejects_invalid_max_flash_bytes_arg(self) -> None:
        raw = build_synthetic_uf2(num_blocks=1)
        with tempfile.TemporaryDirectory() as tmpdir:
            p = _write_temp_uf2(pathlib.Path(tmpdir), "ok.uf2", raw)
            for bad in (0, -1, True, kf.RP2040_MAX_FLASH_SIZE + 1):
                with self.subTest(max_flash=bad):
                    with self.assertRaises(kf.FlashSafetyError):
                        kf.verify_uf2(p, max_flash_bytes=bad)  # type: ignore[arg-type]


class TestPreflightChecks(unittest.TestCase):
    """Fake sysfs USB/hidraw/disk topology tests for run_preflight_checks()."""

    def test_clean_ansi_present_passes_and_detects_reset_interface(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = pathlib.Path(tmpdir)
            usb_root = root / "usb"
            hidraw_root = root / "hidraw"
            by_label = root / "disk" / "by-label"
            by_label.mkdir(parents=True)

            _create_usb_device(
                usb_root,
                "1-4.2",
                vid="32ac",
                pid="0012",
                busnum=1,
                devnum=7,
                product="Laptop 16 Keyboard Module - ANSI",
                reset_iface_hex="04",
            )
            _create_hidraw_node(hidraw_root, "hidraw2", "32AC", "0012")

            with mock.patch.object(kf.shutil, "which", return_value=None):
                report = kf.run_preflight_checks(
                    from_bootloader=False,
                    usb_sysfs_root=str(usb_root),
                    hidraw_sysfs_root=str(hidraw_root),
                    by_label_dir=str(by_label),
                )

        self.assertEqual(report.errors, [])
        self.assertTrue(report.ansi_keyboard_present)
        self.assertEqual(report.ansi_usb_path, "/dev/bus/usb/001/007")
        self.assertEqual(report.reset_iface_num, 4)
        self.assertIn("hid_0xfe", report.available_bootloader_paths)
        self.assertIn("usb_reset_interface", report.available_bootloader_paths)
        self.assertEqual(report.unsupported_modules, [])

    def test_missing_ansi_keyboard_is_hard_error_when_not_from_bootloader(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = pathlib.Path(tmpdir)
            usb_root = root / "usb"
            hidraw_root = root / "hidraw"
            by_label = root / "disk" / "by-label"
            usb_root.mkdir()
            hidraw_root.mkdir()
            by_label.mkdir(parents=True)

            report = kf.run_preflight_checks(
                from_bootloader=False,
                usb_sysfs_root=str(usb_root),
                hidraw_sysfs_root=str(hidraw_root),
                by_label_dir=str(by_label),
            )

        self.assertFalse(report.ansi_keyboard_present)
        self.assertTrue(any("32ac:0012" in e for e in report.errors))

    def test_multiple_rp2_usb_devices_is_hard_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = pathlib.Path(tmpdir)
            usb_root = root / "usb"
            hidraw_root = root / "hidraw"
            by_label = root / "disk" / "by-label"
            hidraw_root.mkdir()
            by_label.mkdir(parents=True)

            _create_usb_device(usb_root, "1-1", vid="2e8a", pid="0003", busnum=1, devnum=10)
            _create_usb_device(usb_root, "1-2", vid="2e8a", pid="0003", busnum=1, devnum=11)

            for from_bl in (False, True):
                with self.subTest(from_bootloader=from_bl):
                    report = kf.run_preflight_checks(
                        from_bootloader=from_bl,
                        usb_sysfs_root=str(usb_root),
                        hidraw_sysfs_root=str(hidraw_root),
                        by_label_dir=str(by_label),
                    )
                    self.assertEqual(len(report.rp2_usb_devices), 2)
                    self.assertTrue(any("cross-flash" in e.lower() for e in report.errors))

    def test_multiple_rp2_block_devices_is_hard_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = pathlib.Path(tmpdir)
            usb_root = root / "usb"
            hidraw_root = root / "hidraw"
            disk_root = root / "disk"
            by_label = disk_root / "by-label"
            by_id = disk_root / "by-id"
            fake_devs = root / "fake_devs"
            for d in (usb_root, hidraw_root, by_label, by_id, fake_devs):
                d.mkdir(parents=True)

            dev_a = fake_devs / "rp2_disk_a1"
            dev_b = fake_devs / "rp2_disk_b1"
            dev_a.write_bytes(b"")
            dev_b.write_bytes(b"")

            os.symlink(dev_a, by_label / "RPI-RP2")
            os.symlink(dev_a, by_id / "usb-RPI_RP2_AAA-0:0-part1")
            os.symlink(dev_b, by_id / "usb-RPI_RP2_BBB-0:0-part1")

            report = kf.run_preflight_checks(
                from_bootloader=True,
                usb_sysfs_root=str(usb_root),
                hidraw_sysfs_root=str(hidraw_root),
                by_label_dir=str(by_label),
            )

        self.assertEqual(len(report.rp2_block_devices), 2)
        self.assertTrue(any("cross-flash" in e.lower() for e in report.errors))

    def test_deduplicate_whole_disk_when_partition_present(self) -> None:
        self.assertEqual(
            kf._deduplicate_block_devices({"/dev/sda", "/dev/sda1"}),
            ["/dev/sda1"],
        )
        self.assertEqual(
            kf._deduplicate_block_devices({"/dev/sda", "/dev/sda1", "/dev/sdb1"}),
            ["/dev/sda1", "/dev/sdb1"],
        )

    def test_unexpected_preexisting_rp2_when_not_from_bootloader_is_hard_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = pathlib.Path(tmpdir)
            usb_root = root / "usb"
            hidraw_root = root / "hidraw"
            by_label = root / "disk" / "by-label"
            hidraw_root.mkdir()
            by_label.mkdir(parents=True)

            _create_usb_device(usb_root, "1-1", vid="32ac", pid="0012", busnum=1, devnum=2)
            _create_usb_device(usb_root, "1-2", vid="2e8a", pid="0003", busnum=1, devnum=3)

            report = kf.run_preflight_checks(
                from_bootloader=False,
                usb_sysfs_root=str(usb_root),
                hidraw_sysfs_root=str(hidraw_root),
                by_label_dir=str(by_label),
            )

        self.assertTrue(any("pre-existing" in e.lower() for e in report.errors))

    def test_valid_single_rp2_when_from_bootloader_passes(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = pathlib.Path(tmpdir)
            usb_root = root / "usb"
            hidraw_root = root / "hidraw"
            by_label = root / "disk" / "by-label"
            fake_devs = root / "fake_devs"
            for d in (usb_root, hidraw_root, by_label, fake_devs):
                d.mkdir(parents=True)

            _create_usb_device(usb_root, "1-2", vid="2e8a", pid="0003", busnum=1, devnum=5)
            dev_a = fake_devs / "rp2_part1"
            dev_a.write_bytes(b"")
            os.symlink(dev_a, by_label / "RPI-RP2")

            report = kf.run_preflight_checks(
                from_bootloader=True,
                usb_sysfs_root=str(usb_root),
                hidraw_sysfs_root=str(hidraw_root),
                by_label_dir=str(by_label),
            )

        self.assertEqual(report.errors, [])
        self.assertEqual(len(report.rp2_usb_devices), 1)
        self.assertEqual(len(report.rp2_block_devices), 1)

    def test_from_bootloader_without_any_rp2_is_hard_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = pathlib.Path(tmpdir)
            usb_root = root / "usb"
            hidraw_root = root / "hidraw"
            by_label = root / "disk" / "by-label"
            usb_root.mkdir()
            hidraw_root.mkdir()
            by_label.mkdir(parents=True)

            report = kf.run_preflight_checks(
                from_bootloader=True,
                usb_sysfs_root=str(usb_root),
                hidraw_sysfs_root=str(hidraw_root),
                by_label_dir=str(by_label),
            )

        self.assertTrue(any("no rp2040 bootsel" in e.lower() for e in report.errors))

    def test_unsupported_framework_modules_populate_list_and_warnings(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = pathlib.Path(tmpdir)
            usb_root = root / "usb"
            hidraw_root = root / "hidraw"
            by_label = root / "disk" / "by-label"
            hidraw_root.mkdir()
            by_label.mkdir(parents=True)

            _create_usb_device(usb_root, "1-1", vid="32ac", pid="0012", busnum=1, devnum=2)
            _create_usb_device(usb_root, "1-2", vid="32ac", pid="0013", busnum=1, devnum=3)
            _create_usb_device(usb_root, "1-3", vid="32ac", pid="0018", busnum=1, devnum=4)
            _create_usb_device(usb_root, "1-4", vid="32ac", pid="0014", busnum=1, devnum=5)
            _create_usb_device(usb_root, "1-5", vid="32ac", pid="0020", busnum=1, devnum=6)

            report = kf.run_preflight_checks(
                from_bootloader=False,
                usb_sysfs_root=str(usb_root),
                hidraw_sysfs_root=str(hidraw_root),
                by_label_dir=str(by_label),
            )

        self.assertEqual(report.errors, [])
        pids = {m["pid"] for m in report.unsupported_modules}
        names = {m["name"] for m in report.unsupported_modules}
        self.assertEqual(pids, {"0013", "0018", "0014"})
        self.assertIn("Framework 16 RGB Macropad", names)
        self.assertIn("Framework 16 ISO Keyboard", names)
        self.assertIn("Framework 16 Numpad", names)
        # Warnings cover each unsupported module + LED matrix notice
        joined_warnings = "\n".join(report.warnings)
        self.assertIn("Framework 16 RGB Macropad", joined_warnings)
        self.assertIn("Framework 16 ISO Keyboard", joined_warnings)
        self.assertIn("Framework 16 Numpad", joined_warnings)
        self.assertIn("LED Matrix", joined_warnings)


class TestVerifyRp2Mount(unittest.TestCase):
    """INFO_UF2.TXT verification before copying bytes to mounted drive."""

    def test_valid_info_uf2_passes(self) -> None:
        valid_texts = [
            "UF2 Bootloader v3.0\nModel: Raspberry Pi RP2\nBoard-ID: RPI-RP2\n",
            "UF2 Bootloader v2.0\nChip: RP2040\n",
        ]
        for idx, text in enumerate(valid_texts):
            with self.subTest(variant=idx):
                with tempfile.TemporaryDirectory() as tmpdir:
                    mnt = pathlib.Path(tmpdir)
                    (mnt / "INFO_UF2.TXT").write_text(text, encoding="utf-8")
                    out = kf.verify_rp2_mount(mnt)
                    self.assertEqual(out, text)

    def test_rejects_missing_empty_directory_and_non_rp2040_info_uf2(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            mnt = pathlib.Path(tmpdir)

            # Missing INFO_UF2.TXT
            with self.assertRaises(kf.FlashSafetyError):
                kf.verify_rp2_mount(mnt)

            # Empty file
            info = mnt / "INFO_UF2.TXT"
            info.write_text("", encoding="utf-8")
            with self.assertRaises(kf.FlashSafetyError):
                kf.verify_rp2_mount(mnt)

            # Whitespace only
            info.write_text("   \n\t  ", encoding="utf-8")
            with self.assertRaises(kf.FlashSafetyError):
                kf.verify_rp2_mount(mnt)

            # Non-RP2040 UF2 bootloader (e.g. SAMD21)
            info.write_text(
                "UF2 Bootloader v3.7.0\nModel: Adafruit Feather M0\nBoard-ID: SAMD21G18A\n",
                encoding="utf-8",
            )
            with self.assertRaises(kf.FlashSafetyError):
                kf.verify_rp2_mount(mnt)

            # Mentions RP2040 without UF2 Bootloader marker
            info.write_text("RP2040 datasheet notes\n", encoding="utf-8")
            with self.assertRaises(kf.FlashSafetyError):
                kf.verify_rp2_mount(mnt)

            # INFO_UF2.TXT is a directory
            info.unlink()
            info.mkdir()
            with self.assertRaises(kf.FlashSafetyError):
                kf.verify_rp2_mount(mnt)


class TestFlashOrchestrationAndFallbackOrder(unittest.TestCase):
    """dry_run, confirm_callback abort, and 3-path bootloader fallback order."""

    def _setup_clean_env(
        self, root: pathlib.Path, *, from_bootloader: bool = False
    ) -> tuple[pathlib.Path, str, str, str]:
        usb_root = root / "usb"
        hidraw_root = root / "hidraw"
        by_label = root / "disk" / "by-label"
        fake_devs = root / "fake_devs"
        for d in (usb_root, hidraw_root, by_label, fake_devs):
            d.mkdir(parents=True)

        if from_bootloader:
            _create_usb_device(usb_root, "1-2", vid="2e8a", pid="0003", busnum=1, devnum=5)
            dev_a = fake_devs / "rp2_part1"
            dev_a.write_bytes(b"")
            os.symlink(dev_a, by_label / "RPI-RP2")
        else:
            _create_usb_device(
                usb_root,
                "1-1",
                vid="32ac",
                pid="0012",
                busnum=1,
                devnum=4,
                reset_iface_hex="04",
            )
            _create_hidraw_node(hidraw_root, "hidraw0", "32AC", "0012")

        uf2_path = _write_temp_uf2(root, "fw16_ansi.uf2", build_synthetic_uf2(num_blocks=4))
        return uf2_path, str(usb_root), str(hidraw_root), str(by_label)

    def test_dry_run_makes_zero_bootloader_mount_or_copy_calls(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            uf2_path, usb_root, hidraw_root, by_label = self._setup_clean_env(pathlib.Path(tmpdir))

            with (
                mock.patch.object(kf, "try_hid_bootloader") as m_hid,
                mock.patch.object(kf, "try_via_bootloader") as m_via,
                mock.patch.object(kf, "trigger_usb_reset_interface") as m_usb,
                mock.patch.object(kf, "_wait_for_single_rp2_block_device") as m_wait,
                mock.patch.object(kf, "_mount_rp2") as m_mount,
                mock.patch.object(kf, "verify_rp2_mount") as m_verify_mnt,
                mock.patch.object(kf.shutil, "copyfile") as m_copy,
                mock.patch.object(kf.os, "sync") as m_sync,
                mock.patch.object(kf, "_wait_for_ansi_reenumeration") as m_reenum,
            ):
                result = kf.flash_keyboard_uf2(
                    uf2_path,
                    dry_run=True,
                    usb_sysfs_root=usb_root,
                    hidraw_sysfs_root=hidraw_root,
                    by_label_dir=by_label,
                )

            self.assertTrue(result["dry_run"])
            self.assertFalse(result["flashed"])
            self.assertFalse(result["aborted"])
            self.assertEqual(result["uf2"]["num_blocks"], 4)
            self.assertEqual(result["preflight"]["errors"], [])

            m_hid.assert_not_called()
            m_via.assert_not_called()
            m_usb.assert_not_called()
            m_wait.assert_not_called()
            m_mount.assert_not_called()
            m_verify_mnt.assert_not_called()
            m_copy.assert_not_called()
            m_sync.assert_not_called()
            m_reenum.assert_not_called()

    def test_confirm_callback_false_aborts_before_bootloader(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            uf2_path, usb_root, hidraw_root, by_label = self._setup_clean_env(pathlib.Path(tmpdir))
            seen_args: list[tuple[kf.UF2ValidationReport, kf.PreflightReport]] = []

            def reject(uf2_rep: kf.UF2ValidationReport, pre_rep: kf.PreflightReport) -> bool:
                seen_args.append((uf2_rep, pre_rep))
                return False

            with (
                mock.patch.object(kf, "try_hid_bootloader") as m_hid,
                mock.patch.object(kf, "try_via_bootloader") as m_via,
                mock.patch.object(kf, "trigger_usb_reset_interface") as m_usb,
                mock.patch.object(kf, "_wait_for_single_rp2_block_device") as m_wait,
                mock.patch.object(kf, "_mount_rp2") as m_mount,
                mock.patch.object(kf.shutil, "copyfile") as m_copy,
                mock.patch.object(kf.os, "sync") as m_sync,
            ):
                result = kf.flash_keyboard_uf2(
                    uf2_path,
                    confirm_callback=reject,
                    usb_sysfs_root=usb_root,
                    hidraw_sysfs_root=hidraw_root,
                    by_label_dir=by_label,
                )

            self.assertEqual(len(seen_args), 1)
            self.assertIsInstance(seen_args[0][0], kf.UF2ValidationReport)
            self.assertIsInstance(seen_args[0][1], kf.PreflightReport)
            self.assertFalse(result["dry_run"])
            self.assertFalse(result["flashed"])
            self.assertTrue(result["aborted"])

            m_hid.assert_not_called()
            m_via.assert_not_called()
            m_usb.assert_not_called()
            m_wait.assert_not_called()
            m_mount.assert_not_called()
            m_copy.assert_not_called()
            m_sync.assert_not_called()

    def test_bootloader_fallback_path1_hid_short_circuits(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = pathlib.Path(tmpdir)
            uf2_path, usb_root, hidraw_root, by_label = self._setup_clean_env(root)
            mount_dir = root / "rp2_mount"
            mount_dir.mkdir()
            (mount_dir / "INFO_UF2.TXT").write_text(
                "UF2 Bootloader v3.0\nBoard-ID: RPI-RP2\n", encoding="utf-8"
            )

            call_order: list[str] = []

            def fake_hid(*, hidraw_sysfs_root: str) -> bool:
                call_order.append("hid")
                return True

            def fake_via() -> bool:
                call_order.append("via")
                return True

            def fake_usb(*, usb_sysfs_root: str) -> bool:
                call_order.append("usb_reset")
                return True

            with (
                mock.patch.object(kf, "try_hid_bootloader", side_effect=fake_hid),
                mock.patch.object(kf, "try_via_bootloader", side_effect=fake_via),
                mock.patch.object(kf, "trigger_usb_reset_interface", side_effect=fake_usb),
                mock.patch.object(
                    kf, "_wait_for_single_rp2_block_device", return_value="/dev/fake_rp2"
                ),
                mock.patch.object(kf, "_mount_rp2", return_value=(str(mount_dir), None)),
                mock.patch.object(kf.os, "sync") as m_sync,
                mock.patch.object(
                    kf,
                    "_wait_for_ansi_reenumeration",
                    return_value={"vid": "32ac", "pid": "0012"},
                ),
            ):
                result = kf.flash_keyboard_uf2(
                    uf2_path,
                    confirm_callback=lambda *_: True,
                    usb_sysfs_root=usb_root,
                    hidraw_sysfs_root=hidraw_root,
                    by_label_dir=by_label,
                )

            self.assertEqual(call_order, ["hid"])
            self.assertTrue(result["flashed"])
            self.assertEqual(result["bootloader_method"], "hid_0xfe")
            self.assertTrue(result["reenumerated"])
            m_sync.assert_called_once()
            self.assertEqual(
                (mount_dir / uf2_path.name).read_bytes(), uf2_path.read_bytes()
            )

    def test_bootloader_fallback_path2_via_used_when_hid_fails(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = pathlib.Path(tmpdir)
            uf2_path, usb_root, hidraw_root, by_label = self._setup_clean_env(root)
            mount_dir = root / "rp2_mount"
            mount_dir.mkdir()
            (mount_dir / "INFO_UF2.TXT").write_text(
                "UF2 Bootloader v3.0\nChip: RP2040\n", encoding="utf-8"
            )

            call_order: list[str] = []

            def fake_hid(*, hidraw_sysfs_root: str) -> bool:
                call_order.append("hid")
                return False

            def fake_via() -> bool:
                call_order.append("via")
                return True

            def fake_usb(*, usb_sysfs_root: str) -> bool:
                call_order.append("usb_reset")
                return True

            with (
                mock.patch.object(kf, "try_hid_bootloader", side_effect=fake_hid),
                mock.patch.object(kf, "try_via_bootloader", side_effect=fake_via),
                mock.patch.object(kf, "trigger_usb_reset_interface", side_effect=fake_usb),
                mock.patch.object(
                    kf, "_wait_for_single_rp2_block_device", return_value="/dev/fake_rp2"
                ),
                mock.patch.object(kf, "_mount_rp2", return_value=(str(mount_dir), None)),
                mock.patch.object(kf.os, "sync") as m_sync,
                mock.patch.object(
                    kf,
                    "_wait_for_ansi_reenumeration",
                    return_value={"vid": "32ac", "pid": "0012"},
                ),
            ):
                result = kf.flash_keyboard_uf2(
                    uf2_path,
                    usb_sysfs_root=usb_root,
                    hidraw_sysfs_root=hidraw_root,
                    by_label_dir=by_label,
                )

            self.assertEqual(call_order, ["hid", "via"])
            self.assertEqual(result["bootloader_method"], "via_qmk_hid")
            self.assertTrue(result["flashed"])
            m_sync.assert_called_once()

    def test_bootloader_fallback_path3_usb_reset_used_when_hid_and_via_fail(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = pathlib.Path(tmpdir)
            uf2_path, usb_root, hidraw_root, by_label = self._setup_clean_env(root)
            mount_dir = root / "rp2_mount"
            mount_dir.mkdir()
            (mount_dir / "INFO_UF2.TXT").write_text(
                "UF2 Bootloader v3.0\nBoard-ID: RPI-RP2\n", encoding="utf-8"
            )

            call_order: list[str] = []

            def fake_hid(*, hidraw_sysfs_root: str) -> bool:
                call_order.append("hid")
                return False

            def fake_via() -> bool:
                call_order.append("via")
                return False

            def fake_usb(*, usb_sysfs_root: str) -> bool:
                call_order.append("usb_reset")
                return True

            with (
                mock.patch.object(kf, "try_hid_bootloader", side_effect=fake_hid),
                mock.patch.object(kf, "try_via_bootloader", side_effect=fake_via),
                mock.patch.object(kf, "trigger_usb_reset_interface", side_effect=fake_usb),
                mock.patch.object(
                    kf, "_wait_for_single_rp2_block_device", return_value="/dev/fake_rp2"
                ),
                mock.patch.object(kf, "_mount_rp2", return_value=(str(mount_dir), None)),
                mock.patch.object(kf.os, "sync") as m_sync,
                mock.patch.object(kf, "_wait_for_ansi_reenumeration", return_value=None),
            ):
                result = kf.flash_keyboard_uf2(
                    uf2_path,
                    usb_sysfs_root=usb_root,
                    hidraw_sysfs_root=hidraw_root,
                    by_label_dir=by_label,
                )

            self.assertEqual(call_order, ["hid", "via", "usb_reset"])
            self.assertEqual(result["bootloader_method"], "usb_reset_interface")
            self.assertTrue(result["flashed"])
            self.assertFalse(result["reenumerated"])
            m_sync.assert_called_once()

    def test_all_three_bootloader_paths_failing_raises_safety_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            uf2_path, usb_root, hidraw_root, by_label = self._setup_clean_env(pathlib.Path(tmpdir))
            call_order: list[str] = []

            with (
                mock.patch.object(
                    kf,
                    "try_hid_bootloader",
                    side_effect=lambda **_: (call_order.append("hid"), False)[1],
                ),
                mock.patch.object(
                    kf,
                    "try_via_bootloader",
                    side_effect=lambda: (call_order.append("via"), False)[1],
                ),
                mock.patch.object(
                    kf,
                    "trigger_usb_reset_interface",
                    side_effect=lambda **_: (call_order.append("usb_reset"), False)[1],
                ),
                mock.patch.object(kf, "_wait_for_single_rp2_block_device") as m_wait,
                mock.patch.object(kf.shutil, "copyfile") as m_copy,
            ):
                with self.assertRaises(kf.FlashSafetyError):
                    kf.flash_keyboard_uf2(
                        uf2_path,
                        usb_sysfs_root=usb_root,
                        hidraw_sysfs_root=hidraw_root,
                        by_label_dir=by_label,
                    )

            self.assertEqual(call_order, ["hid", "via", "usb_reset"])
            m_wait.assert_not_called()
            m_copy.assert_not_called()

    def test_usb_reset_permission_error_wrapped_in_flash_safety_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            uf2_path, usb_root, hidraw_root, by_label = self._setup_clean_env(pathlib.Path(tmpdir))
            with (
                mock.patch.object(kf, "try_hid_bootloader", return_value=False),
                mock.patch.object(kf, "try_via_bootloader", return_value=False),
                mock.patch.object(
                    kf,
                    "trigger_usb_reset_interface",
                    side_effect=PermissionError("permission denied on /dev/bus/usb/001/004"),
                ),
            ):
                with self.assertRaises(kf.FlashSafetyError) as ctx:
                    kf.flash_keyboard_uf2(
                        uf2_path,
                        usb_sysfs_root=usb_root,
                        hidraw_sysfs_root=hidraw_root,
                        by_label_dir=by_label,
                    )
            self.assertIn("permission", str(ctx.exception).lower())

    def test_from_bootloader_skips_all_software_triggers_and_guards_bad_mount(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = pathlib.Path(tmpdir)
            uf2_path, usb_root, hidraw_root, by_label = self._setup_clean_env(
                root, from_bootloader=True
            )
            bad_mount = root / "wrong_drive"
            bad_mount.mkdir()
            (bad_mount / "INFO_UF2.TXT").write_text("Not an RP2040 drive\n", encoding="utf-8")

            with (
                mock.patch.object(kf, "try_hid_bootloader") as m_hid,
                mock.patch.object(kf, "try_via_bootloader") as m_via,
                mock.patch.object(kf, "trigger_usb_reset_interface") as m_usb,
                mock.patch.object(
                    kf, "_wait_for_single_rp2_block_device", return_value="/dev/fake_rp2"
                ),
                mock.patch.object(kf, "_mount_rp2", return_value=(str(bad_mount), None)),
                mock.patch.object(kf.shutil, "copyfile") as m_copy,
                mock.patch.object(kf.os, "sync") as m_sync,
            ):
                with self.assertRaises(kf.FlashSafetyError):
                    kf.flash_keyboard_uf2(
                        uf2_path,
                        from_bootloader=True,
                        usb_sysfs_root=usb_root,
                        hidraw_sysfs_root=hidraw_root,
                        by_label_dir=by_label,
                    )

            m_hid.assert_not_called()
            m_via.assert_not_called()
            m_usb.assert_not_called()
            m_copy.assert_not_called()
            m_sync.assert_not_called()


if __name__ == "__main__":
    unittest.main()
