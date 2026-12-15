"""Safe Bring-Your-Own-UF2 (BYO-UF2) software flasher for the Framework 16 ANSI Keyboard.

This module intentionally bundles ZERO ``.uf2`` binaries. Users supply their own
compiled or official stock ``.uf2`` image, and every single 512-byte UF2 block,
USB preflight guard, and mounted ``INFO_UF2.TXT`` marker is strictly verified
before a single byte is copied to ``RPI-RP2``.

Safety architecture:
1. Full-block UF2 validation (magic numbers, flags, RP2040 family ID, monotonic
   block indices, flash address bounds, and overlap detection) + SHA-256 digest.
2. Strict USB VID/PID targeting (``32ac:0012`` ANSI Keyboard only) and multi-RP2040
   cross-flash prevention across ``/sys/bus/usb/devices``, ``/dev/disk/by-label``,
   ``/dev/disk/by-id``, and ``lsblk``.
3. Three-path software bootloader entry (HID ``0xFE`` + ``0xCAFEBABE``, VIA
   ``qmk_hid``, and RP2040 USB Reset Interface ``ff/00/01``).
4. Post-mount ``INFO_UF2.TXT`` verification prior to copy + ``os.sync()``.
"""

from __future__ import annotations

import dataclasses
import fcntl
import hashlib
import os
import pathlib
import re
import select
import shutil
import stat
import struct
import subprocess
import tempfile
import time
from typing import Any, Callable

from framework_led_matrix.core.keyboard_hid import (
    ANSI_KEYBOARD_PID,
    BOOTLOADER_MAGIC,
    CMD_EXT_BOOTLOADER_JUMP,
    CMD_GET_PROTOCOL_VERSION,
    FRAMEWORK_VID,
    OPENRGB_PROTOCOL_VERSION,
    OPENRGB_SUCCESS,
    RAW_EPSIZE,
    UNSUPPORTED_KEYBOARD_PIDS,
)

# --- UF2 Format & RP2040 Flash Constants ---
UF2_BLOCK_SIZE = 512
UF2_MAGIC_START0 = 0x0A324655
UF2_MAGIC_START1 = 0x9E5D5157
UF2_MAGIC_END = 0x0AB16F30
UF2_FLAG_NOT_MAIN_FLASH = 0x00000001
UF2_FLAG_FAMILY_ID_PRESENT = 0x00002000

RP2040_FAMILY_ID = 0xE48BFF56
RP2040_FLASH_BASE = 0x10000000
FRAMEWORK_FLASH_SIZE = 2 * 1024 * 1024       # 2 MiB default flash bound (W25Q16)
RP2040_MAX_FLASH_SIZE = 16 * 1024 * 1024     # 16 MiB RP2040 XIP architectural ceiling
# Framework keyboard reserves the top 68 KiB of 1 MiB flash for EEPROM wear-leveling + serial.
_FRAMEWORK_1MIB_RESERVED_START = RP2040_FLASH_BASE + (1 * 1024 * 1024) - (68 * 1024)

# --- USB & Linux usbdevfs Constants ---
RP2040_BOOTSEL_VID = "2e8a"
RP2040_BOOTSEL_PID = "0003"
LED_MATRIX_PID = 0x0020

USBDEVFS_CONTROL = 0xC0185500
USBDEVFS_CLAIMINTERFACE = 0x8004550F

_WHOLE_DISK_DEV_RE = re.compile(
    r"^/dev/(?:sd[a-z]+|vd[a-z]+|hd[a-z]+|mmcblk\d+|nvme\d+n\d+|loop\d+)$"
)
_PARTITION_SUFFIX_RE = re.compile(r"^p?\d+$")


class FlashSafetyError(RuntimeError):
    """Raised whenever any UF2, preflight, cross-flash, or mount safety guard fails."""


@dataclasses.dataclass(frozen=True)
class UF2ValidationReport:
    """Detailed verification report produced by :func:`verify_uf2`."""

    path: str
    size_bytes: int
    num_blocks: int
    payload_bytes: int
    min_addr: int
    max_addr: int
    family_id: int
    sha256: str
    warnings: list[str]

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "size_bytes": self.size_bytes,
            "num_blocks": self.num_blocks,
            "payload_bytes": self.payload_bytes,
            "min_addr": self.min_addr,
            "max_addr": self.max_addr,
            "min_addr_hex": f"0x{self.min_addr:08x}",
            "max_addr_hex": f"0x{self.max_addr:08x}",
            "family_id": self.family_id,
            "family_id_hex": f"0x{self.family_id:08x}",
            "sha256": self.sha256,
            "warnings": list(self.warnings),
        }


@dataclasses.dataclass
class PreflightReport:
    """Hardware topology and safety preflight assessment before flashing."""

    ansi_keyboard_present: bool
    ansi_usb_path: str | None
    reset_iface_num: int | None
    unsupported_modules: list[dict[str, Any]]
    rp2_usb_devices: list[dict[str, Any]]
    rp2_block_devices: list[str]
    available_bootloader_paths: list[str]
    warnings: list[str]
    errors: list[str]

    def to_dict(self) -> dict[str, Any]:
        return {
            "ansi_keyboard_present": self.ansi_keyboard_present,
            "ansi_usb_path": self.ansi_usb_path,
            "reset_iface_num": self.reset_iface_num,
            "unsupported_modules": list(self.unsupported_modules),
            "rp2_usb_devices": list(self.rp2_usb_devices),
            "rp2_block_devices": list(self.rp2_block_devices),
            "available_bootloader_paths": list(self.available_bootloader_paths),
            "warnings": list(self.warnings),
            "errors": list(self.errors),
        }


def verify_uf2(
    path: str | pathlib.Path,
    max_flash_bytes: int = FRAMEWORK_FLASH_SIZE,
) -> UF2ValidationReport:
    """Validate EVERY 512-byte block of an RP2040 UF2 firmware image.

    Raises :class:`FlashSafetyError` if the file is missing, non-regular,
    malformed, targets a non-RP2040 family, falls outside allowed flash bounds,
    or contains overlapping/duplicate address ranges.
    """
    if isinstance(max_flash_bytes, bool) or not isinstance(max_flash_bytes, int):
        raise FlashSafetyError(f"max_flash_bytes must be an int, got {max_flash_bytes!r}")
    if not (1 <= max_flash_bytes <= RP2040_MAX_FLASH_SIZE):
        raise FlashSafetyError(
            f"max_flash_bytes ({max_flash_bytes}) must be between 1 and "
            f"RP2040_MAX_FLASH_SIZE ({RP2040_MAX_FLASH_SIZE})"
        )

    p = pathlib.Path(path)
    try:
        st = os.stat(p)
    except FileNotFoundError as exc:
        raise FlashSafetyError(f"UF2 file not found: {p}") from exc
    except OSError as exc:
        raise FlashSafetyError(f"Cannot stat UF2 file {p}: {exc}") from exc

    if not stat.S_ISREG(st.st_mode):
        raise FlashSafetyError(f"UF2 path is not a regular file: {p}")

    size_bytes = st.st_size
    if size_bytes < UF2_BLOCK_SIZE:
        raise FlashSafetyError(
            f"UF2 file too small ({size_bytes} bytes; minimum {UF2_BLOCK_SIZE} bytes): {p}"
        )
    if size_bytes > RP2040_MAX_FLASH_SIZE:
        raise FlashSafetyError(
            f"UF2 file exceeds RP2040 maximum flash size ({size_bytes} > {RP2040_MAX_FLASH_SIZE}): {p}"
        )
    if size_bytes % UF2_BLOCK_SIZE != 0:
        raise FlashSafetyError(
            f"UF2 file size ({size_bytes}) is not a multiple of {UF2_BLOCK_SIZE} bytes: {p}"
        )

    try:
        data = p.read_bytes()
    except OSError as exc:
        raise FlashSafetyError(f"Failed to read UF2 file {p}: {exc}") from exc

    if len(data) != size_bytes:
        raise FlashSafetyError(
            f"UF2 file changed size during read (expected {size_bytes}, read {len(data)}): {p}"
        )

    sha256 = hashlib.sha256(data).hexdigest()
    num_blocks = size_bytes // UF2_BLOCK_SIZE
    flash_limit = RP2040_FLASH_BASE + max_flash_bytes
    ranges: list[tuple[int, int]] = []
    payload_bytes = 0

    for i in range(num_blocks):
        offset = i * UF2_BLOCK_SIZE
        (
            magic0,
            magic1,
            flags,
            target_addr,
            payload_size,
            block_no,
            total_blocks,
            family_id,
        ) = struct.unpack_from("<8I", data, offset)
        (magic_end,) = struct.unpack_from("<I", data, offset + 508)

        if magic0 != UF2_MAGIC_START0 or magic1 != UF2_MAGIC_START1:
            raise FlashSafetyError(
                f"Block {i}: invalid UF2 start magic (0x{magic0:08x}, 0x{magic1:08x})"
            )
        if magic_end != UF2_MAGIC_END:
            raise FlashSafetyError(
                f"Block {i}: invalid UF2 end magic 0x{magic_end:08x} "
                f"(expected 0x{UF2_MAGIC_END:08x})"
            )
        if (flags & UF2_FLAG_FAMILY_ID_PRESENT) == 0:
            raise FlashSafetyError(
                f"Block {i}: UF2_FLAG_FAMILY_ID_PRESENT (0x{UF2_FLAG_FAMILY_ID_PRESENT:08x}) "
                f"is missing (flags=0x{flags:08x})"
            )
        if (flags & UF2_FLAG_NOT_MAIN_FLASH) != 0:
            raise FlashSafetyError(
                f"Block {i}: UF2_FLAG_NOT_MAIN_FLASH is set (flags=0x{flags:08x}); "
                "refusing non-flash UF2 image"
            )
        if family_id != RP2040_FAMILY_ID:
            raise FlashSafetyError(
                f"Block {i}: wrong UF2 family ID 0x{family_id:08x} "
                f"(expected RP2040 0x{RP2040_FAMILY_ID:08x})"
            )
        if block_no != i:
            raise FlashSafetyError(
                f"Block {i}: unexpected blockNo {block_no} (expected {i})"
            )
        if total_blocks != num_blocks:
            raise FlashSafetyError(
                f"Block {i}: mismatched numBlocks {total_blocks} (expected {num_blocks})"
            )
        if not (1 <= payload_size <= 256):
            raise FlashSafetyError(
                f"Block {i}: invalid payloadSize {payload_size} (expected 1..256)"
            )
        end_addr = target_addr + payload_size
        if target_addr < RP2040_FLASH_BASE or end_addr > flash_limit:
            raise FlashSafetyError(
                f"Block {i}: target range [0x{target_addr:08x}, 0x{end_addr:08x}) "
                f"outside allowed RP2040 flash [0x{RP2040_FLASH_BASE:08x}, 0x{flash_limit:08x})"
            )

        ranges.append((target_addr, end_addr))
        payload_bytes += payload_size

    ranges.sort(key=lambda r: (r[0], r[1]))
    for idx in range(len(ranges) - 1):
        s0, e0 = ranges[idx]
        s1, e1 = ranges[idx + 1]
        if s1 < e0:
            raise FlashSafetyError(
                f"Overlapping or duplicate UF2 address ranges detected: "
                f"[0x{s0:08x}, 0x{e0:08x}) overlaps [0x{s1:08x}, 0x{e1:08x})"
            )

    min_addr = ranges[0][0]
    max_addr = ranges[-1][1]
    warnings: list[str] = []
    if max_addr > _FRAMEWORK_1MIB_RESERVED_START:
        warnings.append(
            f"UF2 extends to 0x{max_addr:08x}, overlapping Framework's 1 MiB EEPROM/serial "
            f"region (>= 0x{_FRAMEWORK_1MIB_RESERVED_START:08x}); verify target flash layout."
        )

    return UF2ValidationReport(
        path=str(p),
        size_bytes=size_bytes,
        num_blocks=num_blocks,
        payload_bytes=payload_bytes,
        min_addr=min_addr,
        max_addr=max_addr,
        family_id=RP2040_FAMILY_ID,
        sha256=sha256,
        warnings=warnings,
    )


def _read_sysfs_text(path: pathlib.Path) -> str | None:
    try:
        return path.read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return None


def scan_usb_devices(usb_sysfs_root: str = "/sys/bus/usb/devices") -> list[dict[str, Any]]:
    """Scan Linux USB sysfs and return structured device records."""
    root = pathlib.Path(usb_sysfs_root)
    if not root.is_dir():
        return []

    devices: list[dict[str, Any]] = []
    for dev_dir in sorted(root.iterdir(), key=lambda p: p.name):
        if not dev_dir.is_dir():
            continue
        vid = _read_sysfs_text(dev_dir / "idVendor")
        pid = _read_sysfs_text(dev_dir / "idProduct")
        if not vid or not pid:
            continue

        vid_l = vid.lower()
        pid_l = pid.lower()

        bus_raw = _read_sysfs_text(dev_dir / "busnum")
        dev_raw = _read_sysfs_text(dev_dir / "devnum")
        busnum: int | None = None
        devnum: int | None = None
        usb_path: str | None = None
        if bus_raw and dev_raw:
            try:
                busnum = int(bus_raw)
                devnum = int(dev_raw)
                usb_path = f"/dev/bus/usb/{busnum:03d}/{devnum:03d}"
            except ValueError:
                busnum = None
                devnum = None

        reset_iface_num: int | None = None
        prefix = f"{dev_dir.name}:"
        try:
            iface_dirs = sorted(
                (p for p in dev_dir.iterdir() if p.is_dir() and p.name.startswith(prefix)),
                key=lambda p: p.name,
            )
        except OSError:
            iface_dirs = []

        for iface_dir in iface_dirs:
            cls = (_read_sysfs_text(iface_dir / "bInterfaceClass") or "").lower()
            sub = (_read_sysfs_text(iface_dir / "bInterfaceSubClass") or "").lower()
            pro = (_read_sysfs_text(iface_dir / "bInterfaceProtocol") or "").lower()
            if cls == "ff" and sub == "00" and pro == "01":
                num_raw = _read_sysfs_text(iface_dir / "bInterfaceNumber")
                if num_raw is not None:
                    try:
                        reset_iface_num = int(num_raw, 16)
                        break
                    except ValueError:
                        pass

        devices.append(
            {
                "sysfs_path": str(dev_dir),
                "vid": vid_l,
                "pid": pid_l,
                "busnum": busnum,
                "devnum": devnum,
                "usb_path": usb_path,
                "bcd_device": _read_sysfs_text(dev_dir / "bcdDevice"),
                "product": _read_sysfs_text(dev_dir / "product"),
                "manufacturer": _read_sysfs_text(dev_dir / "manufacturer"),
                "reset_iface_num": reset_iface_num,
            }
        )

    return devices


def _deduplicate_block_devices(devices: set[str]) -> list[str]:
    """Drop whole-disk parents (e.g. ``/dev/sda``) when a child partition (``/dev/sda1``) exists."""
    cleaned: list[str] = []
    for dev in sorted(devices):
        if _WHOLE_DISK_DEV_RE.match(dev):
            has_partition = any(
                other != dev
                and other.startswith(dev)
                and _PARTITION_SUFFIX_RE.match(other[len(dev) :]) is not None
                for other in devices
            )
            if has_partition:
                continue
        cleaned.append(dev)
    return cleaned


def find_rp2_block_devices(
    by_label_dir: str = "/dev/disk/by-label",
    by_id_dir: str | None = None,
    use_lsblk_fallback: bool = True,
) -> list[str]:
    """Find all currently attached ``RPI-RP2`` mass-storage block devices.

    Checks ``by_label_dir``, sibling/explicit ``by-id`` entries matching
    ``*RPI*RP2*``, and ``lsblk`` (only when scanning the real system path
    ``/dev/disk/by-label`` so isolated tests remain deterministic) so that
    multiple simultaneous ``RPI-RP2`` volumes are never missed even though
    ``/dev/disk/by-label/RPI-RP2`` can only point to a single device.
    """
    found: set[str] = set()
    label_root = pathlib.Path(by_label_dir)

    if label_root.is_dir():
        for entry in sorted(label_root.iterdir(), key=lambda p: p.name):
            name_upper = entry.name.upper()
            if name_upper == "RPI-RP2" or name_upper.startswith("RPI-RP2"):
                found.add(os.path.realpath(entry))

    resolved_by_id = (
        pathlib.Path(by_id_dir)
        if by_id_dir is not None
        else label_root.parent / "by-id"
    )
    if resolved_by_id.is_dir():
        for entry in sorted(resolved_by_id.iterdir(), key=lambda p: p.name):
            name_upper = entry.name.upper()
            if "RPI" in name_upper and "RP2" in name_upper:
                found.add(os.path.realpath(entry))

    if use_lsblk_fallback and os.path.normpath(by_label_dir) == "/dev/disk/by-label":
        lsblk_bin = shutil.which("lsblk")
        if lsblk_bin:
            try:
                proc = subprocess.run(
                    [lsblk_bin, "-rnpo", "NAME,LABEL"],
                    capture_output=True,
                    text=True,
                    timeout=3.0,
                    check=False,
                )
                if proc.returncode == 0:
                    for line in proc.stdout.splitlines():
                        parts = line.split(None, 1)
                        if len(parts) == 2 and parts[1].strip().upper() == "RPI-RP2":
                            found.add(os.path.realpath(parts[0].strip()))
            except (OSError, subprocess.SubprocessError):
                pass

    return _deduplicate_block_devices(found)


def _has_ansi_hidraw_node(hidraw_sysfs_root: str) -> bool:
    root = pathlib.Path(hidraw_sysfs_root)
    if not root.is_dir():
        return False
    ansi_token = f"0000{FRAMEWORK_VID:04X}:0000{ANSI_KEYBOARD_PID:04X}"
    for entry in sorted(root.iterdir(), key=lambda p: p.name):
        if not entry.name.startswith("hidraw"):
            continue
        ue = _read_sysfs_text(entry / "device" / "uevent")
        if ue and ansi_token in ue.upper():
            return True
    return False


def run_preflight_checks(
    from_bootloader: bool = False,
    usb_sysfs_root: str = "/sys/bus/usb/devices",
    hidraw_sysfs_root: str = "/sys/class/hidraw",
    by_label_dir: str = "/dev/disk/by-label",
) -> PreflightReport:
    """Run all USB, module, and cross-flash preflight checks without mutating hardware."""
    usb_devices = scan_usb_devices(usb_sysfs_root=usb_sysfs_root)
    rp2_block_devices = find_rp2_block_devices(by_label_dir=by_label_dir)

    fw_vid_hex = f"{FRAMEWORK_VID:04x}"
    ansi_pid_hex = f"{ANSI_KEYBOARD_PID:04x}"
    led_matrix_pid_hex = f"{LED_MATRIX_PID:04x}"

    ansi_devices: list[dict[str, Any]] = []
    unsupported_modules: list[dict[str, Any]] = []
    led_matrix_devices: list[dict[str, Any]] = []
    rp2_usb_devices: list[dict[str, Any]] = []

    for dev in usb_devices:
        vid = dev["vid"]
        pid = dev["pid"]
        if vid == RP2040_BOOTSEL_VID and pid == RP2040_BOOTSEL_PID:
            rp2_usb_devices.append(dev)
            continue
        if vid != fw_vid_hex:
            continue
        if pid == ansi_pid_hex:
            ansi_devices.append(dev)
        elif pid == led_matrix_pid_hex:
            led_matrix_devices.append(dev)
        else:
            try:
                pid_int = int(pid, 16)
            except ValueError:
                continue
            if pid_int in UNSUPPORTED_KEYBOARD_PIDS:
                unsupported_modules.append(
                    {
                        "vid": vid,
                        "pid": pid,
                        "name": UNSUPPORTED_KEYBOARD_PIDS[pid_int],
                        "usb_path": dev.get("usb_path"),
                        "product": dev.get("product"),
                    }
                )

    ansi_keyboard_present = len(ansi_devices) > 0
    ansi_usb_path = ansi_devices[0]["usb_path"] if ansi_keyboard_present else None
    reset_iface_num = ansi_devices[0]["reset_iface_num"] if ansi_keyboard_present else None

    available_bootloader_paths: list[str] = []
    if ansi_keyboard_present:
        if _has_ansi_hidraw_node(hidraw_sysfs_root):
            available_bootloader_paths.append("hid_0xfe")
        if shutil.which("qmk_hid") is not None:
            available_bootloader_paths.append("via_qmk_hid")
        if reset_iface_num is not None:
            available_bootloader_paths.append("usb_reset_interface")

    warnings: list[str] = []
    errors: list[str] = []

    if len(ansi_devices) > 1:
        warnings.append(
            f"Multiple Framework 16 ANSI keyboards (32ac:0012) detected ({len(ansi_devices)}); "
            "disconnect extras to avoid targeting ambiguity."
        )

    for mod in unsupported_modules:
        warnings.append(
            f"Other Framework input module detected: {mod['name']} ({mod['vid']}:{mod['pid']}). "
            "Do NOT put this module into BOOTSEL mode while flashing the ANSI keyboard."
        )

    if led_matrix_devices:
        warnings.append(
            f"{len(led_matrix_devices)} Framework LED Matrix module(s) (32ac:0020) detected "
            "(normal on Framework 16; ensure LED Matrix modules are not in BOOTSEL mode)."
        )

    # --- Hard Anti-Brick / Cross-Flash Guards ---
    if len(rp2_usb_devices) > 1 or len(rp2_block_devices) > 1:
        errors.append(
            f"Multiple RP2040 BOOTSEL devices detected "
            f"(usb={len(rp2_usb_devices)}, block={len(rp2_block_devices)}): "
            "refusing to flash due to cross-flash hazard. Ensure only ONE RPI-RP2 device is active."
        )

    if not from_bootloader and (len(rp2_usb_devices) > 0 or len(rp2_block_devices) > 0):
        errors.append(
            "Unexpected pre-existing RPI-RP2 bootloader device detected. "
            "Refusing automatic bootloader entry; pass --from-bootloader if you intentionally "
            "entered BOOTSEL mode on the ANSI keyboard."
        )

    if not from_bootloader and not ansi_keyboard_present:
        errors.append(
            "Framework 16 ANSI Keyboard (32ac:0012) not detected on USB. "
            "Verify connection or pass --from-bootloader if already in BOOTSEL mode."
        )

    if from_bootloader and len(rp2_usb_devices) == 0 and len(rp2_block_devices) == 0:
        errors.append(
            "No RP2040 BOOTSEL (2e8a:0003 / RPI-RP2) device detected while --from-bootloader was specified."
        )

    return PreflightReport(
        ansi_keyboard_present=ansi_keyboard_present,
        ansi_usb_path=ansi_usb_path,
        reset_iface_num=reset_iface_num,
        unsupported_modules=unsupported_modules,
        rp2_usb_devices=rp2_usb_devices,
        rp2_block_devices=rp2_block_devices,
        available_bootloader_paths=available_bootloader_paths,
        warnings=warnings,
        errors=errors,
    )


def verify_rp2_mount(mount_path: str | pathlib.Path) -> str:
    """Verify ``INFO_UF2.TXT`` at ``mount_path`` identifies an RP2040 UF2 Bootloader.

    Returns the contents of ``INFO_UF2.TXT`` or raises :class:`FlashSafetyError`.
    """
    info_path = pathlib.Path(mount_path) / "INFO_UF2.TXT"
    try:
        st = os.stat(info_path)
    except FileNotFoundError as exc:
        raise FlashSafetyError(
            f"Refusing to copy UF2: INFO_UF2.TXT missing at {mount_path}"
        ) from exc
    except OSError as exc:
        raise FlashSafetyError(f"Cannot inspect {info_path}: {exc}") from exc

    if not stat.S_ISREG(st.st_mode):
        raise FlashSafetyError(f"Refusing to copy UF2: {info_path} is not a regular file")

    try:
        content = info_path.read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        raise FlashSafetyError(f"Failed to read {info_path}: {exc}") from exc

    if not content.strip():
        raise FlashSafetyError(f"Refusing to copy UF2: {info_path} is empty")

    lowered = content.lower()
    has_bootloader = "uf2 bootloader" in lowered
    has_rp2040 = "rp2040" in lowered or "rpi-rp2" in lowered
    if not (has_bootloader and has_rp2040):
        raise FlashSafetyError(
            f"Refusing to copy UF2: {info_path} does not identify an RP2040 UF2 Bootloader "
            f"(content: {content.strip()!r})"
        )

    return content


def try_hid_bootloader(hidraw_sysfs_root: str = "/sys/class/hidraw") -> bool:
    """Path 1: Enter BOOTSEL via v0.3.3+ OpenRGB HID command ``0xFE + 0xCAFEBABE``."""
    root = pathlib.Path(hidraw_sysfs_root)
    if not root.is_dir():
        return False

    ansi_token = f"0000{FRAMEWORK_VID:04X}:0000{ANSI_KEYBOARD_PID:04X}"
    probe_pkt = bytearray(RAW_EPSIZE + 1)
    probe_pkt[0] = 0x00
    probe_pkt[1] = CMD_GET_PROTOCOL_VERSION

    boot_pkt = bytearray(RAW_EPSIZE + 1)
    boot_pkt[0] = 0x00
    boot_pkt[1] = CMD_EXT_BOOTLOADER_JUMP
    boot_pkt[2 : 2 + len(BOOTLOADER_MAGIC)] = BOOTLOADER_MAGIC

    entries = sorted(
        (p for p in root.iterdir() if p.name.startswith("hidraw")),
        key=lambda p: p.name,
    )
    for entry in entries:
        ue = _read_sysfs_text(entry / "device" / "uevent")
        if not ue or ansi_token not in ue.upper():
            continue

        dev = f"/dev/{entry.name}"
        fd: int | None = None
        try:
            fd = os.open(dev, os.O_RDWR | os.O_NONBLOCK)
        except OSError:
            continue

        try:
            # Prove this hidraw endpoint is OpenRGB Protocol v14 (0x01 -> 0x0E)
            os.write(fd, bytes(probe_pkt))
            deadline = time.monotonic() + 0.25
            is_openrgb = False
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
                    is_openrgb = True
                    break

            if not is_openrgb:
                continue

            # Send 0xFE + 0xCAFEBABE magic token and verify OPENRGB_SUCCESS
            os.write(fd, bytes(boot_pkt))
            deadline = time.monotonic() + 0.35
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
                    len(resp) >= 63
                    and resp[0] == CMD_EXT_BOOTLOADER_JUMP
                    and resp[62] == OPENRGB_SUCCESS
                ):
                    return True
                break
        except OSError:
            continue
        finally:
            if fd is not None:
                try:
                    os.close(fd)
                except OSError:
                    pass

    return False


def try_via_bootloader() -> bool:
    """Path 2: Enter BOOTSEL on stock VIA firmware via ``qmk_hid --vid 32ac --pid 0012 via --bootloader``."""
    qmk_hid_bin = shutil.which("qmk_hid")
    if not qmk_hid_bin:
        return False
    try:
        proc = subprocess.run(
            [
                qmk_hid_bin,
                "--vid",
                f"{FRAMEWORK_VID:04x}",
                "--pid",
                f"{ANSI_KEYBOARD_PID:04x}",
                "via",
                "--bootloader",
            ],
            capture_output=True,
            text=True,
            timeout=5.0,
            check=False,
        )
        return proc.returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def trigger_usb_reset_interface(usb_sysfs_root: str = "/sys/bus/usb/devices") -> bool:
    """Path 3: Trigger the RP2040 USB Reset Interface (class ``ff``, subclass ``00``, protocol ``01``)."""
    fw_vid_hex = f"{FRAMEWORK_VID:04x}"
    ansi_pid_hex = f"{ANSI_KEYBOARD_PID:04x}"

    target: dict[str, Any] | None = None
    for dev in scan_usb_devices(usb_sysfs_root=usb_sysfs_root):
        if dev["vid"] == fw_vid_hex and dev["pid"] == ansi_pid_hex:
            target = dev
            break

    if target is None or not target.get("usb_path") or target.get("reset_iface_num") is None:
        return False

    usb_path = str(target["usb_path"])
    iface_num = int(target["reset_iface_num"])

    try:
        fd = os.open(usb_path, os.O_RDWR)
    except PermissionError as exc:
        raise PermissionError(
            f"Permission denied opening {usb_path} for RP2040 USB Reset Interface (iface {iface_num}). "
            'Install a udev rule granting uaccess on SUBSYSTEM=="usb", ATTR{idVendor}=="32ac", '
            'ATTR{idProduct}=="0012", or run with sudo.'
        ) from exc

    try:
        fcntl.ioctl(fd, USBDEVFS_CLAIMINTERFACE, struct.pack("I", iface_num))
        # bmRequestType=0x21 (HOST2DEV|CLASS|INTERFACE), bRequest=0x01 (RESET_REQUEST_BOOTSEL)
        ctrl = struct.pack("BBHHHIP", 0x21, 0x01, 0x0000, iface_num, 0x0000, 1000, 0)
        try:
            fcntl.ioctl(fd, USBDEVFS_CONTROL, ctrl)
        except OSError:
            # Expected: the RP2040 disconnects USB immediately as it jumps to BOOTSEL ROM.
            pass
        return True
    finally:
        try:
            os.close(fd)
        except OSError:
            pass


def _wait_for_single_rp2_block_device(
    timeout: float,
    *,
    usb_sysfs_root: str,
    by_label_dir: str,
) -> str:
    deadline = time.monotonic() + max(0.1, timeout)
    while time.monotonic() < deadline:
        usb_rp2 = [
            d
            for d in scan_usb_devices(usb_sysfs_root=usb_sysfs_root)
            if d["vid"] == RP2040_BOOTSEL_VID and d["pid"] == RP2040_BOOTSEL_PID
        ]
        blocks = find_rp2_block_devices(by_label_dir=by_label_dir)
        if len(usb_rp2) > 1 or len(blocks) > 1:
            raise FlashSafetyError(
                f"Multiple RP2040 BOOTSEL devices appeared during wait "
                f"(usb={len(usb_rp2)}, block={len(blocks)}): aborting to prevent cross-flash!"
            )
        if len(blocks) == 1:
            # Brief settle and re-verify count == 1 before mounting
            time.sleep(0.25)
            blocks_recheck = find_rp2_block_devices(by_label_dir=by_label_dir)
            usb_recheck = [
                d
                for d in scan_usb_devices(usb_sysfs_root=usb_sysfs_root)
                if d["vid"] == RP2040_BOOTSEL_VID and d["pid"] == RP2040_BOOTSEL_PID
            ]
            if len(blocks_recheck) != 1 or len(usb_recheck) > 1:
                raise FlashSafetyError(
                    f"RP2040 BOOTSEL device count changed during verification "
                    f"(usb={len(usb_recheck)}, block={len(blocks_recheck)}): aborting!"
                )
            return blocks_recheck[0]
        time.sleep(0.25)
    raise FlashSafetyError(
        f"Timed out after {timeout:.1f}s waiting for a single RPI-RP2 block device"
    )


def _get_mountpoint(block_dev: str) -> str:
    proc = subprocess.run(
        ["lsblk", "-no", "MOUNTPOINT", block_dev],
        capture_output=True,
        text=True,
        timeout=5.0,
        check=True,
    )
    lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
    return lines[0] if lines else ""


def _mount_rp2(block_dev: str) -> tuple[str, str | None]:
    """Return ``(mount_path, temp_dir_created)`` for ``block_dev``."""
    existing = _get_mountpoint(block_dev)
    if existing:
        return existing, None

    if os.geteuid() == 0:
        temp_dir = tempfile.mkdtemp(prefix="fw16-rpi-rp2-")
        try:
            subprocess.run(
                ["mount", "-t", "vfat", block_dev, temp_dir],
                check=True,
                capture_output=True,
                text=True,
            )
        except Exception:
            try:
                os.rmdir(temp_dir)
            except OSError:
                pass
            raise
        return temp_dir, temp_dir

    subprocess.run(
        ["udisksctl", "mount", "-b", block_dev],
        check=True,
        capture_output=True,
        text=True,
    )
    mounted = _get_mountpoint(block_dev)
    if not mounted:
        raise FlashSafetyError(f"udisksctl reported success, but {block_dev} has no mountpoint")
    return mounted, None


def _wait_for_ansi_reenumeration(
    timeout: float,
    *,
    usb_sysfs_root: str,
) -> dict[str, Any] | None:
    fw_vid_hex = f"{FRAMEWORK_VID:04x}"
    ansi_pid_hex = f"{ANSI_KEYBOARD_PID:04x}"
    deadline = time.monotonic() + max(0.5, timeout)
    # Give RP2040 ROM bootloader a short moment to flash and reboot
    time.sleep(min(1.5, max(0.0, timeout / 4.0)))
    while time.monotonic() < deadline:
        for dev in scan_usb_devices(usb_sysfs_root=usb_sysfs_root):
            if dev["vid"] == fw_vid_hex and dev["pid"] == ansi_pid_hex:
                return dev
        time.sleep(0.25)
    return None


def flash_keyboard_uf2(
    uf2_path: str | pathlib.Path,
    *,
    dry_run: bool = False,
    from_bootloader: bool = False,
    confirm_callback: Callable[[UF2ValidationReport, PreflightReport], bool] | None = None,
    wait_timeout: float = 10.0,
    usb_sysfs_root: str = "/sys/bus/usb/devices",
    hidraw_sysfs_root: str = "/sys/class/hidraw",
    by_label_dir: str = "/dev/disk/by-label",
) -> dict[str, Any]:
    """Safely validate and flash a user-supplied RP2040 ``.uf2`` to the Framework 16 ANSI Keyboard."""
    uf2_file = pathlib.Path(uf2_path)
    uf2_report = verify_uf2(uf2_file)
    preflight = run_preflight_checks(
        from_bootloader=from_bootloader,
        usb_sysfs_root=usb_sysfs_root,
        hidraw_sysfs_root=hidraw_sysfs_root,
        by_label_dir=by_label_dir,
    )

    if preflight.errors:
        raise FlashSafetyError("; ".join(preflight.errors))

    if dry_run:
        return {
            "dry_run": True,
            "flashed": False,
            "aborted": False,
            "uf2": uf2_report.to_dict(),
            "preflight": preflight.to_dict(),
        }

    if confirm_callback is not None:
        if not confirm_callback(uf2_report, preflight):
            return {
                "dry_run": False,
                "flashed": False,
                "aborted": True,
                "uf2": uf2_report.to_dict(),
                "preflight": preflight.to_dict(),
            }

    if from_bootloader:
        bootloader_method = "manual"
    else:
        bootloader_method = ""
        usb_reset_perm_error: PermissionError | None = None
        if try_hid_bootloader(hidraw_sysfs_root=hidraw_sysfs_root):
            bootloader_method = "hid_0xfe"
        elif try_via_bootloader():
            bootloader_method = "via_qmk_hid"
        else:
            try:
                if trigger_usb_reset_interface(usb_sysfs_root=usb_sysfs_root):
                    bootloader_method = "usb_reset_interface"
            except PermissionError as exc:
                usb_reset_perm_error = exc

        if not bootloader_method:
            if usb_reset_perm_error is not None:
                raise FlashSafetyError(
                    f"HID (0xFE) and VIA bootloader paths unavailable, and USB Reset Interface "
                    f"failed with permission error: {usb_reset_perm_error}"
                ) from usb_reset_perm_error
            raise FlashSafetyError(
                "All three software bootloader entry paths (HID 0xFE, VIA qmk_hid, USB Reset "
                "Interface) failed. Enter BOOTSEL manually and retry with --from-bootloader."
            )

    block_dev = _wait_for_single_rp2_block_device(
        wait_timeout,
        usb_sysfs_root=usb_sysfs_root,
        by_label_dir=by_label_dir,
    )

    mount_path, temp_dir = _mount_rp2(block_dev)
    try:
        info_uf2 = verify_rp2_mount(mount_path)
        dest = os.path.join(mount_path, uf2_file.name)
        shutil.copyfile(uf2_file, dest)
        os.sync()
    finally:
        if temp_dir:
            time.sleep(0.5)
            subprocess.run(
                ["umount", "-l", temp_dir],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
            )
            try:
                os.rmdir(temp_dir)
            except OSError:
                pass

    reenum_dev = _wait_for_ansi_reenumeration(
        wait_timeout,
        usb_sysfs_root=usb_sysfs_root,
    )

    return {
        "dry_run": False,
        "flashed": True,
        "aborted": False,
        "bootloader_method": bootloader_method,
        "block_device": block_dev,
        "mount_path": mount_path,
        "info_uf2": info_uf2,
        "reenumerated": reenum_dev is not None,
        "post_flash_device": reenum_dev,
        "uf2": uf2_report.to_dict(),
        "preflight": preflight.to_dict(),
    }
