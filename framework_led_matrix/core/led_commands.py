import atexit
import os
import sys
import threading
from typing import Any, List, Optional, Sequence, Tuple

import serial
import serial.tools.list_ports

WIDTH = 9
HEIGHT = 34
verbose = True
linux = bool(sys.platform == "linux")

# --- HARDWARE SAFETY & USB IDENTITY CONSTANTS ---
FRAMEWORK_VID = 0x32AC
LED_MATRIX_PID = 0x0020
FORBIDDEN_COMMANDS = frozenset({0x02})
MAX_PACKET_LENGTH = 64
BAUDRATE = 115200


class VerboseLogger:
    def __init__(self, verbose: bool = False):
        self.verbose = verbose

    def __call__(self, *args: Any, **kwargs: Any) -> None:
        if self.verbose:
            print(*args, **kwargs)


log = VerboseLogger()
log.verbose = verbose

modules: dict[str, Optional[str]] = {"left": None, "right": None}
_modules_scanned: bool = False
_serial_lock = threading.RLock()
_serial_handles: dict[str, serial.Serial] = {}

# --- HARDWARE CONSTANTS ---
RIGHT_PCI_PATH_WINDOWS = ""
LEFT_PCI_PATH_WINDOWS = ""
RIGHT_PCI_PATH_LINUX = "pci-0000:c2:00.3-usb-0:3.3:1.0"
LEFT_PCI_PATH_LINUX = "pci-0000:c2:00.3-usb-0:4.2:1.0"
RIGHT_PCI_PATH = RIGHT_PCI_PATH_LINUX if linux else RIGHT_PCI_PATH_WINDOWS
LEFT_PCI_PATH = LEFT_PCI_PATH_LINUX if linux else LEFT_PCI_PATH_WINDOWS

DEFAULT_FONT_PATH = "/usr/share/fonts/TTF/DejaVuSansMono.ttf"

# --- COMMAND CONSTANTS ---
# Note: bootloader command 0x02 is intentionally omitted and forbidden for hardware safety.
COMMANDS: dict[str, int] = {
    "brightness": 0x00,
    "pattern": 0x01,
    "sleep": 0x03,
    "animate": 0x04,
    "panic": 0x05,
    "drawbw": 0x06,
    "stagecol": 0x07,
    "flushcols": 0x08,
    "startgame": 0x10,
    "gamecontrol": 0x11,
    "getsleep": 0x03,
    "getanimate": 0x04,
    "gamestatus": 0x12,
    "version": 0x20,
}
PATTERNS: dict[str, List[int]] = {
    "percentage": [0x00],
    "gradient": [0x01],
    "doublegradient": [0x02],
    "lotush": [0x03],
    "zigzag": [0x04],
    "full": [0x05],
    "panic": [0x06],
    "lotusv": [0x07],
}
GAMES: dict[str, List[int]] = {"snake": [0], "pong": [1]}
GAME_CONTROLS: dict[str, Any] = {
    "pong": {
        "far_player": {"left": [2], "right": [3]},
        "close_player": {"left": [5], "right": [6]},
        "stop": [4],
    },
    "snake": {
        "up": [0],
        "down": [1],
        "left": [2],
        "right": [3],
        "stop": [4],
    },
}


def _is_framework_led_matrix(port: Any) -> bool:
    """Return True strictly when a serial port matches Framework LED Matrix VID:PID (32AC:0020)."""
    return (
        getattr(port, "vid", None) == FRAMEWORK_VID
        and getattr(port, "pid", None) == LED_MATRIX_PID
    )


def _port_sort_key(port: Any) -> Tuple[str, str]:
    """Deterministic sort key using (port.location or port.device)."""
    location = getattr(port, "location", None)
    device = getattr(port, "device", None) or ""
    primary = str(location) if location else str(device)
    return (primary, str(device))


def _get_linux_by_path_map(by_path_dir: str = "/dev/serial/by-path") -> dict[str, List[str]]:
    """Map resolved device paths (e.g. '/dev/ttyACM0') to symlink names in /dev/serial/by-path."""
    device_to_symlinks: dict[str, List[str]] = {}
    if not os.path.isdir(by_path_dir):
        return device_to_symlinks
    try:
        for entry in sorted(os.listdir(by_path_dir)):
            full_path = os.path.join(by_path_dir, entry)
            try:
                target = os.path.realpath(full_path)
            except OSError:
                continue
            device_to_symlinks.setdefault(target, []).append(entry)
    except OSError as e:
        log(f"_get_linux_by_path_map: error reading {by_path_dir}: {e}")
    return device_to_symlinks


def find_matching_ports_windows(target_description: Optional[str] = None) -> dict[str, Optional[str]]:
    """Find verified Framework LED Matrix (32AC:0020) ports deterministically.

    Never opens arbitrary COM ports without verifying USB VID/PID.
    """
    verified_ports = sorted(
        (p for p in serial.tools.list_ports.comports() if _is_framework_led_matrix(p)),
        key=_port_sort_key,
    )
    return {
        "left": verified_ports[0].device if len(verified_ports) >= 1 else None,
        "right": verified_ports[1].device if len(verified_ports) >= 2 else None,
    }


def _close_handle_locked(path: str) -> None:
    """Close and remove a single cached serial handle. Caller must hold _serial_lock."""
    handle = _serial_handles.pop(path, None)
    if handle is None:
        return
    try:
        if getattr(handle, "is_open", True):
            handle.close()
    except Exception as e:
        log(f"_close_handle_locked: error closing {path}: {e}")


def _get_serial_handle_locked(path: str) -> serial.Serial:
    """Return an open cached serial handle for ``path``, opening one if needed.

    Caller must hold _serial_lock.
    """
    handle = _serial_handles.get(path)
    if handle is not None and getattr(handle, "is_open", True):
        return handle
    if handle is not None:
        _serial_handles.pop(path, None)
    log(f"_get_serial_handle_locked: opening serial {path} at {BAUDRATE}")
    handle = serial.Serial(path, BAUDRATE, timeout=1.0)
    _serial_handles[path] = handle
    return handle


def close_modules() -> None:
    """Cleanly close all cached serial handles without resetting display state."""
    closed = 0
    with _serial_lock:
        for path in list(_serial_handles.keys()):
            _close_handle_locked(path)
            closed += 1
    if closed:
        log(f"close_modules: closed {closed} cached serial handle(s)")


atexit.register(close_modules)


def clear_module_cache() -> None:
    """Reset cached module paths and close all cached serial connections."""
    global _modules_scanned
    with _serial_lock:
        close_modules()
        modules["left"] = None
        modules["right"] = None
        _modules_scanned = False
    log("clear_module_cache: cleared module path cache and closed serial handles")


def get_module_paths() -> dict[str, Optional[str]]:
    """Find verified Framework LED Matrix (32AC:0020) serial paths for left and right slots.

    On Linux, inspects ``/dev/serial/by-path/`` symlinks and ``port.location`` to match
    ``LEFT_PCI_PATH_LINUX`` / ``RIGHT_PCI_PATH_LINUX`` among strictly verified 32AC:0020 ports,
    falling back deterministically by ``(port.location or port.device)`` for unmatched verified ports.
    On non-Linux platforms, assigns strictly verified 32AC:0020 ports sorted deterministically
    by ``(port.location or port.device)``.

    Returns:
        dict: Mapping ``{'left': path_or_None, 'right': path_or_None}``.
    """
    global _modules_scanned

    with _serial_lock:
        if modules.get("left") is not None and modules.get("right") is not None:
            log("get_module_paths: using cached module paths", modules)
            return modules
        if _modules_scanned and (
            modules.get("left") is not None or modules.get("right") is not None
        ):
            log("get_module_paths: using cached module paths", modules)
            return modules

        verified_ports = [
            port
            for port in serial.tools.list_ports.comports()
            if _is_framework_led_matrix(port)
        ]
        discovered: dict[str, Optional[str]] = {"left": None, "right": None}

        if not linux:
            sorted_ports = sorted(verified_ports, key=_port_sort_key)
            if len(sorted_ports) >= 1:
                discovered["left"] = sorted_ports[0].device
            if len(sorted_ports) >= 2:
                discovered["right"] = sorted_ports[1].device
        else:
            by_path_map = _get_linux_by_path_map()
            unassigned: List[Any] = []

            for port in verified_ports:
                device = port.device
                symlinks = list(by_path_map.get(device, []))
                try:
                    resolved = os.path.realpath(device)
                except OSError:
                    resolved = device
                if resolved != device:
                    for name in by_path_map.get(resolved, []):
                        if name not in symlinks:
                            symlinks.append(name)

                location = getattr(port, "location", None) or ""
                identifiers = symlinks + ([location] if location else [])

                matched_right = bool(RIGHT_PCI_PATH_LINUX) and any(
                    RIGHT_PCI_PATH_LINUX in ident for ident in identifiers
                )
                matched_left = bool(LEFT_PCI_PATH_LINUX) and any(
                    LEFT_PCI_PATH_LINUX in ident for ident in identifiers
                )

                if matched_right and discovered["right"] is None:
                    discovered["right"] = device
                    log(f"get_module_paths: mapped RIGHT -> {device}")
                elif matched_left and discovered["left"] is None:
                    discovered["left"] = device
                    log(f"get_module_paths: mapped LEFT -> {device}")
                else:
                    unassigned.append(port)

            if unassigned:
                unassigned.sort(key=_port_sort_key)
                for slot in ("left", "right"):
                    if discovered[slot] is None and unassigned:
                        port = unassigned.pop(0)
                        discovered[slot] = port.device
                        log(
                            f"get_module_paths: fallback mapped {slot.upper()} -> "
                            f"{port.device} (location={getattr(port, 'location', None)})"
                        )

        modules["left"] = discovered["left"]
        modules["right"] = discovered["right"]
        _modules_scanned = (
            modules["left"] is not None or modules["right"] is not None
        )
        log(f"get_module_paths: result -> {modules}")
        return modules


def create_matrix(matrix_data: Any) -> List[int]:
    """Convert a 2D matrix (34 rows x 9 cols) into a 39-byte drawbw payload.

    Accepts both Python ``list[list[int]]`` and 2D ``numpy.ndarray``.
    Any non-zero/truthy cell is treated as ON (1); zero/falsy as OFF (0).
    """
    log("create_matrix: building payload")
    vals = [0] * 39
    pixels_set = 0
    for row in range(HEIGHT):
        row_data = matrix_data[row]
        for col in range(WIDTH):
            if bool(row_data[col]):
                i = col + row * WIDTH
                vals[i // 8] |= 1 << (i % 8)
                pixels_set += 1
    log(f"create_matrix: packed {pixels_set} pixels into payload")
    return vals


def draw_matrix_on_board(matrix_data: Any, which: str = "both") -> None:
    send_command(COMMANDS["drawbw"], create_matrix(matrix_data), which=which)


def create_greyscale_payloads(matrix_data: Any) -> List[List[int]]:
    """Prepare the 9 separate column payloads for the ``stagecol`` command.

    Args:
        matrix_data: 2D array (34x9) with brightness 0-255.

    Returns:
        List of 9 payloads, each ``[col_index] + [34 bytes of brightness]``.
    """
    all_payloads: List[List[int]] = []
    log("create_greyscale_payloads: preparing 9 column payloads")

    for col in range(WIDTH):
        column_brightness_data: List[int] = []
        for row in range(HEIGHT):
            brightness = int(matrix_data[row][col])
            brightness = max(0, min(255, brightness))
            column_brightness_data.append(brightness)
        all_payloads.append([col] + column_brightness_data)

    log(f"create_greyscale_payloads: created {len(all_payloads)} payloads.")
    return all_payloads


def draw_greyscale_on_board(matrix_data: Any, which: str = "both") -> None:
    """Create and draw a greyscale matrix (34x9, brightness 0-255) on the board."""
    log(f"draw_greyscale_on_board: starting (which={which})")
    all_column_payloads = create_greyscale_payloads(matrix_data)
    for payload in all_column_payloads:
        send_command(COMMANDS["stagecol"], payload, which)
    send_command(COMMANDS["flushcols"], [], which)
    log("draw_greyscale_on_board: flushed staged columns")


def set_led(matrix: Any, row: int, col: int, brightness: int) -> None:
    """Safely set a pixel's brightness in a matrix without sending hardware commands."""
    if 0 <= row < HEIGHT and 0 <= col < WIDTH:
        matrix[row][col] = int(max(0, min(255, int(brightness))))
        log(f"set_led: set ({row},{col}) -> {matrix[row][col]}")
    else:
        log(f"set_led: Warning: Pixel ({row}, {col}) is out of bounds.")
        print(f"Warning: Pixel ({row}, {col}) is out of bounds.")


def set_brightness(brightness: int, which: str = "both") -> None:
    """Set global LED matrix brightness (clamped to 0..255)."""
    clamped = max(0, min(255, int(brightness)))
    log(f"set_brightness: setting brightness={clamped} which={which}")
    send_command(COMMANDS["brightness"], [clamped], which=which)


def send_command(
    command_id: int,
    parameters: Optional[Sequence[int]] = None,
    which: str = "both",
    with_response: bool = False,
) -> Optional[bytes]:
    """Send a single validated command packet to one or both verified LED matrix modules."""
    if command_id in FORBIDDEN_COMMANDS:
        raise ValueError(
            "Refusing to send forbidden bootloader command 0x02 to LED matrix."
        )

    param_list = list(parameters) if parameters is not None else []
    payload = [0x32, 0xAC, command_id] + param_list
    if len(payload) > MAX_PACKET_LENGTH:
        raise ValueError(
            f"Command payload length ({len(payload)} bytes) exceeds "
            f"maximum single-command packet length of {MAX_PACKET_LENGTH} bytes."
        )
    payload_bytes = bytes(payload)

    log(
        f"send_command: enter command_id={command_id} which={which} "
        f"with_response={with_response}"
    )
    if which == "both" and with_response:
        log("send_command: Error - cannot request response from both modules")
        print("Error: Cannot request response from 'both' modules simultaneously.")
        print("Please call separately for 'left' and 'right' if responses are needed.")
        return None

    module_paths = get_module_paths()
    targets: List[Tuple[str, Optional[str]]] = []
    if which == "left":
        targets.append(("left", module_paths.get("left")))
    elif which == "right":
        targets.append(("right", module_paths.get("right")))
    elif which == "both":
        targets.append(("left", module_paths.get("left")))
        targets.append(("right", module_paths.get("right")))
    else:
        log(f"send_command: Error - invalid which parameter '{which}'")
        print(f"Error: 'which' can only be 'left', 'right', or 'both', not '{which}'")
        return None

    response_data: Optional[bytes] = None
    for module_name, path in targets:
        if not path:
            log(f"send_command: Error - Path for '{module_name}' module not found. Skipping.")
            print(f"Error: Path for '{module_name}' module not found. Skipping.")
            continue

        with _serial_lock:
            for attempt in range(2):
                handle: Optional[serial.Serial] = None
                try:
                    handle = _get_serial_handle_locked(path)
                    log(
                        f"send_command: writing payload to {path}: "
                        f"{payload[:16]}{'...' if len(payload) > 16 else ''}"
                    )
                    handle.write(payload_bytes)
                    handle.flush()

                    if with_response:
                        response_data = handle.read(3)
                        log(f"send_command: received response from {path}: {response_data}")
                    else:
                        log(
                            f"send_command: write completed to {path} "
                            "(no response requested)"
                        )
                    break
                except (serial.SerialException, OSError) as e:
                    _close_handle_locked(path)
                    if attempt == 0 and handle is not None:
                        log(
                            f"send_command: serial error on open handle {path} ({e}); "
                            "reconnecting once"
                        )
                        continue
                    log(f"send_command: SerialException/OSError for {path}: {e}")
                    print(f"Error connecting to {path}: {e}")
                    break
                except Exception as e:
                    log(f"send_command: unexpected error for {path}: {e}")
                    print(f"An unexpected error occurred with {path}: {e}")
                    break

    log("send_command: exiting")
    return response_data


def coordinates_to_matrix(
    coordinates: List[Tuple[int, int]] | List[List[int]],
) -> List[List[int]]:
    """Translate a list of (row, col) tuples into a 34x9 2D binary matrix."""
    matrix = [[0 for _ in range(WIDTH)] for _ in range(HEIGHT)]
    for r, c in coordinates:
        if 0 <= r < HEIGHT and 0 <= c < WIDTH:
            matrix[r][c] = 1
    return matrix


def parse_version_string(response_bytes: Optional[bytes]) -> str:
    """Parse a 3-byte firmware version response."""
    log("parse_version_string: parsing response")
    if not response_bytes or len(response_bytes) < 3:
        log("parse_version_string: invalid or missing response")
        return "v?.?.? (Error: No response)"

    try:
        major = response_bytes[0]
        lsb = response_bytes[1]
        pre_release_flag = response_bytes[2]

        # LSB is mmmmPPPP
        minor = (lsb & 0xF0) >> 4
        patch = lsb & 0x0F

        pre_release_str = "-pre" if pre_release_flag == 1 else ""
        version = f"v{major}.{minor}.{patch}{pre_release_str}"
        log(f"parse_version_string: parsed version {version}")
        return version
    except Exception as e:
        log(f"parse_version_string: error parsing response: {e}")
        return f"v?.?.? (Error: {e})"


def get_firmware_version_dict() -> dict[str, Any]:
    """Query both modules for firmware versions and return structured metadata."""
    log("get_firmware_version_dict: querying modules for version")
    paths = dict(get_module_paths())

    right_response = send_command(
        COMMANDS["version"],
        parameters=None,
        which="right",
        with_response=True,
    )
    left_response = send_command(
        COMMANDS["version"],
        parameters=None,
        which="left",
        with_response=True,
    )

    return {
        "left": parse_version_string(left_response),
        "right": parse_version_string(right_response),
        "paths": paths,
    }


def get_firmware_version() -> dict[str, Any]:
    """Get, parse, and print the firmware version for both modules."""
    log("get_firmware_version: querying modules for version")
    print("Querying modules for version...")
    info = get_firmware_version_dict()
    log(f"get_firmware_version: right={info['right']} left={info['left']}")
    print(f"Right LED Module: {info['right']}")
    print(f"Left LED Module:  {info['left']}")
    return info


def clear_graph() -> None:
    """Clear both LED matrices."""
    log("clear_graph: clearing matrix")
    draw_matrix_on_board([[0] * WIDTH for _ in range(HEIGHT)], "both")


def fill_graph() -> None:
    """Fill both LED matrices."""
    log("fill_graph: filling matrix")
    draw_matrix_on_board([[1] * WIDTH for _ in range(HEIGHT)], "both")


def start_animation() -> None:
    """Start the built-in LED animation on both modules."""
    log("start_animation: starting animation on both modules")
    send_command(COMMANDS["animate"], [1], "both")


def stop_animation() -> None:
    """Stop the built-in LED animation on both modules."""
    log("stop_animation: stopping animation on both modules")
    send_command(COMMANDS["animate"], [0], "both")


def reset_modules() -> None:
    """Reset both LED matrix modules (clear display and stop animation)."""
    log("reset_modules: resetting modules (clear + stop animation)")
    clear_graph()
    stop_animation()


def list_ports_data() -> List[dict[str, Any]]:
    """Return structured metadata for all detected serial ports."""
    ports: List[dict[str, Any]] = []
    for port in serial.tools.list_ports.comports():
        vid = getattr(port, "vid", None)
        pid = getattr(port, "pid", None)
        ports.append(
            {
                "device": getattr(port, "device", None),
                "name": getattr(port, "name", None),
                "description": getattr(port, "description", None),
                "hwid": getattr(port, "hwid", None),
                "vid": vid,
                "pid": pid,
                "location": getattr(port, "location", None),
                "is_framework_led_matrix": (
                    vid == FRAMEWORK_VID and pid == LED_MATRIX_PID
                ),
            }
        )
    return ports


def output_ports() -> None:
    """Output detected serial ports for debugging."""
    for port in list_ports_data():
        print(f"Device: {port['device']}")
        print(f"  Name: {port['name']}")
        print(f"  Description: {port['description']}")
        print(f"  HWID: {port['hwid']}")
        print(f"  VID: {port['vid']}")
        print(f"  PID: {port['pid']}")
        print(f"  Location: {port['location']}")
        print(f"  Framework LED Matrix: {port['is_framework_led_matrix']}")
