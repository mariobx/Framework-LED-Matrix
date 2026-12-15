# Framework Laptop 16 Firmware & Safety Guide

Stock Framework Laptop 16 ANSI keyboard firmware (`v0.3.1`) exposes only five global VIA lighting registers (`brightness`, `effect`, `speed`, `hue`, `saturation`) and has no host-addressable per-key RGB buffer. Real-time per-key keyboard animations and unified 3-module input-deck effects require custom QMK firmware with a Raw HID per-key endpoint (`OpenRGB Protocol v14` + our `v0.3.3` per-key brightness and software bootloader extensions).

This document defines the safety boundaries, verified USB hardware IDs, mandatory BIOS/firmware prerequisites, reproducible source build, Linux `udev` + OpenRGB 1.1 configuration, and safe software flashing/rollback workflow.

---

## 1. Why This Repository Ships Zero `.uf2` Binaries

This repository enforces a strict **Bring-Your-Own-UF2 (BYO-UF2)** policy (`*.uf2` and `*.UF2` are gitignored) and never commits compiled firmware images:

1. **GPLv2 source-distribution hygiene:** QMK firmware is licensed under **GPLv2**, while this project is licensed under **GPLv3**. Distributing precompiled QMK `.uf2` blobs directly inside an application repository triggers GPLv2 Section 3 "Corresponding Source" obligations and makes firmware opaque to audit. Providing reproducible build-from-source instructions lets every user inspect the exact C diff and compile locally.
2. **Wrong-hardware safety:** A downloadable `.uf2` sitting in a repository invites accidental flashing onto incompatible Framework 16 input modules (ISO/JIS keyboards, Numpad, Macropad, or white-backlight keyboards) or onto laptops still running BIOS `< 04.02`. Building from source requires explicitly targeting `-kb framework/ansi -km openrgb`, and `frameworkled kb flash` adds strict UF2 header verification and VID/PID gating.
3. **LED Matrix isolation:** This repository **never** flashes LED Matrix Input Modules (`32ac:0020`). The serial driver strips and forbids LED Matrix bootloader command `0x02` so animations and scripts cannot accidentally drop a matrix module into `RPI-RP2` mass-storage mode.

---

## 2. Hardware Compatibility & Strict USB IDs

Every host tool in this repository verifies exact USB Vendor/Product IDs before performing I/O. Verify your connected modules first with `lsusb -d 32ac:`.

| USB `VID:PID` | Hardware Module | QMK Target / Protocol | Status | Notes |
| :--- | :--- | :--- | :--- | :--- |
| **`32ac:0012`** | **Framework Laptop 16 Keyboard Module — ANSI (RGB)** | `framework/ansi` (97 IS31FL3743A RGB LEDs, Raw HID) | **Supported** | Only supported keyboard target for custom `v0.3.3` OpenRGB firmware and `frameworkled kb flash`. |
| **`32ac:0020`** | **Framework Laptop 16 LED Matrix Input Module** | Monochrome 9×34 CDC-ACM serial (`/dev/ttyACM*`) | **Supported (Display Only)** | Supported for rendering/simulations only. Never flashed here; LED Matrix bootloader command `0x02` is blocked. |
| `32ac:0012` *(non-RGB)* | Framework Laptop 16 Keyboard Module — ANSI (**White Backlight**) | PWM white backlight on `GP25` (no IS31FL3743A drivers) | **UNSUPPORTED — Do Not Flash RGB** | Shares ANSI layout family ID `0x0012`. Confirm your ANSI keyboard actually has RGB lighting before flashing OpenRGB firmware. |
| `32ac:0013` | Framework Laptop 16 **RGB Macropad** | `framework/macropad` (24 keys) | **UNSUPPORTED / BLOCKED** | Refused by `frameworkled kb flash` and keyboard driver. |
| `32ac:0014` | Framework Laptop 16 **Numpad Module** | `framework/numpad` (21 keys, white backlight) | **UNSUPPORTED / BLOCKED** | Refused by `frameworkled kb flash` and keyboard driver. |
| `32ac:0018` | Framework Laptop 16 **Keyboard Module — ISO** | `framework/iso` (79 keys, white backlight) | **UNSUPPORTED / BLOCKED** | Refused by `frameworkled kb flash` and keyboard driver. |
| `32ac:0019` | Framework Laptop 16 **Keyboard Module — JIS** | `framework/jis` (83 keys, white backlight) | **UNSUPPORTED / BLOCKED** | Refused by `frameworkled kb flash` and keyboard driver. |
| `2e8a:0003` | RP2040 Silicon ROM Bootloader (`RPI-RP2`) | USB Mass Storage (`/dev/disk/by-label/RPI-RP2`) | **Transient Flash Target Only** | Used only during active flashing; rejected if more than one `RPI-RP2` volume is attached. |

> **Verify before proceeding:**
> ```bash
> lsusb -d 32ac:
> lsusb -d 32ac:0012 -v 2>/dev/null | grep -E 'idVendor|idProduct|bcdDevice|iProduct'
> ```
> Expected for an ANSI keyboard on stock `v0.3.1`: `idVendor 0x32ac`, `idProduct 0x0012`, `bcdDevice 0.31`.

---

## 3. Mandatory Prerequisites Before Flashing Custom Keyboard Firmware

Do **not** flash custom keyboard firmware until your laptop meets all three prerequisites in order:

### 1. Update Official Stock Keyboard Firmware to `v0.3.1` First, Then BIOS to `04.02+` (`04.05` Recommended)

On Framework Laptop 16 (AMD Ryzen 7040 Series), apply official Framework updates in strict order via `fwupdmgr`:

```bash
sudo fwupdmgr refresh --force
fwupdmgr get-updates
sudo fwupdmgr update
```

1. **Keyboard Module ANSI first:** `0.29` -> **`0.31`** (or confirm `bcdDevice 0.31` already installed).
2. **System Firmware / BIOS second:** update to **`04.02+`** (**`04.05`** recommended, which bundles AGESA `1.2.0.0f`, Input Module App `0.3.16`, UCSI 2.0, and PD `0x22`).

### 2. Why This Order Is Mandatory (`sleep_l` Lid-Closed Wakeup Fix)

Framework's official `v0.3.1` keyboard firmware introduces three critical changes required on BIOS `04.02+`:

- **`sleep_l` (`SLEEP_GPIO` / `GP0`) lid-closed handling:** Reads the active-low lid-closed signal so the keyboard suspends its LEDs and ignores matrix keypresses while the lid is closed. Pre-`0.3.1` firmware (including older `v0.2.9` community forks such as `nucleardog/rgb_remote`) lacks this fix and can cause spurious wakeups or broken suspend/wakeup behavior on BIOS `04.02+`.
- **RP2040 USB Reset Interface (`bInterfaceNumber 3`):** Enables reliable software bootloader entry without removing the input deck.
- **`fwupd` BOS descriptor:** Required for clean firmware identification.

Only flash custom firmware rebased on Framework **`v0.3.1+`** (such as our `v0.3.3` patchset on top of `tagno25/qmk_firmware` `fl16-OpenRGB`).

### 3. Keep a Verified Official Stock `v0.3.1` `.uf2` Rollback Copy Locally

Before flashing custom firmware, download and store Framework's official stock ANSI `v0.3.1` `.uf2` outside this git checkout (for example, `~/fw16-firmware/framework_ansi_default_v0.3.1.uf2`) and record its checksum:

```bash
mkdir -p ~/fw16-firmware
sha256sum ~/fw16-firmware/framework_ansi_default_v0.3.1.uf2
```

Keeping a known-good stock `v0.3.1` image locally guarantees one-command recovery back to stock VIA firmware at any time.

---

## 4. Why RP2040 Flashing Is Recoverable — and the Real Hazards We Guard Against

### Why Software Cannot Permanently Brick the RP2040

The Framework 16 keyboard uses an **RP2040** microcontroller whose `RPI-RP2` USB mass-storage bootloader (`2e8a:0003`) is burned into **read-only silicon mask ROM**. No malformed `.uf2`, buggy QMK build, or interrupted copy can erase or corrupt the ROM bootloader.

### The Real Hazards (and Our Software Guardrails)

| Hazard | What Actually Goes Wrong | How We Guard Against It |
| :--- | :--- | :--- |
| **Two RP2040 modules in `RPI-RP2` at once** | Every RP2040 input module mounts identically as `2e8a:0003` / `RPI-RP2`. Flashing while a second RP2040 module (Macropad, Numpad, or LED Matrix) is also in bootloader mode can cross-flash the wrong module. | Never enter bootloader mode on two modules simultaneously. `frameworkled kb flash` checks that **exactly one** `RPI-RP2` block device exists and aborts otherwise. The LED Matrix driver forbids bootloader command `0x02`. |
| **Flashing ANSI firmware onto wrong hardware** | Flashing `framework/ansi` onto ISO (`0018`), JIS (`0019`), Macropad (`0013`), Numpad (`0014`), or a white-backlight ANSI board produces broken keymaps or dead lighting until recovered. | Strict USB VID/PID verification (`32ac:0012` only), interactive confirmation before triggering bootloader, and full pre-flash UF2 header validation (`size >= 512`, `size % 512 == 0`, `magicStart0 == 0x0A324655`, `magicStart1 == 0x9E5D5157`, `numBlocks == size // 512`, `familyID == 0xE48BFF56` RP2040). |
| **Flashing pre-`0.3.1` firmware on BIOS `04.02+`** | Missing `sleep_l` lid-closed handling causes lid-closed wakeup regressions. | Build only from `tagno25/qmk_firmware` `fl16-OpenRGB` (rebased on Framework `v0.3.1`) with our `v0.3.3` patches. |
| **EEPROM wear during animations** | Sending `save=1` on `0x07` or `0xF0` inside animation loops wears RP2040 QSPI flash rapidly. | All runtime animations strictly use `save=0` (`*_noeeprom`). `save=1` is never called inside animation loops. |

### Physical Hardware Recovery

If a custom build fails to enumerate as `32ac:0012` and software bootloader entry cannot reach it, recover using hardware `RPI-RP2` entry:

> **BIOS `Input Modules -> Force On` Caveat:**
> If **`Input Modules -> Force On`** is enabled in your Framework 16 BIOS, sliding the touchpad down does **not** cut power to the keyboard module, so the standard "slide touchpad down + hold Left Alt + Right Alt" sequence will not reset the RP2040. To trigger hardware recovery with `Force On` enabled, either:
> - Power the laptop completely off (or temporarily disable `Input Modules -> Force On` in BIOS), **or**
> - Physically disconnect the keyboard module from its pogo-pin connector / use the physical `BOOTSEL` button on the back of the keyboard module.

**Hardware recovery steps:**

1. Ensure no other RP2040 module is in `RPI-RP2` mode.
2. Enter `RPI-RP2` via either method:
   - **Left Alt + Right Alt on power-up:** Power down the keyboard module (see the `Force On` caveat above), then hold **Left Alt + Right Alt** while reconnecting or powering on the module. Before QMK drives `BOOT_DONE_GPIO` (`GP5`) low, holding both Alt keys pulls `QSPI_SS` low during reset and drops the RP2040 straight into ROM bootloader mode.
   - **Physical `BOOTSEL` button:** Remove the keyboard module and hold the physical `BOOTSEL` button on the back PCB while reconnecting power.
3. Verify `/dev/disk/by-label/RPI-RP2` appears (`lsblk -o NAME,LABEL,SIZE,MOUNTPOINT`).
4. Restore your saved official stock `v0.3.1` `.uf2`:
   ```bash
   frameworkled kb flash --from-bootloader ~/fw16-firmware/framework_ansi_default_v0.3.1.uf2
   ```

---

## 5. Reproducible Build-From-Source Guide (Custom `v0.3.3` on Top of `tagno25/qmk_firmware` `fl16-OpenRGB`)

Upstream [`tagno25/qmk_firmware`](https://github.com/tagno25/qmk_firmware) (`fl16-OpenRGB` branch, `v0.3.2`) is rebased on Framework `v0.3.1`, disables VIA, and adds OpenRGB Protocol v14 (`0x0E`, RevE). Building inside the official QMK container keeps your host clean of ARM cross-compilers.

### Step 1 — Clone `fl16-OpenRGB` and Shallow-Init Only RP2040 Submodules

```bash
mkdir -p ~/fw16-firmware && cd ~/fw16-firmware
git clone --depth 1 --branch fl16-OpenRGB https://github.com/tagno25/qmk_firmware.git
cd qmk_firmware

# Initialize only the 5 submodules needed to build RP2040 targets
git submodule update --init --depth 1 \
  lib/chibios \
  lib/chibios-contrib \
  lib/pico-sdk \
  lib/printf \
  lib/lufa
```

### Step 2 — Apply the `v0.3.3` Patches Over `tagno25 v0.3.2`

Live testing against `openrgb 1.1` (Qt6, RevE / Protocol v14) uncovered several bugs in `tagno25 v0.3.2`. Apply these six firmware patches (plus the Python 3.14 build-container fix in item 7):

1. **Mode `15/16/17` ordering (`quantum/rgb_matrix/animations/rgb_matrix_effects.inc`):**
   OpenRGB 1.1 RevE expects `Static = 1`, `Direct = 42` (`OPENRGB_DIRECT` at the end of `rgb_matrix_effects.inc`), and mode indices `15/16/17` in the exact order:
   - `15`: `rainbow_moving_chevron_anim.h`
   - `16`: `cycle_out_in_anim.h`
   - `17`: `cycle_out_in_dual_anim.h`
   Move `#include "rainbow_moving_chevron_anim.h"` above `cycle_out_in_anim.h` and `cycle_out_in_dual_anim.h`.
2. **Stalled framebuffer modes `28/29` default speed (`quantum/openrgb.c`):**
   OpenRGB 1.1 sends `speed = 0` for `Typing Heatmap (28)` and `Digital Rain (29)`, stalling both animations. In `openrgb_set_mode()`, default `speed = 128` whenever `(mode == RGB_MATRIX_DIGITAL_RAIN || mode == RGB_MATRIX_TYPING_HEATMAP) && speed == 0`.
3. **Universal brightness in `Direct` mode + brightness preservation (`keyboards/framework/ansi/keymaps/openrgb/config.h`, `quantum/openrgb.c`):**
   - Create `keyboards/framework/ansi/keymaps/openrgb/config.h`:
     ```c
     #pragma once
     #define OPENRGB_DIRECT_MODE_USE_UNIVERSAL_BRIGHTNESS
     ```
   - In `openrgb_set_mode()`, when `mode == RGB_MATRIX_OPENRGB_DIRECT && v == 255` (hardcoded by OpenRGB 1.1), preserve the current non-zero `rgb_matrix_get_val()` so `Fn + Space`, `Fn + U`, `Fn + J`, and `0xF0` dim/brighten Direct mode cleanly without resetting to full blast.
4. **Independent per-key hardware brightness & `0xF0–0xF3` extensions (`quantum/openrgb.h`, `quantum/openrgb.c`, `quantum/rgb_matrix/animations/openrgb_direct_anim.h`):**
   - Add `uint8_t g_openrgb_direct_mode_brightness[RGB_MATRIX_LED_COUNT]` initialized to `255`.
   - Replace software floating-point scaling in `openrgb_direct_anim.h` with fast exact integer math suited to the RP2040 Cortex-M0+:
     ```c
     const uint16_t scale = (univ * (uint16_t)g_openrgb_direct_mode_brightness[i] + 127U) / 255U;
     rgb_matrix_set_color(
         i,
         (uint8_t)(((uint16_t)g_openrgb_direct_mode_colors[i].r * scale + 127U) / 255U),
         (uint8_t)(((uint16_t)g_openrgb_direct_mode_colors[i].g * scale + 127U) / 255U),
         (uint8_t)(((uint16_t)g_openrgb_direct_mode_colors[i].b * scale + 127U) / 255U)
     );
     ```
   - Add non-colliding HID command handlers `0xF0` (set universal brightness), `0xF1` (batch per-key brightness, fire-and-forget), `0xF2` (fill all 97 per-key multipliers), and `0xF3` (read per-key multipliers).
5. **Magic-protected software bootloader (`0xFE`) (`quantum/openrgb.h`, `quantum/openrgb.c`):**
   Add `OPENRGB_EXT_BOOTLOADER_JUMP = 0xFE`. Require the 4-byte magic token `0xCA 0xFE 0xBA 0xBE`; on match, reply `OPENRGB_SUCCESS` (`50`), call `wait_ms(50)` for USB flush, and invoke `reset_keyboard()` -> `RPI-RP2`. Any other payload returns `OPENRGB_FAILURE` (`25`).
6. **Bounds checks, startup color fix & version bump (`quantum/openrgb.c`, `keyboards/framework/ansi/info.json`):**
   - Fix the startup initializer typo `{G, R, B}` -> `{R, G, B}` in `g_openrgb_direct_mode_colors`.
   - Clamp batch lengths (`<= 15` for `0x09`, `<= 30` for `0xF1`, `<= 60` for `0xF3`) and enforce `led_idx < RGB_MATRIX_LED_COUNT` bounds checks in `openrgb_direct_mode_set_leds()` and per-key brightness handlers.
   - Bump `keyboards/framework/ansi/info.json` `"device_version"` from `"0.3.2"` to `"0.3.3"` (`bcdDevice 0.33`).
7. **Python 3.14 compatibility in the `qmk_cli` container (`lib/python/qmk/math.py`):**
   Python 3.14 removed `ast.Num`. Update `_eval(node)` in `lib/python/qmk/math.py`:
   ```python
   if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):  # <number>
       return node.value
   ```

### Step 3 — Compile Non-Root Inside `ghcr.io/qmk/qmk_cli:latest`

Run the official QMK CLI container as your own UID/GID so build outputs are owned by your user (installing `appdirs` into a temporary `/tmp/pydeps` directory inside the container if absent on Python 3.14):

```bash
docker run --rm \
  --user "$(id -u):$(id -g)" \
  -v "$PWD":/qmk_firmware \
  -w /qmk_firmware \
  -e HOME=/tmp \
  -e PYTHONPATH=/tmp/pydeps \
  ghcr.io/qmk/qmk_cli:latest \
  bash -lc '
    pip install --no-cache-dir --target /tmp/pydeps appdirs >/dev/null && \
    qmk compile -j "$(nproc)" -kb framework/ansi -km openrgb -e SKIP_GIT=yes
  '
```

Copy the compiled UF2 out of the build tree (never commit `.uf2` files into git):

```bash
cp framework_ansi_openrgb.uf2 ~/fw16-firmware/framework_ansi_openrgb_v0.3.3_custom.uf2
```

### Wire Protocol Quick Reference (`v0.3.3`)

- **Transport:** 64-byte Raw HID endpoint (`bInterfaceNumber 1`), discovered dynamically via `/sys/class/hidraw/hidraw*/device/uevent` matching zero-padded `HID_ID=0003:000032AC:00000012` and probing `0x01` -> `[0x01, 0x0E]`. Never hardcode `/dev/hidraw1` (indices shift across reboots and reflashes).
- **Linux `hidraw` framing:** Always prepend Report ID `0x00` on writes (**65 bytes** total: `[0x00, cmd, ...]`). Reads return **64 bytes** with status at byte `62` (`25 = OPENRGB_FAILURE`, `50 = OPENRGB_SUCCESS`) and `100 = OPENRGB_END_OF_MESSAGE` at byte `63`.
- **LED count:** `97` individually addressable LEDs (physical `(x, y)` coordinates queryable via `0x05`).

| Command | ID | Request Payload (after Report ID `0x00`) | Reply? | Notes |
| :--- | :--- | :--- | :--- | :--- |
| Get Protocol Version | `0x01` | `[0x01]` | Yes | `resp[1] == 0x0E` (Protocol v14 / RevE). |
| Get QMK Version | `0x02` | `[0x02]` | Yes | Null-terminated QMK version string in `resp[1..61]`. *(Distinct from LED Matrix serial `0x02`.)* |
| Get Device Info | `0x03` | `[0x03]` | Yes | `resp[1] == 97` (LED count), `resp[2] == 128` (`16×8` matrix), product & manufacturer strings. |
| Get Mode Info | `0x04` | `[0x04]` | Yes | `mode, speed, h, s, v` at `resp[1..5]`. |
| Get LED Info | `0x05` | `[0x05, first_led, count<=8]` | Yes | 7 bytes/LED: `x, y, flags, r, g, b, keycode`. |
| Get Enabled Modes | `0x06` | `[0x06]` | Yes | Enabled RGB matrix mode IDs in `resp[1..]`. |
| Set Mode | `0x07` | `[0x07, h, s, v, mode, speed, save]` | Yes | `mode=42` Direct, `mode=1` Static. **Always use `save=0` in loops.** |
| Set Single LED | `0x08` | `[0x08, led, r, g, b]` | Yes | Direct mode single-LED update. |
| Set LEDs Batch | `0x09` | `[0x09, count<=15, idx, r, g, b, ...]` | **No** | Fire-and-forget; all 97 LEDs in 7 packets (~3 ms, >200 FPS). |
| **Set Universal Brightness** | `0xF0` | `[0xF0, val (0..255), save (0\|1)]` | Yes | Scales **all 42 modes** without changing mode/color/speed. **Use `save=0` in loops.** |
| **Set Per-Key Brightness** | `0xF1` | `[0xF1, count<=30, idx, val, ...]` | **No** | Fire-and-forget; all 97 multipliers in 4 packets (Direct mode). |
| **Fill Per-Key Brightness** | `0xF2` | `[0xF2, val (0..255)]` | Yes | Sets all 97 per-key brightness multipliers at once. |
| **Get Per-Key Brightness** | `0xF3` | `[0xF3, first_led, count<=60]` | Yes | Reads current per-key multipliers into `resp[1..count]`. |
| **Software Bootloader** | `0xFE` | `[0xFE, 0xCA, 0xFE, 0xBA, 0xBE]` | Yes | Validates magic token, replies `50`, waits `50 ms`, jumps to `RPI-RP2`. |

---

## 6. Linux `udev` Rules & OpenRGB 1.1 Registration

### 1. Rootless `udev` Rules (LED Matrix + ANSI Keyboard + USB Reset Interface)

Create `/etc/udev/rules.d/99-framework16-input-modules.rules`:

```udev
# Framework Laptop 16 LED Matrix Input Modules (32ac:0020) — serial & USB access
SUBSYSTEM=="tty", ATTRS{idVendor}=="32ac", ATTRS{idProduct}=="0020", MODE="0660", TAG+="uaccess"
SUBSYSTEM=="usb", ATTR{idVendor}=="32ac", ATTR{idProduct}=="0020", MODE="0660", TAG+="uaccess"

# Framework Laptop 16 ANSI RGB Keyboard (32ac:0012) — OpenRGB/frameworkled hidraw + USB Reset Interface
SUBSYSTEM=="hidraw", ATTRS{idVendor}=="32ac", ATTRS{idProduct}=="0012", MODE="0660", TAG+="uaccess"
SUBSYSTEM=="usb", ATTR{idVendor}=="32ac", ATTR{idProduct}=="0012", MODE="0660", TAG+="uaccess"
```

Reload and apply immediately:

```bash
sudo udevadm control --reload-rules
sudo udevadm trigger
```

The `SUBSYSTEM=="usb"` rule for `32ac:0012` grants your active desktop session rootless access to Interface 3 (the RP2040 USB Reset Interface), so even flashing off stock `v0.3.1` or `tagno25 v0.3.2` works without `sudo`.

### 2. OpenRGB 1.1 Registration (`~/.config/OpenRGB/OpenRGB.json`)

OpenRGB 1.1 requires QMK devices to be registered in `~/.config/OpenRGB/OpenRGB.json` (while OpenRGB is closed, or via **Settings -> QMK OpenRGB Protocol**):

```json
"QMKOpenRGBDevices": {
    "devices": [
        {
            "name": "Framework 16 ANSI",
            "usb_vid": "32AC",
            "usb_pid": "0012"
        }
    ]
}
```

> **OpenRGB 1.1 Brightness Slider Note:** OpenRGB 1.1's GUI Brightness slider is not wired to rainbow or Direct modes in its QMK RevE controller. Single-color modes use the color wheel's Value (`V`), while hardware hotkeys (`Fn + U` / `Fn + J`, `Fn + Space`) and our `0xF0` HID command adjust universal hardware brightness cleanly across all 42 modes (including Direct).

### 3. How OpenRGB and `frameworkled` Coexist Cleanly

OpenRGB and `frameworkled` both talk to the same `32ac:0012` Raw HID interface. Avoid running an active OpenRGB effects plugin simultaneously with a `frameworkled` animation (both write to the same 97-LED buffer), but static OpenRGB profiles and `frameworkled` interoperate cleanly:

- **Snapshot your live OpenRGB layout (`frameworkled kb snapshot`):** Reads the keyboard's live mode, speed, HSV, all 97 Direct-mode RGB colors (`0x05`), and per-key brightness multipliers (`0xF3`) so you can inspect or persist your current look.
- **Layer animations over your active OpenRGB colors (`--bg-source current`):** Captures the keyboard's current RGB layout before starting a simulation and uses it as the background canvas instead of clearing the deck to black.
- **Automatic restore on exit:** When a `frameworkled` keyboard animation exits (normally or via `Ctrl+C`), it automatically restores the prior mode, speed, HSV, full 97-LED Direct color buffer, and per-key brightness multipliers using `save=0` — leaving your OpenRGB profile intact without wearing EEPROM.

---

## 7. Safe Flashing & Rollback With `frameworkled kb flash`

### Step 1 — Always Dry-Run First (`--dry-run`)

```bash
frameworkled kb flash --dry-run ~/fw16-firmware/framework_ansi_openrgb_v0.3.3_custom.uf2
```

Dry-run performs every pre-flight check without modifying hardware:
- Validates the `.uf2` file (`size >= 512`, `size % 512 == 0`, UF2 magic `0x0A324655`/`0x9E5D5157`, block count, and RP2040 family ID `0xE48BFF56`).
- Verifies that `32ac:0012` (ANSI Keyboard) is attached and refuses unsupported Framework PIDs (`0013`, `0014`, `0018`, `0019`, `0020`).
- Verifies no conflicting `RPI-RP2` volumes are mounted.
- Reports which software bootloader path will be used.

### Step 2 — Flash With Interactive Confirmation

```bash
frameworkled kb flash ~/fw16-firmware/framework_ansi_openrgb_v0.3.3_custom.uf2
```

After printing the UF2 header summary and target device details, `frameworkled kb flash` prompts for explicit confirmation before entering bootloader mode.

#### How the 3 Software Bootloader Entry Paths Work (In Priority Order)

1. **Path 1 — Custom HID Magic Command `0xFE` (`v0.3.3+`, rootless):**
   Probes `/dev/hidraw*` for `32ac:0012` answering `0x01` -> `0x0E`, then sends `[0x00, 0xFE, 0xCA, 0xFE, 0xBA, 0xBE, ...]`. Firmware replies `OPENRGB_SUCCESS` (`50`), flushes USB for `50 ms`, and jumps to `RPI-RP2`.
2. **Path 2 — Stock VIA Bootloader Command (`v0.3.1` stock, rootless):**
   Sends the VIA Raw HID `id_bootloader_jump` command (equivalent to `qmk_hid --vid 32ac --pid 0012 via --bootloader`).
3. **Path 3 — RP2040 USB Reset Interface (`v0.3.1` / `tagno25 v0.3.2` / any `v0.3.1+`):**
   Claims Framework's 0-endpoint vendor reset interface (`bInterfaceClass=0xFF`, `bInterfaceSubClass=0x00`, `bInterfaceProtocol=0x01`, typically `bInterfaceNumber=3`) on `/dev/bus/usb/BBB/DDD` and sends `USBDEVFS_CONTROL` (`bmRequestType=0x21`, `bRequest=0x01` `RESET_REQUEST_BOOTSEL`). Rootless with the `udev` rule from Section 6; otherwise requires `sudo` once.

Once `RPI-RP2` enumerates, `frameworkled kb flash`:
1. Confirms **at most one** `/dev/disk/by-label/RPI-RP2` device is present (aborts if ambiguous).
2. Mounts the FAT volume (`udisksctl mount` as regular user, or `mount -t vfat` if root).
3. Copies the verified `.uf2` to the volume root and calls `os.sync()`.
4. Waits for the RP2040 to program flash, auto-eject `RPI-RP2`, and re-enumerate as `32ac:0012`.
5. Verifies `bcdDevice` and (for OpenRGB builds) confirms the `0x01` -> `[0x01, 0x0E]` HID handshake.

### Step 3 — Flashing When Already in `RPI-RP2` (`--from-bootloader`)

If the keyboard is already in ROM bootloader mode (e.g., after physical `Left Alt + Right Alt` or `BOOTSEL` recovery, when `32ac:0012` is not enumerated):

```bash
frameworkled kb flash --from-bootloader ~/fw16-firmware/framework_ansi_openrgb_v0.3.3_custom.uf2
```

UF2 RP2040 header verification and single-`RPI-RP2` exclusivity checks remain strictly enforced.

### Step 4 — Rolling Back to Official Stock `v0.3.1`

To return to official Framework stock VIA firmware at any time, flash your saved stock `v0.3.1` `.uf2`:

```bash
frameworkled kb flash --dry-run ~/fw16-firmware/framework_ansi_default_v0.3.1.uf2
frameworkled kb flash ~/fw16-firmware/framework_ansi_default_v0.3.1.uf2
```

Confirm stock firmware after re-enumeration:

```bash
lsusb -d 32ac:0012 -v 2>/dev/null | grep -E 'idVendor|idProduct|bcdDevice|iProduct'
# Expected: bcdDevice 0.31
```
