# Framework Laptop 16 LED Matrix & ANSI RGB Keyboard

A Python library and unified CLI (`frameworkled`) for controlling the **Framework Laptop 16 LED Matrix Input Modules (`32ac:0020`)**, the **Framework Laptop 16 ANSI RGB Keyboard (`32ac:0012`)**, and a seamless **Unified 3-Module Input Deck** spanning all three modules at once.

---

## What's New in v0.2.0

* **Three Pluggable Display Targets (`--target`)**:
  * `ledmatrix` (34×9, default): Left, right, or both monochrome LED Matrix modules with strict `32ac:0020` VID/PID verification and persistent serial handles.
  * `keyboard` (6×16 logical grid projected onto 97 physical QMK LEDs): Real-time per-key RGB over OpenRGB Protocol v14 (`0x0E`) plus Framework 16 `v0.3.3` hardware extensions (universal brightness `0xF0`, per-key hardware brightness `0xF1`–`0xF3`).
  * `deck` (34×34 unified canvas): Left LED Matrix (cols `0..8`) + ANSI RGB Keyboard (cols `9..24`, 6 row bands with max-activity projection) + Right LED Matrix (cols `25..33`).
* **Pure-NumPy Tick-Based Simulation Engine**: Grid-size-agnostic vectorized cellular automata and lattice models with fixed still-life/oscillation/empty halt detection and smooth afterglow trails (`--trail-decay`).
* **RGB-Native Cellular Automata**: New `brians-brain` (3-state firing/dying/off), `generations` (multi-state Star Wars `345/2/4` and custom `S/B/C` rules), and `elementary` (Wolfram 1D rules `0..255` scrolling upward).
* **White / Nightlight Background & OpenRGB Base-Layer Coexistence**: Render animations over a dimmed white/warm/indigo backlight (`--bg-color white --bg-brightness 55`), snapshot your live OpenRGB Direct keyboard layout (`--bg-source current`), or load a saved JSON snapshot (`--bg-file layout.json`) and automatically restore your original keyboard state on exit.
* **Key-Name & Zone Painting + Built-in Mood Presets**: Address any of the 97 ANSI keyboard LEDs by canonical key name (`SPACE`, `ESC`, `W`, `KEY_1`), zone (`WASD`, `ARROWS`, `F-ROW`, `MODIFIERS`, `ROW0`..`ROW5`), range (`F1-F12`), or apply 8 RAM-only mood presets (`cyberpunk`, `cozy`, `vaporwave`, `gaming`, `coding`, `nightlight`, `rainbow`, `matrix`).
* **LED Matrix Creative Tools**: Stream horizontal/vertical scrolling marquee banners (`text scroll`), draw 15 built-in pixel icons or custom binary/greyscale ASCII art (`led art`), and render progress/level meters (`led bar`).
* **AI Control (Zero-Dep MCP Server, Ollama/OpenAI Toolset & `SKILL.md`)**: Run `frameworkled mcp` as a pure-stdlib stdio MCP server, plug `framework_led_matrix.ai_tools` into local Ollama or OpenAI SDKs, or hand [SKILL.md](SKILL.md) to any coding agent.
* **Safe Bring-Your-Own-UF2 (BYO-UF2) Flasher**: Full 512-byte block RP2040 UF2 validation, SHA-256 verification, USB VID/PID gating (`32ac:0012` only), multi-RP2040 cross-flash prevention, and `INFO_UF2.TXT` mount verification. Zero `.uf2` binaries are bundled.

---

## Signature Examples

```bash
# White nightlight background + rainbow Game of Life on the ANSI RGB keyboard
frameworkled sim gof --target keyboard --bg-color white --bg-brightness 55 --palette rainbow

# Overlay Game of Life directly on top of your live OpenRGB / Direct keyboard layout
frameworkled sim gof --target keyboard --bg-source current

# Seamless 3-module Unified Input Deck (Left Matrix + Keyboard + Right Matrix)
frameworkled sim gof --target deck --board glider

# RGB-native cellular automata
frameworkled sim brians-brain --target keyboard --palette cyber --bg-color off
frameworkled sim generations --target deck --palette fire
frameworkled sim elementary 30 --target keyboard --palette rainbow

# BML Traffic (real Red/Blue cars on keyboard; 255/128 greyscale on LED matrices)
frameworkled sim bml --target keyboard --density 0.35

# Multi-target screensaver mode
frameworkled background --target keyboard --bg-color white --bg-brightness 55

# Key-name / zone painting & built-in mood presets (RAM-only Direct mode)
frameworkled kb set-key SPACE amber
frameworkled kb set-keys '{"WASD": "cyan", "ARROWS": "magenta", "ESC": "red"}'
frameworkled kb mood cyberpunk

# LED Matrix creative tools (scrolling text, preset icons / ASCII art, level meters)
frameworkled text scroll "FRAMEWORK 16" --direction horizontal --speed 0.05 --loops 2
frameworkled led art heart --which left --hold 5
frameworkled led bar 75 --style meter --which right
```

---

## Installation

Requires Python 3.10+.

```bash
python3 -m venv venv
source venv/bin/activate
pip install -e .
```

After installation, the `frameworkled` command is available on your `PATH` (or invoke `python3 cli.py ...` directly from the repository root).

---

## Global Options

* `-v, --verbose`: Enable detailed verbose logging across all commands.
* `--test`: Run the built-in interactive hardware/software check sequence.

---

## Shared Target & Styling Flags

All multi-target simulations (`sim gof`, `sim outer`, `sim inner`, `sim bml`, `sim hpp`, `sim hpp-math`, `sim brians-brain`, `sim generations`, `sim elementary`) and `background` / `bg` accept these optional flags:

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--target {ledmatrix,keyboard,deck}` | `ledmatrix` | Display surface target (`34×9`, `6×16`, or `34×34`). |
| `--palette {rainbow,cyber,neon,fire,ocean,matrix,mono}` | `rainbow` | RGB palette for keyboard/deck rendering. |
| `--fg-color <color>` | *(palette)* | Override active cell color (`cyan`, `#FF00AA`, `255,0,128`). |
| `--birth-color <color>` | *(palette)* | Highlight color for newly born cells. |
| `--bg-color <color>` | `#140A28` | Solid base background color (`white`, `warm`, `amber`, `off`, `#RRGGBB`, `R,G,B`). |
| `--bg-brightness <0..255>` | `55` | Background per-key brightness. |
| `--fg-brightness <0..255>` | `255` | Active foreground per-key brightness. |
| `--trail-decay <0.0..0.95>` | `0.65` | Afterglow trail decay factor for binary CAs. |
| `--rainbow-speed <float>` | `0.03` | Per-frame hue shift speed for animated palettes. |
| `--bg-source {solid,current,file}` | `solid` | Base layer source: solid color, live OpenRGB/Direct snapshot (`current`), or JSON file (`file`). |
| `--bg-file <path.json>` | `None` | Snapshot JSON path (automatically enables `--bg-source file`). |
| `--which {left,right,both}` | `both` | LED matrix side selection when `--target ledmatrix`. |

---

## CLI Command Reference

### `led` — LED Matrix Modules (`32ac:0020`)

* `frameworkled led version [--json]`: Query firmware versions for left and right modules.
* `frameworkled led ports [--json]`: List detected serial ports and Framework `32ac:0020` verification flags.
* `frameworkled led brightness <0..255> [--which left|right|both]`: Set global LED matrix brightness.
* `frameworkled led art [pattern] [--which left|right|both] [--no-center] [--hold 0] [--persist] [--list] [--json]`: Draw one of 15 built-in 9-column preset icons (`heart`, `skull`, `coffee`, `framework`, `star`, `bolt`, `smile`, `music`, etc.), inline binary or `0`-`9` greyscale ASCII art (supports `\n` escapes), or `@path/to/art.txt`. Use `--list` to print all preset icon names without touching hardware. Stays displayed when `--hold 0`; clears after holding if `--hold > 0` (unless `--persist`).
* `frameworkled led bar <percent> [--style vertical|center|meter] [--which left|right|both] [--hold 0] [--persist] [--json]`: Draw a bottom-up (`vertical`), symmetric (`center`), or greyscale-gradient (`meter`) progress/level bar (`0..100`).
* `frameworkled led clear`: Clear both LED matrices (all LEDs OFF).
* `frameworkled led fill [--hold <sec>]`: Fill both LED matrices (all LEDs ON).
* `frameworkled led start-anim`: Start built-in LED matrix hardware animation.
* `frameworkled led stop-anim`: Stop built-in LED matrix hardware animation.
* `frameworkled led reset`: Clear displays and stop built-in animation.

---

### `kb` (alias: `keyboard`) — ANSI RGB Keyboard (`32ac:0012`)

Keyboard commands are strictly isolated from LED Matrix serial ports and default to RAM-only (`save=0`) operation to prevent RP2040 EEPROM flash wear. Most subcommands support `--json` for clean scripting and agent automation.

* `frameworkled kb info [--json]`: Protocol version (`v14`), QMK version, LED count (`97`), current mode, speed, HSV, and `v0.3.3` extended brightness capability.
* `frameworkled kb leds [--json]`: List all 97 LEDs (`index, key_name, x, y, flags, r, g, b, brightness, keycode`).
* `frameworkled kb mode <id_or_name> [--speed 128] [--hsv H,S,V] [--save] [--json]`: Set QMK RGB Matrix mode (`0..42` or name such as `static`, `breathing`, `cycle_left_right`, `digital_rain`, `direct`). RAM-only unless `--save` is passed.
* `frameworkled kb brightness <0..255> [--save] [--json]`: Set universal hardware brightness across all 42 modes (`v0.3.3+` `0xF0`). RAM-only unless `--save` is passed.
* `frameworkled kb key-brightness <key_or_index|all> <0..255> [--json]`: Set per-key hardware brightness for an LED index, key/zone (`SPACE`, `WASD`, `F-ROW`), or `all` (`v0.3.3+` `0xF1`/`0xF2`).
* `frameworkled kb set-key <key_or_index> <color> [--brightness 0..255] [--json]`: Enter RAM-only Direct mode and paint a single LED index (`0`..`96`), canonical key/alias (`SPACE`, `ESC`, `W`, `KEY_1`), zone (`WASD`, `ARROWS`, `F-ROW`, `MODIFIERS`, `ROW0`..`ROW5`), range (`F1-F12`), or combo (`W,A,S,D`). Multi-LED wide keys (such as `SPACE`, LEDs `86..91`) paint all constituent LEDs atomically.
* `frameworkled kb set-keys <json_spec|@file.json> [--json]`: Batch-update keys/zones in RAM-only Direct mode. Accepts dicts (`'{"WASD": "cyan", "ARROWS": "magenta", "ESC": "red"}'`, `'{"0": "#ff0000", "WASD": {"color": "cyan", "brightness": 200}}'`) or lists (`'[{"key": "SPACE", "color": "amber", "brightness": 180}]'`, `'[{"index": 0, "color": "white", "brightness": 120}]'`).
* `frameworkled kb mood [preset] [--brightness 0..255] [--list] [--json]`: Apply one of 8 RAM-only mood presets (`cyberpunk`, `cozy`, `vaporwave`, `gaming`, `coding`, `nightlight`, `rainbow`, `matrix`) in Direct mode without touching LED matrices. Use `--list` to inspect presets offline.
* `frameworkled kb fill <color> [--brightness 0..255] [--hold 0] [--restore] [--json]`: Fill all keys with a color (and optional per-key brightness), optionally holding and restoring the previous state.
* `frameworkled kb clear [--json]`: Turn all keys off in RAM-only Direct mode.
* `frameworkled kb snapshot <out.json> [--json]`: Capture live Direct RGB colors, per-key brightness, and universal brightness to a version-1 JSON snapshot.
* `frameworkled kb apply <in.json> [--json]`: Apply a saved JSON snapshot to the keyboard in RAM-only Direct mode.
* `frameworkled kb demo [--duration 3.0]`: Run a live per-key brightness wave and universal pulse demo, restoring your previous keyboard state cleanly on exit or Ctrl+C.
* `frameworkled kb bootloader --confirm`: Jump the ANSI keyboard (`32ac:0012`) into RP2040 ROM `BOOTSEL` mode (`0xFE` + `0xCAFEBABE`). Refuses with exit code `2` unless `--confirm` is explicitly passed.
* `frameworkled kb flash <file.uf2> [--dry-run] [--yes] [--from-bootloader] [--timeout 10.0] [--json]`: Validate every 512-byte RP2040 UF2 block, verify USB preflight & single-`RPI-RP2` safety guards, display SHA-256 + hardware warnings, and flash a user-supplied `.uf2` image.

---

### `sim` — Simulations & Cellular Automata

Multi-target simulations (all accept [Shared Target & Styling Flags](#shared-target--styling-flags)):

* **`gof`**: Conway's Game of Life (`B3/S23`).
  * `--board <choice>`: `random`, `blinker`, `toad`, `pentadecathlon`, `glider`, `lwss`, `r_pentomino`, `diehard`, `acorn`, `block`, `beehive`, `rabbit` (auto-centered and auto-oriented for `ledmatrix`, `keyboard`, and `deck`).
  * `--steps <int>` (default: `200`), `--delay <float>` (default: `0.1`).
* **`outer`**: Custom Outer-Totalistic (`B/S`) CA.
  * `--b-rule <csv>` (default: `3`), `--s-rule <csv>` (default: `2,3`), `--steps <int>` (`200`), `--delay <float>` (`0.1`), `--oscil-max <int>` (`20`), `--still-max <int>` (`10`), `--empty-max <int>` (`5`).
* **`inner <rule>`**: Wolfram NKS k=2 Moore 9-cell totalistic CA (e.g., `777`).
  * `--steps <int>` (`200`), `--delay <float>` (`0.1`).
* **`bml`**: Biham-Middleton-Levine traffic model.
  * `--density <float>` (`0.35`), `--steps <int>` (`500`), `--delay <float>` (`0.05`).
* **`hpp`**: Hardy-Pomeau-Pazzis 4-bit lattice gas automaton (exact particle conservation).
  * `--density <float>` (`0.5`), `--steps <int>` (`500`), `--delay <float>` (`0.05`).
* **`hpp-math`**: HPP lattice gas seeded directly from math function curves (`binary_seed=True`).
  * `--density <float>` (`0.3`), `--steps <int>` (`500`), `--delay <float>` (`0.05`), `--graphs <int>` (`5`).
* **`brians-brain`**: Brian's Brain 3-state CA (`Off` / `Firing` / `Dying`).
  * `--density <float>` (`0.25`), `--steps <int>` (`300`), `--delay <float>` (`0.08`).
* **`generations`**: Multi-state Generations CA (default Star Wars `345/2/4`).
  * `--s-rule <csv>` (`3,4,5`), `--b-rule <csv>` (`2`), `--states <int>` (`4`), `--density <float>` (`0.25`), `--steps <int>` (`300`), `--delay <float>` (`0.08`).
* **`elementary <0..255>`**: Wolfram 1D Elementary CA scrolling upward.
  * `--seed {center,random,left,right}` (`center`), `--steps <int>` (`300`), `--delay <float>` (`0.08`).

Local & LED-matrix-specific simulations:

* **`bml-local`**: Run BML traffic in a local Matplotlib window (`--density`, `--steps`).
* **`random-grey`**: LED matrix greyscale noise (`--duration`, `--no-animate`).
* **`anagram-gof`**: Draw random word anagrams on the LED matrix and evolve them with Game of Life (`--words`, `--steps`, `--delay`, `--which`).
* **`anagram-draw`**: Draw anagrams for random words on the LED matrix (`--words`, `--which`).
* **`math-gof`**: Plot math graphs on the LED matrix and evolve them with Game of Life (`--steps`, `--delay`).
* **`math-graphs`**: Cycle through random math function graphs on the LED matrix (`--num`, `--delay`, `--which`, `--hold`).

---

### `background` (alias: `bg`) — Multi-Target Screensaver

Cycles randomly through target-appropriate scenes (all 12 scenes on `ledmatrix`; 8 multi-target CA/particle scenes on `keyboard` and `deck`) and cleanly restores/resets only the active target on exit.

* Accepts all [Shared Target & Styling Flags](#shared-target--styling-flags), plus `--max-scenes <int>` to stop after a fixed number of scenes.

---

### `text`, `anagram`, and `math` — LED Matrix Utilities

* `frameworkled text vertical <text> [--font-size N] [--which left|right|both] [--row-offset N] [--hold sec] [--persist]`
* `frameworkled text horizontal <text> [--font-size N] [--which left|right|both] [--x-offset N] [--y-offset N] [--hold sec] [--persist]`
* `frameworkled text scroll <text> [--direction horizontal|vertical] [--speed 0.05] [--loops 1] [--which left|right|both] [--font-size N] [--step 1] [--json]`: Stream a scrolling marquee across the LED matrix (`--loops 0` scrolls continuously until Ctrl+C) and clear cleanly on exit.
* `frameworkled anagram draw <word> [--which left|right|both] [--no-animate]`
* `frameworkled math plot <sin|cos|tan|exp|log|tanh|...> [--points 500]`

---

## AI Control: Local MCP Server, Ollama/Python Toolset & `SKILL.md`

Control all three Framework Laptop 16 modules safely from MCP clients, local Ollama models, OpenAI-compatible SDKs, or shell-capable coding agents. All AI/MCP tools are strictly RAM-only (`save=False`), never expose firmware flashing or bootloader commands, and automatically capture and restore your original keyboard lighting when the session ends.

### 1. Zero-Dependency MCP Server (`frameworkled mcp`)

`frameworkled mcp` launches a pure-stdlib JSON-RPC 2.0 stdio MCP server exposing 7 stateful tools: `deck_status`, `matrix_display`, `keyboard_paint`, `set_brightness`, `start_animation`, `stop_animation`, and `keyboard_snapshot`.

Add this snippet to your MCP client configuration (Claude Code, Codex, Cursor, Gemini CLI, Zed, etc.):

```json
{
  "mcpServers": {
    "framework-16-input-deck": {
      "command": "frameworkled",
      "args": ["mcp"]
    }
  }
}
```

### 2. Local Ollama / OpenAI Python Toolset (`framework_led_matrix.ai_tools`)

```python
import ollama
from framework_led_matrix.ai_tools import DeckToolController, get_openai_tools

with DeckToolController() as deck:
    res = ollama.chat(model="qwen2.5:14b", messages=[{"role": "user", "content": "Cyberpunk keyboard and coffee icon on left matrix"}], tools=get_openai_tools())
    for tc in res.message.tool_calls or []:
        print(deck.call_tool(tc.function.name, tc.function.arguments))
```

### 3. Agent Skill File (`SKILL.md`)

Point shell-capable coding agents to **[SKILL.md](SKILL.md)** for a concise decision guide, copy-paste CLI and MCP workflows, full selector/icon/mood catalogs, and hardware safety rules.

---

## Firmware & Hardware Safety

Please read the full **[Firmware & Safety Guide](docs/FIRMWARE.md)** before building or flashing custom keyboard firmware.

Key hardware safety guarantees enforced across this repository:

1. **Zero `.uf2` binaries bundled**: This repository follows a strict Bring-Your-Own-UF2 (BYO-UF2) policy (`*.uf2` / `*.UF2` are gitignored and excluded from built packages). Follow [docs/FIRMWARE.md](docs/FIRMWARE.md) to build from source and keep a local stock `v0.3.1` rollback `.uf2`.
2. **Strict USB VID/PID verification**:
   * Keyboard HID control and `frameworkled kb flash` target **Framework Laptop 16 ANSI RGB Keyboard (`32ac:0012`) ONLY**. ISO (`0018`), JIS (`0019`), Numpad (`0014`), Macropad (`0013`), and white-backlight keyboards are unsupported and blocked.
   * LED Matrix serial control strictly verifies **`32ac:0020`** before opening any port and permanently forbids LED Matrix bootloader command `0x02`.
3. **BIOS `04.02+` (`04.05` recommended) & `v0.3.1+` base**: Custom keyboard firmware must be rebased on Framework `v0.3.1+` so `sleep_l` lid-closed handling works properly on BIOS `04.02+`.
4. **EEPROM protection (`save=0`)**: All animation loops, `kb demo`, and `DisplaySurface` render/restore cycles strictly operate in RAM (`save=False`) and never write emulated RP2040 EEPROM flash.

---

## Running the Unit Tests

All hardware-free unit tests run offline using mock transports and synthetic UF2/sysfs fixtures:

```bash
python -m unittest discover -s tests -v
```
