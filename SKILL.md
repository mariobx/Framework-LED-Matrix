---
name: framework-16-input-deck
description: Control the Framework Laptop 16 LED Matrix modules, ANSI RGB Keyboard, and unified 3-module Input Deck via CLI (`frameworkled`) or stdio MCP (`frameworkled mcp`). Supports key-name painting, scrolling text banners, ASCII pixel art, progress bars, RGB cellular automata with nightlight/OpenRGB base layers, and mood presets.
---

# Framework Laptop 16 Input Deck Skill

Control the **Framework Laptop 16 LED Matrix Input Modules (`32AC:0020`, 34x9 each)**, the **ANSI RGB Keyboard (`32AC:0012`, 97 per-key RGB LEDs)**, and the **Unified 3-Module Input Deck (34x34)** via CLI, stdio MCP, or Python tool calling.

## Quick Decision Guide

| Interface | Best For | Key Advantage |
| :--- | :--- | :--- |
| **`frameworkled mcp`** | MCP-native agents (Claude Code, Codex, Cursor, Gemini CLI, Zed) | Stateful background animations (`start_animation`/`stop_animation`), auto-captures and restores keyboard lighting on session close, zero extra dependencies. |
| **`frameworkled` CLI** | Shell-capable agents, scripts, hooks, one-shot updates | Direct shell commands with `--json` machine-readable output (`kb mood`, `kb set-key`, `led art`, `led bar`, `text scroll`, `sim gof`). |
| **`framework_led_matrix.ai_tools`** | Local Ollama (`/api/chat`), OpenAI SDK, custom Python agents | Export OpenAI/Ollama schemas via `get_openai_tools()` and dispatch via `DeckToolController().call_tool(name, args)`. |

---

## Ready-to-Copy CLI Recipes

### 1. RGB Cellular Automata & Unified 3-Module Deck

```bash
# White nightlight background + rainbow Game of Life on the ANSI RGB keyboard
frameworkled sim gof --target keyboard --bg-color white --bg-brightness 55 --palette rainbow

# Overlay Game of Life on top of your live OpenRGB / Direct keyboard layout (auto-restores on exit)
frameworkled sim gof --target keyboard --bg-source current

# Seamless 3-module Unified Deck (Left Matrix + RGB Keyboard + Right Matrix)
frameworkled sim gof --target deck --board glider

# RGB-native cellular automata (Brian's Brain, Star Wars Generations, Wolfram 1D)
frameworkled sim brians-brain --target keyboard --palette cyber --bg-color off
frameworkled sim generations --target deck --palette fire
frameworkled sim elementary 30 --target keyboard --palette rainbow

# Multi-target screensaver (stop after 3 scenes)
frameworkled background --target keyboard --bg-color white --bg-brightness 55 --max-scenes 3
```

### 2. Key-Name & Zone Painting (ANSI 97-LED Map)

Valid selectors include raw LED indices (`0`..`96`), canonical key names (`W`, `SPACE`, `ESC`, `ENTER`, `BACKSPACE`, `LSHIFT`, `KEY_1`/`key:1`), zones (`WASD`, `ESDF`, `HJKL`/`VIM`, `ARROWS`, `F-ROW`, `NUMBERS`, `ALPHA`, `MODIFIERS`, `ROW0`..`ROW5`, `ALL`), ranges (`F1-F12`, `0-16`), and comma combos (`W,A,S,D`). Wide keys like `SPACE` (6 LEDs) and `ESC` (2 LEDs) automatically paint all constituent LEDs.

```bash
# Paint a wide key or zone in RAM-only Direct mode
frameworkled kb set-key SPACE amber --brightness 255
frameworkled kb set-key WASD cyan --brightness 240

# Batch-paint multiple keys and zones at once
frameworkled kb set-keys '{"WASD": "cyan", "ARROWS": "magenta", "SPACE": "amber", "F-ROW": "purple", "ESC": "red"}' --json

# Per-key color + per-key hardware brightness (dict or list format)
frameworkled kb set-keys '{"WASD": {"color": "emerald", "brightness": 255}, "MODIFIERS": {"color": "indigo", "brightness": 160}}' --json
frameworkled kb set-keys '[{"key": "SPACE", "color": "amber", "brightness": 180}]' --json

# Adjust per-key hardware brightness (v0.3.3+) by zone or index
frameworkled kb key-brightness WASD 255 --json
frameworkled kb key-brightness all 90 --json
```

### 3. Built-in Keyboard Mood Presets (RAM-Only)

Presets: `cyberpunk`, `cozy`, `vaporwave`, `gaming`, `coding`, `nightlight`, `rainbow`, `matrix`.

```bash
# List all mood presets without touching hardware
frameworkled kb mood --list --json

# Apply a mood preset (RAM-only Direct mode, never touches LED matrices)
frameworkled kb mood cyberpunk --json
frameworkled kb mood coding --brightness 70 --json
frameworkled kb mood nightlight --json
```

### 4. LED Matrix Creative Tools (Scrolling Banners, ASCII Art, Progress Bars)

15 built-in 9-column preset icons: `arrow_down`, `arrow_left`, `arrow_right`, `arrow_up`, `bolt`, `check`, `coffee`, `cross`, `framework`, `heart`, `music`, `sad`, `skull`, `smile`, `star`.

```bash
# List all 15 preset icons without touching hardware
frameworkled led art --list --json

# Display a preset icon (stays lit when --hold 0; clears after N seconds if --hold N)
frameworkled led art heart --which left --json
frameworkled led art framework --which both --hold 5

# Inline binary ASCII art (literal \n supported) or 0-9 greyscale art, or @file.txt
frameworkled led art '..##.##..\n.#######.\n#########\n.#######.\n..#####..\n...###...\n....#....'
frameworkled led art '123456789\n987654321' --which right
frameworkled led art @my_icon.txt --no-center

# Progress / level bars (styles: vertical, center, meter)
frameworkled led bar 75 --style meter --which left --json
frameworkled led bar 50 --style center --which right --hold 4

# Scrolling marquee banners (direction: horizontal or vertical; --loops 0 = infinite)
frameworkled text scroll "BUILD PASSED" --direction horizontal --speed 0.05 --loops 2
frameworkled text scroll "FW16" --direction vertical --speed 0.06 --which left --loops 1
```

### 5. Hardware Inspection & Snapshots (`--json`)

```bash
frameworkled kb info --json
frameworkled kb leds --json
frameworkled led version --json
frameworkled led ports --json

# Snapshot and restore custom keyboard layouts
frameworkled kb snapshot /tmp/kb_layout.json --json
frameworkled kb apply /tmp/kb_layout.json --json
```

---

## Stdio MCP Server (`frameworkled mcp`)

`frameworkled mcp` runs a pure-stdlib newline-delimited JSON-RPC 2.0 MCP server (protocol versions `2025-03-26` and `2024-11-05`). It reserves `stdout` strictly for JSON-RPC responses and automatically stops active workers and restores the user's pre-session keyboard state on EOF.

### Client Configuration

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

If installed inside a virtualenv not on global `PATH`, set `"command"` to `/path/to/Framework-LED-Matrix/venv/bin/frameworkled`.

### Exposed MCP Tools (7)

1. **`deck_status`**: Inspect LED Matrix and ANSI Keyboard connection status, any active background job, available sims/palettes/moods/icons/zones, and optional full 97-LED ANSI key map (`include_layout=true`).
2. **`matrix_display`**: Render static `text`, non-blocking or blocking `scroll` banners, preset/ASCII/greyscale `art`, `bar` meters (`vertical`/`center`/`meter`), safe AST `math` plots, or `clear` the 34x9 LED matrices.
3. **`keyboard_paint`**: Paint mood `preset`s, solid `base_color`/`base_brightness`, per-key/zone `keys` highlights, RAM-only built-in QMK `mode`s, or `restore=true` to revert to the pre-session keyboard state.
4. **`set_brightness`**: Adjust `keyboard` universal brightness (RAM-only, `save=False`) and/or `ledmatrix` global brightness (`0..255`).
5. **`start_animation`**: Run non-blocking cellular automata (`gof`, `outer`, `inner`, `bml`, `hpp`, `brians_brain`, `generations`, `elementary`) on `keyboard`, `ledmatrix`, or `deck` (`steps=0` loops continuously with auto-reseed).
6. **`stop_animation`**: Stop any active animation/scroll thread, restore captured keyboard lighting (`restore_keyboard=true`), and clear touched LED matrices (`clear_matrix=true`).
7. **`keyboard_snapshot`**: `save` current live keyboard colors/brightness to JSON or `apply` a saved snapshot in RAM-only Direct mode.

---

## Local Ollama / OpenAI Python Tool Calling

```python
import json
import ollama
from framework_led_matrix.ai_tools import DeckToolController, get_openai_tools

tools = get_openai_tools()
with DeckToolController() as deck:
    messages = [{"role": "user", "content": "Set cyberpunk mood on my keyboard and show a coffee icon on the left LED matrix."}]
    response = ollama.chat(model="qwen2.5:14b", messages=messages, tools=tools)
    for call in response.message.tool_calls or []:
        args = call.function.arguments
        if isinstance(args, str):
            args = json.loads(args)
        result = deck.call_tool(call.function.name, args)
        print(call.function.name, "->", result)
```

Note: Using `with DeckToolController() as deck:` restores the original keyboard state when the context exits. If you want painted lighting to persist after the script finishes, instantiate `deck = DeckToolController()` and skip calling `deck.close()`.

---

## Hard Safety Rules for Agents

1. **RAM-Only Lighting (`save=False`)**: Never pass `--save` inside loops or autonomous lighting adjustments. All MCP/AI tools hardcode `save=False` to prevent RP2040 emulated EEPROM flash wear.
2. **Never Flash or Jump Bootloader Autonomously**: Do **not** invoke `frameworkled kb flash` or `frameworkled kb bootloader` without explicit human instruction and a prior `frameworkled kb flash <file.uf2> --dry-run --json` verification. Firmware flashing and bootloader commands are deliberately excluded from the MCP/AI tool surface.
3. **Zero `.uf2` Binaries in Repo**: Never generate, commit, or bundle `.uf2` files in this repository (strict Bring-Your-Own-UF2 policy).
4. **Strict USB VID/PID Hardware Isolation**:
   - LED Matrix serial commands strictly verify **`32AC:0020`** and permanently block LED Matrix bootloader command `0x02`.
   - Keyboard HID commands target **Framework Laptop 16 ANSI RGB Keyboard (`32AC:0012`) ONLY**. ISO (`0018`), JIS (`0019`), Numpad (`0014`), Macropad (`0013`), and white-backlight keyboards are unsupported and blocked.
5. **MCP Stdout Hygiene**: When spawning `frameworkled mcp`, treat `stdout` strictly as newline-delimited JSON-RPC 2.0 and read diagnostics from `stderr`.
