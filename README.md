# parakeet-dictate

Lightweight push-to-talk dictation for macOS. Runs NVIDIA's Parakeet (TDT 0.6B) speech-to-text **fully on-device** on Apple Silicon via MLX — no cloud, no API keys, no network after the first model download.

A small floating pill at the bottom of the screen shows whether it's listening or transcribing. A 🎙 menu-bar item shows daily speech stats (words, speaking time, streak) and opens an HTML dashboard.

## Hotkeys

- **Tap right ⌘** — start recording. Auto-stops after 1.5s of silence (or tap again to stop).
- **Double-tap right ⌘** — continuous mode (won't auto-stop). Tap once to stop.
- **Hold right ⌘ for 3s** — kill switch: hard-exits the daemon and launchd respawns it (useful if anything gets stuck). Also available as "Restart Engine" in the 🎙 menu.

Left ⌘ is left alone. Other ⌘+key shortcuts (⌘V, ⌘Tab, ⌘Space, …) are unaffected — taps that include another key are ignored.

Transcribed text is pasted into the focused app via clipboard + ⌘V (your previous clipboard is restored ~600ms later).

## Requirements

- Apple Silicon Mac (M1 / M2 / M3 / M4)
- macOS 13+
- [uv](https://docs.astral.sh/uv/) (`brew install uv`)
- Python 3.12 (uv installs it for you if needed)

## Install

```bash
git clone https://github.com/patrickmaub/parakeet-dictate.git
cd parakeet-dictate
uv sync
```

## First run (manual — so macOS can prompt for permissions)

```bash
uv run python main.py
```

First launch downloads the model (~600 MB) into the HuggingFace cache. After it prints `Ready.`, tap right ⌘ to test.

macOS will prompt for **Accessibility** (global hotkey + paste) and **Microphone** permissions. Grant both to whichever process it asks about (usually `Python` or your Terminal app). If you don't see a prompt, open **System Settings → Privacy & Security → Accessibility / Microphone** and add the entry manually.

## Auto-launch on login

Once the manual run works and permissions are granted, install the LaunchAgent. The included plist uses a `__INSTALL_DIR__` placeholder — substitute the real path:

```bash
sed "s|__INSTALL_DIR__|$PWD|g" com.user.parakeet-dictate.plist \
  > ~/Library/LaunchAgents/com.user.parakeet-dictate.plist
launchctl load -w ~/Library/LaunchAgents/com.user.parakeet-dictate.plist
```

Logs go to `daemon.log` inside the repo.

To stop or uninstall:

```bash
launchctl unload -w ~/Library/LaunchAgents/com.user.parakeet-dictate.plist
rm ~/Library/LaunchAgents/com.user.parakeet-dictate.plist
```

## Tuning

All knobs are environment variables:

| Var | Default | Meaning |
| --- | --- | --- |
| `PARAKEET_MODEL` | `mlx-community/parakeet-tdt-0.6b-v2` | HuggingFace model id. Try `…-v3` for the newer release. |
| `PARAKEET_SILENCE_RMS` | `0.005` | Silence threshold (RMS). Raise it if it cuts you off mid-sentence in noisy rooms; lower it if it doesn't auto-stop in quiet rooms. |
| `PARAKEET_INPUT_DEVICE` | `MacBook Pro Microphone` | Substring match against input device names, or a numeric index. Avoids the daemon accidentally listening on a phone/AirPods mic that silently drops audio. |

Set them inline for a manual run:

```bash
PARAKEET_MODEL=mlx-community/parakeet-tdt-0.6b-v3 uv run python main.py
```

For the LaunchAgent, add them under `<key>EnvironmentVariables</key>` in the plist before `launchctl load`.

## How it works

- `pynput` listens for right-⌘ key events globally and distinguishes taps from chords.
- `sounddevice` records 16 kHz mono into memory; a watchdog thread monitors RMS for auto-stop.
- Audio is transcribed by [`parakeet-mlx`](https://github.com/senstella/parakeet-mlx) on the GPU (Metal via MLX). Single dedicated worker thread because MLX GPU streams are thread-local.
- Text is injected via clipboard + AppleScript-driven ⌘V; previous clipboard contents are restored shortly after.
- A small floating overlay (AppKit + `NSVisualEffectView` blur) shows status.
- Taps are handed off the pynput listener thread to a dispatcher thread, so a wedged audio stop can never freeze the hotkeys. Stream teardown is fully async (`abort()` + `close()` on a throwaway thread): PortAudio's stop can deadlock against the CoreAudio HAL, so a hung teardown is simply abandoned — the utterance still transcribes — and the daemon respawns at the next idle moment to clear the leak. An independent watchdog also hard-exits (launchd respawns) if the listener dies, a tap handler or transcription hangs, the audio stream stalls, or continuous mode runs past 20 minutes.
- Every transcription is logged to `stats.db` (SQLite). `stats.py` powers the menu-bar summaries and renders `stats.html`; run `uv run python stats.py` for a terminal summary or `uv run python stats.py open` for the dashboard. Everything stays on-device.

## Troubleshooting

- **No prompt for Accessibility/Microphone** — open System Settings and grant them manually to the binary that's actually running (Terminal, iTerm, or `Python.app` from `.venv/bin`).
- **Hotkey does nothing** — Accessibility permission isn't actually granted. Toggle the entry off/on or re-add it.
- **Records silence forever** — wrong input device. Set `PARAKEET_INPUT_DEVICE` to a substring of your real mic name; check the log for the list of available devices.
- **Bluetooth headphones** — many drop audio after a few seconds of mic use. The default `MacBook Pro Microphone` preference avoids this; override only if you know your headset is solid.

## License

MIT
