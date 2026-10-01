#!/usr/bin/env python3
"""Parakeet dictation daemon for macOS.

Hotkeys (right ⌘ only — left ⌘ is untouched):
  - Single tap right ⌘  → record; auto-stops on 1.5s silence (or tap again).
  - Double tap right ⌘  → continuous mode; tap once to stop.
  - Hold right ⌘ 3s     → kill switch: hard-exit, launchd respawns us.

Transcribed text is pasted into the focused app via clipboard + ⌘V, and
recorded in stats.db (see stats.py / the 🎙 menu-bar item). Before pasting we
ask the accessibility API where the keystroke would land: if nothing editable
has focus the text is parked on the clipboard and the pill offers a copy
button instead of firing ⌘V into the void.

The pill also carries a pause/resume button, so a recording can be held
without ending the dictation.

Reliability design: the pynput listener thread does almost nothing — taps are
handed to a dispatcher thread, the kill switch fires os._exit() from its own
timer thread, and an independent watchdog exits for launchd respawn whenever
any part (listener, tap handling, audio stream, transcription, or the AppKit
main loop) wedges. A flock guards against double instances, and a failed or
hung model load exits instead of leaving a zombie that KeepAlive trusts.

The mic stream is long-lived: it stays open across a burst of dictations (a
recording just toggles whether audio is kept) and is released only after 2
minutes idle, so the macOS orange mic indicator turns off between sessions.
PortAudio stream teardown can deadlock against the CoreAudio HAL, so the old
close-per-dictation design wedged every few days with taps dead for ~30s;
teardown now only ever runs while idle, where a wedge self-heals invisibly.

UI preview without loading the model / touching the mic:
  PARAKEET_UI_PREVIEW=1 uv run python main.py
"""
import os
import sys
import time
import fcntl
import threading
import tempfile
import subprocess
import logging
import queue
from collections import deque

# The model is cached after first download; offline mode skips huggingface.co
# HEAD requests at every (re)spawn so Ready doesn't wait on the network. Must
# be set before huggingface_hub is imported (it reads the env at import time);
# _worker_loop falls back to online if the cache is missing.
os.environ.setdefault("HF_HUB_OFFLINE", "1")

# Load our patched PortAudio (vendor/, built from upstream PR #1175) instead
# of whatever find_library digs up (Homebrew's stock 19.7.0, which has the
# CoreAudio stop-stream deadlock of issue #1174). sounddevice binds
# find_library at ITS import time, so the override must precede the import.
import ctypes.util
_vendored_pa = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "vendor", "libportaudio.dylib")
if os.path.exists(_vendored_pa):
    _orig_find_library = ctypes.util.find_library
    ctypes.util.find_library = lambda name: (
        _vendored_pa if name == "portaudio" else _orig_find_library(name))

import numpy as np
import sounddevice as sd

if os.path.exists(_vendored_pa):
    ctypes.util.find_library = _orig_find_library
import soundfile as sf
import mlx.core as mx
from pynput import keyboard
from parakeet_mlx import from_pretrained

import stats

# AppKit overlay imports
import objc
from AppKit import (
    NSApplication, NSApplicationActivationPolicyAccessory,
    NSWindow, NSBackingStoreBuffered, NSScreen, NSColor,
    NSTextField, NSFont, NSAppearance, NSAnimationContext,
    NSVisualEffectView,
    NSStatusBar, NSMenu, NSMenuItem, NSImage, NSVariableStatusItemLength,
    NSPanel, NSButton, NSBezierPath, NSEdgeInsetsMake, NSPasteboard,
    NSPasteboardTypeString,
)
import ApplicationServices as AX
from Foundation import NSMakeRect, NSObject, NSTimer, NSRunLoop, NSRunLoopCommonModes
from Quartz import (
    CALayer, CABasicAnimation, CAMediaTimingFunction, CATransaction,
    kCAMediaTimingFunctionEaseInEaseOut,
)
from PyObjCTools import AppHelper

NS_BORDERLESS = 0
NS_FLOATING_LEVEL = 3
NS_LEVEL_OVERLAY = NS_FLOATING_LEVEL + 2
NS_COLLECTION_ALL_SPACES = 1 << 0
NS_VFX_MATERIAL_HUD = 13
NS_VFX_BLEND_BEHIND = 0
NS_VFX_STATE_ACTIVE = 1
NS_TEXT_ALIGN_LEFT = 0
NS_TEXT_ALIGN_RIGHT = 1
NS_FONT_WEIGHT_MEDIUM = 0.23
NS_FONT_WEIGHT_SEMIBOLD = 0.3
NS_NONACTIVATING_PANEL = 1 << 7
NS_IMAGE_RESIZE_STRETCH = 1
NS_BUTTON_MOMENTARY_CHANGE = 5

# How long the "copied — press ⌘V" pill lingers when we could not paste.
COPY_PILL_SECONDS = 12

MODEL_ID = os.environ.get("PARAKEET_MODEL", "mlx-community/parakeet-tdt-0.6b-v2")
SAMPLE_RATE = 16000
DOUBLE_TAP_WINDOW = 0.4
TAP_MAX_HOLD = 0.5
HOLD_RESTART_DURATION = 3.0
SILENCE_RMS = float(os.environ.get("PARAKEET_SILENCE_RMS", "0.005"))
SILENCE_DURATION = 1.5
MIN_RECORD_DURATION = 0.3
MAX_RECORD_DURATION = 180
MAX_CONTINUOUS_DURATION = 20 * 60   # continuous mode hard cap → auto-stop
MODEL_LOAD_TIMEOUT = 900            # model load/download wedged → respawn
TRANSCRIBE_TIMEOUT = 120            # transcription wedged → respawn
TAP_STUCK_TIMEOUT = 8               # a tap handler wedged → respawn
AUDIO_STALL_TIMEOUT = 10            # stream callbacks stopped → recycle stream
STREAM_RECYCLE_BACKOFF = 30         # min gap between recycle attempts
STREAM_IDLE_CLOSE = 120             # idle this long → release mic (orange dot off)
STOP_DEADLINE = 5                   # stream teardown hung this long → abandon it
IDLE_RESTART_AFTER = 30             # wedged streams pending → respawn once idle
MAIN_LOOP_STALL = 30                # AppKit main loop frozen → respawn
LOG_TRIM_OVER = 10 * 2**20          # daemon.log beyond this at startup → trim
LOG_TRIM_KEEP = 2 * 2**20

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Every dictation's audio is kept in recordings/ (16-bit wav, ~2MB/min) so a
# failed transcription or crash never loses a long clip; pruned after 7 days.
RECORDINGS_DIR = os.path.join(BASE_DIR, "recordings")
RECORDINGS_KEEP_DAYS = 7

# Input device preference. Override with PARAKEET_INPUT_DEVICE (name substring or index).
# Otherwise prefer built-in MacBook Pro mic over phone / bluetooth that can silently drop.
INPUT_DEVICE_PREF = os.environ.get("PARAKEET_INPUT_DEVICE", "MacBook Pro Microphone")


def _pick_input_device():
    """Choose a stable input device. Logs the selection."""
    try:
        devices = sd.query_devices()
    except Exception as e:
        log.warning(f"sd.query_devices failed: {e!r}; falling back to system default")
        return None
    # If user gave an integer, use it
    try:
        idx = int(INPUT_DEVICE_PREF)
        log.info(f"input device (forced by env): #{idx} {devices[idx]['name']}")
        return idx
    except (TypeError, ValueError):
        pass
    # Substring match
    pref = INPUT_DEVICE_PREF.lower()
    for i, d in enumerate(devices):
        if d.get("max_input_channels", 0) <= 0:
            continue
        if pref in d.get("name", "").lower():
            log.info(f"input device (matched '{INPUT_DEVICE_PREF}'): #{i} {d['name']}")
            return i
    # Fall through: log all options and let sounddevice use its default
    log.warning(
        f"No input device matched '{INPUT_DEVICE_PREF}'. Inputs available: "
        + ", ".join(f"#{i} {d['name']}" for i, d in enumerate(devices) if d.get("max_input_channels", 0) > 0)
    )
    return None

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%m-%d %H:%M:%S",
)
log = logging.getLogger("parakeet")


_dictator = None    # set in main(); lets hard_exit salvage in-flight audio


def hard_exit(reason: str):
    """Last-resort recovery: log and die; launchd (KeepAlive) respawns us.
    A recording caught mid-flight (kill switch, wedged tap) is dumped to
    recordings/ first so the clip survives the respawn."""
    log.error(f"hard exit → launchd respawn: {reason}")
    try:
        d = _dictator
        if d is not None and d.capturing and d.chunks:
            os.makedirs(RECORDINGS_DIR, exist_ok=True)
            path = os.path.join(
                RECORDINGS_DIR,
                time.strftime("%Y-%m-%d_%H-%M-%S") + ".crash.wav")
            sf.write(path, np.concatenate(d.chunks), SAMPLE_RATE, subtype="PCM_16")
            log.error(f"in-flight audio salvaged to {path}")
    except Exception:
        pass
    os._exit(1)


def prune_recordings():
    """Delete saved dictation audio older than RECORDINGS_KEEP_DAYS."""
    cutoff = time.time() - RECORDINGS_KEEP_DAYS * 86400
    try:
        for name in os.listdir(RECORDINGS_DIR):
            path = os.path.join(RECORDINGS_DIR, name)
            if name.endswith(".wav") and os.path.getmtime(path) < cutoff:
                os.unlink(path)
    except OSError:
        pass


def trim_log():
    """Keep daemon.log bounded. launchd opens our stdout/stderr O_APPEND, so
    truncating in place is safe — subsequent writes land at the new end."""
    path = os.path.join(BASE_DIR, "daemon.log")
    try:
        if os.path.getsize(path) <= LOG_TRIM_OVER:
            return
        with open(path, "rb+") as f:
            f.seek(-LOG_TRIM_KEEP, os.SEEK_END)
            tail = f.read()
            tail = tail[tail.find(b"\n") + 1:]
            f.seek(0)
            f.write(b"[older log trimmed]\n" + tail)
            f.truncate()
        log.info(f"trimmed daemon.log to ~{LOG_TRIM_KEEP >> 20}MB")
    except OSError:
        pass


_lock_handle = None  # module-level: the flock lives as long as the process


def acquire_single_instance_lock():
    """Two instances means doubled hotkey handling and doubled paste. Refuse
    to run alongside another copy (e.g. a manual `uv run` next to launchd)."""
    global _lock_handle
    _lock_handle = open(os.path.join(BASE_DIR, ".daemon.lock"), "w")
    try:
        fcntl.flock(_lock_handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        # Sleep before exiting so a misconfigured double launchd job can't
        # spin at full speed; launchd also throttles respawns.
        log.error("another instance holds .daemon.lock; exiting in 10s")
        time.sleep(10)
        os._exit(0)
    _lock_handle.write(str(os.getpid()))
    _lock_handle.flush()


def run_with_deadline(fn, timeout: float, desc: str):
    """Run fn on a throwaway thread; if it hangs past timeout, hard-exit.
    Protects against PortAudio calls that can deadlock and never return."""
    done = threading.Event()

    def _run():
        try:
            fn()
        except Exception:
            log.exception(desc)
        finally:
            done.set()

    threading.Thread(target=_run, daemon=True).start()
    if not done.wait(timeout):
        hard_exit(f"{desc} hung > {timeout}s")


class OverlayActions(NSObject):
    """Button target for the overlay pill (AppKit needs a real NSObject)."""

    def initWithOverlay_(self, overlay):
        self = objc.super(OverlayActions, self).init()
        if self is None:
            return None
        self.overlay = overlay
        return self

    def togglePause_(self, sender):
        try:
            self.overlay.on_pause_toggle()
        except Exception:
            log.exception("pause button failed")

    def copyText_(self, sender):
        try:
            self.overlay.copy_pending()
        except Exception:
            log.exception("copy button failed")


def _capsule_mask_image(height: float):
    """A stretchable capsule used as the visual-effect view's mask, so the
    blur AND the window shadow follow the pill outline. Without it AppKit
    shadows/clips the view's rectangular bounds and a faint rectangle shows
    around the rounded pill."""
    img = NSImage.alloc().initWithSize_((height, height))
    img.lockFocus()
    NSColor.blackColor().set()
    NSBezierPath.bezierPathWithRoundedRect_xRadius_yRadius_(
        NSMakeRect(0, 0, height, height), height / 2, height / 2).fill()
    img.unlockFocus()
    img.setCapInsets_(NSEdgeInsetsMake(0, height / 2, 0, height / 2))
    img.setResizingMode_(NS_IMAGE_RESIZE_STRETCH)
    return img


class Overlay:
    """Bottom-center floating pill: glowing state dot, live waveform driven by
    real mic levels, a monospaced elapsed-time readout, and a pause/resume
    button. When a transcription has nowhere to go (no focused text field) the
    pill switches to a "Copied" state with a copy button. Dark glass in any
    system theme; fades in/out. All UI work happens on the AppKit main thread;
    `update`, `push_level` and `show_copy` are safe from any thread."""

    WIDTH = 306
    HEIGHT = 44
    BOTTOM_MARGIN = 80
    DOT_SIZE = 9
    DOT_X = 16
    LABEL_W = 96
    N_BARS = 16
    BAR_W = 2.5
    BAR_GAP = 2.0
    BAR_MIN_H = 3.0
    BAR_MAX_H = 20.0
    TIMER_W = 42
    BTN_SIZE = 22
    LEVEL_FULL = 0.09   # rms mapped to a full-height bar
    TICK = 1.0 / 20

    def __init__(self, on_pause_toggle=lambda: None):
        self.on_pause_toggle = on_pause_toggle
        rect = NSMakeRect(0, 0, self.WIDTH, self.HEIGHT)
        # A non-activating panel: its buttons take clicks WITHOUT stealing key
        # focus, so the text field we are about to paste into keeps it.
        win = NSPanel.alloc().initWithContentRect_styleMask_backing_defer_(
            rect, NS_BORDERLESS | NS_NONACTIVATING_PANEL, NSBackingStoreBuffered, False,
        )
        win.setLevel_(NS_LEVEL_OVERLAY)
        win.setOpaque_(False)
        win.setBackgroundColor_(NSColor.clearColor())
        win.setIgnoresMouseEvents_(False)
        win.setHasShadow_(True)
        win.setFloatingPanel_(True)
        win.setBecomesKeyOnlyIfNeeded_(True)
        win.setHidesOnDeactivate_(False)
        win.setCollectionBehavior_(NS_COLLECTION_ALL_SPACES)

        blur = NSVisualEffectView.alloc().initWithFrame_(
            NSMakeRect(0, 0, self.WIDTH, self.HEIGHT)
        )
        blur.setMaterial_(NS_VFX_MATERIAL_HUD)
        blur.setBlendingMode_(NS_VFX_BLEND_BEHIND)
        blur.setState_(NS_VFX_STATE_ACTIVE)
        blur.setMaskImage_(_capsule_mask_image(self.HEIGHT))
        # Force the dark HUD look on light desktops too.
        dark = NSAppearance.appearanceNamed_("NSAppearanceNameVibrantDark")
        if dark is not None:
            blur.setAppearance_(dark)
        blur.setWantsLayer_(True)
        blur_layer = blur.layer()
        blur_layer.setCornerRadius_(self.HEIGHT / 2)
        blur_layer.setMasksToBounds_(True)
        blur_layer.setBorderWidth_(0.5)
        blur_layer.setBorderColor_(
            NSColor.colorWithCalibratedWhite_alpha_(1.0, 0.14).CGColor()
        )

        # Status dot with a soft glow
        dot = CALayer.layer()
        dot_y = (self.HEIGHT - self.DOT_SIZE) / 2
        dot.setFrame_(NSMakeRect(self.DOT_X, dot_y, self.DOT_SIZE, self.DOT_SIZE))
        dot.setCornerRadius_(self.DOT_SIZE / 2)
        dot.setShadowOpacity_(0.9)
        dot.setShadowRadius_(5.0)
        dot.setShadowOffset_((0.0, 0.0))
        self._set_dot_color(dot, NSColor.systemRedColor())
        blur_layer.addSublayer_(dot)

        # State label
        label_x = self.DOT_X + self.DOT_SIZE + 10
        label = NSTextField.alloc().initWithFrame_(
            NSMakeRect(label_x, (self.HEIGHT - 17) / 2 - 1, self.LABEL_W, 17)
        )
        for f in (label,):
            f.setBezeled_(False)
            f.setDrawsBackground_(False)
            f.setEditable_(False)
            f.setSelectable_(False)
        label.setAlignment_(NS_TEXT_ALIGN_LEFT)
        label.setTextColor_(NSColor.colorWithCalibratedWhite_alpha_(1.0, 0.95))
        label.setFont_(NSFont.systemFontOfSize_weight_(13.0, NS_FONT_WEIGHT_SEMIBOLD))
        blur.addSubview_(label)

        # Waveform bars (rolling level history, newest on the right)
        bars_x = label_x + self.LABEL_W + 6
        self.bars = []
        for i in range(self.N_BARS):
            bar = CALayer.layer()
            x = bars_x + i * (self.BAR_W + self.BAR_GAP)
            bar.setFrame_(NSMakeRect(
                x, (self.HEIGHT - self.BAR_MIN_H) / 2, self.BAR_W, self.BAR_MIN_H))
            bar.setCornerRadius_(self.BAR_W / 2)
            bar.setBackgroundColor_(
                NSColor.colorWithCalibratedWhite_alpha_(1.0, 0.85).CGColor())
            blur_layer.addSublayer_(bar)
            self.bars.append(bar)

        # Elapsed-time readout
        timer_label = NSTextField.alloc().initWithFrame_(
            NSMakeRect(self.WIDTH - 14 - self.TIMER_W,
                       (self.HEIGHT - 16) / 2 - 1, self.TIMER_W, 16)
        )
        for f in (timer_label,):
            f.setBezeled_(False)
            f.setDrawsBackground_(False)
            f.setEditable_(False)
            f.setSelectable_(False)
        timer_label.setAlignment_(NS_TEXT_ALIGN_RIGHT)
        timer_label.setTextColor_(NSColor.colorWithCalibratedWhite_alpha_(1.0, 0.55))
        timer_label.setFont_(
            NSFont.monospacedDigitSystemFontOfSize_weight_(12.0, NS_FONT_WEIGHT_MEDIUM))
        blur.addSubview_(timer_label)

        self.actions = OverlayActions.alloc().initWithOverlay_(self)
        btn_y = (self.HEIGHT - self.BTN_SIZE) / 2
        btn_x = self.WIDTH - 14 - self.TIMER_W - 8 - self.BTN_SIZE
        pause_btn = self._make_button(
            NSMakeRect(btn_x, btn_y, self.BTN_SIZE, self.BTN_SIZE),
            "pause.fill", "Pause", "togglePause:")
        blur.addSubview_(pause_btn)
        # The copy button sits where the timer is; only one is ever visible.
        copy_btn = self._make_button(
            NSMakeRect(self.WIDTH - 14 - self.BTN_SIZE, btn_y,
                       self.BTN_SIZE, self.BTN_SIZE),
            "doc.on.doc", "Copy", "copyText:")
        blur.addSubview_(copy_btn)

        win.setContentView_(blur)
        win.setAlphaValue_(0.0)

        self.window = win
        self.label = label
        self.timer_label = timer_label
        self.dot = dot
        self.pause_btn = pause_btn
        self.copy_btn = copy_btn

        self._mode = "idle"
        self._rec_started = None
        self._paused_at = None
        self._pending_text = None
        self._copy_gen = 0                # cancels stale copy-pill auto-hides
        self._levels = deque(maxlen=64)   # producer: audio thread
        self._hist = deque([0.0] * self.N_BARS, maxlen=self.N_BARS)
        self._last_norm = 0.0
        self._tick_timer = None
        self._vis_gen = 0                 # cancels stale fade-out orderOuts

        # Watchdog heartbeat: proves the AppKit main loop is alive.
        self.heartbeat = time.time()

        def _beat(_timer):
            self.heartbeat = time.time()

        beat = NSTimer.timerWithTimeInterval_repeats_block_(1.0, True, _beat)
        # Common modes so the heartbeat (and bars) keep running while the
        # status-bar menu is open — default-mode timers pause there.
        NSRunLoop.mainRunLoop().addTimer_forMode_(beat, NSRunLoopCommonModes)
        self._beat_timer = beat

    def _make_button(self, frame, symbol, tooltip, action):
        btn = NSButton.alloc().initWithFrame_(frame)
        btn.setBordered_(False)
        btn.setButtonType_(NS_BUTTON_MOMENTARY_CHANGE)
        btn.setTitle_("")
        btn.setToolTip_(tooltip)
        btn.setTarget_(self.actions)
        btn.setAction_(objc.selector(None, selector=action.encode()))
        btn.setHidden_(True)
        self._set_button_symbol(btn, symbol, tooltip)
        return btn

    def _set_button_symbol(self, btn, symbol, tooltip):
        img = None
        try:
            img = NSImage.imageWithSystemSymbolName_accessibilityDescription_(
                symbol, tooltip)
        except Exception:
            img = None
        if img is not None:
            img.setTemplate_(True)
            btn.setImage_(img)
            btn.setContentTintColor_(
                NSColor.colorWithCalibratedWhite_alpha_(1.0, 0.85))
        else:
            # Pre-SF-Symbol fallback: draw a glyph instead.
            btn.setImage_(None)
            btn.setFont_(NSFont.systemFontOfSize_weight_(11.0, NS_FONT_WEIGHT_SEMIBOLD))
            btn.setTitle_({"pause.fill": "❙❙", "play.fill": "▶",
                           "doc.on.doc": "⧉"}.get(symbol, "•"))
        btn.setToolTip_(tooltip)

    # -- thread-safe entry points ---------------------------------------

    def update(self, state: str):
        """Called from any thread; marshals to main thread."""
        AppHelper.callAfter(self._apply_state, state)

    def push_level(self, rms: float):
        """Called from the audio callback thread; deque append is atomic."""
        self._levels.append(rms)

    def show_copy(self, text: str, reason: str = ""):
        """Transcription had nowhere to paste: park it behind a copy button."""
        AppHelper.callAfter(self._show_copy, text, reason)

    def copy_pending(self):
        """Main thread (button action): put the parked text on the clipboard."""
        text = self._pending_text
        if not text:
            return
        pb = NSPasteboard.generalPasteboard()
        pb.clearContents()
        pb.setString_forType_(text, NSPasteboardTypeString)
        self.label.setStringValue_("Copied ✓")
        self._copy_gen += 1
        gen = self._copy_gen
        t = NSTimer.timerWithTimeInterval_repeats_block_(1.2, False, lambda _t: (
            self._hide() if self._copy_gen == gen else None))
        NSRunLoop.mainRunLoop().addTimer_forMode_(t, NSRunLoopCommonModes)

    # -- main-thread internals -------------------------------------------

    def _set_dot_color(self, dot, color):
        dot.setBackgroundColor_(color.CGColor())
        dot.setShadowColor_(color.CGColor())

    def _apply_state(self, state: str):
        try:
            if state == "recording":
                self._show("Listening", NSColor.systemRedColor())
            elif state == "continuous":
                self._show("Continuous", NSColor.systemRedColor())
            elif state == "paused":
                self._show_paused()
            elif state == "transcribing":
                self._show_transcribing()
            else:
                self._hide()
        except Exception:
            log.exception("overlay state update failed")

    def _position(self):
        screen = NSScreen.mainScreen()
        if screen is None:
            return
        vf = screen.visibleFrame()
        x = vf.origin.x + (vf.size.width - self.WIDTH) / 2
        y = vf.origin.y + self.BOTTOM_MARGIN
        self.window.setFrameOrigin_((x, y))

    def _show_bars(self, visible: bool):
        for bar in self.bars:
            bar.setHidden_(not visible)

    def _show(self, message, dot_color):
        resuming = self._mode == "paused"
        if self._rec_started is None:
            self._rec_started = time.time()
            self._levels.clear()
            self._hist.extend([0.0] * self.N_BARS)
            self._last_norm = 0.0
            self._set_timer_text(0.0)
        elif resuming and self._paused_at is not None:
            self._rec_started += time.time() - self._paused_at
        self._paused_at = None
        self._pending_text = None
        self._mode = "recording"
        self.label.setStringValue_(message)
        self._set_dot_color(self.dot, dot_color)
        self._show_bars(True)
        self.timer_label.setHidden_(False)
        self.copy_btn.setHidden_(True)
        self.pause_btn.setHidden_(False)
        self._set_button_symbol(self.pause_btn, "pause.fill", "Pause")
        self._start_pulse()
        self._stop_wave()
        self._ensure_tick_timer()
        self._fade_in()

    def _show_paused(self):
        if self._mode != "paused":
            self._paused_at = time.time()
        self._mode = "paused"
        self.label.setStringValue_("Paused")
        self._set_dot_color(self.dot, NSColor.systemYellowColor())
        self._show_bars(True)
        self.timer_label.setHidden_(False)
        self.copy_btn.setHidden_(True)
        self.pause_btn.setHidden_(False)
        self._set_button_symbol(self.pause_btn, "play.fill", "Resume")
        self._stop_pulse()
        self._stop_wave()
        self._fade_in()

    def _show_transcribing(self):
        if self._rec_started is not None:
            if self._paused_at is not None:
                self._rec_started += time.time() - self._paused_at
                self._paused_at = None
            self._set_timer_text(time.time() - self._rec_started)  # freeze
            self._rec_started = None
        self._mode = "transcribing"
        self.label.setStringValue_("Transcribing…")
        self._set_dot_color(self.dot, NSColor.systemOrangeColor())
        self._show_bars(True)
        self.timer_label.setHidden_(False)
        self.pause_btn.setHidden_(True)
        self.copy_btn.setHidden_(True)
        self._start_pulse(duration=1.1)
        self._start_wave()
        self._fade_in()

    def _show_copy(self, text: str, reason: str = ""):
        self._mode = "copy"
        self._rec_started = None
        self._paused_at = None
        self._pending_text = text
        if self._tick_timer is not None:
            self._tick_timer.invalidate()
            self._tick_timer = None
        self.label.setStringValue_("Press ⌘V")
        self._set_dot_color(self.dot, NSColor.systemBlueColor())
        self._show_bars(False)
        self.timer_label.setHidden_(True)
        self.pause_btn.setHidden_(True)
        self.copy_btn.setHidden_(False)
        self._stop_pulse()
        self._stop_wave()
        self._fade_in()
        log.info(f"(no paste target{': ' + reason if reason else ''} — "
                 f"text left on clipboard)")
        self._copy_gen += 1
        gen = self._copy_gen

        def _expire(_timer):
            if self._copy_gen == gen and self._mode == "copy":
                self._hide()

        t = NSTimer.timerWithTimeInterval_repeats_block_(
            COPY_PILL_SECONDS, False, _expire)
        NSRunLoop.mainRunLoop().addTimer_forMode_(t, NSRunLoopCommonModes)

    def _hide(self):
        self._mode = "idle"
        self._rec_started = None
        self._paused_at = None
        self._pending_text = None
        self._copy_gen += 1
        if self._tick_timer is not None:
            self._tick_timer.invalidate()
            self._tick_timer = None
        self._vis_gen += 1
        gen = self._vis_gen
        NSAnimationContext.beginGrouping()
        NSAnimationContext.currentContext().setDuration_(0.2)
        self.window.animator().setAlphaValue_(0.0)
        NSAnimationContext.endGrouping()

        def _order_out(_timer):
            if self._vis_gen == gen:
                self._stop_pulse()
                self._stop_wave()
                self.window.orderOut_(None)

        t = NSTimer.timerWithTimeInterval_repeats_block_(0.25, False, _order_out)
        NSRunLoop.mainRunLoop().addTimer_forMode_(t, NSRunLoopCommonModes)

    def _fade_in(self):
        self._vis_gen += 1
        if not self.window.isVisible():
            self._position()
            self.window.setAlphaValue_(0.0)
        self.window.orderFrontRegardless()
        self.window.invalidateShadow()
        NSAnimationContext.beginGrouping()
        NSAnimationContext.currentContext().setDuration_(0.16)
        self.window.animator().setAlphaValue_(1.0)
        NSAnimationContext.endGrouping()

    def _ensure_tick_timer(self):
        if self._tick_timer is not None:
            return
        t = NSTimer.timerWithTimeInterval_repeats_block_(self.TICK, True, self._tick)
        NSRunLoop.mainRunLoop().addTimer_forMode_(t, NSRunLoopCommonModes)
        self._tick_timer = t

    def _tick(self, _timer):
        try:
            if self._mode != "recording":
                return
            # Drain fresh levels; decay gently when the mic goes quiet so the
            # waveform relaxes instead of snapping flat.
            norm = self._last_norm * 0.6
            while self._levels:
                rms = self._levels.popleft()
                norm = max(norm, min(1.0, (max(rms, 0.0) / self.LEVEL_FULL) ** 0.5))
            self._last_norm = norm
            self._hist.append(norm)
            self._render_bars()
            if self._rec_started is not None:
                self._set_timer_text(time.time() - self._rec_started)
        except Exception:
            log.exception("overlay tick failed")

    def _render_bars(self):
        CATransaction.begin()
        CATransaction.setAnimationDuration_(self.TICK * 1.6)
        for bar, norm in zip(self.bars, self._hist):
            h = self.BAR_MIN_H + norm * (self.BAR_MAX_H - self.BAR_MIN_H)
            frame = bar.frame()
            bar.setFrame_(NSMakeRect(
                frame.origin.x, (self.HEIGHT - h) / 2, self.BAR_W, h))
        CATransaction.commit()

    def _set_timer_text(self, elapsed: float):
        secs = max(0, int(elapsed))
        self.timer_label.setStringValue_(f"{secs // 60}:{secs % 60:02d}")

    def _start_pulse(self, duration=0.7):
        anim = CABasicAnimation.animationWithKeyPath_("opacity")
        anim.setFromValue_(1.0)
        anim.setToValue_(0.35)
        anim.setDuration_(duration)
        anim.setAutoreverses_(True)
        anim.setRepeatCount_(1e9)
        anim.setTimingFunction_(
            CAMediaTimingFunction.functionWithName_(kCAMediaTimingFunctionEaseInEaseOut)
        )
        self.dot.removeAnimationForKey_("pulse")
        self.dot.addAnimation_forKey_(anim, "pulse")

    def _stop_pulse(self):
        self.dot.removeAnimationForKey_("pulse")
        self.dot.setOpacity_(1.0)

    def _start_wave(self):
        """Phase-shifted breathing bars while the model chews on the audio."""
        CATransaction.begin()
        CATransaction.setAnimationDuration_(0.15)
        for bar in self.bars:
            frame = bar.frame()
            h = 13.0
            bar.setFrame_(NSMakeRect(
                frame.origin.x, (self.HEIGHT - h) / 2, self.BAR_W, h))
        CATransaction.commit()
        for i, bar in enumerate(self.bars):
            anim = CABasicAnimation.animationWithKeyPath_("transform.scale.y")
            anim.setFromValue_(1.0)
            anim.setToValue_(0.25)
            anim.setDuration_(0.5)
            anim.setAutoreverses_(True)
            anim.setRepeatCount_(1e9)
            anim.setTimeOffset_(i * 0.07)
            anim.setTimingFunction_(
                CAMediaTimingFunction.functionWithName_(kCAMediaTimingFunctionEaseInEaseOut)
            )
            bar.removeAnimationForKey_("wave")
            bar.addAnimation_forKey_(anim, "wave")

    def _stop_wave(self):
        for bar in self.bars:
            bar.removeAnimationForKey_("wave")


class StatusMenu(NSObject):
    """Menu-bar 🎙 item: daily speech stats, dashboard, manual restart.
    Lives inside this process — no extra app, no extra memory."""

    def init(self):
        self = objc.super(StatusMenu, self).init()
        if self is None:
            return None
        item = NSStatusBar.systemStatusBar().statusItemWithLength_(
            NSVariableStatusItemLength)
        img = NSImage.imageWithSystemSymbolName_accessibilityDescription_(
            "mic", "Parakeet dictation")
        if img is not None:
            img.setTemplate_(True)
            item.button().setImage_(img)
        else:
            item.button().setTitle_("🎙")
        menu = NSMenu.alloc().init()
        menu.setAutoenablesItems_(False)
        menu.setDelegate_(self)
        item.setMenu_(menu)
        self.status_item = item
        return self

    def menuWillOpen_(self, menu):
        menu.removeAllItems()
        try:
            lines = stats.menu_lines()
        except Exception:
            log.exception("stats read failed")
            lines = ["stats unavailable (see daemon.log)"]
        for line in lines:
            mi = NSMenuItem.alloc().initWithTitle_action_keyEquivalent_(line, None, "")
            mi.setEnabled_(False)
            menu.addItem_(mi)
        menu.addItem_(NSMenuItem.separatorItem())
        for title, sel in (("Open Dashboard", "openDashboard:"),
                           ("Restart Engine", "restartEngine:")):
            mi = NSMenuItem.alloc().initWithTitle_action_keyEquivalent_(title, sel, "")
            mi.setTarget_(self)
            mi.setEnabled_(True)
            menu.addItem_(mi)

    def openDashboard_(self, sender):
        def _gen():
            try:
                stats.open_dashboard()
            except Exception:
                log.exception("dashboard generation failed")
        threading.Thread(target=_gen, daemon=True).start()

    def restartEngine_(self, sender):
        hard_exit("manual restart from menu")


class Dictator:
    def __init__(self, on_state=lambda _s: None, on_level=lambda _l: None,
                 on_copy=lambda _t, _r: None):
        self.on_state = on_state
        self.on_level = on_level
        self.on_copy = on_copy
        self._copy_shown = False   # copy pill is up; don't hide it with "idle"
        self.lock = threading.Lock()
        self.state = "IDLE"  # IDLE | SINGLE | CONTINUOUS
        self.last_tap_time = 0.0
        self.record_start = 0.0
        self.last_voice = 0.0
        self.last_cb = 0.0          # watchdog: last audio callback heard
        self.last_recycle = 0.0     # watchdog: last stream recycle attempt
        self.last_activity = time.time()  # last tap or dictation end; idle checks
        self.job_started = None     # watchdog: transcription in flight since
        self.capturing = False      # callback keeps audio only while True
        self.paused = False         # pause button: keep the session, drop audio
        self.stream_gen = 0         # gates zombie callbacks from abandoned streams
        self.wedged_streams = 0     # abandoned streams; watchdog clears when idle
        self.chunks: list[np.ndarray] = []
        self.stream: sd.InputStream | None = None
        self.model = None
        self._cb_seen = False
        self._cb_err = False

        # MLX GPU streams are thread-local; load the model and run all
        # transcription on the same dedicated worker thread.
        self.work_q: queue.Queue = queue.Queue()
        self._ready = threading.Event()
        threading.Thread(target=self._worker_loop, daemon=True).start()
        # A load that neither finishes nor raises (hung download, wedged GPU
        # init) would otherwise park us here forever with launchd fooled by a
        # "healthy" process.
        if not self._ready.wait(MODEL_LOAD_TIMEOUT):
            hard_exit(f"model load hung > {MODEL_LOAD_TIMEOUT}s")
        try:
            self._open_stream()
        except Exception:
            log.exception("initial stream open failed; will reopen on first tap")

    def _worker_loop(self):
        try:
            mx.set_default_device(mx.gpu)
            log.info(f"Loading {MODEL_ID} (first run downloads ~600MB)...")
            try:
                self.model = from_pretrained(MODEL_ID)
            except Exception:
                # Cache miss (fresh install or new PARAKEET_MODEL): lift
                # offline mode and download for real.
                log.warning("offline model load failed; retrying with network")
                import huggingface_hub.constants as hf_const
                os.environ.pop("HF_HUB_OFFLINE", None)
                hf_const.HF_HUB_OFFLINE = False
                self.model = from_pretrained(MODEL_ID)
        except Exception:
            # Exit rather than strand __init__ on _ready with launchd seeing
            # a "healthy" process; KeepAlive restarts us.
            log.exception("model load failed; exiting for launchd restart")
            os._exit(1)
        try:
            stats_conn = stats.connect()  # sqlite conns are thread-bound
        except Exception:
            log.exception("stats.db unavailable; continuing without stats")
            stats_conn = None
        log.info("Ready. Tap right ⌘ to dictate; hold 3s for kill switch.")
        self._ready.set()
        while True:
            chunks, mode, started = self.work_q.get()
            self.job_started = time.time()
            self._copy_shown = False
            try:
                self._transcribe_and_type(chunks, mode, started, stats_conn)
            except Exception:
                log.exception("transcribe failed")
            finally:
                self.job_started = None
                mx.clear_cache()
                if not self._copy_shown:
                    self.on_state("idle")

    def _audio_cb(self, sgen, indata, frames, time_info, status):
        # A raised exception here makes PortAudio abort the whole stream, so
        # nothing is allowed to escape.
        try:
            if sgen != self.stream_gen:
                return  # zombie callback from an abandoned stream
            self.last_cb = time.time()
            if not self._cb_seen:
                self._cb_seen = True
                log.info(f"  ↳ audio callback firing ({frames} frames @ {SAMPLE_RATE}Hz)")
            if not self.capturing:
                return
            if self.paused:
                return   # pause button held: session alive, audio discarded
            if status:
                log.warning(f"audio status: {status}")
            chunk = indata[:, 0].copy()
            self.chunks.append(chunk)
            rms = float(np.sqrt(np.mean(chunk * chunk)))
            if rms > SILENCE_RMS:
                self.last_voice = time.time()
            self.on_level(rms)
        except Exception:
            if not self._cb_err:
                self._cb_err = True
                log.exception("audio callback failed")

    def _open_stream(self):
        """Open the long-lived input stream (at startup, on the first tap
        after an idle release, or on the recycle path)."""
        device = _pick_input_device()
        self.stream_gen += 1
        sgen = self.stream_gen
        self._cb_seen = False
        self._cb_err = False
        self.last_cb = time.time()
        try:
            stream = sd.InputStream(
                samplerate=SAMPLE_RATE, channels=1, dtype="float32",
                device=device,
                callback=lambda *a: self._audio_cb(sgen, *a),
            )
            stream.start()
        except Exception:
            log.exception(f"failed to start input stream (device={device})")
            self.stream = None
            raise
        self.stream = stream
        log.info(f"  ↳ input stream opened (device={device})")

    def _close_stream(self):
        """Tear down the stream on a throwaway thread. PortAudio teardown can
        deadlock against the CoreAudio HAL (that is how the daemon originally
        got stuck in Listening); if it wedges we abandon it and the watchdog
        respawns us at the next idle moment to clear the leak. The generation
        bump means a zombie stream's callbacks are discarded."""
        old, self.stream = self.stream, None
        self.stream_gen += 1
        if old is None:
            return
        done = threading.Event()

        def _teardown():
            # abort() over stop(): no buffer-drain wait (the callback already
            # delivered the audio), which is the wait that deadlocks.
            try:
                old.abort()
            except Exception:
                log.exception("stream.abort failed")
            try:
                old.close()
            except Exception:
                log.exception("stream.close failed")
            done.set()

        def _watch():
            if not done.wait(STOP_DEADLINE):
                self.wedged_streams += 1
                log.error(
                    f"stream teardown hung > {STOP_DEADLINE}s; abandoned it "
                    f"({self.wedged_streams} wedged — will respawn when idle)")

        threading.Thread(target=_teardown, daemon=True).start()
        threading.Thread(target=_watch, daemon=True).start()

    def _recycle_stream(self):
        self._close_stream()
        self._open_stream()

    def ensure_stream_alive(self):
        """Idle-time recovery: if callbacks stopped (device vanished, HAL
        glitch, wake from sleep), recycle the stream now so the next tap never
        starts dead. Called from the watchdog; skips if a recording began or
        the stream was already released on purpose."""
        with self.lock:
            if self.state != "IDLE" or self.stream is None:
                return
            self.last_recycle = time.time()
            log.warning("stream silent — recycling it")
            try:
                self._recycle_stream()
            except Exception:
                log.exception("stream recycle failed; will retry")

    def close_idle_stream(self):
        """Release the mic between dictation bursts so the macOS orange
        privacy indicator turns off while idle. Reopened on the next tap."""
        with self.lock:
            if self.state != "IDLE" or self.stream is None:
                return
            log.info("(idle — releasing mic)")
            self._close_stream()

    def _start_capture(self):
        now = time.time()
        if self.stream is None:
            self._open_stream()   # released while idle; reopen (~50ms)
        elif now - self.last_cb > AUDIO_STALL_TIMEOUT:
            # Stream died and idle recovery hasn't caught it yet; revive it
            # inline (raises → the tap aborts cleanly, same as a failed open).
            log.warning("stream dead at tap; recycling before capture")
            self.last_recycle = now
            self._recycle_stream()
        self.chunks = []
        self.record_start = now
        self.last_voice = now
        self.paused = False
        self.capturing = True

    def _transcribe_and_type(self, chunks: list[np.ndarray], mode: str,
                             started: float, stats_conn):
        if not chunks:
            return
        audio = np.concatenate(chunks)
        if len(audio) < SAMPLE_RATE * MIN_RECORD_DURATION:
            log.info("(too short, ignored)")
            return
        # Audio goes to disk BEFORE transcribing, and stays there (pruned
        # after RECORDINGS_KEEP_DAYS): a failed or wedged transcription can
        # no longer lose a long clip.
        saved = True
        try:
            os.makedirs(RECORDINGS_DIR, exist_ok=True)
            base = time.strftime("%Y-%m-%d_%H-%M-%S", time.localtime(started))
            path = os.path.join(RECORDINGS_DIR, base + ".wav")
            n = 2
            while os.path.exists(path):
                path = os.path.join(RECORDINGS_DIR, f"{base}-{n}.wav")
                n += 1
            sf.write(path, audio, SAMPLE_RATE, subtype="PCM_16")
        except Exception:
            log.exception("could not save recording; falling back to temp file")
            saved = False
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
                path = f.name
            sf.write(path, audio, SAMPLE_RATE)
        try:
            t0 = time.time()
            result = self.model.transcribe(path)
            text = (getattr(result, "text", "") or "").strip()
            if "<unk>" in text:
                # bf16 encoder blowup → decoder spams <unk>; transient, so a
                # rerun on the same wav recovers (fp32 would fix it for +1.3GB
                # resident — not worth it at ~1/200 frequency).
                log.warning("(<unk> spam detected — retrying transcription)")
                result = self.model.transcribe(path)
                text = (getattr(result, "text", "") or "").strip()
                if "<unk>" in text:
                    log.warning("(retry still contained <unk>; stripping)")
                    text = text.replace("<unk>", "").strip()
            dt = time.time() - t0
            audio_secs = len(audio) / SAMPLE_RATE
            log.info(f"({dt:.1f}s, {audio_secs:.1f}s audio) → {text!r}")
            if text:
                verdict, reason = focused_text_target()
                log.info(f"  ↳ paste target: {verdict} ({reason})")
                if verdict == "none":
                    # Nothing would have received the ⌘V — park the text on the
                    # clipboard and show the copy pill instead of dropping it.
                    copy_to_clipboard(text)
                    self._copy_shown = True
                    self.on_copy(text, reason)
                elif not inject_text(text + " ",
                                     restore_clipboard=(verdict == "text")):
                    self._copy_shown = True
                    self.on_copy(text, f"paste failed ({reason})")
                if stats_conn is not None:
                    try:
                        stats.record(stats_conn, audio_secs, dt, mode, text)
                    except Exception:
                        log.exception("stats record failed")
        except Exception:
            if saved:
                log.error(f"transcription failed; audio kept at {path}")
            raise
        finally:
            if not saved:
                try:
                    os.unlink(path)
                except OSError:
                    pass

    def _silence_watchdog(self):
        while True:
            time.sleep(0.1)
            with self.lock:
                if self.state != "SINGLE":
                    return
                now = time.time()
                if self.paused:
                    # Paused time counts toward neither the silence timeout
                    # nor the max-duration cap.
                    self.record_start += 0.1
                    self.last_voice = now
                    continue
                elapsed = now - self.record_start
                quiet_for = now - self.last_voice
                if elapsed > MAX_RECORD_DURATION:
                    log.info("(max duration → stopping)")
                    self._stop_locked()
                    return
                if elapsed > MIN_RECORD_DURATION and quiet_for > SILENCE_DURATION:
                    log.info("(silence → stopping)")
                    self._stop_locked()
                    return

    def _stop_locked(self):
        mode = "continuous" if self.state == "CONTINUOUS" else "single"
        self.state = "IDLE"
        self.capturing = False   # stream stays open; callbacks just discard
        self.paused = False
        self.last_activity = time.time()
        chunks = self.chunks
        self.chunks = []
        self.on_state("transcribing")
        self.work_q.put((chunks, mode, self.record_start))

    def toggle_pause(self):
        """Overlay pause/resume button. No-op unless a recording is running."""
        with self.lock:
            if self.state == "IDLE":
                return
            self.paused = not self.paused
            if self.paused:
                log.info("‖ paused")
                self.on_state("paused")
            else:
                log.info("● resumed")
                self.last_voice = time.time()
                self.on_state(
                    "continuous" if self.state == "CONTINUOUS" else "recording")

    def force_stop(self, reason: str):
        """Recovery stop from the watchdog; hard-exits if the stop hangs."""
        log.warning(f"forced stop: {reason}")

        def _stop():
            with self.lock:
                if self.state != "IDLE":
                    self._stop_locked()

        run_with_deadline(_stop, STOP_DEADLINE, "forced stop")

    def on_tap(self):
        now = time.time()
        with self.lock:
            self.last_activity = now
            if self.state == "IDLE":
                log.info("● recording (tap to stop, or wait for silence)")
                self.state = "SINGLE"
                self.last_tap_time = now
                try:
                    self._start_capture()
                except Exception:
                    self.state = "IDLE"
                    self.on_state("idle")
                    return
                self.on_state("recording")
                threading.Thread(target=self._silence_watchdog, daemon=True).start()
            elif self.state == "SINGLE":
                if now - self.last_tap_time < DOUBLE_TAP_WINDOW:
                    log.info("●● continuous (tap to stop)")
                    self.state = "CONTINUOUS"
                    self.on_state("continuous")
                else:
                    log.info("○ stopping")
                    self._stop_locked()
                self.last_tap_time = now
            elif self.state == "CONTINUOUS":
                log.info("○ stopping")
                self._stop_locked()
                self.last_tap_time = now


class TapDispatcher:
    """Runs taps on its own thread so the pynput listener thread never blocks
    (a wedged tap used to freeze ALL hotkeys, including the kill switch)."""

    def __init__(self, dictator: Dictator):
        self.dictator = dictator
        self.q: queue.Queue = queue.Queue()
        self.busy_since = None  # watchdog: tap handler running since
        threading.Thread(target=self._loop, daemon=True).start()

    def tap(self):
        self.q.put(time.time())

    def _loop(self):
        while True:
            queued_at = self.q.get()
            if time.time() - queued_at > 2.0:
                log.warning("(stale tap dropped)")
                continue
            self.busy_since = time.time()
            try:
                self.dictator.on_tap()
            except Exception:
                log.exception("tap handler failed; resetting")
                try:
                    with self.dictator.lock:
                        self.dictator.state = "IDLE"
                        self.dictator.capturing = False
                    self.dictator.on_state("idle")
                except Exception:
                    log.exception("reset failed")
            finally:
                self.busy_since = None


def watchdog(listener, dispatcher: TapDispatcher, dictator: Dictator, overlay: Overlay):
    """Independent health check; on any wedge, exit and let launchd respawn."""
    while True:
        time.sleep(1.0)
        now = time.time()
        if not listener.running:
            hard_exit("keyboard listener died")
        if now - overlay.heartbeat > MAIN_LOOP_STALL:
            hard_exit(f"AppKit main loop silent > {MAIN_LOOP_STALL}s")
        busy = dispatcher.busy_since
        if busy and now - busy > TAP_STUCK_TIMEOUT:
            hard_exit(f"tap handler stuck > {TAP_STUCK_TIMEOUT}s")
        job = dictator.job_started
        if job and now - job > TRANSCRIBE_TIMEOUT:
            hard_exit(f"transcription stuck > {TRANSCRIBE_TIMEOUT}s")
        state = dictator.state
        if state in ("SINGLE", "CONTINUOUS"):
            if now - dictator.last_cb > AUDIO_STALL_TIMEOUT:
                dictator.force_stop(
                    f"no audio callbacks for {AUDIO_STALL_TIMEOUT}s (device gone?)")
            elif state == "CONTINUOUS" and now - dictator.record_start > MAX_CONTINUOUS_DURATION:
                dictator.force_stop(
                    f"continuous mode hit {MAX_CONTINUOUS_DURATION / 60:.0f} min cap")
        elif job is None and not busy:
            if (dictator.wedged_streams
                    and now - dictator.last_activity > IDLE_RESTART_AFTER):
                # An abandoned stream leaks a thread and can pin the mic
                # indicator; respawn now, while it costs nothing (model reload
                # is ~2s warm).
                hard_exit(f"clearing {dictator.wedged_streams} wedged audio stream(s) while idle")
            if dictator.stream is not None:
                if (now - dictator.last_cb > AUDIO_STALL_TIMEOUT
                        and now - dictator.last_recycle > STREAM_RECYCLE_BACKOFF):
                    # Stream went silent while idle (sleep/wake, device
                    # glitch); heal it now so the next tap never starts dead.
                    # The deadline covers a PortAudio open that hangs.
                    run_with_deadline(
                        dictator.ensure_stream_alive, TAP_STUCK_TIMEOUT, "idle stream recycle")
                elif now - dictator.last_activity > STREAM_IDLE_CLOSE:
                    # Long idle: release the mic so the orange privacy
                    # indicator turns off. A wedged teardown here is invisible
                    # (the respawn above clears it while still idle).
                    run_with_deadline(
                        dictator.close_idle_stream, TAP_STUCK_TIMEOUT, "idle stream close")


# Roles that are unambiguously an editable text destination.
AX_TEXT_ROLES = {"AXTextField", "AXTextArea", "AXComboBox", "AXSearchField"}
# Roles that tell us nothing either way (web views, Electron, inaccessible
# apps). We still paste into these — only a definite "no text field here"
# diverts to the clipboard pill.
AX_VAGUE_ROLES = {"AXWebArea", "AXGroup", "AXScrollArea", "AXUnknown", "", None}
AX_ERR_CANNOT_COMPLETE = -25204


def focused_text_target():
    """Where would a ⌘V land right now? Returns (verdict, reason) with verdict
    one of "text" (a real editable field has focus), "none" (something has
    focus and it definitely is not editable, or nothing has focus at all), or
    "unknown" (the app doesn't expose enough over the accessibility API).
    Only "none" diverts the transcription to the clipboard pill, so an app we
    can't inspect behaves exactly as it did before."""
    try:
        sw = AX.AXUIElementCreateSystemWide()
        err, el = AX.AXUIElementCopyAttributeValue(
            sw, AX.kAXFocusedUIElementAttribute, None)
        if err == AX_ERR_CANNOT_COMPLETE:
            return "unknown", f"ax cannot complete ({err})"
        if err != 0 or el is None:
            return "none", f"no focused element (ax {err})"
        _, role = AX.AXUIElementCopyAttributeValue(el, AX.kAXRoleAttribute, None)
        if role in AX_TEXT_ROLES:
            return "text", role
        serr, settable = AX.AXUIElementIsAttributeSettable(
            el, AX.kAXValueAttribute, None)
        if serr == 0 and settable:
            return "text", f"{role} (settable value)"
        if role in AX_VAGUE_ROLES:
            return "unknown", str(role)
        return "none", str(role)
    except Exception:
        log.exception("focus detection failed; assuming unknown")
        return "unknown", "exception"


def copy_to_clipboard(text: str) -> bool:
    payload = text.encode("utf-8")
    for attempt in (1, 2):
        try:
            subprocess.run(["pbcopy"], input=payload, timeout=1, check=True)
            return True
        except Exception:
            if attempt == 2:
                log.exception("pbcopy failed twice")
                return False
            time.sleep(0.1)
    return False


def inject_text(text: str, restore_clipboard: bool = True) -> bool:
    """Paste text into focused app via clipboard + ⌘V. Returns True if the
    paste keystroke went out. On any failure the dictated text is left ON the
    clipboard (and the old clipboard is not restored) so it stays recoverable
    with a manual ⌘V. `restore_clipboard=False` also leaves it there on
    success — used when we are not fully sure the paste landed anywhere."""
    old = None
    if restore_clipboard:
        try:
            old = subprocess.run(["pbpaste"], capture_output=True, timeout=1).stdout
        except Exception:
            old = None
    if not copy_to_clipboard(text):
        log.error("dictated text lost: could not reach the clipboard")
        return False
    try:
        subprocess.run(
            ["osascript", "-e",
             'tell application "System Events" to keystroke "v" using command down'],
            timeout=2, check=True,
        )
    except Exception:
        log.exception("paste keystroke failed; text left on clipboard — press ⌘V")
        return False

    def restore():
        time.sleep(0.6)
        if old is None:
            return
        try:
            subprocess.run(["pbcopy"], input=old, timeout=1)
        except Exception:
            pass
    threading.Thread(target=restore, daemon=True).start()
    return True


def main():
    trim_log()

    # Set up AppKit app first so the overlay window can be created.
    app = NSApplication.sharedApplication()
    app.setActivationPolicy_(NSApplicationActivationPolicyAccessory)

    overlay = Overlay(on_pause_toggle=lambda: _dictator and _dictator.toggle_pause())

    # UI preview: cycle overlay states with synthetic mic levels. No model,
    # no mic, no hotkeys, no instance lock — safe next to the real daemon.
    if os.environ.get("PARAKEET_UI_PREVIEW"):
        import math

        def _drive():
            while True:
                overlay.update("recording")
                for t in range(70):
                    overlay.push_level(abs(math.sin(t / 3.1)) * 0.07 + 0.004)
                    time.sleep(0.05)
                overlay.update("continuous")
                for t in range(50):
                    overlay.push_level(abs(math.sin(t / 2.3)) * 0.09 + 0.004)
                    time.sleep(0.05)
                overlay.update("paused")
                time.sleep(3.0)
                overlay.update("recording")
                for t in range(30):
                    overlay.push_level(abs(math.sin(t / 2.0)) * 0.08 + 0.004)
                    time.sleep(0.05)
                overlay.update("transcribing")
                time.sleep(3.0)
                overlay.show_copy("preview text with nowhere to go", "preview")
                time.sleep(6.0)
                overlay.update("idle")
                time.sleep(1.5)

        threading.Thread(target=_drive, daemon=True).start()
        log.info("UI preview mode: cycling overlay states (ctrl-C to quit)")
        AppHelper.runEventLoop()
        return

    acquire_single_instance_lock()
    prune_recordings()

    def _prune_loop():
        # Startup-only pruning isn't enough now that the daemon can run for
        # weeks without a respawn; sweep every 6h so recordings/ stays bounded.
        while True:
            time.sleep(6 * 3600)
            prune_recordings()

    threading.Thread(target=_prune_loop, daemon=True).start()

    global _dictator
    dictator = _dictator = Dictator(
        on_state=overlay.update, on_level=overlay.push_level,
        on_copy=overlay.show_copy)
    dispatcher = TapDispatcher(dictator)
    status_menu = StatusMenu.alloc().init()  # noqa: F841 (kept alive by ref)

    state = {"down_at": None, "other_key": False, "restart_timer": None}

    def _hard_restart():
        hard_exit(f"kill switch: right-⌘ held {HOLD_RESTART_DURATION:.0f}s")

    def _cancel_restart_timer():
        t = state["restart_timer"]
        if t is not None:
            t.cancel()
            state["restart_timer"] = None

    # The listener callbacks must stay trivial and exception-free: pynput
    # kills the listener if a callback raises, and any blocking call here
    # would freeze every hotkey (that is exactly how the old version wedged).
    def on_press(key):
        try:
            if key == keyboard.Key.cmd_r:
                if state["down_at"] is None:
                    state["down_at"] = time.time()
                    state["other_key"] = False
                    timer = threading.Timer(HOLD_RESTART_DURATION, _hard_restart)
                    timer.daemon = True
                    timer.start()
                    state["restart_timer"] = timer
            elif state["down_at"] is not None:
                state["other_key"] = True
                _cancel_restart_timer()
        except Exception:
            log.exception("on_press failed")

    def on_release(key):
        try:
            if key == keyboard.Key.cmd_r:
                t = state["down_at"]
                other = state["other_key"]
                state["down_at"] = None
                state["other_key"] = False
                _cancel_restart_timer()
                if t is None or other:
                    return
                if (time.time() - t) <= TAP_MAX_HOLD:
                    dispatcher.tap()
        except Exception:
            log.exception("on_release failed")

    listener = keyboard.Listener(on_press=on_press, on_release=on_release)
    listener.start()

    threading.Thread(
        target=watchdog, args=(listener, dispatcher, dictator, overlay), daemon=True
    ).start()

    # AppKit event loop on main thread (required for any UI updates).
    AppHelper.runEventLoop()


if __name__ == "__main__":
    main()
