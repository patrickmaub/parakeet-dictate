#!/usr/bin/env python3
"""Parakeet dictation daemon for macOS.

Hotkeys (right ⌘ only — left ⌘ is untouched):
  - Single tap right ⌘  → record; auto-stops on 1.5s silence (or tap again).
  - Double tap right ⌘  → continuous mode; tap once to stop.

Transcribed text is pasted into the focused app via clipboard + ⌘V.
"""
import os
import time
import threading
import tempfile
import subprocess
import logging
import queue

import numpy as np
import sounddevice as sd
import soundfile as sf
import mlx.core as mx
from pynput import keyboard
from parakeet_mlx import from_pretrained

# AppKit overlay imports
from AppKit import (
    NSApplication, NSApplicationActivationPolicyAccessory,
    NSWindow, NSBackingStoreBuffered, NSScreen, NSColor,
    NSTextField, NSFont,
    NSVisualEffectView,
)
from Foundation import NSMakeRect
from Quartz import (
    CALayer, CABasicAnimation, CAMediaTimingFunction,
    kCAMediaTimingFunctionEaseInEaseOut,
)
from PyObjCTools import AppHelper

NS_BORDERLESS = 0
NS_FLOATING_LEVEL = 3
NS_LEVEL_OVERLAY = NS_FLOATING_LEVEL + 2
NS_COLLECTION_ALL_SPACES = 1 << 0
NS_VFX_MATERIAL_POPOVER = 6
NS_VFX_BLEND_BEHIND = 0
NS_VFX_STATE_ACTIVE = 1
NS_TEXT_ALIGN_LEFT = 0
NS_FONT_WEIGHT_MEDIUM = 0.23

MODEL_ID = os.environ.get("PARAKEET_MODEL", "mlx-community/parakeet-tdt-0.6b-v2")
SAMPLE_RATE = 16000
DOUBLE_TAP_WINDOW = 0.4
TAP_MAX_HOLD = 0.5
HOLD_RESTART_DURATION = 3.0
SILENCE_RMS = float(os.environ.get("PARAKEET_SILENCE_RMS", "0.005"))
SILENCE_DURATION = 1.5
MIN_RECORD_DURATION = 0.3
MAX_RECORD_DURATION = 180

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
    datefmt="%H:%M:%S",
)
log = logging.getLogger("parakeet")


class Overlay:
    """Bottom-center floating pill that shows recording/transcribing state."""
    WIDTH = 200
    HEIGHT = 36
    BOTTOM_MARGIN = 80
    DOT_SIZE = 8
    DOT_X = 14
    LABEL_GAP = 9

    def __init__(self):
        screen = NSScreen.mainScreen().visibleFrame()
        x = screen.origin.x + (screen.size.width - self.WIDTH) / 2
        y = screen.origin.y + self.BOTTOM_MARGIN
        rect = NSMakeRect(x, y, self.WIDTH, self.HEIGHT)

        win = NSWindow.alloc().initWithContentRect_styleMask_backing_defer_(
            rect, NS_BORDERLESS, NSBackingStoreBuffered, False,
        )
        win.setLevel_(NS_LEVEL_OVERLAY)
        win.setOpaque_(False)
        win.setBackgroundColor_(NSColor.clearColor())
        win.setIgnoresMouseEvents_(True)
        win.setHasShadow_(True)
        win.setCollectionBehavior_(NS_COLLECTION_ALL_SPACES)

        blur = NSVisualEffectView.alloc().initWithFrame_(
            NSMakeRect(0, 0, self.WIDTH, self.HEIGHT)
        )
        blur.setMaterial_(NS_VFX_MATERIAL_POPOVER)
        blur.setBlendingMode_(NS_VFX_BLEND_BEHIND)
        blur.setState_(NS_VFX_STATE_ACTIVE)
        blur.setWantsLayer_(True)
        blur_layer = blur.layer()
        blur_layer.setCornerRadius_(self.HEIGHT / 2)
        blur_layer.setMasksToBounds_(True)
        blur_layer.setBorderWidth_(0.5)
        blur_layer.setBorderColor_(
            NSColor.colorWithCalibratedWhite_alpha_(1.0, 0.10).CGColor()
        )

        # Status dot (CALayer)
        dot = CALayer.layer()
        dot_y = (self.HEIGHT - self.DOT_SIZE) / 2
        dot.setFrame_(NSMakeRect(self.DOT_X, dot_y, self.DOT_SIZE, self.DOT_SIZE))
        dot.setCornerRadius_(self.DOT_SIZE / 2)
        dot.setBackgroundColor_(NSColor.systemRedColor().CGColor())
        blur_layer.addSublayer_(dot)

        # Label
        label_x = self.DOT_X + self.DOT_SIZE + self.LABEL_GAP
        label_w = self.WIDTH - label_x - 14
        label = NSTextField.alloc().initWithFrame_(
            NSMakeRect(label_x, (self.HEIGHT - 16) / 2 - 1, label_w, 16)
        )
        label.setBezeled_(False)
        label.setDrawsBackground_(False)
        label.setEditable_(False)
        label.setSelectable_(False)
        label.setAlignment_(NS_TEXT_ALIGN_LEFT)
        label.setTextColor_(
            NSColor.colorWithCalibratedWhite_alpha_(1.0, 0.92)
        )
        label.setFont_(
            NSFont.systemFontOfSize_weight_(13.0, NS_FONT_WEIGHT_MEDIUM)
        )
        blur.addSubview_(label)

        win.setContentView_(blur)

        self.window = win
        self.label = label
        self.dot = dot

    def _start_pulse(self):
        anim = CABasicAnimation.animationWithKeyPath_("opacity")
        anim.setFromValue_(1.0)
        anim.setToValue_(0.35)
        anim.setDuration_(0.7)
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

    def _show(self, message, dot_color, pulse):
        self.label.setStringValue_(message)
        self.dot.setBackgroundColor_(dot_color.CGColor())
        if pulse:
            self._start_pulse()
        else:
            self._stop_pulse()
        self.window.orderFrontRegardless()

    def _hide(self):
        self._stop_pulse()
        self.window.orderOut_(None)

    def update(self, state: str):
        """Called from any thread; marshals to main thread."""
        if state == "recording":
            AppHelper.callAfter(self._show, "Listening", NSColor.systemRedColor(), True)
        elif state == "continuous":
            AppHelper.callAfter(self._show, "Listening · continuous", NSColor.systemRedColor(), True)
        elif state == "transcribing":
            AppHelper.callAfter(self._show, "Transcribing", NSColor.systemYellowColor(), False)
        else:
            AppHelper.callAfter(self._hide)


class Dictator:
    def __init__(self, on_state=lambda _s: None):
        self.on_state = on_state
        self.lock = threading.Lock()
        self.state = "IDLE"  # IDLE | SINGLE | CONTINUOUS
        self.last_tap_time = 0.0
        self.record_start = 0.0
        self.last_voice = 0.0
        self.chunks: list[np.ndarray] = []
        self.stream: sd.InputStream | None = None
        self.model = None

        # MLX GPU streams are thread-local; load the model and run all
        # transcription on the same dedicated worker thread.
        self.work_q: queue.Queue = queue.Queue()
        self._ready = threading.Event()
        threading.Thread(target=self._worker_loop, daemon=True).start()
        self._ready.wait()

    def _worker_loop(self):
        mx.set_default_device(mx.gpu)
        log.info(f"Loading {MODEL_ID} (first run downloads ~600MB)...")
        self.model = from_pretrained(MODEL_ID)
        log.info("Ready. Tap right ⌘ to dictate.")
        self._ready.set()
        while True:
            chunks = self.work_q.get()
            if chunks is None:
                return
            try:
                self._transcribe_and_type(chunks)
            except Exception:
                log.exception("transcribe failed")
            finally:
                self.on_state("idle")

    def _audio_cb(self, indata, frames, time_info, status):
        if status:
            log.warning(f"audio status: {status}")
        if not self._cb_seen:
            self._cb_seen = True
            log.info(f"  ↳ audio callback firing ({frames} frames @ {SAMPLE_RATE}Hz)")
        chunk = indata[:, 0].copy()
        self.chunks.append(chunk)
        rms = float(np.sqrt(np.mean(chunk * chunk)))
        if rms > SILENCE_RMS:
            self.last_voice = time.time()

    def _start_audio(self):
        self.chunks = []
        self._cb_seen = False
        now = time.time()
        self.record_start = now
        self.last_voice = now
        device = _pick_input_device()
        try:
            self.stream = sd.InputStream(
                samplerate=SAMPLE_RATE, channels=1, dtype="float32",
                device=device,
                callback=self._audio_cb,
            )
            self.stream.start()
            log.info(f"  ↳ input stream started (device={device})")
        except Exception as e:
            log.exception(f"failed to start input stream (device={device})")
            self.stream = None
            raise

    def _stop_audio(self):
        if self.stream is not None:
            self.stream.stop()
            self.stream.close()
            self.stream = None

    def _transcribe_and_type(self, chunks: list[np.ndarray]):
        if not chunks:
            return
        audio = np.concatenate(chunks)
        if len(audio) < SAMPLE_RATE * MIN_RECORD_DURATION:
            log.info("(too short, ignored)")
            return
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
            path = f.name
        try:
            sf.write(path, audio, SAMPLE_RATE)
            t0 = time.time()
            result = self.model.transcribe(path)
            dt = time.time() - t0
            text = (getattr(result, "text", "") or "").strip()
            log.info(f"({dt:.1f}s, {len(audio)/SAMPLE_RATE:.1f}s audio) → {text!r}")
            if text:
                inject_text(text + " ")
        finally:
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
        self.state = "IDLE"
        self._stop_audio()
        chunks = self.chunks
        self.chunks = []
        self.on_state("transcribing")
        self.work_q.put(chunks)

    def on_tap(self):
        now = time.time()
        with self.lock:
            if self.state == "IDLE":
                log.info("● recording (tap to stop, or wait for silence)")
                self.state = "SINGLE"
                self.last_tap_time = now
                self._start_audio()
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


def inject_text(text: str):
    """Paste text into focused app via clipboard + ⌘V, then restore clipboard."""
    try:
        old = subprocess.run(["pbpaste"], capture_output=True, timeout=1).stdout
    except Exception:
        old = b""
    subprocess.run(["pbcopy"], input=text.encode("utf-8"), timeout=1)
    subprocess.run(
        ["osascript", "-e",
         'tell application "System Events" to keystroke "v" using command down'],
        timeout=2,
    )
    def restore():
        time.sleep(0.6)
        try:
            subprocess.run(["pbcopy"], input=old, timeout=1)
        except Exception:
            pass
    threading.Thread(target=restore, daemon=True).start()


def main():
    # Set up AppKit app first so the overlay window can be created.
    app = NSApplication.sharedApplication()
    app.setActivationPolicy_(NSApplicationActivationPolicyAccessory)

    overlay = Overlay()
    dictator = Dictator(on_state=overlay.update)

    state = {"down_at": None, "other_key": False, "restart_timer": None}

    def _hard_restart():
        log.warning(
            f"hold-to-restart triggered ({HOLD_RESTART_DURATION}s right-⌘ hold); "
            "exiting for launchd respawn"
        )
        os._exit(1)

    def _cancel_restart_timer():
        t = state["restart_timer"]
        if t is not None:
            t.cancel()
            state["restart_timer"] = None

    def on_press(key):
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

    def on_release(key):
        if key == keyboard.Key.cmd_r:
            t = state["down_at"]
            other = state["other_key"]
            state["down_at"] = None
            state["other_key"] = False
            _cancel_restart_timer()
            if t is None or other:
                return
            if (time.time() - t) <= TAP_MAX_HOLD:
                dictator.on_tap()

    listener = keyboard.Listener(on_press=on_press, on_release=on_release)
    listener.start()

    # AppKit event loop on main thread (required for any UI updates).
    AppHelper.runEventLoop()


if __name__ == "__main__":
    main()
