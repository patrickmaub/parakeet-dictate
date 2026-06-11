#!/usr/bin/env python3
"""Parakeet dictation daemon for macOS.

Hotkeys (right ⌘ only — left ⌘ is untouched):
  - Single tap right ⌘  → record; auto-stops on 1.5s silence (or tap again).
  - Double tap right ⌘  → continuous mode; tap once to stop.
  - Hold right ⌘ 3s     → kill switch: hard-exit, launchd respawns us.

Transcribed text is pasted into the focused app via clipboard + ⌘V, and
recorded in stats.db (see stats.py / the 🎙 menu-bar item).

Reliability design: the pynput listener thread does almost nothing — taps are
handed to a dispatcher thread, the kill switch fires os._exit() from its own
timer thread, and an independent watchdog exits for launchd respawn whenever
any part (listener, tap handling, audio stream, transcription) wedges.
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

import stats

# AppKit overlay imports
import objc
from AppKit import (
    NSApplication, NSApplicationActivationPolicyAccessory,
    NSWindow, NSBackingStoreBuffered, NSScreen, NSColor,
    NSTextField, NSFont,
    NSVisualEffectView,
    NSStatusBar, NSMenu, NSMenuItem, NSImage, NSVariableStatusItemLength,
)
from Foundation import NSMakeRect, NSObject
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
MAX_CONTINUOUS_DURATION = 20 * 60   # continuous mode hard cap → auto-stop
TRANSCRIBE_TIMEOUT = 120            # transcription wedged → respawn
TAP_STUCK_TIMEOUT = 8               # a tap handler wedged → respawn
AUDIO_STALL_TIMEOUT = 10            # recording but callbacks stopped → recover
STOP_DEADLINE = 5                   # stream teardown hung this long → abandon it
IDLE_RESTART_AFTER = 30             # wedged streams pending → respawn once idle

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


def hard_exit(reason: str):
    """Last-resort recovery: log and die; launchd (KeepAlive) respawns us."""
    log.error(f"hard exit → launchd respawn: {reason}")
    os._exit(1)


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
    def __init__(self, on_state=lambda _s: None):
        self.on_state = on_state
        self.lock = threading.Lock()
        self.state = "IDLE"  # IDLE | SINGLE | CONTINUOUS
        self.last_tap_time = 0.0
        self.record_start = 0.0
        self.last_voice = 0.0
        self.last_cb = 0.0          # watchdog: last audio callback heard
        self.job_started = None     # watchdog: transcription in flight since
        self.gen = 0                # recording generation; gates zombie callbacks
        self.wedged_streams = 0     # abandoned streams; watchdog clears when idle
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
        stats_conn = stats.connect()  # sqlite conns are thread-bound
        log.info("Ready. Tap right ⌘ to dictate; hold 3s for kill switch.")
        self._ready.set()
        while True:
            chunks, mode = self.work_q.get()
            self.job_started = time.time()
            try:
                self._transcribe_and_type(chunks, mode, stats_conn)
            except Exception:
                log.exception("transcribe failed")
            finally:
                self.job_started = None
                self.on_state("idle")

    def _audio_cb(self, gen, indata, frames, time_info, status):
        if gen != self.gen:
            return  # zombie callback from an abandoned stream
        if status:
            log.warning(f"audio status: {status}")
        self.last_cb = time.time()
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
        self.last_cb = now
        device = _pick_input_device()
        self.gen += 1
        gen = self.gen
        try:
            self.stream = sd.InputStream(
                samplerate=SAMPLE_RATE, channels=1, dtype="float32",
                device=device,
                callback=lambda *a: self._audio_cb(gen, *a),
            )
            self.stream.start()
            log.info(f"  ↳ input stream started (device={device})")
        except Exception:
            log.exception(f"failed to start input stream (device={device})")
            self.stream = None
            raise

    def _stop_audio(self):
        """Non-blocking. PortAudio teardown can deadlock against the CoreAudio
        HAL (that is how the daemon originally got stuck in Listening), so it
        runs on a throwaway thread; if it wedges we abandon the stream and the
        watchdog respawns us at the next idle moment to clear the leak. The
        generation bump means a zombie stream's callbacks are discarded."""
        stream, self.stream = self.stream, None
        self.gen += 1
        if stream is None:
            return
        done = threading.Event()

        def _teardown():
            # abort() over stop(): no buffer-drain wait (the callback already
            # delivered the audio), which is the wait that deadlocks.
            try:
                stream.abort()
            except Exception:
                log.exception("stream.abort failed")
            try:
                stream.close()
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

    def _transcribe_and_type(self, chunks: list[np.ndarray], mode: str, stats_conn):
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
            audio_secs = len(audio) / SAMPLE_RATE
            text = (getattr(result, "text", "") or "").strip()
            log.info(f"({dt:.1f}s, {audio_secs:.1f}s audio) → {text!r}")
            if text:
                inject_text(text + " ")
                try:
                    stats.record(stats_conn, audio_secs, dt, mode, text)
                except Exception:
                    log.exception("stats record failed")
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
        mode = "continuous" if self.state == "CONTINUOUS" else "single"
        self.state = "IDLE"
        chunks = self.chunks
        self.chunks = []
        self.on_state("transcribing")
        self.work_q.put((chunks, mode))   # queue first: audio survives a bad stop
        self._stop_audio()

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
            if self.state == "IDLE":
                log.info("● recording (tap to stop, or wait for silence)")
                self.state = "SINGLE"
                self.last_tap_time = now
                try:
                    self._start_audio()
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
                        self.dictator._stop_audio()
                    self.dictator.on_state("idle")
                except Exception:
                    log.exception("reset failed")
            finally:
                self.busy_since = None


def watchdog(listener, dispatcher: TapDispatcher, dictator: Dictator):
    """Independent health check; on any wedge, exit and let launchd respawn."""
    while True:
        time.sleep(1.0)
        now = time.time()
        if not listener.running:
            hard_exit("keyboard listener died")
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
        elif (dictator.wedged_streams and job is None and not busy
              and now - max(dictator.last_tap_time, dictator.last_cb) > IDLE_RESTART_AFTER):
            # An abandoned stream leaks a thread and can pin the mic indicator;
            # respawn now, while it costs nothing (model reload is ~2s warm).
            hard_exit(f"clearing {dictator.wedged_streams} wedged audio stream(s) while idle")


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
        target=watchdog, args=(listener, dispatcher, dictator), daemon=True
    ).start()

    # AppKit event loop on main thread (required for any UI updates).
    AppHelper.runEventLoop()


if __name__ == "__main__":
    main()
