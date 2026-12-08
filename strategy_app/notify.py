"""Sounds and desktop notifications for trade events, played by the app's server on this computer (Windows), so they
work even when the browser page is closed.

Each kind of event has its own sound: one short high beep when an order is sent, two rising beeps when it fills, and
two low tones for an error. Notifications use Windows' own notification area. Both run on a background thread, one
event at a time, so trading never waits for them. On other systems nothing is played; the page still shows pop-ups.
"""
from __future__ import annotations

import os
import queue
import subprocess
import sys
import threading

SOUNDS = {"attempted": [(880, 140)], "filled": [(660, 120), (990, 200)], "error": [(330, 300), (220, 450)]}
ICON = {"attempted": "📤", "filled": "✅", "error": "⚠️"}
WINDOWS = sys.platform == "win32"
_TOAST = r"""
$ErrorActionPreference = 'Stop'
[void][Windows.UI.Notifications.ToastNotificationManager, Windows.UI.Notifications, ContentType = WindowsRuntime]
$x = [Windows.UI.Notifications.ToastNotificationManager]::GetTemplateContent([Windows.UI.Notifications.ToastTemplateType]::ToastText02)
$t = $x.GetElementsByTagName('text')
[void]$t.Item(0).AppendChild($x.CreateTextNode($env:SL_TITLE))
[void]$t.Item(1).AppendChild($x.CreateTextNode($env:SL_TEXT))
$n = [Windows.UI.Notifications.ToastNotification]::new($x)
[Windows.UI.Notifications.ToastNotificationManager]::CreateToastNotifier('{1AC14E77-02E7-4E5D-B744-2EB1AE5198B7}\WindowsPowerShell\v1.0\powershell.exe').Show($n)
"""
_queue: queue.Queue = queue.Queue()
_worker: threading.Thread | None = None
_lock = threading.Lock()
last_error = ""


def notify(kind: str, title: str, text: str, sound: bool = True, desktop: bool = True) -> None:
    """Queue a sound and/or a desktop notification. Returns at once."""
    global _worker
    if not WINDOWS or not (sound or desktop):
        return
    _queue.put((kind, title, text, sound, desktop))
    with _lock:
        if _worker is None or not _worker.is_alive():
            _worker = threading.Thread(target=_run, daemon=True, name="trade-notifications")
            _worker.start()


def take(q: queue.Queue) -> tuple:
    """The next alert. A burst (3 or more waiting) becomes one alert, with the error sound if any was an error."""
    kind, title, text, sound, desktop = q.get()
    pending = q.qsize()
    if pending >= 3:                                      # say so once instead of beeping on and on
        more = [q.get() for _ in range(pending)]
        text = f"{text} (and {len(more)} more trade events: see the Live paper tab)"
        kind = "error" if any(m[0] == "error" for m in more) else kind
        sound, desktop = sound or any(m[3] for m in more), desktop or any(m[4] for m in more)
    return kind, title, text, sound, desktop


def _run():
    while True:
        kind, title, text, sound, desktop = take(_queue)
        if sound:
            play(kind)
        if desktop:
            popup(title, text)


def play(kind: str) -> None:
    global last_error
    try:
        import winsound
        for freq, ms in SOUNDS.get(kind, SOUNDS["attempted"]):
            winsound.Beep(freq, ms)
    except Exception as e:                                # no sound device: never break trading
        last_error = f"sound: {e}"


def popup(title: str, text: str) -> None:
    global last_error
    try:
        subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-Command", _TOAST],
                       env={**os.environ, "SL_TITLE": title[:120], "SL_TEXT": text[:500]}, timeout=30,
                       capture_output=True, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except Exception as e:
        last_error = f"desktop notification: {e}"
