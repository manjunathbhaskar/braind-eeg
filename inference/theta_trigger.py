"""
Approach 1 — Threshold trigger (no ML).

Reads live EEG from LSL, computes rolling theta power every 250 ms,
fires a spacebar press when theta exceeds baseline by THRESHOLD for
CONFIRM_WINDOWS consecutive windows.

Run:
    python -m inference.theta_trigger --stream UnicornRecorderLSLStream
"""

import argparse
import collections
import time
import threading
import numpy as np
from scipy.signal import welch

from utils.utils import EEGListener, trigger_key


SFREQ        = 250
WIN_SAMPLES  = int(SFREQ * 0.5)    # 500 ms window
BASELINE_SEC = 30                   # seconds of rest to calibrate baseline
THETA_BAND   = (4, 8)
_trapz       = getattr(np, "trapezoid", getattr(np, "trapz"))


def theta_power(samples: np.ndarray, sfreq=SFREQ) -> float:
    """Mean theta power across all channels for one window."""
    f, pxx = welch(samples, fs=sfreq, nperseg=min(len(samples), sfreq),
                   axis=0)                   # pxx shape: (freqs, channels)
    mask = (f >= THETA_BAND[0]) & (f <= THETA_BAND[1])
    return float(np.mean(_trapz(pxx[mask], f[mask], axis=0)))


class ThetaTrigger:

    def __init__(
        self,
        stream_name: str,
        threshold: float = 0.15,
        confirm_windows: int = 2,
        cooldown_sec: float = 1.0,
        action_key: str = "space",
        record_log: str = None,
    ):
        self.threshold       = threshold
        self.confirm_windows = confirm_windows
        self.cooldown_sec    = cooldown_sec
        self.action_key      = action_key

        self._buf            = collections.deque(maxlen=WIN_SAMPLES)
        self._baseline       = None
        self._above_count    = 0
        self._last_trigger   = 0.0
        self._lock           = threading.Lock()
        self._events         = []          # (timestamp, theta, triggered)
        self._log_path       = record_log
        self._calibrating    = True
        self._cal_samples    = []

        self.listener = EEGListener(stream_name, callback=self._on_sample)

    # ── calibration ─────────────────────────────────────────────────────────

    def _calibrate(self):
        print(f"[calibrate] collecting {BASELINE_SEC} s of resting EEG…")
        deadline = time.time() + BASELINE_SEC
        while time.time() < deadline:
            remaining = int(deadline - time.time())
            print(f"\r  {remaining} s remaining…", end="", flush=True)
            time.sleep(1)
        print()

        arr = np.array(self._cal_samples[-SFREQ * BASELINE_SEC:])
        powers = []
        for i in range(0, len(arr) - WIN_SAMPLES, WIN_SAMPLES // 2):
            powers.append(theta_power(arr[i : i + WIN_SAMPLES]))
        self._baseline = float(np.median(powers))
        print(f"[calibrate] baseline theta power = {self._baseline:.4f}")
        self._calibrating = False
        self._cal_samples.clear()

    # ── sample callback ──────────────────────────────────────────────────────

    def _on_sample(self, sample, sys_time, eeg_time):
        chs = np.array(sample[:8], dtype=np.float32)

        if self._calibrating:
            self._cal_samples.append(chs)
            return

        with self._lock:
            self._buf.append(chs)
            if len(self._buf) < WIN_SAMPLES:
                return

            arr = np.array(self._buf)     # (WIN_SAMPLES, n_channels)
            power = theta_power(arr)
            ratio = power / (self._baseline + 1e-12)
            triggered = False

            if ratio >= 1.0 + self.threshold:
                self._above_count += 1
            else:
                self._above_count = 0

            if (self._above_count >= self.confirm_windows
                    and (sys_time - self._last_trigger) > self.cooldown_sec):
                self._last_trigger = sys_time
                self._above_count  = 0
                triggered = True
                threading.Thread(
                    target=trigger_key,
                    args=(self.action_key,),
                    daemon=True,
                ).start()
                print(f"  ★ TRIGGERED  theta={power:.4f}  ratio={ratio:.3f}")

            self._events.append((sys_time, power, ratio, triggered))

            if len(self._events) % 20 == 0:
                print(f"  theta={power:.4f}  ratio_vs_baseline={ratio:.3f}  "
                      f"consecutive_above={self._above_count}")

    # ── public ───────────────────────────────────────────────────────────────

    def run(self):
        self.listener.start()
        self._calibrate()
        print(f"\n[trigger] running — threshold={self.threshold*100:.0f}%  "
              f"confirm={self.confirm_windows} windows  "
              f"cooldown={self.cooldown_sec}s")
        print("Press Ctrl-C to stop.\n")
        try:
            while True:
                time.sleep(0.1)
        except KeyboardInterrupt:
            pass
        finally:
            self.listener.stop()
            self._save_log()

    def _save_log(self):
        if not self._log_path or not self._events:
            return
        import csv
        with open(self._log_path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["timestamp", "theta_power", "ratio", "triggered"])
            w.writerows(self._events)
        print(f"[log] saved {len(self._events)} windows → {self._log_path}")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--stream",     default="UnicornRecorderLSLStream")
    p.add_argument("--threshold",  type=float, default=0.15,
                   help="fraction above baseline to trigger (default 0.15 = 15%%)")
    p.add_argument("--confirm",    type=int,   default=2,
                   help="consecutive windows above threshold before firing")
    p.add_argument("--cooldown",   type=float, default=1.0)
    p.add_argument("--key",        default="space")
    p.add_argument("--log",        default="logs/theta_trigger_log.csv")
    return p.parse_args()


if __name__ == "__main__":
    import os; os.makedirs("logs", exist_ok=True)
    args = parse_args()
    ThetaTrigger(
        stream_name=args.stream,
        threshold=args.threshold,
        confirm_windows=args.confirm,
        cooldown_sec=args.cooldown,
        action_key=args.key,
        record_log=args.log,
    ).run()
