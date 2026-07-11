"""
Approach 3 — GRU continuous control trigger.

Runs the trained GRU on each incoming 1-second window and maps
predicted classes to key hold/release for directional or continuous control.

Class→key mapping (matches event_ids2.json):
    0 = up_press / up_release  → hold 'up'
    2 = down_press             → hold 'down'
    4 = left_press             → hold 'left'
    6 = right_press            → hold 'right'
    8 = space_press            → tap 'space'

Run:
    python -m inference.gru_trigger \
        --model checkpoints/gru/<run>/best_model.pth \
        --config checkpoints/gru/<run>/config.json
"""

import argparse
import collections
import json
import time
import threading
import numpy as np
import torch

from utils.utils import EEGListener, trigger_key
from preprocessing.ceemdan import CEEMDANDenoiser


SFREQ       = 250
WIN_SAMPLES = int(SFREQ * 1.0)
STEP        = int(SFREQ * 0.25)     # new prediction every 250 ms

CLASS_TO_KEY = {
    0: ("up",    "hold"),
    2: ("down",  "hold"),
    4: ("left",  "hold"),
    6: ("right", "hold"),
    8: ("space", "tap"),
}
IDLE_CLASS = -1   # any class not in CLASS_TO_KEY = no action


class GRUTrigger:

    def __init__(
        self,
        model_path: str,
        config_path: str,
        stream_name: str,
        min_prob: float = 0.65,
        cooldown_sec: float = 0.4,
        record_log: str = None,
    ):
        with open(config_path) as f:
            cfg = json.load(f)
        self.n_channels = cfg["n_channels"]
        self.n_classes  = cfg["n_classes"]
        self.min_prob   = min_prob
        self.cooldown_sec = cooldown_sec

        from models.gru_model import EEGGRUModel
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model  = EEGGRUModel(
            n_channels=self.n_channels,
            n_classes=self.n_classes,
            hidden_size=cfg.get("hidden_size", 128),
            n_layers=cfg.get("n_layers", 2),
        ).to(self.device)
        self.model.load_state_dict(
            torch.load(model_path, map_location=self.device)
        )
        self.model.eval()
        print(f"[load] GRU loaded  classes={self.n_classes}  device={self.device}")

        self.denoiser = CEEMDANDenoiser()

        self._buf          = collections.deque(maxlen=WIN_SAMPLES)
        self._step_counter = 0
        self._last_trigger = {}   # key → last trigger time
        self._held_keys    = set()
        self._events       = []
        self._log_path     = record_log
        self._lock         = threading.Lock()

        self.listener = EEGListener(stream_name, callback=self._on_sample)

    @torch.no_grad()
    def _infer(self, arr: np.ndarray):
        """arr: (WIN_SAMPLES, n_channels) → predicted class, proba"""
        x = arr.T[np.newaxis]                          # (1, ch, time)
        x_clean = self.denoiser.transform(x)
        t = torch.tensor(x_clean, dtype=torch.float32).to(self.device)
        logits = self.model(t)
        proba  = torch.softmax(logits, dim=-1)[0].cpu().numpy()
        return int(proba.argmax()), proba

    def _act(self, pred_class, proba, sys_time):
        conf = proba[pred_class]
        if conf < self.min_prob:
            # release any held keys
            for k in list(self._held_keys):
                from pyKey import releaseKey
                releaseKey(k)
                self._held_keys.discard(k)
            return None, conf

        info = CLASS_TO_KEY.get(pred_class)
        if info is None:
            return None, conf

        key, mode = info
        now = sys_time
        last = self._last_trigger.get(key, 0)

        if mode == "tap" and (now - last) > self.cooldown_sec:
            self._last_trigger[key] = now
            threading.Thread(target=trigger_key, args=(key,), daemon=True).start()
            print(f"  ★ TAP  {key}  prob={conf:.3f}")

        elif mode == "hold":
            if key not in self._held_keys:
                from pyKey import pressKey
                pressKey(key)
                self._held_keys.add(key)
                print(f"  ▼ HOLD {key}  prob={conf:.3f}")
            # release other held keys
            for k in list(self._held_keys):
                if k != key:
                    from pyKey import releaseKey
                    releaseKey(k)
                    self._held_keys.discard(k)

        return key, conf

    def _on_sample(self, sample, sys_time, eeg_time):
        chs = np.array(sample[:8], dtype=np.float32)
        with self._lock:
            self._buf.append(chs)
            self._step_counter += 1
            if len(self._buf) < WIN_SAMPLES:
                return
            if self._step_counter % STEP != 0:
                return

            arr   = np.array(self._buf)
            pred, proba = self._infer(arr)
            key, conf   = self._act(pred, proba, sys_time)
            self._events.append((sys_time, pred, conf, key))

    def run(self):
        self.listener.start()
        print(f"[trigger] GRU running  min_prob={self.min_prob}")
        print("Press Ctrl-C to stop.\n")
        try:
            while True:
                time.sleep(0.1)
        except KeyboardInterrupt:
            pass
        finally:
            for k in self._held_keys:
                try:
                    from pyKey import releaseKey; releaseKey(k)
                except Exception:
                    pass
            self.listener.stop()
            self._save_log()

    def _save_log(self):
        if not self._log_path or not self._events:
            return
        import csv
        with open(self._log_path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["timestamp", "pred_class", "confidence", "key"])
            w.writerows(self._events)
        print(f"[log] saved → {self._log_path}")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model",    required=True)
    p.add_argument("--config",   required=True)
    p.add_argument("--stream",   default="UnicornRecorderLSLStream")
    p.add_argument("--min_prob", type=float, default=0.65)
    p.add_argument("--cooldown", type=float, default=0.4)
    p.add_argument("--log",      default="logs/gru_trigger_log.csv")
    return p.parse_args()


if __name__ == "__main__":
    import os; os.makedirs("logs", exist_ok=True)
    args = parse_args()
    GRUTrigger(
        model_path=args.model,
        config_path=args.config,
        stream_name=args.stream,
        min_prob=args.min_prob,
        cooldown_sec=args.cooldown,
        record_log=args.log,
    ).run()
