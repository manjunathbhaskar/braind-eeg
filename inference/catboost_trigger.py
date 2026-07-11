"""
Approach 2 — CatBoost trigger (trained model, live inference).

Loads a trained CatBoost model from a checkpoint, runs sliding-window
inference on the live LSL stream, and fires a key when the model
predicts the target class with high enough confidence.

Run (after training):
    python -m inference.catboost_trigger \
        --model checkpoints/catboost/<run>/model.pkl \
        --target_class 1 \
        --min_prob 0.70
"""

import argparse
import collections
import time
import threading
import pickle
import numpy as np

from utils.utils import EEGListener, trigger_key


SFREQ       = 250
WIN_SAMPLES = int(SFREQ * 1.0)     # 1 s window — matches training


class CatBoostTrigger:

    def __init__(
        self,
        model_path: str,
        stream_name: str,
        target_class: int = 1,
        min_prob: float = 0.70,
        cooldown_sec: float = 1.0,
        action_key: str = "space",
        record_log: str = None,
    ):
        print(f"[load] loading model from {model_path}…")
        with open(model_path, "rb") as f:
            self.model = pickle.load(f)

        self.target_class = target_class
        self.min_prob     = min_prob
        self.cooldown_sec = cooldown_sec
        self.action_key   = action_key

        self._buf          = collections.deque(maxlen=WIN_SAMPLES)
        self._last_trigger = 0.0
        self._events       = []
        self._log_path     = record_log
        self._lock         = threading.Lock()

        self.listener = EEGListener(stream_name, callback=self._on_sample)

    def _on_sample(self, sample, sys_time, eeg_time):
        chs = np.array(sample[:8], dtype=np.float32)
        with self._lock:
            self._buf.append(chs)
            if len(self._buf) < WIN_SAMPLES:
                return

            # shape: (1, n_channels, n_times)
            arr = np.array(self._buf).T[np.newaxis]   # (1, 8, 250)

            try:
                proba = self.model.predict_proba(arr)[0]
            except Exception as e:
                print(f"[warn] inference error: {e}")
                return

            confidence = proba[self.target_class]
            triggered  = False

            if (confidence >= self.min_prob
                    and (sys_time - self._last_trigger) > self.cooldown_sec):
                self._last_trigger = sys_time
                triggered = True
                threading.Thread(
                    target=trigger_key,
                    args=(self.action_key,),
                    daemon=True,
                ).start()
                print(f"  ★ TRIGGERED  prob={confidence:.3f}")

            self._events.append((sys_time, confidence, triggered))

            if len(self._events) % 10 == 0:
                print(f"  class_{self.target_class}_prob={confidence:.3f}")

    def run(self):
        self.listener.start()
        print(f"[trigger] CatBoost running  target_class={self.target_class}  "
              f"min_prob={self.min_prob}  cooldown={self.cooldown_sec}s")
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
            w.writerow(["timestamp", "confidence", "triggered"])
            w.writerows(self._events)
        print(f"[log] saved → {self._log_path}")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model",        required=True)
    p.add_argument("--stream",       default="UnicornRecorderLSLStream")
    p.add_argument("--target_class", type=int,   default=1)
    p.add_argument("--min_prob",     type=float, default=0.70)
    p.add_argument("--cooldown",     type=float, default=1.0)
    p.add_argument("--key",          default="space")
    p.add_argument("--log",          default="logs/catboost_trigger_log.csv")
    return p.parse_args()


if __name__ == "__main__":
    import os; os.makedirs("logs", exist_ok=True)
    args = parse_args()
    CatBoostTrigger(
        model_path=args.model,
        stream_name=args.stream,
        target_class=args.target_class,
        min_prob=args.min_prob,
        cooldown_sec=args.cooldown,
        action_key=args.key,
        record_log=args.log,
    ).run()
