from __future__ import annotations

import json
import os
import threading
import time
from datetime import datetime, timezone

import app as base


def _seconds_until_cutoff() -> float:
    raw = os.getenv("ERV_STOP_AT_UTC", "2026-12-29T12:00:00+00:00")
    cutoff = datetime.fromisoformat(raw.replace("Z", "+00:00"))
    if cutoff.tzinfo is None:
        cutoff = cutoff.replace(tzinfo=timezone.utc)
    return (cutoff - datetime.now(timezone.utc)).total_seconds()


def main() -> None:
    if os.getenv("ERV_OVERNIGHT_TRAIN") != "1":
        raise SystemExit("Set ERV_OVERNIGHT_TRAIN=1 to run the bounded overnight curriculum.")
    if base.MAX_ITERATIONS != 0:
        raise SystemExit("Overnight mode requires ERV_MAX_ITERATIONS=0; the timer controls the stop.")

    segment_limit = int(os.getenv("ERV_SEGMENT_SECONDS", "20400"))
    safety_margin = int(os.getenv("ERV_STOP_MARGIN_SECONDS", "240"))
    seconds = min(float(segment_limit), _seconds_until_cutoff() - safety_margin)
    if seconds < 120:
        raise SystemExit("The 09:00 Argentina deadline has passed or there is not enough time to finish safely.")

    base.stop_event.clear()
    stop_at = datetime.now(timezone.utc).timestamp() + seconds
    timer = threading.Timer(seconds, base.stop_event.set)
    timer.daemon = True
    timer.start()
    print(json.dumps({
        "event": "overnight_segment_started",
        "seconds": int(seconds),
        "stop_at_utc": datetime.fromtimestamp(stop_at, timezone.utc).isoformat(),
        "deadline_utc": os.getenv("ERV_STOP_AT_UTC"),
        "training_focus": [
            "four-corner RFS chains on both attacking directions",
            "close control and anti-skid recovery",
            "defensive pressure and goal-lane cover",
            "unmarked-space exploitation and varied attacking lanes",
            "balanced 1v1, 2v2, 3v3 and 4v4",
        ],
    }, indent=2))
    try:
        base.train_loop()
    finally:
        timer.cancel()
    print("ERV_OVERNIGHT_RESULT", json.dumps(base.status, sort_keys=True))


if __name__ == "__main__":
    main()
