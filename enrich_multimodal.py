"""
enrich_multimodal.py - CLI Entrypoint for Full-Video AI Analysis

Removes the legacy 5-word caption restriction and delegates to the persistent
AnalysisQueueManager so every Reel without a completed full-video analysis
is processed safely and resumably.
"""

import time
from queue_manager import queue_manager


def main() -> None:
    status = queue_manager.get_status_summary()
    print(
        f"Total Reels: {status['total_reels']} | "
        f"Completed: {status['completed_reels']} | "
        f"Pending: {status['pending_reels']} | "
        f"Failed: {status['failed_reels']}"
    )

    res = queue_manager.start(include_failed=False)
    print(res.get("message"))
    if not res.get("started"):
        return

    try:
        while queue_manager.is_running():
            time.sleep(2)
    except KeyboardInterrupt:
        print("\nInterrupted by user. Pausing queue cleanly...")
        queue_manager.pause()


if __name__ == "__main__":
    main()
