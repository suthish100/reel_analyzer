"""
notifications.py - Dashboard & Windows Desktop Notification Manager

Maintains a thread-safe notification history for the dashboard UI and triggers
non-blocking Windows desktop notifications for key lifecycle events.
"""

import logging
import subprocess
import threading
import uuid
from collections import deque
from datetime import datetime, timezone
from typing import Any, Dict, List

logger = logging.getLogger("reelvault.notifications")

_notif_lock = threading.RLock()
_notifications: deque = deque(maxlen=50)


def add_notification(
    title: str,
    message: str,
    level: str = "info",  # info, success, warning, error, quota_exhausted
    desktop: bool = False,
) -> Dict[str, Any]:
    """Records a notification for the dashboard and optionally shows a Windows toast."""
    entry = {
        "id": str(uuid.uuid4())[:8],
        "title": title,
        "message": message,
        "level": level,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }
    with _notif_lock:
        _notifications.appendleft(entry)

    logger.info("[%s] %s: %s", level.upper(), title, message.replace("\n", " "))

    if desktop:
        threading.Thread(
            target=_send_windows_toast,
            args=(title, message),
            daemon=True,
        ).start()

    return entry


def get_notifications(limit: int = 20) -> List[Dict[str, Any]]:
    with _notif_lock:
        return list(_notifications)[:limit]


def clear_notifications() -> None:
    with _notif_lock:
        _notifications.clear()


def _send_windows_toast(title: str, message: str) -> None:
    """Best-effort non-blocking Windows desktop notification via PowerShell."""
    try:
        safe_title = title.replace("'", "''").replace("\n", " ")[:80]
        safe_msg = message.replace("'", "''").replace("\n", " ")[:200]
        ps_script = (
            "[Windows.UI.Notifications.ToastNotificationManager, Windows.UI.Notifications, ContentType = WindowsRuntime] > $null;"
            "$template = [Windows.UI.Notifications.ToastNotificationManager]::GetTemplateContent([Windows.UI.Notifications.ToastTemplateType]::ToastText02);"
            "$textNodes = $template.GetElementsByTagName('text');"
            f"$textNodes.Item(0).AppendChild($template.CreateTextNode('{safe_title}')) > $null;"
            f"$textNodes.Item(1).AppendChild($template.CreateTextNode('{safe_msg}')) > $null;"
            "$toast = [Windows.UI.Notifications.ToastNotification]::new($template);"
            "[Windows.UI.Notifications.ToastNotificationManager]::CreateToastNotifier('ReelVault').Show($toast);"
        )
        subprocess.run(
            ["powershell", "-NoProfile", "-WindowStyle", "Hidden", "-Command", ps_script],
            capture_output=True,
            timeout=5,
        )
    except Exception:
        # Silently ignore if Windows toast API is unavailable in headless/restricted environment
        pass
